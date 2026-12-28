//! Tarn entry point: loads the startup configuration, initializes the catalog
//! over object storage and either serves the HTTP API or drives an index
//! build from the command line.

mod config;
mod index_build;
mod service;
mod transport;

#[cfg(test)]
mod ann_e2e;

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Duration;

use clap::{Parser, Subcommand};
use tracing::{error, info, warn};
use tracing_subscriber::EnvFilter;

use config::{Config, VaultConfig};
use tarn_catalog::Catalog;
use tarn_core::tenant::{DEFAULT_TENANT, TenantId};
use tarn_storage::opendal::ObjectStore;
use transport::http::{AppState, router};

/// Tarn command-line arguments.
#[derive(Parser)]
#[command(name = "tarn", version, about = "Tarn server")]
struct Args {
    /// Path to the TOML configuration file.
    ///
    /// Resolution order: `--config <path>` → `TARN_CONFIG` env var →
    /// `tarn.toml` in the working directory (clap applies CLI > env > default).
    #[arg(
        long,
        value_name = "PATH",
        env = "TARN_CONFIG",
        default_value = "tarn.toml"
    )]
    config: PathBuf,
    /// The subcommand to run; absent means `serve`.
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand)]
enum Command {
    /// Serve the HTTP API — the default when no subcommand is given.
    Serve,
    /// Capture an immutable build plan for one mount and drive the build
    /// through the implemented chain (plan → training → Map → Reduce →
    /// frozen output list). Prints the identities a later resume needs.
    #[command(name = "index-build")]
    Build {
        /// The mount path to build an index for, e.g. `/finance/reports`.
        #[arg(long, value_name = "MOUNT")]
        mount: String,
        /// Number of IVF clusters to train (default 4096).
        #[arg(long, default_value_t = 4096, value_name = "K")]
        clusters: u32,
        /// Target number of TIDX segments (default 16).
        #[arg(long, default_value_t = 16, value_name = "S")]
        segments: u32,
        /// Optional override for the maximum sampled training rows.
        #[arg(long, value_name = "ROWS")]
        sample_rows: Option<usize>,
        /// Maximum concurrent Map / Reduce stage tasks (default 1).
        #[arg(long, default_value_t = 1, value_name = "N")]
        concurrency: usize,
    },
    /// Resume an existing build by its plan identity: completed stages are
    /// reused after revalidation, incomplete stages retry with fresh
    /// attempt identities.
    #[command(name = "index-resume")]
    Resume {
        /// The tenant the build's workspace lives under.
        #[arg(long, default_value = DEFAULT_TENANT, value_name = "TENANT")]
        tenant: TenantId,
        /// The index identity the build reported.
        #[arg(long, value_name = "INDEX")]
        index: String,
        /// The plan identity the build reported.
        #[arg(long, value_name = "PLAN")]
        plan: String,
        /// Maximum concurrent Map / Reduce stage tasks (default 1).
        #[arg(long, default_value_t = 1, value_name = "N")]
        concurrency: usize,
    },
}

#[tokio::main]
async fn main() -> ExitCode {
    init_tracing();
    match try_main().await {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(err) => {
            error!(%err, "startup failed");
            ExitCode::FAILURE
        }
    }
}

/// Install the global tracing subscriber: honors `RUST_LOG` when set, `info` otherwise.
fn init_tracing() {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    tracing_subscriber::fmt().with_env_filter(filter).init();
}

/// Returns whether the invocation completed successfully; terminal build
/// outcomes (invalidated, cancelled, failed) report `false` after printing
/// their reasons.
async fn try_main() -> Result<bool, Box<dyn std::error::Error>> {
    let args = Args::parse();
    let config = Config::load(&args.config).await?;
    match args.command {
        None | Some(Command::Serve) => serve(config).await.map(|()| true),
        Some(Command::Build {
            mount,
            clusters,
            segments,
            sample_rows,
            concurrency,
        }) => {
            index_build::run_build(
                &config,
                &mount,
                index_build::CliBuildOptions {
                    clusters,
                    segments,
                    sample_rows,
                    concurrency,
                },
            )
            .await
        }
        Some(Command::Resume {
            tenant,
            index,
            plan,
            concurrency,
        }) => index_build::run_resume(&config, &tenant, &index, &plan, concurrency).await,
    }
}

/// Build the index plane's read-through cache when `[index.cache]` enables
/// it; `None` leaves the index reads uncached.
///
/// # Errors
/// An invalid cache section, or a failed cache build (for example an
/// unavailable `io_uring` engine).
async fn build_index_cache(
    config: &Config,
) -> Result<Option<Arc<tarn_storage::cache::IndexObjectCache>>, Box<dyn std::error::Error>> {
    let Some(cache_config) = config.index.cache.build()? else {
        return Ok(None);
    };
    let cache = tarn_storage::cache::IndexObjectCache::build(cache_config.clone()).await?;
    info!(
        layout = ?cache_config.layout,
        engine = ?cache_config.engine,
        dir = %cache_config.dir.display(),
        "index cache configured"
    );
    Ok(Some(Arc::new(cache)))
}

async fn serve(config: Config) -> Result<(), Box<dyn std::error::Error>> {
    let provider = config.storage.provider_name();
    info!(provider, "loaded config");
    match &config.storage {
        tarn_core::source::SourceSpec::S3(pc) => info!(
            bucket = %pc.bucket,
            base_path = %pc.base_path,
            region = ?pc.region,
            endpoint = ?pc.endpoint,
            force_path_style = pc.force_path_style,
            cred = pc.cred.kind(),
            "storage configured"
        ),
        tarn_core::source::SourceSpec::Gcs(pc) => info!(
            bucket = %pc.bucket,
            base_path = %pc.base_path,
            endpoint = ?pc.endpoint,
            scope = ?pc.scope,
            cred = pc.cred.kind(),
            "storage configured"
        ),
        tarn_core::source::SourceSpec::Fs(fs) => {
            // The fs backend's conditional writes are only serialized within
            // this process: concurrent writers against one root can
            // silently fork commits, so it is a testing and experience
            // backend, never a production one.
            warn!(
                root = %fs.root,
                "fs storage is for local testing and experience only; \
                 production requires an S3-compatible or GCS store with atomic \
                 and conditional writes"
            );
            info!(root = %fs.root, "storage configured");
        }
        tarn_core::source::SourceSpec::Ram => info!("storage configured"),
    }

    let store = ObjectStore::from_source_spec(&config.storage)?;
    // Fail fast on vault misconfiguration before any catalog write happens.
    let vault = config.vault.build()?;
    match &config.vault {
        VaultConfig::Static(static_config) => info!(
            vault = "static",
            key_id = %static_config.key_id,
            "credential vault configured"
        ),
        other => info!(vault = other.provider_name(), "credential vault configured"),
    }
    let catalog = Catalog::with_cache_ttl(
        store.clone(),
        vault,
        Duration::from_secs(config.catalog.cache_ttl_seconds),
    );
    // The epoch is generated for a fresh catalog and only changes when the
    // whole catalog is deliberately reinitialized. `init` returns the stored
    // epoch, so an existing catalog reports its actual epoch.
    let epoch = uuid::Uuid::new_v4().to_string();
    let stored_epoch = catalog.init(&epoch).await?;
    info!(
        epoch = %stored_epoch,
        cache_ttl_seconds = config.catalog.cache_ttl_seconds,
        "catalog initialized"
    );

    // One store cache per process: every service that reads Source data is
    // composed over this handle, because a `ram` Source is process-local
    // memory and two caches would address two different stores.
    let store_cache = tarn_storage::store_cache::ObjectStoreCache::new();
    let mount_service = crate::service::MountService::new(catalog.clone(), store_cache);
    let index_cache = build_index_cache(&config).await?;
    let app = router(Arc::new(AppState {
        service: mount_service.clone(),
        search: crate::service::SearchService::with_index_cache(mount_service, store, index_cache),
        catalog,
    }));
    let listener = tokio::net::TcpListener::bind(&config.server.bind).await?;
    info!(bind = %config.server.bind, "tarn listening");
    axum::serve(listener, app).await?;
    Ok(())
}
