//! Tarn entry point: loads the startup configuration, initializes the catalog
//! over object storage and serves the HTTP API.

mod config;
mod index_build;
mod service;
mod transport;

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use clap::Parser;
use tracing::{error, info};
use tracing_subscriber::EnvFilter;

use config::{Config, VaultConfig};
use tarn_catalog::repository::Catalog;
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
}

#[tokio::main]
async fn main() -> ExitCode {
    init_tracing();
    match try_main().await {
        Ok(()) => ExitCode::SUCCESS,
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

async fn try_main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let path = &args.config;
    let config = Config::load(path).await?;

    let provider = config.storage.provider_name();
    info!(path = %path.display(), provider, "loaded config");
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
        tarn_core::source::SourceSpec::Fs(fs) => info!(root = %fs.root, "storage configured"),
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
    let catalog = Catalog::new(store, vault);
    // The epoch is generated for a fresh catalog and only changes when the
    // whole catalog is deliberately reinitialized. `init` returns the stored
    // descriptor, so an existing catalog reports its actual epoch.
    let epoch = uuid::Uuid::new_v4().to_string();
    let descriptor = catalog.init(&epoch).await?;
    info!(epoch = %descriptor.epoch, "catalog initialized");

    // One data plane per process: every service that reads Source data is
    // composed over this handle, because a `ram` Source is process-local
    // memory and two planes would address two different stores.
    let data_plane = tarn_storage::data_plane::DataPlane::new();
    let mount_service = crate::service::MountService::new(catalog.clone(), data_plane);
    let app = router(Arc::new(AppState {
        service: mount_service.clone(),
        search: crate::service::SearchService::new(mount_service),
        catalog,
    }));
    let listener = tokio::net::TcpListener::bind(&config.server.bind).await?;
    info!(bind = %config.server.bind, "tarn listening");
    axum::serve(listener, app).await?;
    Ok(())
}
