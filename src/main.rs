//! Tarn entry point: currently only loads the startup configuration; the HTTP
//! service is not implemented yet.

mod config;

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use tracing::{error, info};
use tracing_subscriber::EnvFilter;

use config::Config;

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

    let catalog = &config.catalog;
    let pc = &catalog.provider_config;
    info!(path = %path.display(), "loaded config");
    info!(
        provider = catalog.provider.as_str(),
        bucket = %pc.bucket,
        base_path = %pc.base_path,
        region = ?pc.region,
        endpoint = ?pc.endpoint,
        force_path_style = pc.force_path_style,
        cred = pc.cred.kind(),
        "catalog configured",
    );
    Ok(())
}
