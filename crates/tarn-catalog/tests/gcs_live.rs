//! Live Google Cloud Storage integration tests for the catalog's version
//! chain.
//!
//! Ignored by default because they need a real GCS bucket (or emulator that
//! honors `ifGenerationMatch=0`). Run with Application Default Credentials:
//!
//! ```text
//! TARN_TEST_GCS_BUCKET=my-tarn-test-bucket \
//! cargo test -p tarn-catalog --test gcs_live -- --ignored --test-threads=1
//! ```
//!
//! Optional overrides:
//! - `TARN_TEST_GCS_BASE_PATH`: prefix inside the bucket (defaults to a fresh
//!   `tarn-live-<uuid>` prefix per run)
//! - `TARN_TEST_GCS_KEY_PATH`: path to a service account JSON file (uses ADC
//!   when omitted)
//! - `TARN_TEST_GCS_ENDPOINT`: custom GCS endpoint (e.g. local emulator)
//! - `TARN_TEST_GCS_ANONYMOUS=1`: skip signing (for public/emulator endpoints)

mod common;

use tarn_core::source::{GcsCredentials, GcsProviderConfig, SourceSpec};

fn live_spec() -> Option<SourceSpec> {
    let bucket = std::env::var("TARN_TEST_GCS_BUCKET").ok()?;
    let endpoint = std::env::var("TARN_TEST_GCS_ENDPOINT").ok();
    let base_path = std::env::var("TARN_TEST_GCS_BASE_PATH")
        .unwrap_or_else(|_| format!("tarn-live-{}", uuid::Uuid::new_v4().simple()));
    let anonymous = matches!(
        std::env::var("TARN_TEST_GCS_ANONYMOUS").as_deref(),
        Ok("1" | "true" | "TRUE")
    );
    let cred = if anonymous {
        GcsCredentials::Anonymous
    } else if let Ok(key_path) = std::env::var("TARN_TEST_GCS_KEY_PATH") {
        GcsCredentials::ServiceAccount {
            key: None,
            key_path: Some(key_path),
        }
    } else {
        GcsCredentials::Adc {
            service_account: None,
        }
    };

    Some(SourceSpec::Gcs(GcsProviderConfig {
        bucket,
        base_path,
        endpoint,
        scope: None,
        cred,
    }))
}

fn expect_live() -> SourceSpec {
    live_spec().unwrap_or_else(|| {
        panic!(
            "live GCS tests were explicitly requested but no bucket is configured: \
             set TARN_TEST_GCS_BUCKET (and optionally TARN_TEST_GCS_KEY_PATH or \
             TARN_TEST_GCS_ENDPOINT)"
        )
    })
}

fn source_spec(bucket: &str) -> SourceSpec {
    SourceSpec::Gcs(GcsProviderConfig {
        bucket: bucket.into(),
        base_path: String::new(),
        endpoint: None,
        scope: None,
        cred: GcsCredentials::Anonymous,
    })
}

#[tokio::test]
#[ignore = "requires a live GCS bucket or emulator"]
async fn repository_lifecycle_over_gcs() {
    let spec = expect_live();
    common::assert_catalog_lifecycle(&spec, source_spec, "gcs-live").await;
}
