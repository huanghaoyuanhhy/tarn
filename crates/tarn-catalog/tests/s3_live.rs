//! Live S3-compatible integration tests for the catalog's version chain.
//!
//! Ignored by default because they need a running S3-compatible endpoint
//! (`RustFS`, `MinIO`, AWS S3, ...) and a pre-created bucket. Run with:
//!
//! ```text
//! TARN_TEST_S3_ENDPOINT=http://127.0.0.1:9000 \
//! TARN_TEST_S3_BUCKET=tarn-test \
//! TARN_TEST_S3_ACCESS_KEY=... \
//! TARN_TEST_S3_SECRET_KEY=... \
//! cargo test -p tarn-catalog --test s3_live -- --ignored --test-threads=1
//! ```
//!
//! `TARN_TEST_S3_REGION` defaults to `us-east-1`. Every test run uses a fresh
//! base path inside the bucket unless `TARN_TEST_S3_BASE_PATH` is set.
//! `scripts/rustfs-live-test.sh` starts a throwaway `RustFS` and runs both
//! the `tarn-storage` and `tarn-catalog` live S3 suites.

mod common;

use tarn_core::source::{Credentials, S3ProviderConfig, SourceSpec};

fn live_spec() -> Option<SourceSpec> {
    let endpoint = std::env::var("TARN_TEST_S3_ENDPOINT").ok()?;
    let bucket = std::env::var("TARN_TEST_S3_BUCKET").ok()?;
    let access_key_id = std::env::var("TARN_TEST_S3_ACCESS_KEY").ok()?;
    let secret_access_key = std::env::var("TARN_TEST_S3_SECRET_KEY").ok()?;
    let region = std::env::var("TARN_TEST_S3_REGION").unwrap_or_else(|_| "us-east-1".into());
    let base_path = std::env::var("TARN_TEST_S3_BASE_PATH")
        .unwrap_or_else(|_| format!("tarn-live-{}", uuid::Uuid::new_v4().simple()));

    Some(SourceSpec::S3(S3ProviderConfig {
        bucket,
        base_path,
        region: Some(region),
        endpoint: Some(endpoint),
        force_path_style: true,
        cred: Credentials::Static {
            access_key_id,
            secret_access_key,
            session_token: None,
        },
    }))
}

fn expect_live() -> SourceSpec {
    live_spec().unwrap_or_else(|| {
        panic!(
            "live S3 tests were explicitly requested but no endpoint is configured: \
             set TARN_TEST_S3_ENDPOINT, TARN_TEST_S3_BUCKET, TARN_TEST_S3_ACCESS_KEY \
             and TARN_TEST_S3_SECRET_KEY"
        )
    })
}

fn source_spec(bucket: &str) -> SourceSpec {
    SourceSpec::S3(S3ProviderConfig {
        bucket: bucket.into(),
        base_path: String::new(),
        region: Some("us-east-1".into()),
        endpoint: None,
        force_path_style: true,
        cred: Credentials::Anonymous,
    })
}

#[tokio::test]
#[ignore = "requires a live S3-compatible endpoint"]
async fn repository_lifecycle_over_s3() {
    let spec = expect_live();
    common::assert_catalog_lifecycle(&spec, source_spec, "s3-live").await;
}
