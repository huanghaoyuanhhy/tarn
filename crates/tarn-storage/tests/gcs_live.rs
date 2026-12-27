//! Live Google Cloud Storage integration tests for `ObjectStore::create_new`
//! (`ifGenerationMatch=0`) and streaming object creation.
//!
//! Ignored by default because they require a real GCS bucket or emulator that
//! honors `ifGenerationMatch=0`. Run with:
//!
//! ```text
//! TARN_TEST_GCS_BUCKET=my-tarn-test-bucket \
//! cargo test -p tarn-storage --test gcs_live -- --ignored --test-threads=1
//! ```

mod common;

use tarn_core::source::{GcsCredentials, GcsProviderConfig, SourceSpec};
use tarn_storage::opendal::{ObjectStore, StoreError};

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

#[tokio::test]
#[ignore = "requires a live GCS bucket or emulator"]
async fn create_new_is_mutually_exclusive_over_gcs() {
    let spec = expect_live();
    common::assert_create_new_is_mutually_exclusive(&spec, "ifGenerationMatch=0").await;
}

#[tokio::test]
#[ignore = "requires a live GCS bucket or emulator"]
async fn create_new_streaming_is_atomic_and_exclusive_over_gcs() {
    let spec = expect_live();
    let store = ObjectStore::from_source_spec(&spec).unwrap();
    let key = format!(
        "_tarn/v1/live/stream-{}.tidx",
        uuid::Uuid::new_v4().simple()
    );
    let expected: Vec<u8> = (0..100_000u32).map(|i| (i % 251) as u8).collect();

    let mut writer = store
        .create_new_streaming(&key, 32 * 1024, 2)
        .await
        .unwrap();
    for chunk in expected.chunks(7_531) {
        writer.write(chunk.to_vec()).await.unwrap();
    }
    writer.close().await.unwrap();

    let stored = store.read_plain(&key).await.unwrap().unwrap();
    assert_eq!(stored.as_ref(), expected.as_slice());
    assert_eq!(
        store.read_range(&key, 100, 164).await.unwrap().as_ref(),
        &expected[100..164]
    );
    assert_eq!(
        store.read_suffix(&key, 32).await.unwrap().as_ref(),
        &expected[expected.len() - 32..]
    );

    // A second streaming create against the same key must lose with
    // ConditionNotMatch (at initiate or close).
    let duplicate = async {
        let mut second = store.create_new_streaming(&key, 32 * 1024, 2).await?;
        second.write(b"duplicate".to_vec()).await?;
        second.close().await
    }
    .await;
    assert!(
        matches!(duplicate, Err(StoreError::ConditionNotMatch)),
        "expected ConditionNotMatch, got {duplicate:?}"
    );

    // An aborted streaming upload leaves no visible object behind.
    let aborted_key = format!(
        "_tarn/v1/live/aborted-{}.tidx",
        uuid::Uuid::new_v4().simple()
    );
    let mut aborted = store
        .create_new_streaming(&aborted_key, 32 * 1024, 2)
        .await
        .unwrap();
    aborted.write(b"partial".to_vec()).await.unwrap();
    aborted.abort().await.unwrap();
    assert!(store.read_plain(&aborted_key).await.unwrap().is_none());
}
