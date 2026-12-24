//! Live Google Cloud Storage integration tests for the catalog's conditional
//! writes (`ifGenerationMatch=0`) and streaming object creation.
//!
//! These tests are ignored by default because they need a real GCS bucket (or
//! a GCS emulator that honors `ifGenerationMatch=0`). Run them with Application
//! Default Credentials (e.g. GCE VM service account or
//! `gcloud auth application-default login`):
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
//!
//! Run the tests serially: each `#[tokio::test]` has its own runtime, and the
//! shared HTTP client must not outlive one test runtime while another uses it.

use std::sync::Arc;

use tarn_catalog::repository::{Catalog, RepoError};
use tarn_core::source::{GcsCredentials, GcsProviderConfig, SourceName, SourceSpec};
use tarn_core::vault::Vault;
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
async fn create_new_is_mutually_exclusive_over_gcs() {
    let spec = expect_live();
    let store = Arc::new(ObjectStore::from_source_spec(&spec).unwrap());
    let key = format!(
        "_tarn/v1/live/create-{}.json",
        uuid::Uuid::new_v4().simple()
    );

    let mut tasks = tokio::task::JoinSet::new();
    for payload in ["writer-a", "writer-b"] {
        let store = Arc::clone(&store);
        let key = key.clone();
        tasks.spawn(async move { store.create_new(&key, payload.as_bytes()).await });
    }

    let mut wins = 0;
    while let Some(joined) = tasks.join_next().await {
        match joined.unwrap() {
            Ok(()) => wins += 1,
            Err(StoreError::ConditionNotMatch) => {}
            Err(err) => panic!("unexpected store error: {err}"),
        }
    }
    assert_eq!(
        wins, 1,
        "ifGenerationMatch=0 must admit exactly one creator"
    );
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

#[tokio::test]
#[ignore = "requires a live GCS bucket or emulator"]
async fn repository_lifecycle_over_gcs() {
    let spec = expect_live();
    let catalog = Catalog::new(ObjectStore::from_source_spec(&spec).unwrap(), Vault::Noop);
    catalog.init("epoch-live").await.unwrap();

    let name = SourceName::new(format!("gcs-live-{}", uuid::Uuid::new_v4().simple())).unwrap();

    let created = catalog
        .sources()
        .put(&name, source_spec("bucket-a"), 100)
        .await
        .unwrap();
    assert!(created.created);
    assert_eq!(created.entity.created_at, 100);
    assert_eq!(catalog.sources().get(&name).await.unwrap(), created.entity);

    let updated = catalog
        .sources()
        .put(&name, source_spec("bucket-b"), 200)
        .await
        .unwrap();
    assert!(!updated.created);
    assert_eq!(updated.entity.created_at, 100);
    assert_ne!(updated.entity.revision, created.entity.revision);

    catalog.sources().delete(&name, 300).await.unwrap();
    assert!(matches!(
        catalog.sources().get(&name).await,
        Err(RepoError::NotFound)
    ));
    assert!(
        catalog.sources().list().await.unwrap().is_empty(),
        "deletion is absence from the snapshot, not a tombstone"
    );

    let recreated = catalog
        .sources()
        .put(&name, source_spec("bucket-c"), 400)
        .await
        .unwrap();
    assert!(recreated.created);
    assert_eq!(recreated.entity.created_at, 400);
    assert_eq!(recreated.entity.spec, source_spec("bucket-c"));
}

#[tokio::test]
#[ignore = "requires a live GCS bucket or emulator"]
async fn recreate_after_delete_gets_a_fresh_revision_over_gcs() {
    let spec = expect_live();
    let catalog = Catalog::new(ObjectStore::from_source_spec(&spec).unwrap(), Vault::Noop);
    catalog.init("epoch-live").await.unwrap();

    let name = SourceName::new(format!("gcs-aba-{}", uuid::Uuid::new_v4().simple())).unwrap();

    let first = catalog
        .sources()
        .put(&name, source_spec("bucket-a"), 100)
        .await
        .unwrap();
    catalog.sources().delete(&name, 200).await.unwrap();
    let recreated = catalog
        .sources()
        .put(&name, source_spec("bucket-a"), 300)
        .await
        .unwrap();

    assert!(recreated.created);
    assert_ne!(recreated.entity.revision, first.entity.revision);
    assert_eq!(
        catalog.sources().get(&name).await.unwrap().revision,
        recreated.entity.revision
    );
}
