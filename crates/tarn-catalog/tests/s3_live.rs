//! Live S3-compatible integration tests for the catalog's conditional writes.
//!
//! These tests are ignored by default because they need a running
//! S3-compatible endpoint (`RustFS`, `MinIO`, AWS S3, ...) and a pre-created
//! bucket. Run them with:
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
//! base path inside the bucket unless `TARN_TEST_S3_BASE_PATH` is set, so runs
//! do not interfere with each other. `scripts/rustfs-live-test.sh` downloads
//! and starts a throwaway `RustFS`, creates the bucket and runs these tests.
//! Run the tests serially: each `#[tokio::test]` has its own runtime, and the
//! shared HTTP client must not outlive one test runtime while another uses it.

use std::sync::Arc;

use tarn_catalog::layout::source_key;
use tarn_catalog::repository::{Catalog, RepoError};
use tarn_core::source::{Credentials, S3ProviderConfig, SourceName, SourceSpec};
use tarn_core::vault::Vault;
use tarn_storage::opendal::{ObjectStore, StoreError};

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

/// Skip the test (rather than fail) when the live endpoint is not configured.
fn spec_or_skip() -> Option<SourceSpec> {
    let spec = live_spec();
    if spec.is_none() {
        eprintln!(
            "skipping live S3 test: set TARN_TEST_S3_ENDPOINT, TARN_TEST_S3_BUCKET, \
             TARN_TEST_S3_ACCESS_KEY and TARN_TEST_S3_SECRET_KEY"
        );
    }
    spec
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
async fn create_new_is_mutually_exclusive_over_s3() {
    let Some(spec) = spec_or_skip() else {
        return;
    };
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
    assert_eq!(wins, 1, "If-None-Match must admit exactly one creator");
}

#[tokio::test]
#[ignore = "requires a live S3-compatible endpoint"]
async fn compare_and_swap_has_one_winner_over_s3() {
    let Some(spec) = spec_or_skip() else {
        return;
    };
    let store = Arc::new(ObjectStore::from_source_spec(&spec).unwrap());
    let key = format!("_tarn/v1/live/cas-{}.json", uuid::Uuid::new_v4().simple());
    store.create_new(&key, b"version-0").await.unwrap();
    let token = store.read(&key).await.unwrap().unwrap().token;

    let mut tasks = tokio::task::JoinSet::new();
    for payload in ["writer-a", "writer-b"] {
        let store = Arc::clone(&store);
        let token = token.clone();
        let key = key.clone();
        tasks.spawn(async move {
            store
                .compare_and_swap(&key, &token, payload.as_bytes())
                .await
        });
    }
    let mut wins = 0;
    while let Some(joined) = tasks.join_next().await {
        match joined.unwrap() {
            Ok(()) => wins += 1,
            Err(StoreError::ConditionNotMatch) => {}
            Err(err) => panic!("unexpected store error: {err}"),
        }
    }
    assert_eq!(wins, 1, "If-Match must admit exactly one writer");

    assert!(matches!(
        store.compare_and_swap(&key, &token, b"stale").await,
        Err(StoreError::ConditionNotMatch)
    ));
    let current = store.read(&key).await.unwrap().unwrap();
    assert!(current.bytes == b"writer-a" || current.bytes == b"writer-b");
}

#[tokio::test]
#[ignore = "requires a live S3-compatible endpoint"]
async fn repository_lifecycle_over_s3() {
    let Some(spec) = spec_or_skip() else {
        return;
    };
    let catalog = Catalog::new(ObjectStore::from_source_spec(&spec).unwrap(), Vault::Noop);
    catalog.init("epoch-live").await.unwrap();

    let name = SourceName::new(format!("s3-live-{}", uuid::Uuid::new_v4().simple())).unwrap();
    let key = source_key(&name);
    let raw = ObjectStore::from_source_spec(&spec).unwrap();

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
    let tombstone: serde_json::Value =
        serde_json::from_slice(&raw.read(&key).await.unwrap().unwrap().bytes).unwrap();
    assert!(tombstone["deleted_at"].is_number());
    assert!(tombstone["spec"].is_null());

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
#[ignore = "requires a live S3-compatible endpoint"]
async fn revision_defeats_aba_over_s3() {
    let Some(spec) = spec_or_skip() else {
        return;
    };
    let catalog = Catalog::new(ObjectStore::from_source_spec(&spec).unwrap(), Vault::Noop);
    catalog.init("epoch-live").await.unwrap();

    let name = SourceName::new(format!("s3-aba-{}", uuid::Uuid::new_v4().simple())).unwrap();
    let key = source_key(&name);
    let raw = ObjectStore::from_source_spec(&spec).unwrap();

    catalog
        .sources()
        .put(&name, source_spec("bucket-a"), 100)
        .await
        .unwrap();
    let stale = raw.read(&key).await.unwrap().unwrap();

    catalog.sources().delete(&name, 200).await.unwrap();
    catalog
        .sources()
        .put(&name, source_spec("bucket-a"), 100)
        .await
        .unwrap();

    let current = raw.read(&key).await.unwrap().unwrap();
    assert_ne!(current.token, stale.token);
    assert!(matches!(
        raw.compare_and_swap(&key, &stale.token, b"stale").await,
        Err(StoreError::ConditionNotMatch)
    ));
    assert_eq!(
        catalog.sources().get(&name).await.unwrap().spec,
        source_spec("bucket-a")
    );
}
