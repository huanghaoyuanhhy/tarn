//! Repository tests over the guarded backends (`ram`, `fs`). The native (S3)
//! backend shares the repository logic and is exercised by the ignored live
//! suite in `tests/s3_live.rs`, since unit tests cannot stand up an object
//! store.

use std::sync::Arc;

use tarn_core::mount::{
    CachePolicy, DistanceMetric, MountPath, MountSpec, TableFormat, VectorSchema,
};
use tarn_core::source::{Credentials, FsProviderConfig, S3ProviderConfig, SourceName, SourceSpec};
use tarn_core::vault::{StaticKey, Vault, VaultError};
use tarn_storage::opendal::{ObjectStore, StoreError};

use super::*;
use crate::layout::{CATALOG_DESCRIPTOR_KEY, source_key};
use crate::model::CatalogDescriptor;

fn s3_spec(bucket: &str) -> SourceSpec {
    SourceSpec::S3(S3ProviderConfig {
        bucket: bucket.into(),
        base_path: String::new(),
        region: Some("us-west-2".into()),
        endpoint: None,
        force_path_style: true,
        cred: Credentials::Anonymous,
    })
}

fn mount_spec(subpath: &str) -> MountSpec {
    MountSpec {
        source: SourceName::new("s3-prod").unwrap(),
        subpath: subpath.into(),
        format: TableFormat::Iceberg,
        vector_schema: VectorSchema {
            column: "embedding".into(),
            metric: DistanceMetric::Cosine,
            dimension: 3,
        },
        id_column: None,
        cache_policy: CachePolicy {
            metadata_ttl_seconds: 300,
        },
    }
}

fn ram_catalog() -> Catalog {
    Catalog::new(
        ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap(),
        Vault::Noop,
    )
}

fn fs_catalog() -> (tempfile::TempDir, Catalog) {
    let dir = tempfile::tempdir().unwrap();
    let catalog = Catalog::new(
        ObjectStore::from_source_spec(&SourceSpec::Fs(FsProviderConfig {
            root: dir.path().to_string_lossy().into_owned(),
        }))
        .unwrap(),
        Vault::Noop,
    );
    (dir, catalog)
}

fn catalog_for(backend: &str) -> (Option<tempfile::TempDir>, Catalog) {
    if backend == "ram" {
        (None, ram_catalog())
    } else {
        let (dir, catalog) = fs_catalog();
        (Some(dir), catalog)
    }
}

fn decode(bytes: &[u8]) -> serde_json::Value {
    serde_json::from_slice(bytes).unwrap()
}

#[tokio::test]
async fn source_lifecycle_follows_single_object_semantics() {
    for backend in ["ram", "fs"] {
        let (_dir, catalog) = catalog_for(backend);
        catalog.init("epoch-1").await.unwrap();
        let repo = catalog.sources();
        let name = SourceName::new("s3-prod").unwrap();
        let key = source_key(&name);

        let created = repo.put(&name, s3_spec("bucket-a"), 100).await.unwrap();
        assert!(created.created, "{backend}");
        assert_eq!(created.entity.created_at, 100, "{backend}");
        assert_eq!(created.entity.updated_at, 100, "{backend}");
        assert!(!created.entity.revision.is_empty(), "{backend}");
        assert_eq!(repo.get(&name).await.unwrap(), created.entity, "{backend}");

        let updated = repo.put(&name, s3_spec("bucket-b"), 200).await.unwrap();
        assert!(!updated.created, "{backend}");
        assert_eq!(updated.entity.created_at, 100, "{backend}");
        assert_eq!(updated.entity.updated_at, 200, "{backend}");
        assert_ne!(
            updated.entity.revision, created.entity.revision,
            "{backend}"
        );
        assert_eq!(updated.entity.spec, s3_spec("bucket-b"), "{backend}");

        // Republishing the identical spec is a no-op: no write, no new revision.
        let noop = repo.put(&name, s3_spec("bucket-b"), 300).await.unwrap();
        assert!(!noop.created, "{backend}");
        assert_eq!(noop.entity, updated.entity, "{backend}");

        repo.delete(&name, 400).await.unwrap();
        assert!(
            matches!(repo.get(&name).await, Err(RepoError::NotFound)),
            "{backend}"
        );
        assert!(
            matches!(repo.delete(&name, 500).await, Err(RepoError::NotFound)),
            "{backend}"
        );

        // The tombstone keeps the key but clears the spec and credentials.
        let stored = repo.store().read(&key).await.unwrap().unwrap();
        let json = decode(&stored.bytes);
        assert!(json["deleted_at"].is_number(), "{backend}");
        assert!(json["spec"].is_null(), "{backend}");
        assert_eq!(json["created_at"].as_u64(), Some(100), "{backend}");

        let recreated = repo.put(&name, s3_spec("bucket-c"), 600).await.unwrap();
        assert!(recreated.created, "{backend}");
        assert_eq!(recreated.entity.created_at, 600, "{backend}");
        assert_eq!(recreated.entity.updated_at, 600, "{backend}");
        assert_ne!(
            recreated.entity.revision, updated.entity.revision,
            "{backend}"
        );
        assert_eq!(recreated.entity.spec, s3_spec("bucket-c"), "{backend}");
    }
}

#[tokio::test]
async fn mount_lifecycle_follows_single_object_semantics() {
    for backend in ["ram", "fs"] {
        let (_dir, catalog) = catalog_for(backend);
        catalog.init("epoch-1").await.unwrap();
        let path = MountPath::new("/finance/reports").unwrap();
        let key = "_tarn/v1/catalog/mounts/%2Ffinance%2Freports.json";

        let created = catalog
            .mounts()
            .put(&path, mount_spec("finance/quarterly"), 100)
            .await
            .unwrap();
        assert!(created.created, "{backend}");
        assert_eq!(created.entity.created_at, 100, "{backend}");
        assert!(!created.entity.revision.is_empty(), "{backend}");

        let updated = catalog
            .mounts()
            .put(&path, mount_spec("finance/other"), 200)
            .await
            .unwrap();
        assert!(!updated.created, "{backend}");
        assert_eq!(updated.entity.created_at, 100, "{backend}");
        assert_eq!(updated.entity.updated_at, 200, "{backend}");
        assert_eq!(
            updated.entity.spec,
            mount_spec("finance/other"),
            "{backend}"
        );

        let stored = catalog.mounts().store().read(key).await.unwrap().unwrap();
        let json = decode(&stored.bytes);
        assert_eq!(json["entity"], "mount", "{backend}");
        assert_eq!(json["spec"]["source"], "s3-prod", "{backend}");

        catalog.mounts().delete(&path, 300).await.unwrap();
        assert!(
            matches!(catalog.mounts().get(&path).await, Err(RepoError::NotFound)),
            "{backend}"
        );
        let stored = catalog.mounts().store().read(key).await.unwrap().unwrap();
        let json = decode(&stored.bytes);
        assert!(json["deleted_at"].is_number(), "{backend}");
        assert!(json["spec"].is_null(), "{backend}");

        let recreated = catalog
            .mounts()
            .put(&path, mount_spec("finance/other"), 400)
            .await
            .unwrap();
        assert!(recreated.created, "{backend}");
        assert_eq!(recreated.entity.created_at, 400, "{backend}");
        assert_eq!(
            recreated.entity.spec,
            mount_spec("finance/other"),
            "{backend}"
        );
    }
}

#[tokio::test]
async fn init_catalog_is_idempotent_and_validates_descriptors() {
    for backend in ["ram", "fs"] {
        let (_dir, catalog) = catalog_for(backend);
        let first = catalog.init("epoch-1").await.unwrap();
        assert_eq!(first.epoch, "epoch-1", "{backend}");

        // An existing descriptor wins; the second epoch is not applied.
        let second = catalog.init("epoch-2").await.unwrap();
        assert_eq!(second, first, "{backend}");

        // Overwrite the descriptor with an unsupported schema version; the
        // next initialization must refuse to continue.
        let current = catalog
            .sources()
            .store()
            .read(CATALOG_DESCRIPTOR_KEY)
            .await
            .unwrap()
            .unwrap();
        let unsupported = CatalogDescriptor {
            schema_version: 99,
            epoch: "epoch-3".into(),
        };
        catalog
            .sources()
            .store()
            .compare_and_swap(
                CATALOG_DESCRIPTOR_KEY,
                &current.token,
                &serde_json::to_vec(&unsupported).unwrap(),
            )
            .await
            .unwrap();
        assert!(matches!(
            catalog.init("epoch-4").await,
            Err(RepoError::UnsupportedSchema(99))
        ));
    }
}

#[tokio::test]
async fn concurrent_upserts_converge_without_corrupting_the_record() {
    let catalog = Arc::new(ram_catalog());
    catalog.init("epoch-1").await.unwrap();

    let name = Arc::new(SourceName::new("s3-prod").unwrap());
    let mut tasks = tokio::task::JoinSet::new();
    for bucket in ["bucket-a", "bucket-b", "bucket-c"] {
        let catalog = Arc::clone(&catalog);
        let name = Arc::clone(&name);
        tasks.spawn(async move { catalog.sources().put(&name, s3_spec(bucket), 100).await });
    }
    while let Some(joined) = tasks.join_next().await {
        joined.unwrap().unwrap();
    }

    let final_entity = catalog.sources().get(&name).await.unwrap();
    assert!(
        matches!(
            final_entity.spec,
            SourceSpec::S3(ref config)
                if ["bucket-a", "bucket-b", "bucket-c"].contains(&config.bucket.as_str())
        ),
        "unexpected final spec {:?}",
        final_entity.spec
    );

    // The object on storage is exactly the entity that `get` returned: no
    // pointer can reference a record written by another operation.
    let stored = catalog
        .sources()
        .store()
        .read(&source_key(name.as_ref()))
        .await
        .unwrap()
        .unwrap();
    let json = decode(&stored.bytes);
    assert_eq!(
        json["revision"].as_str(),
        Some(final_entity.revision.as_str())
    );
}

#[tokio::test]
async fn two_writers_on_the_same_token_cannot_both_commit() {
    let store = Arc::new(ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap());
    let key = source_key(&SourceName::new("s3-prod").unwrap());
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
    assert_eq!(wins, 1);

    // The stale token of the loser cannot overwrite the winner either.
    assert!(matches!(
        store.compare_and_swap(&key, &token, b"stale").await,
        Err(StoreError::ConditionNotMatch)
    ));
    let current = store.read(&key).await.unwrap().unwrap();
    assert!(current.bytes == b"writer-a" || current.bytes == b"writer-b");
}

#[tokio::test]
async fn revision_defeats_aba_after_delete_and_recreate() {
    for backend in ["ram", "fs"] {
        let (_dir, catalog) = catalog_for(backend);
        catalog.init("epoch-1").await.unwrap();
        let repo = catalog.sources();
        let name = SourceName::new("s3-prod").unwrap();
        let key = source_key(&name);

        // Timestamps are deliberately identical on creation and recreation,
        // so the revision is the only field that can change the bytes.
        repo.put(&name, s3_spec("bucket-a"), 100).await.unwrap();
        let stale = repo.store().read(&key).await.unwrap().unwrap();
        let stale_json = decode(&stale.bytes);

        repo.delete(&name, 200).await.unwrap();
        let recreated = repo.put(&name, s3_spec("bucket-a"), 100).await.unwrap();
        assert!(recreated.created, "{backend}");
        assert_eq!(recreated.entity.created_at, 100, "{backend}");
        assert_eq!(recreated.entity.updated_at, 100, "{backend}");

        let current = repo.store().read(&key).await.unwrap().unwrap();
        let current_json = decode(&current.bytes);
        assert_ne!(
            current_json["revision"], stale_json["revision"],
            "{backend}"
        );
        assert_ne!(current.token, stale.token, "{backend}");

        assert!(
            matches!(
                repo.store()
                    .compare_and_swap(&key, &stale.token, b"stale")
                    .await,
                Err(StoreError::ConditionNotMatch)
            ),
            "{backend}: a stale token must not overwrite the recreated entity"
        );
        assert_eq!(repo.get(&name).await.unwrap().spec, s3_spec("bucket-a"));
    }
}

#[test]
fn revisions_use_the_canonical_uuid_form() {
    // One spelling across catalog records, build plans and index identities:
    // 36 characters, hyphenated. The value stays opaque, but the format is
    // pinned so the dialect cannot drift back to the 32-character form.
    let revision = new_revision();
    assert_eq!(revision.len(), 36);
    assert_eq!(
        uuid::Uuid::parse_str(&revision).unwrap().to_string(),
        revision
    );
}

#[tokio::test]
async fn fs_upserts_stay_consistent_under_churn() {
    let (_dir, catalog) = fs_catalog();
    catalog.init("epoch-1").await.unwrap();
    let catalog = Arc::new(catalog);

    let name = Arc::new(SourceName::new("s3-prod").unwrap());
    let mut tasks = tokio::task::JoinSet::new();
    for bucket in ["bucket-a", "bucket-b"] {
        let catalog = Arc::clone(&catalog);
        let name = Arc::clone(&name);
        tasks.spawn(async move {
            for i in 0..20 {
                catalog
                    .sources()
                    .put(&name, s3_spec(&format!("{bucket}-{i}")), 100 + i)
                    .await
                    .unwrap();
            }
        });
    }
    while let Some(joined) = tasks.join_next().await {
        joined.unwrap();
    }

    let final_entity = catalog.sources().get(&name).await.unwrap();
    let stored = catalog
        .sources()
        .store()
        .read(&source_key(name.as_ref()))
        .await
        .unwrap()
        .unwrap();
    let json = decode(&stored.bytes);
    assert_eq!(
        json["revision"].as_str(),
        Some(final_entity.revision.as_str())
    );
}

#[tokio::test]
async fn listing_returns_active_entities_in_order_and_skips_tombstones() {
    for backend in ["ram", "fs"] {
        let (_dir, catalog) = catalog_for(backend);
        catalog.init("epoch-1").await.unwrap();

        assert!(
            catalog.sources().list().await.unwrap().is_empty(),
            "{backend}"
        );
        assert!(
            catalog.mounts().list().await.unwrap().is_empty(),
            "{backend}"
        );

        for name in ["s3-prod", "another", "third.bucket_1"] {
            catalog
                .sources()
                .put(&SourceName::new(name).unwrap(), s3_spec("bucket-a"), 100)
                .await
                .unwrap();
        }
        for path in ["/finance/reports", "/finance", "/a/财务"] {
            catalog
                .mounts()
                .put(&MountPath::new(path).unwrap(), mount_spec("x"), 100)
                .await
                .unwrap();
        }

        let names: Vec<_> = catalog
            .sources()
            .list()
            .await
            .unwrap()
            .into_iter()
            .map(|entity| entity.name.as_str().to_owned())
            .collect();
        assert_eq!(names, ["another", "s3-prod", "third.bucket_1"], "{backend}");

        let paths: Vec<_> = catalog
            .mounts()
            .list()
            .await
            .unwrap()
            .into_iter()
            .map(|entity| entity.path.as_str().to_owned())
            .collect();
        assert_eq!(
            paths,
            ["/a/财务", "/finance", "/finance/reports"],
            "{backend}"
        );

        catalog
            .sources()
            .delete(&SourceName::new("s3-prod").unwrap(), 200)
            .await
            .unwrap();
        catalog
            .mounts()
            .delete(&MountPath::new("/finance").unwrap(), 200)
            .await
            .unwrap();

        let names: Vec<_> = catalog
            .sources()
            .list()
            .await
            .unwrap()
            .into_iter()
            .map(|entity| entity.name.as_str().to_owned())
            .collect();
        assert_eq!(names, ["another", "third.bucket_1"], "{backend}");
        let paths: Vec<_> = catalog
            .mounts()
            .list()
            .await
            .unwrap()
            .into_iter()
            .map(|entity| entity.path.as_str().to_owned())
            .collect();
        assert_eq!(paths, ["/a/财务", "/finance/reports"], "{backend}");
    }
}

#[tokio::test]
async fn records_are_validated_before_commit_and_on_read() {
    let catalog = ram_catalog();
    catalog.init("epoch-1").await.unwrap();

    let invalid_source = SourceSpec::S3(S3ProviderConfig {
        bucket: "  ".into(),
        base_path: String::new(),
        region: None,
        endpoint: None,
        force_path_style: false,
        cred: Credentials::Iam,
    });
    let name = SourceName::new("s3-prod").unwrap();
    assert!(matches!(
        catalog.sources().put(&name, invalid_source, 100).await,
        Err(RepoError::InvalidSpec(_))
    ));
    assert!(matches!(
        catalog.sources().get(&name).await,
        Err(RepoError::NotFound)
    ));

    let invalid_mount = MountSpec {
        subpath: "a/../b".into(),
        ..mount_spec("")
    };
    let path = MountPath::new("/finance").unwrap();
    assert!(matches!(
        catalog.mounts().put(&path, invalid_mount, 100).await,
        Err(RepoError::InvalidSpec(_))
    ));

    // A stored record whose spec no longer validates is rejected on read.
    let key = source_key(&name);
    let stored = serde_json::json!({
        "schema_version": 1,
        "entity": "source",
        "revision": "rev-1",
        "created_at": 100,
        "updated_at": 100,
        "deleted_at": null,
        "spec": {
            "provider": "s3",
            "provider_config": {
                "bucket": "",
                "region": null,
                "endpoint": null,
                "force_path_style": false,
                "cred": { "type": "iam" }
            }
        }
    });
    catalog
        .sources()
        .store()
        .create_new(&key, &serde_json::to_vec(&stored).unwrap())
        .await
        .unwrap();
    assert!(matches!(
        catalog.sources().get(&name).await,
        Err(RepoError::Corrupt { .. })
    ));
}

#[tokio::test]
async fn corrupt_records_are_rejected() {
    let catalog = ram_catalog();
    catalog.init("epoch-1").await.unwrap();
    let name = SourceName::new("s3-prod").unwrap();
    let key = source_key(&name);
    catalog
        .sources()
        .store()
        .create_new(&key, b"not json")
        .await
        .unwrap();
    assert!(matches!(
        catalog.sources().get(&name).await,
        Err(RepoError::Corrupt { .. })
    ));
}

#[tokio::test]
async fn mount_records_do_not_collide_with_source_names() {
    let catalog = ram_catalog();
    catalog.init("epoch-1").await.unwrap();
    let path = MountPath::new("/finance/reports").unwrap();
    catalog
        .mounts()
        .put(&path, mount_spec(""), 100)
        .await
        .unwrap();
    catalog
        .sources()
        .put(&SourceName::new("finance").unwrap(), s3_spec("bucket"), 200)
        .await
        .unwrap();

    assert_eq!(
        catalog.mounts().get(&path).await.unwrap().spec,
        mount_spec("")
    );
    assert_eq!(
        catalog
            .sources()
            .get(&SourceName::new("finance").unwrap())
            .await
            .unwrap()
            .spec,
        s3_spec("bucket")
    );
}

fn static_vault() -> Vault {
    Vault::Static(StaticKey::new("test-key", &[0x2Au8; 32]).unwrap())
}

fn s3_static_spec(bucket: &str) -> SourceSpec {
    SourceSpec::S3(S3ProviderConfig {
        bucket: bucket.into(),
        base_path: String::new(),
        region: Some("us-west-2".into()),
        endpoint: None,
        force_path_style: true,
        cred: Credentials::Static {
            access_key_id: "AKIAIOSFODNN7EXAMPLE".into(),
            secret_access_key: "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY".into(),
            session_token: Some("SESSION-TOKEN".into()),
        },
    })
}

#[tokio::test]
async fn static_vault_seals_credentials_at_rest_and_unseals_on_read() {
    let catalog = Catalog::new(
        ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap(),
        static_vault(),
    );
    catalog.init("epoch-1").await.unwrap();
    let repo = catalog.sources();
    let name = SourceName::new("s3-prod").unwrap();
    let key = source_key(&name);

    let put = repo
        .put(&name, s3_static_spec("bucket-a"), 100)
        .await
        .unwrap();
    let expected = put.entity.spec.clone();

    // The stored bytes carry no credential material, only the sealed blob.
    let stored = repo.store().read(&key).await.unwrap().unwrap();
    let text = String::from_utf8(stored.bytes).unwrap();
    assert!(
        text.contains("tarnenc:v1:static:test-key:"),
        "record must carry a sealed blob: {text}"
    );
    assert!(!text.contains("wJalrXUtnFEMI"), "{text}");
    assert!(!text.contains("SESSION-TOKEN"), "{text}");
    assert!(!text.contains("AKIAIOSFODNN7EXAMPLE"), "{text}");

    // Reads, listings and write results all present unsealed credentials.
    assert_eq!(repo.get(&name).await.unwrap().spec, expected);
    assert_eq!(repo.list().await.unwrap()[0].spec, expected);

    // Republishing the identical spec stays a no-op despite fresh ciphertext.
    let noop = repo
        .put(&name, s3_static_spec("bucket-a"), 200)
        .await
        .unwrap();
    assert!(!noop.created);
    assert_eq!(noop.entity.revision, put.entity.revision);
}

#[tokio::test]
async fn legacy_plaintext_records_stay_readable_with_a_vault() {
    let store = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();
    let vaulted = Catalog::new(store.clone(), static_vault());
    vaulted.init("epoch-1").await.unwrap();

    // A record written by a build without a vault: plain static credentials.
    let name = SourceName::new("s3-prod").unwrap();
    let legacy = SourceRecord::active(
        ENTITY_RECORD_SCHEMA_VERSION,
        SOURCE_ENTITY,
        "rev-1",
        100,
        100,
        s3_static_spec("bucket-a"),
    );
    store
        .create_new(&source_key(&name), &serde_json::to_vec(&legacy).unwrap())
        .await
        .unwrap();

    let fetched = vaulted.sources().get(&name).await.unwrap();
    assert_eq!(fetched.spec, s3_static_spec("bucket-a"));
}

#[tokio::test]
async fn sealed_records_fail_without_their_vault() {
    let store = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();
    let sealed_catalog = Catalog::new(store.clone(), static_vault());
    sealed_catalog.init("epoch-1").await.unwrap();
    let name = SourceName::new("s3-prod").unwrap();
    sealed_catalog
        .sources()
        .put(&name, s3_static_spec("bucket-a"), 100)
        .await
        .unwrap();

    // Reading the same record without the vault fails loudly instead of
    // degrading to wrong credentials.
    let unsealed = Catalog::new(store, Vault::Noop);
    assert!(matches!(
        unsealed.sources().get(&name).await,
        Err(RepoError::Vault(VaultError::NotConfigured))
    ));
}

#[tokio::test]
async fn sealed_records_fail_with_a_different_key() {
    let store = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();
    let sealed_catalog = Catalog::new(store.clone(), static_vault());
    sealed_catalog.init("epoch-1").await.unwrap();
    let name = SourceName::new("s3-prod").unwrap();
    sealed_catalog
        .sources()
        .put(&name, s3_static_spec("bucket-a"), 100)
        .await
        .unwrap();

    // Same key id, different material: authentication failure.
    let other_material = Catalog::new(
        store.clone(),
        Vault::Static(StaticKey::new("test-key", &[1u8; 32]).unwrap()),
    );
    assert!(matches!(
        other_material.sources().get(&name).await,
        Err(RepoError::Vault(VaultError::Crypto))
    ));

    // Different key id: the mismatch names both ids.
    let other_id = Catalog::new(
        store,
        Vault::Static(StaticKey::new("other-key", &[0x2Au8; 32]).unwrap()),
    );
    assert!(matches!(
        other_id.sources().get(&name).await,
        Err(RepoError::Vault(VaultError::KeyMismatch { .. }))
    ));
}
