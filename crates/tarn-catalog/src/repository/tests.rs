//! Repository tests over the guarded backends (`ram`, `fs`). The native (S3)
//! backend shares the repository logic and is exercised by the live-backend
//! suite, since unit tests cannot stand up an object store.

use std::sync::Arc;

use tarn_core::mount::{
    CachePolicy, DistanceMetric, MountPath, MountSpec, TableFormat, VectorSchema,
};
use tarn_core::source::{Credentials, FsProviderConfig, S3ProviderConfig, SourceName, SourceSpec};

use super::*;
use tarn_storage::opendal::StoreError;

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

fn fs_repo() -> (tempfile::TempDir, SourceRepository) {
    let dir = tempfile::tempdir().unwrap();
    let repo = SourceRepository::new(
        ObjectStore::from_source_spec(&SourceSpec::Fs(FsProviderConfig {
            root: dir.path().to_string_lossy().into_owned(),
        }))
        .unwrap(),
    );
    (dir, repo)
}

#[tokio::test]
async fn source_lifecycle_follows_the_commit_protocol() {
    for backend in ["ram", "fs"] {
        let repo = if backend == "ram" {
            SourceRepository::new(ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap())
        } else {
            let (_dir, repo) = fs_repo();
            repo
        };

        repo.init_catalog("epoch-1").await.unwrap();

        let name = SourceName::new("s3-prod").unwrap();
        let created = repo
            .put(&name, s3_spec("bucket-a"), "create-1", 100)
            .await
            .unwrap();
        assert!(created.created, "{backend}");
        assert_eq!(created.entity.generation, 1, "{backend}");
        assert_eq!(created.entity.version, 1, "{backend}");
        assert_eq!(created.entity.created_at, 100, "{backend}");

        let got = repo.get(&name).await.unwrap();
        assert_eq!(got, created.entity, "{backend}");

        let updated = repo
            .put(&name, s3_spec("bucket-b"), "update-2", 200)
            .await
            .unwrap();
        assert!(!updated.created, "{backend}");
        assert_eq!(updated.entity.version, 2, "{backend}");
        assert_eq!(updated.entity.created_at, 100, "{backend}");
        assert_eq!(updated.entity.spec, s3_spec("bucket-b"), "{backend}");

        // Republishing the identical spec is a no-op.
        let noop = repo
            .put(&name, s3_spec("bucket-b"), "update-3", 300)
            .await
            .unwrap();
        assert!(!noop.created, "{backend}");
        assert_eq!(noop.entity.version, 2, "{backend}");

        repo.delete(&name, "delete-4", 400).await.unwrap();
        assert!(
            matches!(repo.get(&name).await, Err(RepoError::NotFound)),
            "{backend}"
        );
        assert!(
            matches!(
                repo.delete(&name, "delete-5", 500).await,
                Err(RepoError::NotFound)
            ),
            "{backend}"
        );

        // Recreating the name starts a fresh incarnation.
        let recreated = repo
            .put(&name, s3_spec("bucket-c"), "recreate-6", 600)
            .await
            .unwrap();
        assert!(recreated.created, "{backend}");
        assert_eq!(recreated.entity.generation, 2, "{backend}");
        assert_eq!(recreated.entity.version, 1, "{backend}");
        assert_eq!(recreated.entity.created_at, 600, "{backend}");
    }
}

#[tokio::test]
async fn init_catalog_rejects_unsupported_descriptors() {
    for backend in ["ram", "fs"] {
        let repo = if backend == "ram" {
            SourceRepository::new(ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap())
        } else {
            let (_dir, repo) = fs_repo();
            repo
        };
        repo.init_catalog("epoch-1").await.unwrap();
        // Idempotent: an existing supported descriptor validates.
        repo.init_catalog("epoch-2").await.unwrap();

        // Overwrite the descriptor with an unsupported schema version; the
        // next startup must refuse to continue.
        let current = repo
            .store()
            .read(CATALOG_DESCRIPTOR_KEY)
            .await
            .unwrap()
            .unwrap();
        let unsupported = CatalogDescriptor {
            schema_version: 99,
            epoch: "epoch-3".into(),
        };
        repo.store()
            .compare_and_swap(
                CATALOG_DESCRIPTOR_KEY,
                &current.token,
                &serde_json::to_vec(&unsupported).unwrap(),
            )
            .await
            .unwrap();
        assert!(matches!(
            repo.init_catalog("epoch-4").await,
            Err(RepoError::UnsupportedSchema(99))
        ));
    }
}

#[tokio::test]
async fn retrying_with_the_same_operation_id_reports_the_published_state() {
    let repo = SourceRepository::new(ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap());
    repo.init_catalog("epoch-1").await.unwrap();

    let name = SourceName::new("s3-prod").unwrap();
    let first = repo
        .put(&name, s3_spec("bucket-a"), "op-1", 100)
        .await
        .unwrap();
    assert!(first.created);

    // A client that lost its response retries the same logical operation; the
    // repository recognizes its own operation and does not republish.
    let retried = repo
        .put(&name, s3_spec("bucket-b"), "op-1", 200)
        .await
        .unwrap();
    assert_eq!(retried.entity.spec, s3_spec("bucket-a"));
    assert_eq!(retried.entity.version, 1);

    // A delete retried after an ambiguous outcome is also recognized.
    repo.delete(&name, "op-del", 300).await.unwrap();
    repo.delete(&name, "op-del", 400).await.unwrap();
}

#[tokio::test]
async fn concurrent_upserts_converge_without_losing_the_pointer() {
    let repo = Arc::new(SourceRepository::new(
        ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap(),
    ));
    repo.init_catalog("epoch-1").await.unwrap();

    let name = Arc::new(SourceName::new("s3-prod").unwrap());
    let mut tasks = tokio::task::JoinSet::new();
    for bucket in ["bucket-a", "bucket-b", "bucket-c"] {
        let repo = Arc::clone(&repo);
        let name = Arc::clone(&name);
        tasks.spawn(async move {
            repo.put(&name, s3_spec(bucket), &format!("put-{bucket}"), 100)
                .await
        });
    }
    while let Some(joined) = tasks.join_next().await {
        joined.unwrap().unwrap();
    }

    let final_state = repo.get(&name).await.unwrap();
    assert!(
        matches!(
            final_state.spec,
            SourceSpec::S3(ref config)
                if ["bucket-a", "bucket-b", "bucket-c"].contains(&config.bucket.as_str())
        ),
        "unexpected final spec {final_state:?}"
    );
    // Every concurrent create/update passed the CAS protocol, so the version
    // must have moved forward beyond the initial commit.
    assert!(final_state.version >= 2);
}

#[tokio::test]
async fn two_writers_on_the_same_token_cannot_both_commit() {
    let store = Arc::new(ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap());
    let key = "_tarn/v1/sources/s3-prod/current.json";
    store.write(key, b"version-0").await.unwrap();

    let token = store.read(key).await.unwrap().unwrap().token;
    let mut tasks = tokio::task::JoinSet::new();
    for payload in ["writer-a", "writer-b"] {
        let store = Arc::clone(&store);
        let token = token.clone();
        tasks.spawn(async move {
            store
                .compare_and_swap(key, &token, payload.as_bytes())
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
        store.compare_and_swap(key, &token, b"stale").await,
        Err(StoreError::ConditionNotMatch)
    ));
    let current = store.read(key).await.unwrap().unwrap();
    assert!(current.bytes == b"writer-a" || current.bytes == b"writer-b");
}

#[tokio::test]
async fn old_incarnation_writers_cannot_revive_deleted_names() {
    for backend in ["ram", "fs"] {
        let repo = if backend == "ram" {
            SourceRepository::new(ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap())
        } else {
            let (_dir, repo) = fs_repo();
            repo
        };
        repo.init_catalog("epoch-1").await.unwrap();
        let name = SourceName::new("s3-prod").unwrap();
        let layout = EntityLayout::source(&name);
        let current_key = layout.current_key();

        repo.put(&name, s3_spec("bucket-a"), "create-1", 100)
            .await
            .unwrap();

        // A writer snapshots the pointer and token of incarnation 1...
        let stale = repo.store().read(&current_key).await.unwrap().unwrap();
        let stale_pointer: CommitPointer = serde_json::from_slice(&stale.bytes).unwrap();

        // ...while another writer deletes and recreates the name.
        repo.delete(&name, "delete-2", 200).await.unwrap();
        repo.put(&name, s3_spec("bucket-b"), "recreate-3", 300)
            .await
            .unwrap();

        // The stale writer's conditional publish must fail: its token no
        // longer matches, and its generation could not pass the state
        // machine anyway.
        let update = stale_pointer
            .next_commit(
                Generation::INITIAL,
                EntityVersion::INITIAL,
                "stale-update-4",
                400,
            )
            .unwrap();
        let result = repo
            .store()
            .compare_and_swap(
                &current_key,
                &stale.token,
                &serde_json::to_vec(&update).unwrap(),
            )
            .await;
        assert!(
            matches!(result, Err(StoreError::ConditionNotMatch)),
            "{backend}: stale writer must not win the CAS"
        );
        assert_eq!(repo.get(&name).await.unwrap().spec, s3_spec("bucket-b"));
    }
}

#[tokio::test]
async fn fs_upserts_stay_consistent_under_churn() {
    let (_dir, repo) = fs_repo();
    let repo = Arc::new(repo);
    repo.init_catalog("epoch-1").await.unwrap();

    let name = Arc::new(SourceName::new("s3-prod").unwrap());
    let mut tasks = tokio::task::JoinSet::new();
    for bucket in ["bucket-a", "bucket-b"] {
        let repo = Arc::clone(&repo);
        let name = Arc::clone(&name);
        tasks.spawn(async move {
            for i in 0..20 {
                let spec = s3_spec(&format!("{bucket}-{i}"));
                repo.put(&name, spec, &format!("put-{bucket}-{i}"), 100 + i)
                    .await
                    .unwrap();
            }
        });
    }
    while let Some(joined) = tasks.join_next().await {
        joined.unwrap();
    }
    let final_state = repo.get(&name).await.unwrap();
    assert!(final_state.version > 1);
}

fn mount_spec(subpath: &str) -> MountSpec {
    MountSpec {
        source: SourceName::new("s3-prod").unwrap(),
        subpath: subpath.into(),
        format: TableFormat::Iceberg,
        vector_schema: VectorSchema {
            column: "embedding".into(),
            metric: DistanceMetric::Cosine,
        },
        cache_policy: CachePolicy {
            metadata_ttl_seconds: 300,
        },
    }
}

fn mount_repo(backend: &str) -> (Option<tempfile::TempDir>, MountRepository) {
    if backend == "ram" {
        (
            None,
            MountRepository::new(ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap()),
        )
    } else {
        let dir = tempfile::tempdir().unwrap();
        let repo = MountRepository::new(
            ObjectStore::from_source_spec(&SourceSpec::Fs(FsProviderConfig {
                root: dir.path().to_string_lossy().into_owned(),
            }))
            .unwrap(),
        );
        (Some(dir), repo)
    }
}

#[tokio::test]
async fn mount_lifecycle_follows_the_commit_protocol() {
    for backend in ["ram", "fs"] {
        let (_dir, repo) = mount_repo(backend);
        repo.init_catalog("epoch-1").await.unwrap();

        let path = MountPath::new("/finance/reports").unwrap();
        let created = repo
            .put(&path, mount_spec("finance/quarterly"), "create-1", 100)
            .await
            .unwrap();
        assert!(created.created, "{backend}");
        assert_eq!(created.entity.generation, 1, "{backend}");
        assert_eq!(created.entity.version, 1, "{backend}");
        assert_eq!(
            created.entity.spec,
            mount_spec("finance/quarterly"),
            "{backend}"
        );

        let got = repo.get(&path).await.unwrap();
        assert_eq!(got, created.entity, "{backend}");

        let updated = repo
            .put(&path, mount_spec("finance/other"), "update-2", 200)
            .await
            .unwrap();
        assert!(!updated.created, "{backend}");
        assert_eq!(updated.entity.version, 2, "{backend}");
        assert_eq!(updated.entity.created_at, 100, "{backend}");
        assert_eq!(
            updated.entity.spec,
            mount_spec("finance/other"),
            "{backend}"
        );

        // Republishing the identical spec is a no-op.
        let noop = repo
            .put(&path, mount_spec("finance/other"), "update-3", 300)
            .await
            .unwrap();
        assert!(!noop.created, "{backend}");
        assert_eq!(noop.entity.version, 2, "{backend}");

        repo.delete(&path, "delete-4", 400).await.unwrap();
        assert!(
            matches!(repo.get(&path).await, Err(RepoError::NotFound)),
            "{backend}"
        );
        assert!(
            matches!(
                repo.delete(&path, "delete-5", 500).await,
                Err(RepoError::NotFound)
            ),
            "{backend}"
        );

        // Re-mounting the path starts a fresh incarnation.
        let recreated = repo
            .put(&path, mount_spec("finance/other"), "recreate-6", 600)
            .await
            .unwrap();
        assert!(recreated.created, "{backend}");
        assert_eq!(recreated.entity.generation, 2, "{backend}");
        assert_eq!(recreated.entity.version, 1, "{backend}");
        assert_eq!(recreated.entity.created_at, 600, "{backend}");
    }
}

#[tokio::test]
async fn listing_returns_active_entities_in_order() {
    for backend in ["ram", "fs"] {
        let source_repo = if backend == "ram" {
            SourceRepository::new(ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap())
        } else {
            let (_dir, repo) = fs_repo();
            repo
        };
        source_repo.init_catalog("epoch-1").await.unwrap();
        let (_mount_dir, mount_repo) = mount_repo(backend);
        mount_repo.init_catalog("epoch-1").await.unwrap();

        // Nothing registered: the listing is empty.
        assert!(source_repo.list().await.unwrap().is_empty(), "{backend}");
        assert!(mount_repo.list().await.unwrap().is_empty(), "{backend}");

        for name in ["s3-prod", "another", "third.bucket_1"] {
            source_repo
                .put(
                    &SourceName::new(name).unwrap(),
                    s3_spec("bucket-a"),
                    "create",
                    100,
                )
                .await
                .unwrap();
        }
        for path in ["/finance/reports", "/finance", "/a/财务"] {
            mount_repo
                .put(&MountPath::new(path).unwrap(), mount_spec("x"), "create", 100)
                .await
                .unwrap();
        }

        let names: Vec<_> = source_repo
            .list()
            .await
            .unwrap()
            .into_iter()
            .map(|entity| entity.name.as_str().to_owned())
            .collect();
        assert_eq!(names, ["another", "s3-prod", "third.bucket_1"], "{backend}");

        let paths: Vec<_> = mount_repo
            .list()
            .await
            .unwrap()
            .into_iter()
            .map(|entity| entity.path.as_str().to_owned())
            .collect();
        assert_eq!(paths, ["/a/财务", "/finance", "/finance/reports"], "{backend}");

        // Deleted entities disappear from the listing, and version objects
        // never masquerade as entities.
        source_repo
            .delete(&SourceName::new("s3-prod").unwrap(), "delete", 200)
            .await
            .unwrap();
        mount_repo
            .delete(&MountPath::new("/finance").unwrap(), "delete", 200)
            .await
            .unwrap();
        let names: Vec<_> = source_repo
            .list()
            .await
            .unwrap()
            .into_iter()
            .map(|entity| entity.name.as_str().to_owned())
            .collect();
        assert_eq!(names, ["another", "third.bucket_1"], "{backend}");
        let paths: Vec<_> = mount_repo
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
async fn mount_records_live_under_the_encoded_path_prefix() {
    let (_dir, repo) = mount_repo("ram");
    repo.init_catalog("epoch-1").await.unwrap();

    let path = MountPath::new("/finance/reports").unwrap();
    repo.put(&path, mount_spec(""), "create-1", 100)
        .await
        .unwrap();

    let current_key = "_tarn/v1/mounts/%2Ffinance%2Freports/current.json";
    let stored = repo.store().read(current_key).await.unwrap().unwrap();
    let pointer: CommitPointer = serde_json::from_slice(&stored.bytes).unwrap();
    assert!(pointer.is_operation("create-1"));

    let record = repo
        .store()
        .read(pointer.active_record_key().unwrap())
        .await
        .unwrap()
        .unwrap();
    let json: serde_json::Value = serde_json::from_slice(&record.bytes).unwrap();
    assert_eq!(json["entity"], "mount");
    assert_eq!(json["schema_version"], 1);
    assert_eq!(json["spec"]["source"], "s3-prod");

    // A Source with a similar name must not collide with the Mount namespace.
    let source_repo =
        SourceRepository::new(ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap());
    source_repo.init_catalog("epoch-2").await.unwrap();
    source_repo
        .put(
            &SourceName::new("finance").unwrap(),
            s3_spec("bucket"),
            "create-2",
            200,
        )
        .await
        .unwrap();
    assert!(repo.get(&path).await.is_ok());
}
