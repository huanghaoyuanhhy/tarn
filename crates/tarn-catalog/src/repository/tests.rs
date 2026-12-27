//! Integration behavior of the version-chain repository, on the `ram`
//! backend: every conditional write is natively atomic there, so races are
//! decided by the store and the submit loop, not by lock timing. The native
//! (S3) backend shares this logic and is exercised by the ignored live suite
//! in `tests/s3_live.rs`; the fs backend is covered by the HTTP e2e.

use std::sync::Arc;
use std::time::Duration;

use tarn_core::mount::{
    CachePolicy, DistanceMetric, MountPath, MountSpec, TableFormat, VectorSchema,
};
use tarn_core::query::ReadConsistency;
use tarn_core::source::{Credentials, S3ProviderConfig, SourceName, SourceSpec};
use tarn_core::vault::{StaticKey, Vault};
use tarn_storage::opendal::ObjectStore;

use super::{Catalog, RepoError};
use crate::layout::{TenantId, parse_version, version_key, versions_prefix};

fn ram_catalog(vault: Vault) -> Catalog {
    Catalog::new(
        ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap(),
        vault,
    )
}

fn s3_spec(access_key: &str) -> SourceSpec {
    SourceSpec::S3(S3ProviderConfig {
        bucket: "lake".into(),
        base_path: String::new(),
        region: Some("us-east-1".into()),
        endpoint: None,
        force_path_style: false,
        cred: Credentials::Static {
            access_key_id: access_key.into(),
            secret_access_key: "secret".into(),
            session_token: None,
        },
    })
}

fn mount_spec() -> MountSpec {
    MountSpec {
        source: SourceName::new("lake").unwrap(),
        subpath: "table".into(),
        format: TableFormat::Iceberg,
        vector_schema: VectorSchema {
            column: "embedding".into(),
            metric: DistanceMetric::Cosine,
            dimension: 8,
        },
        id_column: None,
        cache_policy: CachePolicy {
            metadata_ttl_seconds: 300,
        },
    }
}

/// Parsed version numbers currently in the chain, ascending.
async fn chain_versions(catalog: &Catalog) -> Vec<u64> {
    let tenant = TenantId::default_tenant();
    let mut versions: Vec<u64> = catalog
        .store()
        .list(&versions_prefix(&tenant))
        .await
        .unwrap()
        .iter()
        .filter_map(|key| parse_version(&tenant, key))
        .collect();
    versions.sort_unstable();
    versions
}

#[tokio::test]
async fn an_uninitialized_catalog_reports_not_initialized() {
    let catalog = ram_catalog(Vault::Noop);
    let name = SourceName::new("lake").unwrap();
    let err = catalog.sources().get(&name).await.unwrap_err();
    assert!(matches!(err, RepoError::NotInitialized), "{err}");
}

#[tokio::test]
async fn init_is_idempotent_and_reports_the_stored_epoch() {
    let catalog = ram_catalog(Vault::Noop);
    assert_eq!(catalog.init("epoch-1").await.unwrap(), "epoch-1");
    // A second init — or a racing one — resolves the existing head and
    // reports its epoch, never a fresh one.
    assert_eq!(catalog.init("epoch-2").await.unwrap(), "epoch-1");
}

#[tokio::test]
async fn put_get_round_trip_preserves_created_at() {
    let catalog = ram_catalog(Vault::Noop);
    catalog.init("epoch-1").await.unwrap();
    let name = SourceName::new("lake").unwrap();

    let first = catalog
        .sources()
        .put(&name, s3_spec("AKIA_1"), 100)
        .await
        .unwrap();
    assert!(first.created);
    assert_eq!(first.entity.created_at, 100);
    assert_eq!(first.entity.updated_at, 100);

    let second = catalog
        .sources()
        .put(&name, s3_spec("AKIA_2"), 200)
        .await
        .unwrap();
    assert!(!second.created, "an update is not a create");
    assert_eq!(second.entity.created_at, 100, "created_at is the birthday");
    assert_eq!(second.entity.updated_at, 200);
    assert_ne!(first.entity.revision, second.entity.revision);

    let fetched = catalog.sources().get(&name).await.unwrap();
    assert_eq!(fetched, second.entity);
}

#[tokio::test]
async fn an_identical_put_commits_nothing() {
    let catalog = ram_catalog(Vault::Noop);
    catalog.init("epoch-1").await.unwrap();
    let name = SourceName::new("lake").unwrap();
    let first = catalog
        .sources()
        .put(&name, s3_spec("AKIA_1"), 100)
        .await
        .unwrap();
    let versions_after_first = chain_versions(&catalog).await;

    let again = catalog
        .sources()
        .put(&name, s3_spec("AKIA_1"), 200)
        .await
        .unwrap();
    assert!(!again.created);
    assert_eq!(again.entity, first.entity, "a no-op returns the same state");
    assert_eq!(
        chain_versions(&catalog).await,
        versions_after_first,
        "a no-op must not create a version"
    );
    assert_eq!(
        catalog.sources().get(&name).await.unwrap().updated_at,
        100,
        "a no-op must not touch the entity"
    );
}

#[tokio::test]
async fn delete_removes_and_then_404s() {
    let catalog = ram_catalog(Vault::Noop);
    catalog.init("epoch-1").await.unwrap();
    let name = SourceName::new("lake").unwrap();
    catalog
        .sources()
        .put(&name, s3_spec("AKIA_1"), 100)
        .await
        .unwrap();

    catalog.sources().delete(&name, 200).await.unwrap();
    assert!(matches!(
        catalog.sources().get(&name).await,
        Err(RepoError::NotFound)
    ));
    // There are no tombstones: a second delete finds an absent entity.
    assert!(matches!(
        catalog.sources().delete(&name, 300).await,
        Err(RepoError::NotFound)
    ));

    // Recreating is an ordinary create again.
    let recreated = catalog
        .sources()
        .put(&name, s3_spec("AKIA_2"), 400)
        .await
        .unwrap();
    assert!(recreated.created);
    assert_eq!(recreated.entity.created_at, 400);
}

#[tokio::test]
async fn snapshot_bodies_are_sealed_at_rest_and_plaintext_in_memory() {
    let catalog = ram_catalog(Vault::Static(
        StaticKey::new("test-key", &[0x2Au8; 32]).unwrap(),
    ));
    catalog.init("epoch-1").await.unwrap();
    let name = SourceName::new("lake").unwrap();
    catalog
        .sources()
        .put(&name, s3_spec("AKIA_VISIBLE"), 100)
        .await
        .unwrap();

    // The head object's raw bytes must not carry the secrets.
    let head = chain_versions(&catalog).await.pop().unwrap();
    let key = version_key(&TenantId::default_tenant(), head).unwrap();
    let raw = catalog.store().read_plain(&key).await.unwrap().unwrap();
    assert!(
        !raw.windows(11).any(|window| window == b"AKIA_VISIBLE"),
        "stored snapshot leaks the access key"
    );

    let fetched = catalog.sources().get(&name).await.unwrap();
    assert_eq!(fetched.spec, s3_spec("AKIA_VISIBLE"));
}

#[tokio::test]
async fn concurrent_puts_of_different_names_all_land() {
    let catalog = Arc::new(ram_catalog(Vault::Noop));
    catalog.clone().init("epoch-1").await.unwrap();

    let mut tasks = tokio::task::JoinSet::new();
    for writer in 0..8u8 {
        let catalog = Arc::clone(&catalog);
        tasks.spawn(async move {
            let name = SourceName::new(format!("lake-{writer}")).unwrap();
            catalog
                .sources()
                .put(&name, s3_spec(&format!("AKIA_{writer}")), 100)
                .await
                .unwrap()
        });
    }
    while let Some(joined) = tasks.join_next().await {
        joined.unwrap();
    }

    let listed = catalog.sources().list().await.unwrap();
    assert_eq!(listed.len(), 8, "every writer's entity must be present");

    // One create per writer plus the genesis: the chain is contiguous with
    // exactly one commit per version number. Eight commits push the genesis
    // out of the retained window — that is compaction working, not a loss.
    let versions = chain_versions(&catalog).await;
    for pair in versions.windows(2) {
        assert_eq!(pair[1] - pair[0], 1, "chain has a gap: {versions:?}");
    }
    assert_eq!(versions, vec![2, 3, 4, 5, 6, 7, 8, 9]);
}

#[tokio::test]
async fn concurrent_identical_puts_collapse_into_one_version() {
    let catalog = Arc::new(ram_catalog(Vault::Noop));
    catalog.clone().init("epoch-1").await.unwrap();

    let mut tasks = tokio::task::JoinSet::new();
    for _ in 0..8u8 {
        let catalog = Arc::clone(&catalog);
        tasks.spawn(async move {
            let name = SourceName::new("lake").unwrap();
            catalog
                .sources()
                .put(&name, s3_spec("AKIA_SAME"), 100)
                .await
        });
    }
    let mut created_count = 0;
    while let Some(joined) = tasks.join_next().await {
        if joined.unwrap().unwrap().created {
            created_count += 1;
        }
    }

    assert_eq!(created_count, 1, "exactly one writer creates the entity");
    assert_eq!(
        chain_versions(&catalog).await,
        vec![1, 2],
        "the losers rebase onto the winner and no-op"
    );
}

#[tokio::test]
async fn concurrent_different_specs_race_to_a_last_writer_wins_state() {
    let catalog = Arc::new(ram_catalog(Vault::Noop));
    catalog.clone().init("epoch-1").await.unwrap();

    let mut tasks = tokio::task::JoinSet::new();
    for writer in 0..6u8 {
        let catalog = Arc::clone(&catalog);
        tasks.spawn(async move {
            let name = SourceName::new("lake").unwrap();
            catalog
                .sources()
                .put(&name, s3_spec(&format!("AKIA_{writer}")), 100)
                .await
                .unwrap()
        });
    }
    while let Some(joined) = tasks.join_next().await {
        joined.unwrap();
    }

    let final_entity = catalog
        .sources()
        .get(&SourceName::new("lake").unwrap())
        .await
        .unwrap();
    let winner = (0..6u8).any(|writer| final_entity.spec == s3_spec(&format!("AKIA_{writer}")));
    assert!(
        winner,
        "the final spec must be one writer's: {final_entity:?}"
    );
    // Every writer committed exactly once, rebasing onto whichever head it
    // saw: the chain grew by one version per writer, contiguously after the
    // genesis version.
    assert_eq!(
        chain_versions(&catalog).await,
        (1..=7).collect::<Vec<_>>(),
        "genesis plus one commit per writer, no gaps"
    );
}

#[tokio::test]
async fn compaction_keeps_the_newest_eight_versions() {
    let catalog = ram_catalog(Vault::Noop);
    catalog.init("epoch-1").await.unwrap();

    for writer in 0..12u8 {
        let name = SourceName::new(format!("lake-{writer}")).unwrap();
        catalog
            .sources()
            .put(&name, s3_spec("AKIA_1"), 100)
            .await
            .unwrap();
    }

    let versions = chain_versions(&catalog).await;
    assert!(
        versions.len() <= 9,
        "the retained window at most: {versions:?}"
    );
    let head = *versions.last().unwrap();
    assert_eq!(head, 13, "twelve commits plus the genesis");
    assert_eq!(
        versions.first().unwrap() + 7,
        head,
        "only the newest window survives: {versions:?}"
    );

    // Compaction never loses entities: every one of the twelve is readable.
    assert_eq!(catalog.sources().list().await.unwrap().len(), 12);
}

#[tokio::test]
async fn mounts_round_trip_like_sources() {
    let catalog = ram_catalog(Vault::Noop);
    catalog.init("epoch-1").await.unwrap();
    let path = MountPath::new("/finance/reports").unwrap();

    let outcome = catalog
        .mounts()
        .put(&path, mount_spec(), 100)
        .await
        .unwrap();
    assert!(outcome.created);
    assert_eq!(catalog.mounts().get(&path).await.unwrap(), outcome.entity);

    let listed = catalog.mounts().list().await.unwrap();
    assert_eq!(listed, vec![outcome.entity.clone()]);

    catalog.mounts().delete(&path, 200).await.unwrap();
    assert!(matches!(
        catalog.mounts().get(&path).await,
        Err(RepoError::NotFound)
    ));
}

/// The system binding's lifecycle: minted once as a canonical UUID at
/// creation, preserved verbatim across no-op puts and spec updates, and
/// re-minted — different from the old one — by a re-created incarnation.
#[tokio::test]
async fn the_index_id_is_write_once_and_recreated_mounts_get_a_fresh_one() {
    let catalog = ram_catalog(Vault::Noop);
    catalog.init("epoch-1").await.unwrap();
    let path = MountPath::new("/finance/reports").unwrap();

    let first = catalog
        .mounts()
        .put(&path, mount_spec(), 100)
        .await
        .unwrap();
    assert!(first.created);
    let minted = &first.entity.index_id;
    let parsed = uuid::Uuid::parse_str(minted)
        .unwrap_or_else(|err| panic!("the minted index id is a UUID: {err}"));
    assert_eq!(parsed.to_string(), *minted, "the canonical spelling");

    // A no-op put and a spec update both keep the id: only creation mints.
    let again = catalog
        .mounts()
        .put(&path, mount_spec(), 150)
        .await
        .unwrap();
    assert!(!again.created);
    assert_eq!(again.entity.index_id, *minted);
    let mut changed = mount_spec();
    changed.cache_policy.metadata_ttl_seconds = 600;
    let updated = catalog.mounts().put(&path, changed, 200).await.unwrap();
    assert_eq!(updated.entity.index_id, *minted);

    // Delete-and-recreate is a fresh incarnation with a fresh id.
    catalog.mounts().delete(&path, 300).await.unwrap();
    let second = catalog
        .mounts()
        .put(&path, mount_spec(), 400)
        .await
        .unwrap();
    assert!(second.created);
    assert_ne!(second.entity.index_id, *minted);
}

#[tokio::test]
async fn an_invalid_spec_fails_before_any_write() {
    let catalog = ram_catalog(Vault::Noop);
    catalog.init("epoch-1").await.unwrap();
    let name = SourceName::new("lake").unwrap();

    let mut invalid = s3_spec("AKIA_1");
    if let SourceSpec::S3(config) = &mut invalid {
        config.bucket = String::new();
    }
    let err = catalog
        .sources()
        .put(&name, invalid, 100)
        .await
        .unwrap_err();
    assert!(matches!(err, RepoError::InvalidSpec(_)), "{err}");
    assert!(
        catalog.sources().get(&name).await.is_err(),
        "nothing was written"
    );
}

#[tokio::test]
async fn eventual_snapshot_reuses_cache_within_ttl_and_strong_probes_live() {
    let store = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();
    let writer = Catalog::new(store.clone(), Vault::Noop);
    writer.init("epoch-1").await.unwrap();
    let reader = Catalog::with_cache_ttl(store, Vault::Noop, Duration::from_secs(60));

    // Cold eventual read fetches v1 and warms the reader's cache.
    let v1 = reader
        .snapshot_with(ReadConsistency::Eventual)
        .await
        .unwrap();
    assert_eq!(v1.version, 1);

    // An external writer advances the chain to v2.
    writer
        .sources()
        .put(&SourceName::new("lake").unwrap(), s3_spec("AKIA_1"), 100)
        .await
        .unwrap();

    // Within TTL, eventual consistency serves the cached Arc without probing.
    let cached = reader
        .snapshot_with(ReadConsistency::Eventual)
        .await
        .unwrap();
    assert_eq!(cached.version, 1);
    assert!(Arc::ptr_eq(&v1, &cached));

    // Strong consistency triggers a 1-RTT LIST probe and observes v2 immediately.
    let fresh = reader.snapshot_with(ReadConsistency::Strong).await.unwrap();
    assert_eq!(fresh.version, 2);
    assert!(fresh.sources.contains_key("lake"));

    // Subsequent eventual reads see the refreshed v2 snapshot.
    let after = reader
        .snapshot_with(ReadConsistency::Eventual)
        .await
        .unwrap();
    assert!(Arc::ptr_eq(&fresh, &after));
}

#[tokio::test]
async fn eventual_snapshot_refreshes_after_ttl_and_zero_ttl_always_probes() {
    let store = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();
    let writer = Catalog::new(store.clone(), Vault::Noop);
    writer.init("epoch-1").await.unwrap();

    let short = Catalog::with_cache_ttl(store.clone(), Vault::Noop, Duration::from_millis(25));
    let v1 = short
        .snapshot_with(ReadConsistency::Eventual)
        .await
        .unwrap();
    assert_eq!(v1.version, 1);

    writer
        .sources()
        .put(&SourceName::new("s1").unwrap(), s3_spec("AKIA_1"), 100)
        .await
        .unwrap();
    tokio::time::sleep(Duration::from_millis(40)).await;

    let refreshed = short
        .snapshot_with(ReadConsistency::Eventual)
        .await
        .unwrap();
    assert_eq!(refreshed.version, 2);

    // Zero TTL disables eventual reuse and probes via LIST on every read.
    let uncached = Catalog::with_cache_ttl(store, Vault::Noop, Duration::ZERO);
    assert_eq!(
        uncached
            .snapshot_with(ReadConsistency::Eventual)
            .await
            .unwrap()
            .version,
        2
    );
    writer
        .sources()
        .put(&SourceName::new("s2").unwrap(), s3_spec("AKIA_2"), 200)
        .await
        .unwrap();
    assert_eq!(
        uncached
            .snapshot_with(ReadConsistency::Eventual)
            .await
            .unwrap()
            .version,
        3
    );
}

#[tokio::test]
async fn init_after_compaction_does_not_resurrect_genesis_or_poison_cache() {
    let store = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();
    let initial = Catalog::new(store.clone(), Vault::Noop);
    initial.init("epoch-1").await.unwrap();

    // Advance past RETAINED_VERSIONS so compaction deletes version 1.
    for i in 0..9u8 {
        let name = SourceName::new(format!("src-{i}")).unwrap();
        initial
            .sources()
            .put(&name, s3_spec("AKIA_1"), 100)
            .await
            .unwrap();
    }
    let versions_before = chain_versions(&initial).await;
    assert!(!versions_before.contains(&1), "{versions_before:?}");

    // A restarted server with a long eventual TTL runs init(): it must see
    // the existing chain, keep its epoch, avoid resurrecting version 1, and
    // warm its cache with the real head rather than an empty genesis.
    let restarted = Catalog::with_cache_ttl(store.clone(), Vault::Noop, Duration::from_secs(60));
    assert_eq!(restarted.init("epoch-new").await.unwrap(), "epoch-1");
    assert_eq!(chain_versions(&restarted).await, versions_before);

    let cached = restarted
        .snapshot_with(ReadConsistency::Eventual)
        .await
        .unwrap();
    assert_eq!(cached.version, 10);
    assert_eq!(cached.sources.len(), 9);

    // Restarting with a mismatched vault fails fast with RepoError::Vault
    // instead of silently creating a zombie v1 or reporting corruption.
    let wrong_vault = Catalog::new(
        store,
        Vault::Static(StaticKey::new("k1", &[0x55u8; 32]).unwrap()),
    );
    let err = wrong_vault.init("epoch-wrong").await.unwrap_err();
    assert!(
        matches!(
            err,
            RepoError::Vault(tarn_core::vault::VaultError::ProviderMismatch(_))
        ),
        "expected vault provider mismatch, got {err}"
    );
}

#[tokio::test]
async fn init_rejects_empty_epoch_without_writing() {
    let catalog = ram_catalog(Vault::Noop);
    let err = catalog.init("").await.unwrap_err();
    assert!(matches!(err, RepoError::Encode(_)), "{err}");
    assert_eq!(chain_versions(&catalog).await, Vec::<u64>::new());
}

#[tokio::test]
async fn nested_keys_under_versions_prefix_are_ignored() {
    let catalog = ram_catalog(Vault::Noop);
    catalog.init("epoch-1").await.unwrap();
    let tenant = TenantId::default_tenant();
    // Place a valid-looking 20-digit filename (version 99) in a nested
    // subdirectory under versions/. Recursive LIST returns it, but strict
    // prefix parsing must ignore it.
    let nested_key = format!(
        "{}nested/{:020}.json",
        versions_prefix(&tenant),
        u64::MAX - 99
    );
    catalog
        .store()
        .create_new(&nested_key, b"not-a-snapshot".to_vec())
        .await
        .unwrap();

    let snapshot = catalog.snapshot().await.unwrap();
    assert_eq!(snapshot.version, 1);
}

#[test]
fn post_create_classification_preserves_fast_followers_and_catches_zombies() {
    use super::{PostCreateVerdict, classify_post_create};

    assert_eq!(classify_post_create(2, &[1, 2]), PostCreateVerdict::Head);
    assert_eq!(
        classify_post_create(2, &[1, 2, 3]),
        PostCreateVerdict::Superseded { head_version: 3 }
    );
    assert_eq!(
        classify_post_create(2, &[4, 5, 6, 7, 8, 9, 10, 11]),
        PostCreateVerdict::Superseded { head_version: 11 }
    );
    assert_eq!(
        classify_post_create(2, &[2, 4, 5, 6, 7, 8, 9, 10, 11]),
        PostCreateVerdict::BelowHeadZombie
    );
}
