use tarn_catalog::{Catalog, RepoError};
use tarn_core::source::{SourceName, SourceSpec};
use tarn_core::vault::Vault;
use tarn_storage::opendal::ObjectStore;

/// Exercise the full version-chain catalog lifecycle over a live object store:
/// init, create, read, update (preserving `created_at` and minting a fresh
/// revision), delete (absence rather than tombstone), and recreate with the
/// identical spec (minting a fresh incarnation revision).
pub async fn assert_catalog_lifecycle(
    live_spec: &SourceSpec,
    make_source_spec: impl Fn(&str) -> SourceSpec,
    name_prefix: &str,
) {
    let catalog = Catalog::new(
        ObjectStore::from_source_spec(live_spec).unwrap(),
        Vault::Noop,
    );
    catalog.init("epoch-live").await.unwrap();

    let name = SourceName::new(format!("{name_prefix}-{}", uuid::Uuid::new_v4().simple())).unwrap();

    let created = catalog
        .put_source(&name, make_source_spec("bucket-a"), 100)
        .await
        .unwrap();
    assert!(created.created);
    assert_eq!(created.entity.created_at, 100);
    assert_eq!(catalog.get_source(&name).await.unwrap(), created.entity);

    let updated = catalog
        .put_source(&name, make_source_spec("bucket-b"), 200)
        .await
        .unwrap();
    assert!(!updated.created);
    assert_eq!(updated.entity.created_at, 100);
    assert_ne!(updated.entity.revision, created.entity.revision);

    catalog.delete_source(&name).await.unwrap();
    assert!(matches!(
        catalog.get_source(&name).await,
        Err(RepoError::NotFound)
    ));
    assert!(
        !catalog
            .list_sources()
            .await
            .unwrap()
            .iter()
            .any(|entity| entity.name == name),
        "deleted entity must be absent from list_sources"
    );

    // Recreating with the same spec as the first incarnation must still mint
    // a new revision and created_at so stale readers cannot confuse them.
    let recreated = catalog
        .put_source(&name, make_source_spec("bucket-a"), 400)
        .await
        .unwrap();
    assert!(recreated.created);
    assert_eq!(recreated.entity.created_at, 400);
    assert_eq!(recreated.entity.spec, make_source_spec("bucket-a"));
    assert_ne!(recreated.entity.revision, created.entity.revision);
    assert_ne!(recreated.entity.revision, updated.entity.revision);
    assert_eq!(
        catalog.get_source(&name).await.unwrap().revision,
        recreated.entity.revision
    );
}
