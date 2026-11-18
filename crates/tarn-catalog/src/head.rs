//! Locating and reading the current version of one tenant's chain.
//!
//! Discovery lists the chain and takes the highest version — the chain is
//! bounded by compaction, so the listing is a handful of keys. Freshness is
//! probed, not assumed: a reader with a cached snapshot spends at most two
//! 1-byte GETs to prove its version is still the head, and falls back to a
//! full discovery only when that proof fails.
//!
//! The proof rests on two invariants: chain versions are contiguous, and
//! compaction only trims the old end. With a cached version `v`, an absent
//! `v+1` together with an existing `v` means `v` is the head; if `v` is gone
//! too, the reader was stale enough for compaction to trim its whole window
//! and must rediscover.

use std::sync::Arc;

use tarn_core::vault::Vault;
use tarn_storage::opendal::{ObjectStore, StoreError};

use crate::layout::{TenantId, parse_version, version_key, versions_prefix};
use crate::repository::RepoError;
use crate::snapshot::CatalogSnapshot;

/// The highest version in the chain, or `None` when the tenant has no chain
/// (never initialized).
///
/// # Errors
/// Returns [`StoreError`] on listing failures.
pub async fn head(store: &ObjectStore, tenant: &TenantId) -> Result<Option<u64>, StoreError> {
    let keys = store.list(&versions_prefix(tenant)).await?;
    Ok(head_from_keys(&keys))
}

/// The newest version among well-formed chain keys. Order-independent, so it
/// works on every backend regardless of listing order.
#[must_use]
pub fn head_from_keys(keys: &[String]) -> Option<u64> {
    keys.iter().filter_map(|key| parse_version(key)).max()
}

/// Resolve the tenant's current snapshot, using a cached one when a probe
/// proves it is still the head.
///
/// With a cached version `v`: probe `v+1` (1-byte GET); if it exists the
/// cache is stale and the head is loaded. If `v+1` is absent, prove `v`
/// itself still exists (compaction may have trimmed the reader's whole
/// window); if it does, the cached snapshot is the head. Without a cache the
/// head is loaded directly.
///
/// # Errors
/// Returns [`RepoError::NotInitialized`] when the tenant has no chain, and
/// [`RepoError::Corrupt`] when a head object fails to decode.
pub async fn resolve(
    store: &ObjectStore,
    tenant: &TenantId,
    vault: &Vault,
    cached: Option<(u64, Arc<CatalogSnapshot>)>,
) -> Result<Arc<CatalogSnapshot>, RepoError> {
    let Some((version, snapshot)) = cached else {
        return load_head(store, tenant, vault).await;
    };
    // Versions are at least 1, so `version + 1` cannot overflow a version
    // that exists; past `u64::MAX` there is no next version to probe.
    if let Some(next_key) = version_key(tenant, version.saturating_add(1)) {
        match store.read_range(&next_key, 0, 1).await {
            Ok(_) => return load_head(store, tenant, vault).await,
            Err(err) if err.is_not_found() => {}
            Err(err) => return Err(err.into()),
        }
    }
    let own_key = version_key(tenant, version).ok_or_else(|| RepoError::Corrupt {
        key: String::new(),
        detail: format!("cached version {version} is not a chain version"),
    })?;
    match store.read_range(&own_key, 0, 1).await {
        Ok(_) => Ok(snapshot),
        Err(err) if err.is_not_found() => load_head(store, tenant, vault).await,
        Err(err) => Err(err.into()),
    }
}

/// Discover the head and read its snapshot.
async fn load_head(
    store: &ObjectStore,
    tenant: &TenantId,
    vault: &Vault,
) -> Result<Arc<CatalogSnapshot>, RepoError> {
    let Some(version) = head(store, tenant).await? else {
        return Err(RepoError::NotInitialized);
    };
    let key = version_key(tenant, version).expect("chain versions are at least 1");
    let Some(bytes) = store.read_plain(&key).await? else {
        return Err(RepoError::Corrupt {
            key,
            detail: "head version vanished between listing and reading".into(),
        });
    };
    let snapshot = CatalogSnapshot::decode(&bytes, vault, tenant, version)?;
    Ok(Arc::new(snapshot))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tenant() -> TenantId {
        TenantId::new("default").unwrap()
    }

    fn ram_store() -> ObjectStore {
        ObjectStore::from_source_spec(&tarn_core::source::SourceSpec::Ram).unwrap()
    }

    async fn put_version(store: &ObjectStore, tenant: &TenantId, version: u64, epoch: &str) {
        let key = version_key(tenant, version).unwrap();
        let bytes = CatalogSnapshot::genesis(version, epoch)
            .encode(&Vault::Noop, tenant, version)
            .unwrap();
        store.create_new(&key, &bytes).await.unwrap();
    }

    #[test]
    fn head_picks_the_highest_version_regardless_of_order() {
        let tenant = tenant();
        let keys = vec![
            version_key(&tenant, 3).unwrap(),
            "_tarn/v1/tenants/default/catalog/versions/junk.json".to_owned(),
            version_key(&tenant, 7).unwrap(),
            version_key(&tenant, 5).unwrap(),
        ];
        assert_eq!(head_from_keys(&keys), Some(7));
        assert_eq!(head_from_keys(&["unrelated/key.json".to_owned()]), None);
        assert_eq!(head_from_keys(&[]), None);
    }

    #[tokio::test]
    async fn an_uninitialized_chain_is_not_initialized() {
        let store = ram_store();
        let err = resolve(&store, &tenant(), &Vault::Noop, None)
            .await
            .unwrap_err();
        assert!(matches!(err, RepoError::NotInitialized), "{err}");
    }

    #[tokio::test]
    async fn a_cache_proven_current_serves_without_rereading() {
        let store = ram_store();
        let tenant = tenant();
        put_version(&store, &tenant, 1, "epoch-1").await;
        let snapshot = resolve(&store, &tenant, &Vault::Noop, None).await.unwrap();
        assert_eq!(snapshot.version, 1);

        // No newer version, the cached version still exists: the probe
        // proves the cache is the head and serves it.
        let again = resolve(
            &store,
            &tenant,
            &Vault::Noop,
            Some((1, Arc::clone(&snapshot))),
        )
        .await
        .unwrap();
        assert_eq!(again.version, 1);
        assert!(
            Arc::ptr_eq(&snapshot, &again),
            "the cached snapshot must be reused, not redecoded"
        );
    }

    #[tokio::test]
    async fn a_newer_version_refreshes_the_cache() {
        let store = ram_store();
        let tenant = tenant();
        put_version(&store, &tenant, 1, "epoch-1").await;
        let stale = resolve(&store, &tenant, &Vault::Noop, None).await.unwrap();
        put_version(&store, &tenant, 2, "epoch-1").await;

        let fresh = resolve(&store, &tenant, &Vault::Noop, Some((1, Arc::clone(&stale))))
            .await
            .unwrap();
        assert_eq!(fresh.version, 2);
        assert_eq!(fresh.epoch, "epoch-1");
    }

    #[tokio::test]
    async fn a_trimmed_cache_window_falls_back_to_discovery() {
        let store = ram_store();
        let tenant = tenant();
        // The reader cached version 1; the chain moved nine versions ahead
        // and compaction trimmed everything outside the newest eight —
        // version 1 and its probe target are both gone.
        put_version(&store, &tenant, 1, "epoch-1").await;
        let stale = resolve(&store, &tenant, &Vault::Noop, None).await.unwrap();
        for version in 2..=10u64 {
            put_version(&store, &tenant, version, "epoch-1").await;
        }
        store
            .delete(&version_key(&tenant, 1).unwrap())
            .await
            .unwrap();
        store
            .delete(&version_key(&tenant, 2).unwrap())
            .await
            .unwrap();

        let fresh = resolve(&store, &tenant, &Vault::Noop, Some((1, Arc::clone(&stale))))
            .await
            .unwrap();
        assert_eq!(fresh.version, 10);
    }
}
