//! Locating and reading the current version of one tenant's chain.
//!
//! Strong resolution lists the chain in one round trip and takes the highest
//! version — the chain is bounded by compaction, so the listing is a handful
//! of keys. When the caller already holds a cached snapshot at that version,
//! the cached `Arc` is returned directly with zero object GETs and zero
//! decoding; otherwise only the new head object is fetched and decoded.

use std::sync::Arc;

use tarn_core::tenant::TenantId;
use tarn_core::vault::Vault;
use tarn_storage::opendal::{ObjectStore, StoreError};

use crate::error::RepoError;
use crate::layout::{version_key, versions_prefix};
use crate::snapshot::CatalogSnapshot;

/// Retries when the head discovered by `LIST` is compacted away before `GET`.
const MAX_HEAD_READ_ATTEMPTS: usize = 3;

/// The highest version in the chain, or `None` when the tenant has no chain
/// (never initialized).
///
/// # Errors
/// Returns [`StoreError`] on listing failures.
pub(crate) async fn head(
    store: &ObjectStore,
    tenant: &TenantId,
) -> Result<Option<u64>, StoreError> {
    let keys = store.list(&versions_prefix(tenant)).await?;
    Ok(head_from_keys(tenant, &keys))
}

/// The newest version among well-formed chain keys under `tenant`'s version
/// prefix. Order-independent, so it works on every backend regardless of
/// listing order.
#[must_use]
pub(crate) fn head_from_keys(tenant: &TenantId, keys: &[String]) -> Option<u64> {
    tarn_core::chain::head_from_keys(&versions_prefix(tenant), keys)
}

/// Resolve the tenant's current snapshot via a single `LIST` probe, reusing
/// `cached` without re-reading or re-decoding when its version is still the
/// head.
///
/// # Errors
/// Returns [`RepoError::NotInitialized`] when the tenant has no chain,
/// [`RepoError::Vault`] when the configured vault does not match the stored
/// envelope, and [`RepoError::Corrupt`] when a head object fails to decode.
pub(crate) async fn resolve(
    store: &ObjectStore,
    tenant: &TenantId,
    vault: &Vault,
    cached: Option<(u64, Arc<CatalogSnapshot>)>,
) -> Result<Arc<CatalogSnapshot>, RepoError> {
    let mut last_vanished_key = String::new();
    for _ in 0..MAX_HEAD_READ_ATTEMPTS {
        let Some(version) = head(store, tenant).await? else {
            return Err(RepoError::NotInitialized);
        };
        if let Some((cached_version, ref snapshot)) = cached
            && cached_version == version
        {
            return Ok(Arc::clone(snapshot));
        }
        let key = version_key(tenant, version).ok_or_else(|| RepoError::Corrupt {
            key: String::new(),
            detail: format!("version {version} is not a chain version"),
        })?;
        match store.read_plain(&key).await? {
            Some(bytes) => {
                let snapshot = CatalogSnapshot::decode(&bytes, vault, tenant, version)?;
                return Ok(Arc::new(snapshot));
            }
            None => {
                last_vanished_key = key;
            }
        }
    }
    Err(RepoError::Corrupt {
        key: last_vanished_key,
        detail: "head version vanished between listing and reading".into(),
    })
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
            .encode(&Vault::Noop, tenant)
            .unwrap();
        store.create_new(&key, bytes).await.unwrap();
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
    async fn warm_list_probe_reuses_cache_with_zero_gets_and_handles_holes() {
        let store = ram_store();
        let tenant = tenant();
        put_version(&store, &tenant, 1, "epoch-1").await;
        let snapshot = resolve(&store, &tenant, &Vault::Noop, None).await.unwrap();

        let meter = Arc::new(tarn_storage::opendal::ReadMeter::default());
        let metered = store.with_meter(Arc::clone(&meter));
        let again = resolve(
            &metered,
            &tenant,
            &Vault::Noop,
            Some((1, Arc::clone(&snapshot))),
        )
        .await
        .unwrap();
        assert!(Arc::ptr_eq(&snapshot, &again));
        let reads = meter.snapshot();
        assert_eq!(reads.object_gets, 0, "unchanged head must not GET the body");
        assert_eq!(reads.range_gets, 0, "unchanged head must not range-GET");

        // Even if a hole exists at version 2 (store holds {1, 3}), LIST still
        // discovers version 3 rather than returning stale version 1.
        put_version(&store, &tenant, 3, "epoch-1").await;
        let fresh = resolve(
            &store,
            &tenant,
            &Vault::Noop,
            Some((1, Arc::clone(&snapshot))),
        )
        .await
        .unwrap();
        assert_eq!(fresh.version, 3);
    }
}
