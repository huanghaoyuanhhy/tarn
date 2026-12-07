//! Cached [`ObjectStore`] access for registered Sources.
//!
//! The catalog's conditional-write store serves metadata records only; table
//! formats read table metadata and data through plain object access. Operators
//! are built once per Source configuration and reused: building an operator
//! re-resolves credentials, and a `ram` Source allocates fresh process memory
//! per operator, so a rebuilt operator per request would strand every read on
//! an empty store.
//!
//! An [`ObjectStoreCache`] is therefore process-scoped state, not per-service
//! state: compose one per process and hand clones to every service that reads
//! Source data (mount resolution, index builds), or a `ram` Source will look
//! like two different stores. `ram` memory also does not outlive the process,
//! so a build plan captured against one cannot be resumed in another process.

use std::sync::Arc;

use moka::policy::EvictionPolicy;
use moka::sync::Cache;
use tarn_core::source::SourceSpec;

use crate::opendal::{ObjectStore, StoreError};

/// Maximum distinct Source configurations kept alive. Registered Sources are
/// few; superseded or cold configurations (a Source re-registered with a new
/// bucket or rotated credentials) are evicted least-recently-used first.
const MAX_CACHED_OPERATORS: u64 = 64;

/// Reuses one [`ObjectStore`] per equal [`SourceSpec`], bounded by an LRU
/// cache.
///
/// Cheaply cloneable: clones share one underlying cache.
#[derive(Clone)]
pub struct ObjectStoreCache {
    stores: Cache<SourceSpec, ObjectStore>,
}

impl Default for ObjectStoreCache {
    fn default() -> Self {
        Self::new()
    }
}

impl ObjectStoreCache {
    /// An empty cache bounded to [`MAX_CACHED_OPERATORS`] entries with LRU
    /// eviction.
    #[must_use]
    pub fn new() -> Self {
        Self {
            stores: Cache::builder()
                .max_capacity(MAX_CACHED_OPERATORS)
                .eviction_policy(EvictionPolicy::lru())
                .build(),
        }
    }

    /// The object store for a Source configuration, reused across calls with
    /// an equal spec. Concurrent misses for the same spec build the operator
    /// once and share it.
    ///
    /// # Errors
    /// Returns `StoreError` when the provider configuration is rejected.
    pub fn get(&self, spec: &SourceSpec) -> Result<ObjectStore, StoreError> {
        self.stores
            .try_get_with_by_ref(spec, || ObjectStore::from_source_spec(spec))
            .map_err(|err| {
                let opendal_err = Arc::try_unwrap(err).unwrap_or_else(|shared| {
                    opendal::Error::new(shared.kind(), shared.to_string())
                });
                StoreError::Backend(opendal_err)
            })
    }
}

#[cfg(test)]
mod tests {
    use tarn_core::source::FsProviderConfig;

    use super::*;

    fn fs_spec(index: u64) -> SourceSpec {
        SourceSpec::Fs(FsProviderConfig {
            root: format!("/tmp/tarn-evict-test-{index}"),
        })
    }

    #[tokio::test]
    async fn equal_specs_share_one_store() {
        let cache = ObjectStoreCache::new();
        let first = cache.get(&SourceSpec::Ram).unwrap();
        let second = cache.get(&SourceSpec::Ram).unwrap();

        // Both handles address the same operator: an object written through
        // one is visible to the other. `ram` operators are per-instance, so
        // visibility proves reuse rather than two empty stores.
        first.create_new("probe", b"1".as_slice()).await.unwrap();
        let read = second
            .read_plain("probe")
            .await
            .unwrap()
            .expect("same store");
        assert_eq!(read.as_ref(), b"1");
    }

    /// The cache evicts its least-recently-used entry once
    /// `MAX_CACHED_OPERATORS` is exceeded. `ram` makes the eviction
    /// observable: an evicted spec rebuilds as fresh per-instance memory, so
    /// the object written before the eviction is gone — without eviction it
    /// would still be readable.
    #[tokio::test]
    async fn the_least_recently_used_operator_is_evicted_at_capacity() {
        let cache = ObjectStoreCache::new();
        let ram = cache.get(&SourceSpec::Ram).unwrap();
        ram.create_new("probe", b"1".as_slice()).await.unwrap();

        // 64 distinct fs specs fill the cache past the untouched ram entry;
        // fs operators are cheap to construct and never touch the network.
        for index in 0..MAX_CACHED_OPERATORS {
            cache.get(&fs_spec(index)).unwrap();
        }
        cache.stores.run_pending_tasks();

        // The ram entry was the least recently used: a fresh operator sees an
        // empty store, where a never-evicting cache would return the object.
        let rebuilt = cache.get(&SourceSpec::Ram).unwrap();
        let read = rebuilt.read_plain("probe").await.unwrap();
        assert!(read.is_none(), "the entry was evicted and rebuilt");

        // One more distinct spec evicts instead of growing unbounded.
        cache
            .get(&SourceSpec::Fs(FsProviderConfig {
                root: "/tmp/tarn-evict-test-final".to_owned(),
            }))
            .unwrap();
        cache.stores.run_pending_tasks();
        assert_eq!(cache.stores.entry_count(), MAX_CACHED_OPERATORS);
    }

    /// Accessing an older entry refreshes its recency so it survives while
    /// untouched newer entries are evicted first — the behavior that
    /// separates LRU from FIFO.
    #[tokio::test]
    async fn recently_used_operator_survives_eviction() {
        let cache = ObjectStoreCache::new();
        let ram = cache.get(&SourceSpec::Ram).unwrap();
        ram.create_new("probe", b"1".as_slice()).await.unwrap();

        // Fill the remaining slots so the cache is at capacity with `ram`
        // initially the oldest entry.
        for index in 0..(MAX_CACHED_OPERATORS - 1) {
            cache.get(&fs_spec(index)).unwrap();
        }
        cache.stores.run_pending_tasks();

        // Touch `ram` so it becomes most-recently-used, then flush the read
        // buffer before inserting one more spec.
        cache.get(&SourceSpec::Ram).unwrap();
        cache.stores.run_pending_tasks();

        cache.get(&fs_spec(MAX_CACHED_OPERATORS)).unwrap();
        cache.stores.run_pending_tasks();

        // `ram` survived eviction because it was touched; fs_spec(0) was
        // evicted instead.
        let still_hot = cache.get(&SourceSpec::Ram).unwrap();
        let read = still_hot
            .read_plain("probe")
            .await
            .unwrap()
            .expect("touched ram entry must survive eviction");
        assert_eq!(read.as_ref(), b"1");
        assert_eq!(cache.stores.entry_count(), MAX_CACHED_OPERATORS);
    }

    #[tokio::test]
    async fn changed_specs_rebuild_the_operator() {
        let cache = ObjectStoreCache::new();
        let ram = cache.get(&SourceSpec::Ram).unwrap();
        ram.create_new("probe", b"1".as_slice()).await.unwrap();

        let fs = cache
            .get(&SourceSpec::Fs(FsProviderConfig {
                root: std::env::temp_dir()
                    .join("tarn-store-cache-test")
                    .to_string_lossy()
                    .into_owned(),
            }))
            .unwrap();
        assert!(
            fs.read_plain("probe").await.unwrap().is_none(),
            "a different spec must not see the ram store's objects"
        );
        // The old handle stays valid; the cache keeps both configurations.
        let read = ram
            .read_plain("probe")
            .await
            .unwrap()
            .expect("ram handle intact");
        assert_eq!(read.as_ref(), b"1");
    }
}
