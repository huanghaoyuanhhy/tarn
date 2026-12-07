//! Data-plane object access for registered Sources.
//!
//! The catalog's conditional-write store serves metadata records only; table
//! formats read table metadata and (later) data through plain object access.
//! Operators are built once per Source configuration and reused: building an
//! operator re-resolves credentials, and a `ram` Source allocates fresh
//! process memory per operator, so a rebuilt operator per request would
//! strand every read on an empty store.
//!
//! A plane is therefore process-scoped state, not per-service state: compose
//! one per process and hand clones to every service that reads Source data
//! (mount resolution, index builds), or a `ram` Source will look like two
//! different stores. `ram` memory also does not outlive the process, so a
//! build plan captured against one cannot be resumed in another process.

use std::sync::{Arc, Mutex};

use tarn_core::source::SourceSpec;

use crate::opendal::{ObjectStore, StoreError};

/// Maximum distinct Source configurations kept alive. Registered Sources are
/// few; superseded configurations (a Source re-registered with a new bucket)
/// are evicted oldest-first.
const MAX_CACHED_OPERATORS: usize = 64;

/// Reuses one [`ObjectStore`] per equal [`SourceSpec`].
///
/// Cheaply cloneable: clones share one cache.
#[derive(Clone, Default)]
pub struct DataPlane {
    operators: Arc<Mutex<Vec<(SourceSpec, ObjectStore)>>>,
}

impl DataPlane {
    /// An empty data plane.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The object store for a Source configuration, reused across calls with
    /// an equal spec.
    ///
    /// # Errors
    /// Returns `StoreError` when the provider configuration is rejected.
    pub fn store(&self, spec: &SourceSpec) -> Result<ObjectStore, StoreError> {
        let mut operators = self.poisoned_or_locked();
        if let Some((_, store)) = operators.iter().find(|(cached, _)| cached == spec) {
            return Ok(store.clone());
        }
        let store = ObjectStore::from_source_spec(spec).map_err(StoreError::Backend)?;
        if let Some((_, existing)) = operators.iter_mut().find(|(cached, _)| cached == spec) {
            // A concurrent caller built it while the lock was released.
            *existing = store.clone();
        } else {
            if operators.len() >= MAX_CACHED_OPERATORS {
                operators.remove(0);
            }
            operators.push((spec.clone(), store.clone()));
        }
        Ok(store)
    }

    /// Locking recovers from poisoning: the cache entries are always valid.
    fn poisoned_or_locked(&self) -> std::sync::MutexGuard<'_, Vec<(SourceSpec, ObjectStore)>> {
        self.operators
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn equal_specs_share_one_store() {
        let data_plane = DataPlane::new();
        let first = data_plane.store(&SourceSpec::Ram).unwrap();
        let second = data_plane.store(&SourceSpec::Ram).unwrap();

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

    /// The cache evicts its oldest entry once `MAX_CACHED_OPERATORS` is
    /// exceeded. `ram` makes the eviction observable: an evicted spec
    /// rebuilds as fresh per-instance memory, so the object written before
    /// the eviction is gone — without eviction it would still be readable.
    #[tokio::test]
    async fn the_oldest_operator_is_evicted_at_capacity() {
        let data_plane = DataPlane::new();
        let ram = data_plane.store(&SourceSpec::Ram).unwrap();
        ram.create_new("probe", b"1".as_slice()).await.unwrap();

        // 64 distinct fs specs fill the cache past the ram entry; fs
        // operators are cheap to construct and never touch the network.
        for index in 0..MAX_CACHED_OPERATORS {
            data_plane
                .store(&SourceSpec::Fs(tarn_core::source::FsProviderConfig {
                    root: format!("/tmp/tarn-evict-test-{index}"),
                }))
                .unwrap();
        }

        // The ram entry was the oldest: a fresh operator sees an empty
        // store, where a never-evicting cache would return the object.
        let rebuilt = data_plane.store(&SourceSpec::Ram).unwrap();
        let read = rebuilt.read_plain("probe").await.unwrap();
        assert!(read.is_none(), "the entry was evicted and rebuilt");

        // And the fs entries survive: one more distinct spec evicts the
        // oldest fs spec instead of growing unbounded.
        data_plane
            .store(&SourceSpec::Fs(tarn_core::source::FsProviderConfig {
                root: "/tmp/tarn-evict-test-final".to_owned(),
            }))
            .unwrap();
        assert_eq!(
            data_plane.operators.lock().unwrap().len(),
            MAX_CACHED_OPERATORS
        );
    }

    #[tokio::test]
    async fn changed_specs_rebuild_the_operator() {
        let data_plane = DataPlane::new();
        let ram = data_plane.store(&SourceSpec::Ram).unwrap();
        ram.create_new("probe", b"1".as_slice()).await.unwrap();

        let fs = data_plane
            .store(&SourceSpec::Fs(tarn_core::source::FsProviderConfig {
                root: std::env::temp_dir()
                    .join("tarn-data-plane-test")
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
