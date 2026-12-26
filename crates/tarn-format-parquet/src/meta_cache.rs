//! Process-wide LRU cache for immutable Parquet file metadata (footer,
//! field-id column index, row-group layout, and optional offset index).
//!
//! Iceberg data files and position-delete files are write-once objects, so
//! their Parquet footers and offset indexes never change after publication.
//! Caching the decoded structures by `(store.id(), object_key)` avoids
//! re-fetching and re-decoding footers both within a single ANN query
//! (rerank row-group lookup followed by late projection) and across queries.
//!
//! Errors are never cached: a transient backend failure or corrupt file is
//! always re-attempted on the next request. `CachedOffsetIndex::Absent` is
//! not an error — it records that a validated footer declared no complete
//! offset index, which is an immutable property of the file.

use std::sync::Arc;

use moka::policy::EvictionPolicy;
use moka::sync::Cache;
use parquet::file::metadata::{ParquetMetaData, ParquetOffsetIndex};
use tarn_query::scan::FileLayout;

use crate::ColumnIndex;

/// Default maximum number of distinct Parquet files retained in each cache.
/// Each footer + offset index is typically tens of kilobytes, so 4,096 files
/// stay well within a few tens of megabytes.
const DEFAULT_MAX_CACHED_FILES: u64 = 4096;

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct MetaKey {
    store_id: u64,
    key: String,
}

/// Decoded footer metadata shared across scanners touching the same file.
pub(crate) struct CachedFooter {
    pub metadata: Arc<ParquetMetaData>,
    pub columns: Arc<ColumnIndex>,
    pub layout: FileLayout,
}

/// Decoded offset index presence for one immutable Parquet file.
#[derive(Clone)]
pub(crate) enum CachedOffsetIndex {
    Absent,
    Present(Arc<ParquetOffsetIndex>),
}

/// Bounded LRU cache of decoded Parquet footers and offset indexes, keyed by
/// `(ObjectStore::id, object_key)`.
///
/// Cheaply cloneable: clones share the same underlying caches.
#[derive(Clone)]
pub struct ParquetMetaCache {
    footers: Cache<MetaKey, Arc<CachedFooter>>,
    offset_indexes: Cache<MetaKey, CachedOffsetIndex>,
}

impl Default for ParquetMetaCache {
    fn default() -> Self {
        Self::new()
    }
}

impl ParquetMetaCache {
    /// An empty cache bounded to `DEFAULT_MAX_CACHED_FILES` files per tier
    /// with LRU eviction.
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(DEFAULT_MAX_CACHED_FILES)
    }

    /// An empty cache bounded to `max_files` files per tier with LRU
    /// eviction.
    #[must_use]
    pub fn with_capacity(max_files: u64) -> Self {
        Self {
            footers: Cache::builder()
                .max_capacity(max_files)
                .eviction_policy(EvictionPolicy::lru())
                .build(),
            offset_indexes: Cache::builder()
                .max_capacity(max_files)
                .eviction_policy(EvictionPolicy::lru())
                .build(),
        }
    }

    pub(crate) fn get_footer(&self, store_id: u64, key: &str) -> Option<Arc<CachedFooter>> {
        self.footers.get(&MetaKey {
            store_id,
            key: key.to_owned(),
        })
    }

    pub(crate) fn insert_footer(&self, store_id: u64, key: &str, footer: Arc<CachedFooter>) {
        self.footers.insert(
            MetaKey {
                store_id,
                key: key.to_owned(),
            },
            footer,
        );
    }

    pub(crate) fn get_offset_index(&self, store_id: u64, key: &str) -> Option<CachedOffsetIndex> {
        self.offset_indexes.get(&MetaKey {
            store_id,
            key: key.to_owned(),
        })
    }

    pub(crate) fn insert_offset_index(&self, store_id: u64, key: &str, index: CachedOffsetIndex) {
        self.offset_indexes.insert(
            MetaKey {
                store_id,
                key: key.to_owned(),
            },
            index,
        );
    }
}
