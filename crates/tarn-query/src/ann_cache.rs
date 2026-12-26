//! Process-wide LRU cache for parsed, immutable ANN index metadata
//! artifacts: the shared [`Training`] parameters (rotation matrix + centroid
//! table) and each TIDX segment's [`SegmentCatalog`] (config, manifest,
//! cluster directory, and chunk directory).
//!
//! Raw byte reads can already ride [`tarn_storage::cache::IndexObjectCache`],
//! but without a parsed metadata cache every query still re-runs CRC32C and
//! re-allocates the multi-megabyte training artifact plus all routing
//! sections of every opened segment. Both artifacts are immutable and
//! identity-bound by generation/artifact UUIDs (and length/CRC32C), so cached
//! values never require invalidation; LRU byte budgets bound memory cleanly.
//!
//! Callers still validate cached entries against the current query's binding
//! and frozen parameters (cheap integer/UUID checks), and invalid or missing
//! artifacts are never inserted.

use std::sync::Arc;

use moka::policy::EvictionPolicy;
use moka::sync::Cache;
use tarn_index::tidx::bounded::SegmentCatalog;
use tarn_index::tidx::records::{ChunkDirEntry, ClusterDirEntry};
use tarn_index::training::Training;
use uuid::Uuid;

/// Default memory budget for parsed [`Training`] artifacts (256 MiB).
const DEFAULT_TRAINING_MEMORY_BYTES: u64 = 256 * 1024 * 1024;

/// Default memory budget for parsed [`SegmentCatalog`] directories (128 MiB).
const DEFAULT_SEGMENT_MEMORY_BYTES: u64 = 128 * 1024 * 1024;

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(crate) struct TrainingCacheKey {
    pub index_generation: String,
    pub training_id: Uuid,
    pub object_key: String,
    pub file_len: u64,
    pub crc32c: u32,
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(crate) struct SegmentCacheKey {
    pub index_generation: Uuid,
    pub segment_id: Uuid,
    pub object_key: String,
    pub file_len: u64,
}

/// Bounded LRU cache of parsed [`Training`] and [`SegmentCatalog`] objects.
///
/// Cheaply cloneable: clones share the same underlying caches.
#[derive(Clone)]
pub struct AnnMetaCache {
    trainings: Cache<TrainingCacheKey, Arc<Training>>,
    segments: Cache<SegmentCacheKey, Arc<SegmentCatalog>>,
}

impl Default for AnnMetaCache {
    fn default() -> Self {
        Self::new()
    }
}

impl AnnMetaCache {
    /// An empty cache with the default byte budgets (256 MiB for training
    /// artifacts, 128 MiB for segment catalogs) and LRU eviction.
    #[must_use]
    pub fn new() -> Self {
        Self::with_budgets(DEFAULT_TRAINING_MEMORY_BYTES, DEFAULT_SEGMENT_MEMORY_BYTES)
    }

    /// An empty cache with explicit byte budgets per tier.
    #[must_use]
    pub fn with_budgets(training_bytes: u64, segment_bytes: u64) -> Self {
        let trainings = Cache::builder()
            .max_capacity(training_bytes)
            .weigher(|_key: &TrainingCacheKey, value: &Arc<Training>| training_weight(value))
            .eviction_policy(EvictionPolicy::lru())
            .build();
        let segments = Cache::builder()
            .max_capacity(segment_bytes)
            .weigher(|_key: &SegmentCacheKey, value: &Arc<SegmentCatalog>| segment_weight(value))
            .eviction_policy(EvictionPolicy::lru())
            .build();
        Self {
            trainings,
            segments,
        }
    }

    pub(crate) fn get_training(&self, key: &TrainingCacheKey) -> Option<Arc<Training>> {
        self.trainings.get(key)
    }

    pub(crate) fn insert_training(&self, key: TrainingCacheKey, training: Arc<Training>) {
        self.trainings.insert(key, training);
    }

    pub(crate) fn get_segment(&self, key: &SegmentCacheKey) -> Option<Arc<SegmentCatalog>> {
        self.segments.get(key)
    }

    pub(crate) fn insert_segment(&self, key: SegmentCacheKey, catalog: Arc<SegmentCatalog>) {
        self.segments.insert(key, catalog);
    }
}

/// Approximate in-memory size of a parsed [`Training`] artifact: the
/// `D*D` rotation matrix plus `K*D` centroid table in `f32` plus fixed
/// struct overhead.
fn training_weight(training: &Training) -> u32 {
    let d = u64::from(training.dimension());
    let k = u64::from(training.num_clusters());
    let floats = d.saturating_mul(d).saturating_add(k.saturating_mul(d));
    let bytes = floats.saturating_mul(4).saturating_add(1024);
    u32::try_from(bytes).unwrap_or(u32::MAX)
}

/// Approximate in-memory size of a parsed [`SegmentCatalog`].
fn segment_weight(catalog: &SegmentCatalog) -> u32 {
    let clusters = catalog
        .clusters
        .len()
        .saturating_mul(std::mem::size_of::<ClusterDirEntry>());
    let chunks = catalog
        .chunks
        .len()
        .saturating_mul(std::mem::size_of::<ChunkDirEntry>());
    let manifest: usize = catalog
        .manifest
        .files
        .iter()
        .map(|file| {
            file.uri
                .len()
                .saturating_add(file.object_identity.len())
                .saturating_add(64)
        })
        .sum();
    let bytes = clusters
        .saturating_add(chunks)
        .saturating_add(manifest)
        .saturating_add(1024);
    u32::try_from(bytes).unwrap_or(u32::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tarn_index::config::{
        AssignmentRule, Metric, Normalization, SelectionRule, TransformKind, ZeroVectorPolicy,
    };
    use tarn_index::identity::{IndexGeneration, TrainingId};
    use tarn_index::training::TrainingSpec;

    fn sample_training(id: TrainingId) -> Arc<Training> {
        let spec = TrainingSpec {
            index_generation: IndexGeneration::generate(),
            training_id: id,
            vector_field_id: 1,
            dimension: 2,
            num_clusters: 2,
            metric: Metric::SquaredL2,
            normalization: Normalization::None,
            zero_vector_policy: ZeroVectorPolicy::RawScanFallback,
            assignment_rule: AssignmentRule::LowestClusterId,
            selection_rule: SelectionRule::MetricSpecificV1,
            transform_kind: TransformKind::Identity,
            diagnostics: "{}".to_owned(),
            rotation: vec![1.0, 0.0, 0.0, 1.0],
            centroids: vec![0.0, 0.0, 1.0, 1.0],
        };
        Arc::new(Training::new(spec).unwrap())
    }

    #[test]
    fn training_entries_share_arc_and_evict_within_byte_budget() {
        let first = sample_training(TrainingId::generate());
        let weight = u64::from(training_weight(&first));
        // Budget fits one training artifact, not two.
        let cache = AnnMetaCache::with_budgets(weight + 16, 4096);

        let key1 = TrainingCacheKey {
            index_generation: "gen-1".to_owned(),
            training_id: first.training_id().as_uuid(),
            object_key: "t1".to_owned(),
            file_len: 100,
            crc32c: 1,
        };
        cache.insert_training(key1.clone(), Arc::clone(&first));
        let hit = cache.get_training(&key1).expect("cached training");
        assert!(Arc::ptr_eq(&first, &hit));

        let second = sample_training(TrainingId::generate());
        let key2 = TrainingCacheKey {
            index_generation: "gen-2".to_owned(),
            training_id: second.training_id().as_uuid(),
            object_key: "t2".to_owned(),
            file_len: 100,
            crc32c: 2,
        };
        cache.insert_training(key2.clone(), Arc::clone(&second));
        cache.trainings.run_pending_tasks();

        assert!(cache.get_training(&key2).is_some());
        assert!(
            cache.get_training(&key1).is_none(),
            "byte budget must evict the older training entry"
        );
    }
}
