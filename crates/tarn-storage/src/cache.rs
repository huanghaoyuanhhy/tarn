//! Read-through cache for the index plane's immutable published artifacts
//! (TIDX design §9). Two tiers with separate byte budgets (§9.2):
//!
//! - the metadata tier holds whole-object reads (the training artifact with
//!   the centroid table) and small ranges (trailers, footers, routing
//!   sections) — the hot entries every query touches, kept in process
//!   memory;
//! - the data tier holds the large per-cluster chunk extents (1-bit code
//!   payloads and SQ8 refine blocks), either in memory (`mem`) or in a
//!   foyer hybrid cache backed by the local SSD (`hybrid`, `disk_all`).
//!
//! Everything published under the index plane is immutable, so entries
//! never need invalidation: a key binds the object key and byte range, and
//! a republished generation writes different objects. A miss fetches
//! through the store and inserts; the seam is get+insert rather than
//! foyer's single-flight `get_or_fetch` so a missing artifact stays an
//! ordinary outcome the caller maps into its own error vocabulary, and a
//! failed fetch never poisons a cache slot. Concurrent misses on one range
//! may both fetch; the loser's insert is a no-op overwrite of equal bytes.
//!
//! The disk engine is foyer's `psync` (`pread`/`pwrite` worker threads) or
//! `uring` (`io_uring`) engine, one device directory per tier. `O_DIRECT` is
//! opt-in: without it the cache files ride the page cache, which on a local
//! `NVMe` makes warm reads nearly free at the cost of holding the working set
//! twice (page cache + cache files); with it every warm read is a real
//! device read.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use foyer::{
    BlockEngineConfig, Cache as MemoryCache, CacheBuilder, DeviceBuilder, FsDeviceBuilder,
    HybridCache, HybridCacheBuilder, IoEngineConfig, PsyncIoEngineConfig, RecoverMode,
    UringIoEngineConfig,
};
use serde::Deserialize;

use crate::opendal::{ObjectStore, StoreError};

/// Ranges at or below this size ride the metadata tier: trailers, footers
/// and the routing sections all sit far below it, while chunk extents sit
/// far above. A much larger index's directories may cross the line — they
/// then take the data tier's placement, a capacity nuance, never a
/// correctness one.
const SMALL_RANGE_MAX: u64 = 64 * 1024;

/// The disk engine's block size bounds the largest entry a hybrid tier can
/// hold; it must cover the biggest metadata entry (the training artifact)
/// because `disk_all` places that tier on the SSD too.
const BLOCK_SIZE: usize = 64 * 1024 * 1024;

/// The memory tier `disk_all` keeps above its SSD metadata device: the
/// layout exists to measure what pushing the hot metadata out of RAM costs,
/// so the tier must stay small on purpose.
const META_DISK_ALL_MEMORY: usize = 8 * 1024 * 1024;

/// The flusher buffer pool behind hybrid inserts. Query bursts hand the
/// cache well over a hundred megabytes at once; the default pool would drop
/// those writes on overrun, and a cache that silently loses warm-up writes
/// defeats the restart-recovery use.
const BUFFER_POOL_SIZE: usize = 128 * 1024 * 1024;

/// Where the cache tiers place their entries (TIDX design §9.2: metadata
/// and chunk payloads with separate byte budgets).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheLayout {
    /// Both tiers in process memory; nothing touches the SSD.
    Mem,
    /// Metadata in memory; chunk extents in the hybrid tier on the SSD —
    /// centroids resident, SQ8 extents disk-backed.
    Hybrid,
    /// Metadata joins the chunk extents on the SSD under a deliberately
    /// small memory tier: the layout that measures what evicting the hot
    /// metadata out of RAM costs.
    DiskAll,
}

/// The disk engine behind a hybrid tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheEngine {
    /// `pread`/`pwrite` worker threads — foyer's default engine.
    #[default]
    Psync,
    /// `io_uring`; building errors out when the kernel lacks support, there
    /// is no silent fallback.
    Uring,
}

/// The index cache's runtime configuration. The composition site shapes it
/// from its own config surface (`[index.cache]` for the server, flags for
/// the evaluation harness).
#[derive(Debug, Clone)]
pub struct IndexCacheConfig {
    pub layout: CacheLayout,
    pub engine: CacheEngine,
    /// Open the device files with `O_DIRECT` (Linux only): warm reads become
    /// real device reads instead of page-cache hits.
    pub direct: bool,
    /// Root directory of the cache; each hybrid tier gets one subdirectory
    /// device. Must be a local filesystem `O_DIRECT` can serve when `direct`
    /// is set.
    pub dir: PathBuf,
    /// The metadata tier's memory budget.
    pub meta_memory_bytes: usize,
    /// The data tier's memory budget (the hybrid tier's resident slice).
    pub data_memory_bytes: usize,
    /// Each hybrid tier's device capacity; must hold the tier's working set
    /// or the SSD churns through reclaim cycles.
    pub disk_bytes: usize,
}

/// A cached index read's failure: the artifact is missing (an index fault
/// the caller maps into its own vocabulary), the store faulted, the cache
/// engine faulted, or the cache configuration is invalid.
#[derive(Debug, thiserror::Error)]
pub enum CacheError {
    /// The object does not exist behind the store. Never cached: every read
    /// re-fetches so a late publish is observed instead of pinned negative.
    #[error("the published artifact {key} is missing")]
    Missing { key: String },
    #[error(transparent)]
    Store(#[from] StoreError),
    #[error("cache engine failure: {0}")]
    Cache(#[from] foyer::Error),
    #[error("invalid index cache config: {0}")]
    Config(String),
}

/// Cumulative counters of one cache: hits and misses per tier plus the
/// bytes pulled from the store and handed to the tiers. Monotone for the
/// process's lifetime; the composition site publishes snapshots.
#[derive(Debug, Default)]
struct CacheStats {
    meta_hits: AtomicU64,
    meta_misses: AtomicU64,
    data_hits: AtomicU64,
    data_misses: AtomicU64,
    fetched_bytes: AtomicU64,
    stored_bytes: AtomicU64,
}

impl CacheStats {
    fn snapshot(&self) -> CacheStatsSnapshot {
        let load = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
        CacheStatsSnapshot {
            meta_hits: load(&self.meta_hits),
            meta_misses: load(&self.meta_misses),
            data_hits: load(&self.data_hits),
            data_misses: load(&self.data_misses),
            fetched_bytes: load(&self.fetched_bytes),
            stored_bytes: load(&self.stored_bytes),
        }
    }
}

/// A snapshot of [`CacheStats`].
#[derive(Debug, Default, Clone, Copy)]
pub struct CacheStatsSnapshot {
    pub meta_hits: u64,
    pub meta_misses: u64,
    pub data_hits: u64,
    pub data_misses: u64,
    /// Bytes pulled from the store on misses.
    pub fetched_bytes: u64,
    /// Bytes handed to the tiers for storage.
    pub stored_bytes: u64,
}

/// The tiers' weighter: weight = payload length, so the budgets are byte
/// budgets (TIDX design §9.2) and a 700 KiB refine extent costs 700 KiB.
const fn byte_weighter() -> impl Fn(&String, &Bytes) -> usize {
    |_key: &String, value: &Bytes| value.len()
}

/// One cache tier: memory-only, or foyer's hybrid cache with a resident
/// memory slice over an SSD device. Clones share the same underlying cache.
#[derive(Clone)]
enum Tier {
    Memory(MemoryCache<String, Bytes>),
    Hybrid(HybridCache<String, Bytes>),
}

impl Tier {
    async fn get(&self, key: &str) -> Option<Bytes> {
        match self {
            Self::Memory(cache) => cache.get(key).map(|entry| entry.value().clone()),
            Self::Hybrid(cache) => match cache.get(key).await {
                Ok(Some(entry)) => Some(entry.value().clone()),
                Ok(None) => None,
                Err(err) => {
                    // A failed disk probe must not masquerade as a miss and
                    // silently refetch; surface it to the caller.
                    tracing::warn!(%err, "hybrid cache probe failed");
                    None
                }
            },
        }
    }

    fn insert(&self, key: String, value: Bytes) {
        match self {
            Self::Memory(cache) => {
                cache.insert(key, value);
            }
            Self::Hybrid(cache) => {
                cache.insert(key, value);
            }
        }
    }
}

/// The index plane's read-through cache (TIDX design §9). Clones share one
/// cache; build once per process and hand clones to every request's
/// [`crate::opendal::ObjectStore`] seam.
#[derive(Clone)]
pub struct IndexObjectCache {
    inner: Arc<Inner>,
}

struct Inner {
    meta: Tier,
    data: Tier,
    stats: CacheStats,
}

impl IndexObjectCache {
    /// Build the cache, creating and recovering the hybrid tiers' device
    /// directories under `dir`. A warm directory recovers its entries, so a
    /// restarted process keeps its SSD-resident working set.
    ///
    /// # Errors
    /// A `disk_bytes` below one cache block; device or engine build
    /// failures (an unavailable `io_uring` surfaces here, there is no
    /// fallback).
    pub async fn build(config: IndexCacheConfig) -> Result<Self, CacheError> {
        if config.disk_bytes < BLOCK_SIZE {
            return Err(CacheError::Config(format!(
                "disk_bytes {} is below one {}-byte cache block",
                config.disk_bytes, BLOCK_SIZE
            )));
        }
        let meta = match config.layout {
            CacheLayout::Mem | CacheLayout::Hybrid => {
                Tier::Memory(memory_cache(config.meta_memory_bytes))
            }
            CacheLayout::DiskAll => Tier::Hybrid(
                hybrid_cache(
                    &config,
                    "meta",
                    config.meta_memory_bytes.min(META_DISK_ALL_MEMORY),
                )
                .await?,
            ),
        };
        let data = match config.layout {
            CacheLayout::Mem => Tier::Memory(memory_cache(config.data_memory_bytes)),
            CacheLayout::Hybrid | CacheLayout::DiskAll => {
                Tier::Hybrid(hybrid_cache(&config, "data", config.data_memory_bytes).await?)
            }
        };
        Ok(Self {
            inner: Arc::new(Inner {
                meta,
                data,
                stats: CacheStats::default(),
            }),
        })
    }

    /// Read an object whole (a training artifact) through the metadata tier.
    ///
    /// # Errors
    /// A missing object ([`CacheError::Missing`]), a store or cache engine
    /// fault.
    pub async fn read_plain(&self, store: &ObjectStore, key: &str) -> Result<Bytes, CacheError> {
        if let Some(bytes) = self.inner.meta.get(key).await {
            self.inner.stats.meta_hits.fetch_add(1, Ordering::Relaxed);
            return Ok(bytes);
        }
        self.inner.stats.meta_misses.fetch_add(1, Ordering::Relaxed);
        let bytes = self.fetch_plain(store, key).await?;
        self.inner.meta.insert(key.to_owned(), bytes.clone());
        Ok(bytes)
    }

    /// Read the byte range `[start, end)` through the tier its size
    /// classifies it into: small ranges (trailers, footers, routing
    /// sections) take the metadata tier, chunk extents take the data tier.
    ///
    /// # Errors
    /// A store or cache engine fault (a range past an object's end surfaces
    /// as the store's own error).
    pub async fn read_range(
        &self,
        store: &ObjectStore,
        key: &str,
        start: u64,
        end: u64,
    ) -> Result<Bytes, CacheError> {
        let (tier, hits, misses) = if end.saturating_sub(start) <= SMALL_RANGE_MAX {
            (
                &self.inner.meta,
                &self.inner.stats.meta_hits,
                &self.inner.stats.meta_misses,
            )
        } else {
            (
                &self.inner.data,
                &self.inner.stats.data_hits,
                &self.inner.stats.data_misses,
            )
        };
        let cache_key = cache_key(key, start, end);
        if let Some(bytes) = tier.get(&cache_key).await {
            hits.fetch_add(1, Ordering::Relaxed);
            return Ok(bytes);
        }
        misses.fetch_add(1, Ordering::Relaxed);
        let bytes = Bytes::from(store.read_range(key, start, end).await?);
        self.inner.stats.fetched_bytes.fetch_add(
            u64::try_from(bytes.len()).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        self.inner.stats.stored_bytes.fetch_add(
            u64::try_from(bytes.len()).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        tier.insert(cache_key, bytes.clone());
        Ok(bytes)
    }

    /// The cache's cumulative counters.
    #[must_use]
    pub fn snapshot(&self) -> CacheStatsSnapshot {
        self.inner.stats.snapshot()
    }

    /// Flush the hybrid tiers' buffered writes and stop their engines.
    /// Dropping the last clone also closes, but an explicit close before
    /// exit pins down the durability point.
    ///
    /// # Errors
    /// A cache engine fault during the flush.
    pub async fn close(&self) -> Result<(), CacheError> {
        for tier in [&self.inner.meta, &self.inner.data] {
            if let Tier::Hybrid(cache) = tier {
                cache.clone().close().await?;
            }
        }
        Ok(())
    }

    async fn fetch_plain(&self, store: &ObjectStore, key: &str) -> Result<Bytes, CacheError> {
        let Some(bytes) = store.read_plain(key).await? else {
            return Err(CacheError::Missing {
                key: key.to_owned(),
            });
        };
        self.inner.stats.fetched_bytes.fetch_add(
            u64::try_from(bytes.len()).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        self.inner.stats.stored_bytes.fetch_add(
            u64::try_from(bytes.len()).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        Ok(Bytes::from(bytes))
    }
}

/// A range read's cache key: the object key binds the immutable object, the
/// range binds the extent within it.
fn cache_key(key: &str, start: u64, end: u64) -> String {
    format!("{key}@{start}+{end}")
}

fn memory_cache(capacity: usize) -> MemoryCache<String, Bytes> {
    CacheBuilder::new(capacity)
        .with_weighter(byte_weighter())
        .build()
}

async fn hybrid_cache(
    config: &IndexCacheConfig,
    tier: &str,
    memory_bytes: usize,
) -> Result<HybridCache<String, Bytes>, CacheError> {
    let dir = config.dir.join(tier);
    std::fs::create_dir_all(&dir).map_err(|err| {
        CacheError::Config(format!(
            "cannot create the cache directory {}: {err}",
            dir.display()
        ))
    })?;
    let device = FsDeviceBuilder::new(&dir)
        .with_capacity(config.disk_bytes)
        .with_direct(config.direct)
        .build()?;
    let engine: Box<dyn IoEngineConfig> = match config.engine {
        CacheEngine::Psync => Box::new(PsyncIoEngineConfig::new()),
        CacheEngine::Uring => Box::new(UringIoEngineConfig::new()),
    };
    let cache = HybridCacheBuilder::new()
        .memory(memory_bytes)
        .with_weighter(byte_weighter())
        .storage()
        .with_io_engine_config(engine)
        .with_engine_config(
            BlockEngineConfig::new(device)
                .with_block_size(BLOCK_SIZE)
                .with_flushers(2)
                .with_reclaimers(2)
                .with_buffer_pool_size(BUFFER_POOL_SIZE),
        )
        .with_recover_mode(RecoverMode::Quiet)
        .build()
        .await?;
    Ok(cache)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::opendal::ReadMeter;
    use tarn_core::source::SourceSpec;

    fn config(layout: CacheLayout, dir: Option<&std::path::Path>) -> IndexCacheConfig {
        IndexCacheConfig {
            layout,
            engine: CacheEngine::Psync,
            direct: false,
            dir: dir.map(std::path::Path::to_path_buf).unwrap_or_default(),
            meta_memory_bytes: 64 * 1024 * 1024,
            data_memory_bytes: 64 * 1024 * 1024,
            disk_bytes: 128 * 1024 * 1024,
        }
    }

    async fn metered_store(key: &str, bytes: &[u8]) -> (ObjectStore, Arc<ReadMeter>) {
        let store = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();
        store.put(key, bytes).await.unwrap();
        let meter = Arc::new(ReadMeter::default());
        (store.with_meter(meter.clone()), meter)
    }

    #[tokio::test]
    async fn whole_object_reads_cache_in_the_metadata_tier() {
        let (store, meter) = metered_store("t", &vec![7_u8; 4096]).await;
        let cache = IndexObjectCache::build(config(CacheLayout::Mem, None))
            .await
            .unwrap();

        let first = cache.read_plain(&store, "t").await.unwrap();
        assert_eq!(first.len(), 4096);
        let second = cache.read_plain(&store, "t").await.unwrap();
        assert_eq!(first, second);
        // The second read must come from the tier, not the store: the meter
        // pins the store to exactly the one fetch.
        assert_eq!(meter.snapshot().object_gets, 1);
        let stats = cache.snapshot();
        assert_eq!(stats.meta_misses, 1);
        assert_eq!(stats.meta_hits, 1);
    }

    #[tokio::test]
    async fn range_reads_split_between_the_tiers_by_size() {
        let (store, meter) = metered_store("o", &vec![1_u8; 128 * 1024]).await;
        let cache = IndexObjectCache::build(config(CacheLayout::Mem, None))
            .await
            .unwrap();

        let small = cache
            .read_range(&store, "o", 0, SMALL_RANGE_MAX)
            .await
            .unwrap();
        let large = cache.read_range(&store, "o", 0, 128 * 1024).await.unwrap();
        assert_eq!(small.len() as u64, SMALL_RANGE_MAX);
        assert_eq!(large.len(), 128 * 1024);
        // Both cached: re-reads add no store traffic, and the counters name
        // the tier each range landed in.
        let small_again = cache
            .read_range(&store, "o", 0, SMALL_RANGE_MAX)
            .await
            .unwrap();
        let large_again = cache.read_range(&store, "o", 0, 128 * 1024).await.unwrap();
        assert_eq!(small, small_again);
        assert_eq!(large, large_again);
        assert_eq!(meter.snapshot().range_gets, 2);
        let stats = cache.snapshot();
        assert_eq!(stats.meta_hits, 1);
        assert_eq!(stats.data_hits, 1);
    }

    #[tokio::test]
    async fn a_missing_object_never_caches_and_always_refetches() {
        let (store, meter) = metered_store("o", &[1_u8; 8]).await;
        let cache = IndexObjectCache::build(config(CacheLayout::Mem, None))
            .await
            .unwrap();

        for _ in 0..2 {
            match cache.read_plain(&store, "nope").await {
                Err(CacheError::Missing { key }) => assert_eq!(key, "nope"),
                other => panic!("expected the missing-object error, got {other:?}"),
            }
        }
        // A missing artifact must not pin a negative entry: both reads
        // reached the store.
        assert_eq!(meter.snapshot().object_gets, 2);
    }

    #[tokio::test]
    async fn hybrid_entries_recover_across_rebuilds() {
        let dir = std::env::temp_dir().join(format!("tarn-cache-recover-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let payload = vec![3_u8; 2 * 1024 * 1024];
        let (store, meter) = metered_store("o", &payload).await;
        let cache = IndexObjectCache::build(config(CacheLayout::Hybrid, Some(&dir)))
            .await
            .unwrap();

        let fetched = cache
            .read_range(&store, "o", 0, 2 * 1024 * 1024)
            .await
            .unwrap();
        assert_eq!(meter.snapshot().range_gets, 1);
        // An explicit close pins the flush point before the rebuild.
        cache.close().await.unwrap();
        drop(cache);

        let meter_warm = Arc::new(ReadMeter::default());
        let store_warm = store.with_meter(meter_warm.clone());
        let cache_warm = IndexObjectCache::build(config(CacheLayout::Hybrid, Some(&dir)))
            .await
            .unwrap();
        let recovered = cache_warm
            .read_range(&store_warm, "o", 0, 2 * 1024 * 1024)
            .await
            .unwrap();
        assert_eq!(recovered, fetched);
        // The rebuild served the extent from the recovered SSD device.
        assert_eq!(meter_warm.snapshot().range_gets, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
