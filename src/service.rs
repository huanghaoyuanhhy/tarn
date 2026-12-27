//! Mount resolution: the composition shared by the Mount API and, later,
//! search. Resolving a mount reads its catalog record, the Source record it
//! names, and — for table formats with a reader — the table's current
//! snapshot. Observed-state failures travel inside `MountView`; the
//! transport publishes them under `status` and maps only request-level
//! failures (a missing record, catalog faults) onto HTTP statuses. This
//! module moves into the planned namespace crate when routing lands.

use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use moka::policy::EvictionPolicy;
use moka::sync::Cache;
use tarn_catalog::layout::TenantId;
use tarn_catalog::repository::{Catalog, MountEntity, RepoError, SourceEntity};
use tarn_catalog::snapshot::CatalogSnapshot;
use tarn_core::data::{DataFileInfo, DeleteFileInfo};
use tarn_core::io::ObjectReads;
use tarn_core::mount::{MountPath, MountSpec, TableFormat};
use tarn_core::query::{ReadConsistency, SearchQuery};
use tarn_core::schema::{DataType, Schema};
use tarn_core::source::SourceName;
use tarn_format_iceberg::{IcebergReader, PathResolver, ReaderError, TableSnapshot};
use tarn_format_parquet::{ParquetMetaCache, ParquetScannerFactory};
use tarn_index_build::ResolvedBuild;
use tarn_query::scan::{ByteLimiter, SearchLimits};
use tarn_query::{AnnMetaCache, ScanSource, SearchExecutor, SearchResponse as EngineResponse};
use tarn_storage::cache::{CacheError, IndexObjectCache};
use tarn_storage::opendal::{ObjectStore, ReadMeter, StoreError};
use tarn_storage::store_cache::ObjectStoreCache;

/// Maximum distinct mount observations retained in the table-metadata cache.
const MAX_CACHED_SNAPSHOTS: u64 = 1024;

/// Maximum distinct published index-meta records retained in memory.
const MAX_CACHED_INDEX_METAS: u64 = 1024;

/// Key for a cached Iceberg table observation. Binding both entity revisions
/// guarantees that any mount or source update (or delete/recreate) misses the
/// cache immediately, while catalog resolution itself stays freshly probed
/// (search design §4.1).
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct SnapshotCacheKey {
    tenant: String,
    mount_path: String,
    mount_revision: String,
    source_revision: String,
}

#[derive(Clone)]
struct CachedObservation {
    snapshot: Arc<TableSnapshot>,
    schema_identity: String,
    vector_field_id: i32,
    cached_at: Instant,
}

/// Key for a cached published [`tarn_index::meta::IndexMeta`]. Including the
/// resolved revisions and table snapshot id ensures a configuration change or
/// table snapshot advance misses immediately instead of pinning an older
/// generation.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct IndexMetaCacheKey {
    tenant: String,
    index_id: String,
    mount_revision: String,
    source_revision: String,
    snapshot_id: Option<i64>,
}

#[derive(Clone)]
struct CachedIndexMeta {
    meta: Arc<tarn_index::meta::IndexMeta>,
    cached_at: Instant,
}

/// Whether a metadata cache entry written at `cached_at` is still fresh under
/// [`tarn_core::mount::CachePolicy::metadata_ttl_seconds`]: `-1` is pinned,
/// `0` disables caching, and positive values expire after that many seconds.
fn ttl_allows(cached_at: Instant, ttl_seconds: i64) -> bool {
    if ttl_seconds < 0 {
        return true;
    }
    let Ok(secs) = u64::try_from(ttl_seconds) else {
        return false;
    };
    secs > 0 && cached_at.elapsed() < Duration::from_secs(secs)
}

/// A resolved mount: the published record plus the on-read observation of
/// the table it names.
#[derive(Debug)]
pub struct MountView {
    pub entity: MountEntity,
    /// Observation of the table behind the mount: the current snapshot for
    /// formats with a reader, `None` when there is nothing to observe (no
    /// reader for the format, or an `auto` mount whose subpath holds no
    /// Iceberg metadata), or the failure the transport publishes under
    /// `status`. Request-level failures never land here: `view` fails the
    /// request for them instead.
    pub observation: Result<Option<TableSnapshot>, MountError>,
}

#[derive(Debug, thiserror::Error)]
pub enum MountError {
    #[error("mount not found")]
    NotFound,
    #[error("source {0} is not registered; the mount cannot be resolved")]
    SourceMissing(SourceName),
    #[error("no table metadata found under `{0}`")]
    TableNotFound(String),
    #[error("invalid mount: {0}")]
    InvalidMount(String),
    #[error("query vector has {query} dimensions but the mount declares {declared}")]
    DimensionMismatch { declared: u32, query: usize },
    #[error("corrupt table metadata: {0}")]
    Corrupt(String),
    #[error("{0}")]
    Unsupported(String),
    #[error(transparent)]
    Store(#[from] StoreError),
    #[error(transparent)]
    Repo(#[from] RepoError),
}

/// A failure observed while resolving a mount: the Source record, the
/// table reader and the store. Search and build resolution both observe
/// exactly these; a query's dimension check is a *request* error and
/// lives on [`MountError`] only, so build resolution cannot name one.
#[derive(Debug, thiserror::Error)]
pub enum ResolveFault {
    #[error("source {0} is not registered; the mount cannot be resolved")]
    SourceMissing(SourceName),
    #[error("no table metadata found under `{0}`")]
    TableNotFound(String),
    #[error("invalid mount: {0}")]
    InvalidMount(String),
    #[error("corrupt table metadata: {0}")]
    Corrupt(String),
    #[error("{0}")]
    Unsupported(String),
    #[error(transparent)]
    Store(#[from] StoreError),
    #[error(transparent)]
    Repo(#[from] RepoError),
}

impl From<ResolveFault> for MountError {
    fn from(fault: ResolveFault) -> Self {
        match fault {
            ResolveFault::SourceMissing(name) => Self::SourceMissing(name),
            ResolveFault::TableNotFound(root) => Self::TableNotFound(root),
            ResolveFault::InvalidMount(detail) => Self::InvalidMount(detail),
            ResolveFault::Corrupt(detail) => Self::Corrupt(detail),
            ResolveFault::Unsupported(detail) => Self::Unsupported(detail),
            ResolveFault::Store(err) => Self::Store(err),
            ResolveFault::Repo(err) => Self::Repo(err),
        }
    }
}

impl From<ResolveFault> for tarn_index_build::BuildResolveError {
    fn from(fault: ResolveFault) -> Self {
        match fault {
            ResolveFault::SourceMissing(name) => Self::SourceMissing(name),
            ResolveFault::TableNotFound(root) => Self::TableNotFound(root),
            ResolveFault::InvalidMount(detail) => Self::InvalidMount(detail),
            ResolveFault::Corrupt(detail) => Self::CorruptTable(detail),
            ResolveFault::Unsupported(detail) => Self::Unsupported(detail),
            ResolveFault::Store(err) => Self::Store(err),
            ResolveFault::Repo(err) => Self::Repo(err),
        }
    }
}

/// Resolves logical mount paths against the catalog and the table-format
/// readers. Cheaply cloneable; clones share one [`ObjectStoreCache`] and one
/// TTL-bounded table-snapshot metadata cache (search design §4.1, §15).
#[derive(Clone)]
pub struct MountService {
    catalog: Catalog,
    store_cache: ObjectStoreCache,
    snapshot_cache: Cache<SnapshotCacheKey, CachedObservation>,
}

impl MountService {
    /// Compose over the process's shared [`ObjectStoreCache`]. The cache is
    /// deliberately not created here: a `ram` Source is process-local memory,
    /// so a service that minted a private cache would resolve the same Source
    /// into a different, empty store than the rest of the process.
    #[must_use]
    pub fn new(catalog: Catalog, store_cache: ObjectStoreCache) -> Self {
        Self {
            catalog,
            store_cache,
            snapshot_cache: Cache::builder()
                .max_capacity(MAX_CACHED_SNAPSHOTS)
                .eviction_policy(EvictionPolicy::lru())
                .build(),
        }
    }

    /// Resolve a mount path into its record and the on-read observation of
    /// its table. Observation failures — an unresolvable source or missing
    /// table, an invalid vector column, unreadable metadata, an unreachable
    /// store — ride inside [`MountView::observation`] so the transport can
    /// publish them under `status` with a 200.
    ///
    /// # Errors
    /// `NotFound` for missing mounts and `Repo` for catalog failures; these
    /// are request-level and never carry observed state.
    pub async fn view(&self, path: &MountPath) -> Result<MountView, MountError> {
        // The mount GET does not publish read accounting; observation still
        // runs through the same metered seam as search.
        self.view_metered(path, Arc::new(ReadMeter::default()))
            .await
    }

    /// [`Self::view`] with the observation's object reads counted into
    /// `meter` (search design §11). Search resolves through this so one
    /// request's meter covers its table-metadata reads too.
    async fn view_metered(
        &self,
        path: &MountPath,
        meter: Arc<ReadMeter>,
    ) -> Result<MountView, MountError> {
        // One snapshot per request: the mount and its Source are read from
        // the same committed catalog version, so they can never disagree.
        let catalog = self.catalog.snapshot().await.map_err(MountError::Repo)?;
        let entity =
            catalog_mount(&self.catalog.tenant(), &catalog, path).ok_or(MountError::NotFound)?;

        let observation = match entity.spec.format {
            TableFormat::Iceberg => self
                .observe_metered(&catalog, &entity, Arc::clone(&meter))
                .await
                .map(Some),
            TableFormat::Auto => {
                match self
                    .observe_metered(&catalog, &entity, Arc::clone(&meter))
                    .await
                {
                    // `auto` means "detect": a subpath without Iceberg metadata is
                    // simply not an Iceberg table, not a broken mount.
                    Err(MountError::TableNotFound(_)) => Ok(None),
                    other => other.map(Some),
                }
            }
            // No reader for the format: nothing to observe.
            TableFormat::Parquet | TableFormat::MilvusBackup => Ok(None),
        };
        match observation {
            // Catalog faults fail the request even mid-observation: they are
            // our outage, not the mount's observed state.
            Err(err @ MountError::Repo(_)) => Err(err),
            observation => Ok(MountView {
                entity,
                observation,
            }),
        }
    }

    /// The object store backing a Source configuration; exposed for tests to
    /// seed data through the same operator the service reads with.
    #[cfg(test)]
    pub fn test_store(
        &self,
        spec: &tarn_core::source::SourceSpec,
    ) -> Result<tarn_storage::opendal::ObjectStore, MountError> {
        Ok(self.store_cache.get(spec)?)
    }

    /// Observe the mount through one request-scoped resolution: the Source
    /// record comes from the request's resolved catalog snapshot, its
    /// operator is built once and metered, and the snapshot is read through
    /// that handle. `view`'s observation rides on this;
    /// [`Self::resolve_search`] threads the same pieces itself so nothing is
    /// resolved twice.
    async fn observe_metered(
        &self,
        catalog: &CatalogSnapshot,
        entity: &MountEntity,
        meter: Arc<ReadMeter>,
    ) -> Result<TableSnapshot, MountError> {
        let source = resolve_source_from(catalog, entity)?;
        let store = self.store_cache.get(&source.spec)?.with_meter(meter);
        let observed = self
            .observe_cached(entity, &source, store, ReadConsistency::Eventual)
            .await
            .map_err(MountError::from)?;
        Ok((*observed.snapshot).clone())
    }

    /// Observe the mount's table, reusing a cached snapshot when `consistency`
    /// is `Eventual` and the mount's `cache_policy.metadata_ttl_seconds` allows
    /// it. `Strong` bypasses the cache read and refreshes the entry on success.
    /// Errors (including `TableNotFound` for a pending `auto` mount) are never
    /// cached.
    async fn observe_cached(
        &self,
        entity: &MountEntity,
        source: &SourceEntity,
        store: ObjectStore,
        consistency: ReadConsistency,
    ) -> Result<CachedObservation, ResolveFault> {
        let ttl = entity.spec.cache_policy.metadata_ttl_seconds;
        let key = SnapshotCacheKey {
            tenant: entity.tenant.clone(),
            mount_path: entity.path.to_string(),
            mount_revision: entity.revision.clone(),
            source_revision: source.revision.clone(),
        };
        if consistency == ReadConsistency::Eventual
            && ttl != 0
            && let Some(entry) = self.snapshot_cache.get(&key)
            && ttl_allows(entry.cached_at, ttl)
        {
            return Ok(entry);
        }
        let snapshot = self.observe(entity, source, store).await?;
        let schema_identity = tarn_index::meta::schema_identity(&snapshot.schema);
        let vector_field_id = snapshot
            .schema
            .field_by_name(&entity.spec.vector_schema.column)
            .map(|field| field.id.0)
            .ok_or_else(|| {
                ResolveFault::InvalidMount(format!(
                    "vector column `{}` is not in the table schema",
                    entity.spec.vector_schema.column
                ))
            })?;
        let entry = CachedObservation {
            snapshot: Arc::new(snapshot),
            schema_identity,
            vector_field_id,
            cached_at: Instant::now(),
        };
        if ttl != 0 {
            self.snapshot_cache.insert(key, entry.clone());
        }
        Ok(entry)
    }

    /// Observe the mount's table: read the current snapshot through `store`
    /// (already metered and resolved from `source`) and check the declared
    /// vector column against its schema.
    async fn observe(
        &self,
        entity: &MountEntity,
        source: &SourceEntity,
        store: ObjectStore,
    ) -> Result<TableSnapshot, ResolveFault> {
        let snapshot = self.current_snapshot(entity, source, store).await?;
        validate_vector_column(&entity.spec, &snapshot)?;
        Ok(snapshot)
    }

    async fn current_snapshot(
        &self,
        entity: &MountEntity,
        source: &SourceEntity,
        store: ObjectStore,
    ) -> Result<TableSnapshot, ResolveFault> {
        let resolver = PathResolver::from_source_spec(&source.spec).map_err(map_reader_error)?;
        let reader = IcebergReader::new(store, resolver);
        reader
            .current_snapshot(&entity.spec.subpath)
            .await
            .map_err(map_reader_error)
    }

    /// Resolve a mount for search (search design §4.1): the chain "mount
    /// record → Source record → format reader → snapshot" runs exactly once
    /// per request, and every later stage consumes that one resolution — the
    /// snapshot observation reads table metadata through the metered operator
    /// built here, and execution scans data through the same handle, which
    /// [`ResolvedMount`] carries. Nothing downstream re-resolves the Source,
    /// so a re-registration mid-request cannot make one request read metadata
    /// through one Source configuration and data through another. The query's
    /// dimension is checked against the mount's declaration right after the
    /// record read, so a wrong-length query costs one catalog read and never
    /// touches the Source or table metadata. Observed failures fail the
    /// request instead of riding inside a view (§10). The resolution's object
    /// reads count into `meter`.
    ///
    /// # Errors
    /// Request-level failures (`NotFound`, catalog faults, a query whose
    /// dimension contradicts the mount's declaration) and every observed
    /// failure: a missing table, a missing Source, an invalid vector column,
    /// corrupt metadata or an unreachable store.
    pub async fn resolve_search(
        &self,
        path: &MountPath,
        query: &SearchQuery,
        meter: Arc<ReadMeter>,
    ) -> Result<ResolvedMount, MountError> {
        let consistency = query.consistency.unwrap_or_default();
        let catalog = self
            .catalog
            .snapshot_with(consistency)
            .await
            .map_err(MountError::Repo)?;
        let entity =
            catalog_mount(&self.catalog.tenant(), &catalog, path).ok_or(MountError::NotFound)?;
        let declared = entity.spec.vector_schema.dimension;
        if declared as usize != query.vector.len() {
            return Err(MountError::DimensionMismatch {
                declared,
                query: query.vector.len(),
            });
        }
        // Formats with no reader are refused before the Source is touched,
        // matching `view`, which has nothing to observe for them.
        if matches!(
            entity.spec.format,
            TableFormat::Parquet | TableFormat::MilvusBackup
        ) {
            return Err(MountError::Unsupported(format!(
                "format {:?} has no search reader yet",
                entity.spec.format
            )));
        }
        let source = resolve_source_from(&catalog, &entity)?;
        let store = self.store_cache.get(&source.spec)?.with_meter(meter);
        // `auto` mounts whose subpath holds no Iceberg metadata surface the
        // reader's `TableNotFound` here like plain `iceberg` ones: there is
        // nothing to search under the path either way.
        let observed = self
            .observe_cached(&entity, &source, store.clone(), consistency)
            .await?;
        let snapshot = &observed.snapshot;
        Ok(ResolvedMount {
            spec: entity.spec.clone(),
            // The index plane keys the published meta chain by the mount's
            // engine-minted identity inside this tenant's subtree; both come
            // from the same resolved record, never a second catalog read.
            tenant: entity.tenant.clone(),
            index_id: entity.index_id.clone(),
            mount_path: entity.path.to_string(),
            mount_revision: entity.revision.clone(),
            source_name: source.name.to_string(),
            source_revision: source.revision.clone(),
            table_identity: entity.spec.subpath.clone(),
            schema_identity: observed.schema_identity,
            vector_field_id: observed.vector_field_id,
            snapshot_id: snapshot.snapshot_id,
            schema: snapshot.schema.clone(),
            files: snapshot.data_files.clone(),
            position_deletes: snapshot.position_deletes.clone(),
            store,
        })
    }
    /// Resolve a mount for index build planning (index build design §4): the
    /// same one-shot chain as search — mount record → Source record → format
    /// reader → snapshot — without a query. Formats without a reader cannot
    /// be indexed and are refused before the Source is touched; an `auto`
    /// mount whose subpath holds no Iceberg metadata fails resolution
    /// instead of degrading, because there is nothing to plan against.
    /// Observed failures fail the call: a plan cannot be captured from a
    /// partially resolved mount, and equality deletes stay an explicit
    /// refusal (design §5) rather than a silently empty input.
    ///
    /// # Errors
    /// A missing mount, and every observed failure: a missing table, a
    /// missing Source, an invalid vector column, corrupt metadata or an
    /// unreachable store. A query's dimension check is not among them: it
    /// is a search-request error, so this signature cannot name one.
    // `src/index_build.rs` adapts this once-only resolution to the build
    // library without exposing provider or credential configuration there.
    pub async fn resolve_build(
        &self,
        path: &MountPath,
    ) -> Result<ResolvedBuild, tarn_index_build::BuildResolveError> {
        let catalog = self
            .catalog
            .snapshot()
            .await
            .map_err(tarn_index_build::BuildResolveError::Repo)?;
        let entity = catalog_mount(&self.catalog.tenant(), &catalog, path)
            .ok_or(tarn_index_build::BuildResolveError::MountMissing)?;
        if matches!(
            entity.spec.format,
            TableFormat::Parquet | TableFormat::MilvusBackup
        ) {
            return Err(tarn_index_build::BuildResolveError::Unsupported(format!(
                "format {:?} has no index build reader yet",
                entity.spec.format
            )));
        }
        let source = resolve_source_from(&catalog, &entity)?;
        let store = self.store_cache.get(&source.spec)?;
        let snapshot = self.observe(&entity, &source, store).await?;
        Ok(ResolvedBuild {
            mount: entity,
            source,
            snapshot,
        })
    }
}

fn map_reader_error(err: ReaderError) -> ResolveFault {
    match err {
        ReaderError::TableNotFound(root) => ResolveFault::TableNotFound(root),
        ReaderError::ObjectNotFound(key) => {
            ResolveFault::Corrupt(format!("table references missing object `{key}`"))
        }
        ReaderError::Corrupt(detail) => ResolveFault::Corrupt(detail),
        ReaderError::Unsupported(detail) => ResolveFault::Unsupported(detail),
        ReaderError::Store(store_err) => ResolveFault::Store(store_err),
    }
}

/// The Mount entity a resolved snapshot carries under `path`. The snapshot's
/// keys are validated at decode, so the entry is rebuilt against the stored
/// canonical key, not the request's spelling. The tenant is the one the
/// snapshot was resolved under.
fn catalog_mount(
    tenant: &TenantId,
    snapshot: &CatalogSnapshot,
    path: &MountPath,
) -> Option<MountEntity> {
    let (_, entry) = snapshot.mounts.get_key_value(path.as_str())?;
    Some(tarn_catalog::repository::mount_from_snapshot(
        tenant, path, entry,
    ))
}

/// The Source record a mount names, read from the request's resolved
/// snapshot — or `SourceMissing` when the snapshot does not carry it,
/// i.e. it was deleted in a version this request did not resolve.
fn resolve_source_from(
    catalog: &CatalogSnapshot,
    entity: &MountEntity,
) -> Result<SourceEntity, ResolveFault> {
    let Some((_, entry)) = catalog.sources.get_key_value(entity.spec.source.as_str()) else {
        return Err(ResolveFault::SourceMissing(entity.spec.source.clone()));
    };
    Ok(tarn_catalog::repository::source_from_snapshot(
        &entity.spec.source,
        entry,
    ))
}

/// The request-scoped view of a mounted table for search (search design
/// §4.1): resolved once at entry, immutable for the rest of the request. It
/// owns everything execution needs — the cloned spec, the snapshot's schema
/// and alive data files, and the request's metered data-plane operator of the
/// resolved Source, which keeps the Source's backend alive even if the record
/// is re-registered and the [`ObjectStoreCache`] evicts mid-flight. Execution
/// never re-resolves and never sees credentials.
// The binding identities below are read by the ANN access-path check the
// planner gains next (search design §14.1); they are captured here, with the
// rest of the view, so nothing about the binding can drift mid-request.
#[allow(dead_code)]
pub struct ResolvedMount {
    pub spec: MountSpec,
    /// The tenant scope and the mount's write-once index identity: the
    /// published meta chain is `_tarn/v1/tenants/{tenant}/indexes/{index_id}/
    /// meta/versions/`, resolved from this same record.
    pub tenant: String,
    pub index_id: String,
    /// The binding identities a published index generation is checked
    /// against (search design §14.1): the mount and source records this
    /// request resolved, the table location inside the source, and the
    /// digest of the pinned schema. They are captured once, with the rest
    /// of the view, so a re-registered mount cannot make the binding check
    /// compare against a newer record than the one the scan executes.
    pub mount_path: String,
    pub mount_revision: String,
    pub source_name: String,
    pub source_revision: String,
    pub table_identity: String,
    pub schema_identity: String,
    /// The vector column's stable field id, resolved against the pinned
    /// schema during resolution.
    pub vector_field_id: i32,
    pub snapshot_id: Option<i64>,
    pub schema: Schema,
    pub files: Vec<DataFileInfo>,
    pub position_deletes: Vec<DeleteFileInfo>,
    /// Counts into the resolving request's meter: data reads through this
    /// handle land in the same totals as the resolution's metadata reads.
    pub store: ObjectStore,
}

impl ResolvedMount {
    /// The execution view the query engine consumes (the stores stay here
    /// and with the index-plane adapter).
    fn scan_source(&self) -> ScanSource {
        ScanSource {
            spec: self.spec.clone(),
            tenant: self.tenant.clone(),
            index_id: self.index_id.clone(),
            mount_path: self.mount_path.clone(),
            mount_revision: self.mount_revision.clone(),
            source_name: self.source_name.clone(),
            source_revision: self.source_revision.clone(),
            table_identity: self.table_identity.clone(),
            schema_identity: self.schema_identity.clone(),
            vector_field_id: self.vector_field_id,
            snapshot_id: self.snapshot_id,
            schema: self.schema.clone(),
            files: self.files.clone(),
            position_deletes: self.position_deletes.clone(),
        }
    }
}

/// The published meta chain's answer for this request (search design
/// §14.1): the head version is read once and fixed for the whole request.
/// Reading failures degrade to `Unreadable` — the planner scans the full
/// snapshot with a reason — because a missing or unreadable meta is an
/// index-plane fact, not a request error (search design §10).
#[derive(Debug)]
enum PublishedMeta {
    /// `exact` mode: the index plane was never consulted.
    NotConsulted,
    /// No head version has ever been published.
    Absent,
    /// A head version exists but its bytes could not be read or parsed.
    Unreadable { detail: String },
    /// The head version's parsed meta.
    Parsed(Arc<tarn_index::meta::IndexMeta>),
}

/// The index-plane read seam (search design §14.3): byte reads of the
/// immutable published artifacts through the shared Tarn-owned storage,
/// bounded by the index byte limiter and counted into the request's index
/// meter — separate from the source store's totals.
#[derive(Clone)]
struct IndexPlaneStore {
    store: ObjectStore,
    limiter: ByteLimiter,
    /// The process-wide read-through cache; `None` leaves every read on the
    /// store (the `[index.cache]`-disabled path).
    cache: Option<Arc<IndexObjectCache>>,
}

/// Map a cache fault onto the seam's error vocabulary: a missing artifact
/// keeps its dedicated detail (an index fault, not a store outage), every
/// other fault reports itself.
fn cache_fault(key: &str, err: CacheError) -> tarn_query::ScanError {
    let detail = match err {
        CacheError::Missing { .. } => "the published artifact is missing".to_owned(),
        other => other.to_string(),
    };
    tarn_query::ScanError::Store {
        key: key.to_owned(),
        detail,
    }
}

impl tarn_query::IndexSource for IndexPlaneStore {
    async fn read(&self, key: &str) -> Result<Bytes, tarn_query::ScanError> {
        let _permit = self.limiter.acquire(u64::MAX).await?;
        if let Some(cache) = &self.cache {
            return cache
                .read_plain(&self.store, key)
                .await
                .map_err(|err| cache_fault(key, err));
        }
        match self.store.read_plain(key).await {
            Ok(Some(bytes)) => Ok(bytes),
            // A published artifact missing at read time is an index fault,
            // not a store outage: the planner reports it as the fallback
            // reason instead of failing the request.
            Ok(None) => Err(tarn_query::ScanError::Store {
                key: key.to_owned(),
                detail: "the published artifact is missing".to_owned(),
            }),
            Err(err) => Err(tarn_query::ScanError::Store {
                key: key.to_owned(),
                detail: err.to_string(),
            }),
        }
    }

    async fn read_range(
        &self,
        key: &str,
        start: u64,
        end: u64,
    ) -> Result<Bytes, tarn_query::ScanError> {
        let _permit = self.limiter.acquire(end.saturating_sub(start)).await?;
        if let Some(cache) = &self.cache {
            return cache
                .read_range(&self.store, key, start, end)
                .await
                .map_err(|err| cache_fault(key, err));
        }
        self.store
            .read_range(key, start, end)
            .await
            .map_err(|err| tarn_query::ScanError::Store {
                key: key.to_owned(),
                detail: err.to_string(),
            })
    }
}

/// A completed search at the service boundary: the query engine's result
/// paired with the two per-request object-store meters the service owns
/// (source plane and index plane, search design §11).
#[derive(Debug)]
pub struct SearchOutcome {
    pub response: EngineResponse,
    /// Source-plane object-store read traffic (resolution metadata, scans,
    /// rerank, projection).
    pub io: ObjectReads,
    /// Index-plane object-store read traffic (published chain, training
    /// artifact, segments). Separate from `io`; the request's total is their
    /// sum.
    pub index_io: ObjectReads,
}

/// Search failure categories: request-level query faults, mount resolution
/// (mapped per search design §10) and query execution failures.
#[derive(Debug, thiserror::Error)]
pub enum SearchServiceError {
    #[error("query vector[{index}] is not finite")]
    NonFiniteVector { index: usize },
    #[error(transparent)]
    Resolve(#[from] MountError),
    #[error(transparent)]
    Query(#[from] tarn_query::SearchError),
}

/// Executes searches against resolved mounts: composition beside
/// [`MountService`] (search design §3). One process-wide byte limiter bounds
/// the column-chunk bytes in flight across all concurrent queries, a second
/// bounds the index plane's reads, and process-wide LRU caches retain
/// decoded Parquet metadata, parsed ANN training/segment metadata, and
/// TTL-bounded published index-meta records.
#[derive(Clone)]
pub struct SearchService {
    mounts: MountService,
    limiter: ByteLimiter,
    /// The Tarn-owned storage the index plane publishes into: the same
    /// store the catalog records live in, scoped by the meta key helpers.
    index_store: ObjectStore,
    index_limiter: ByteLimiter,
    /// The process-wide index read-through cache; absent when
    /// `[index.cache]` is left disabled.
    index_cache: Option<Arc<IndexObjectCache>>,
    /// Process-wide cache of immutable Parquet footers and offset indexes.
    parquet_meta_cache: ParquetMetaCache,
    /// Process-wide cache of parsed immutable training artifacts and segment
    /// catalogs.
    ann_meta_cache: AnnMetaCache,
    /// TTL-bounded cache of published `IndexMeta` head records that match
    /// their resolved mount/source/snapshot binding.
    index_meta_cache: Cache<IndexMetaCacheKey, CachedIndexMeta>,
}

impl SearchService {
    /// Compose the service over the process-wide index read-through cache;
    /// `None` leaves the index plane's reads uncached.
    #[must_use]
    pub fn with_index_cache(
        mounts: MountService,
        index_store: ObjectStore,
        index_cache: Option<Arc<IndexObjectCache>>,
    ) -> Self {
        Self {
            mounts,
            limiter: ByteLimiter::new(SearchLimits::default().inflight_bytes),
            index_store,
            index_limiter: ByteLimiter::new(SearchLimits::default().inflight_bytes),
            index_cache,
            parquet_meta_cache: ParquetMetaCache::new(),
            ann_meta_cache: AnnMetaCache::new(),
            index_meta_cache: Cache::builder()
                .max_capacity(MAX_CACHED_INDEX_METAS)
                .eviction_policy(EvictionPolicy::lru())
                .build(),
        }
    }

    /// Read the head version of one index's meta chain, serving a matching
    /// record from `index_meta_cache` while `consistency` is `Eventual` and
    /// `metadata_ttl_seconds` allows it. `Strong` bypasses the cache read and
    /// refreshes (or invalidates) the entry from storage. Absent, unreadable,
    /// or stale-binding heads are never cached so a newly published generation
    /// is discovered on the very next request.
    async fn read_published_meta_cached(
        &self,
        mount: &ResolvedMount,
        index_meter: &Arc<ReadMeter>,
        consistency: ReadConsistency,
    ) -> (PublishedMeta, Option<IndexMetaCacheKey>) {
        let ttl = mount.spec.cache_policy.metadata_ttl_seconds;
        let cache_key = IndexMetaCacheKey {
            tenant: mount.tenant.clone(),
            index_id: mount.index_id.clone(),
            mount_revision: mount.mount_revision.clone(),
            source_revision: mount.source_revision.clone(),
            snapshot_id: mount.snapshot_id,
        };
        if consistency == ReadConsistency::Eventual
            && ttl != 0
            && let Some(entry) = self.index_meta_cache.get(&cache_key)
            && ttl_allows(entry.cached_at, ttl)
        {
            return (PublishedMeta::Parsed(entry.meta), Some(cache_key));
        }
        let store = self.index_store.with_meter(Arc::clone(index_meter));
        let published = self
            .read_published_meta(&store, &mount.tenant, &mount.index_id)
            .await;
        if ttl != 0
            && let PublishedMeta::Parsed(ref meta) = published
            && meta_matches_mount(meta, mount)
        {
            self.index_meta_cache.insert(
                cache_key.clone(),
                CachedIndexMeta {
                    meta: Arc::clone(meta),
                    cached_at: Instant::now(),
                },
            );
        } else if consistency == ReadConsistency::Strong {
            self.index_meta_cache.invalidate(&cache_key);
        }
        (published, Some(cache_key))
    }

    /// Read the head version of one index's meta chain (search design
    /// §14.1): one listing, one key derivation through the shared helpers,
    /// one object GET — fixed for the whole request. Chain reads count into
    /// `meter`.
    async fn read_published_meta(
        &self,
        store: &ObjectStore,
        tenant: &str,
        index_id: &str,
    ) -> PublishedMeta {
        let prefix = tarn_index::meta::index_meta_versions_prefix(tenant, index_id);
        let keys = match store.list(&prefix).await {
            Ok(keys) => keys,
            Err(err) => {
                return PublishedMeta::Unreadable {
                    detail: err.to_string(),
                };
            }
        };
        let Some(version) = tarn_index::meta::index_meta_head_from_keys(tenant, index_id, &keys)
        else {
            return PublishedMeta::Absent;
        };
        let Some(key) = tarn_index::meta::index_meta_version_key(tenant, index_id, version) else {
            return PublishedMeta::Unreadable {
                detail: format!("chain head version {version} has no object key"),
            };
        };
        match store.read_plain(&key).await {
            Ok(Some(bytes)) => match serde_json::from_slice(&bytes) {
                Ok(meta) => PublishedMeta::Parsed(Arc::new(meta)),
                Err(err) => PublishedMeta::Unreadable {
                    detail: format!("head version {version} is not a valid index meta: {err}"),
                },
            },
            // The head is never a compaction candidate; a vanished head is
            // tampering or a listing/read race, never an empty index.
            Ok(None) => PublishedMeta::Unreadable {
                detail: format!("head version {version} vanished between listing and read"),
            },
            Err(err) => PublishedMeta::Unreadable {
                detail: err.to_string(),
            },
        }
    }

    /// Resolve the mount and execute the query. Observed failures fail the
    /// request (search design §10): an empty 200 would be indistinguishable
    /// from "no matches" and would corrupt recall metrics.
    ///
    /// # Errors
    /// A query vector with a non-finite coordinate, rejected before any
    /// catalog read; resolution failures per the design's table; planning
    /// failures (`InvalidInput`) for bad queries; scan failures for storage
    /// faults.
    pub async fn search(
        &self,
        path: &MountPath,
        query: &SearchQuery,
    ) -> Result<SearchOutcome, SearchServiceError> {
        // inf/NaN coordinates poison the cosine normalization and defeat the
        // kernel's NaN guard (a +inf query turns cosine into an empty 200),
        // so the vector is rejected before resolution: a bad query costs
        // zero object reads and maps to `InvalidInput` like a dimension
        // mismatch.
        if let Some(index) = tarn_core::query::validate_finite(&query.vector) {
            return Err(SearchServiceError::NonFiniteVector { index });
        }
        // One meter per plane per request: the source meter covers the
        // table-metadata reads during resolution and the data reads during
        // execution; the index meter covers the published chain, training
        // artifact and segment reads. The response publishes both (search
        // design §11: the two planes are metered separately, the total is
        // their sum).
        let meter = Arc::new(ReadMeter::default());
        let index_meter = Arc::new(ReadMeter::default());
        let mount = self
            .mounts
            .resolve_search(path, query, Arc::clone(&meter))
            .await?;
        let limits = SearchLimits::default();
        // The scanner resolves every column by stable field id; the vector
        // field rides in with its full identity. Resolution already validated
        // the declared column against this schema.
        let vector_field = mount
            .schema
            .field_by_name(&mount.spec.vector_schema.column)
            .ok_or_else(|| {
                MountError::InvalidMount(format!(
                    "vector column `{}` is not in the table schema",
                    mount.spec.vector_schema.column
                ))
            })?
            .clone();
        let scan_source = mount.scan_source();
        let factory = ParquetScannerFactory::with_meta_cache(
            mount.store.clone(),
            self.limiter.clone(),
            vector_field,
            self.parquet_meta_cache.clone(),
        );

        // `exact` never consults the index plane (search design §5.3 rule 2);
        // `auto` fixes the chain's head version once, before execution.
        let consistency = query.consistency.unwrap_or_default();
        let (published, index_meta_key) =
            if query.mode.unwrap_or_default() == tarn_core::query::SearchMode::Exact {
                (PublishedMeta::NotConsulted, None)
            } else {
                self.read_published_meta_cached(&mount, &index_meter, consistency)
                    .await
            };
        let published_ref = match &published {
            PublishedMeta::NotConsulted => tarn_query::PublishedIndex::NotConsulted,
            PublishedMeta::Absent => tarn_query::PublishedIndex::Absent,
            PublishedMeta::Unreadable { detail } => tarn_query::PublishedIndex::Unreadable {
                detail: detail.clone(),
            },
            PublishedMeta::Parsed(meta) => tarn_query::PublishedIndex::Parsed(meta),
        };

        let index_source = IndexPlaneStore {
            store: self.index_store.with_meter(Arc::clone(&index_meter)),
            limiter: self.index_limiter.clone(),
            cache: self.index_cache.clone(),
        };
        let executor = SearchExecutor::with_limits(factory, index_source, limits)
            .with_ann_meta_cache(self.ann_meta_cache.clone());
        let response = executor.search(&scan_source, query, &published_ref).await?;
        if matches!(response.plan_reason, tarn_query::PlanReason::AnnFallback(_))
            && let Some(key) = index_meta_key
        {
            self.index_meta_cache.invalidate(&key);
        }
        Ok(SearchOutcome {
            response,
            io: meter.snapshot(),
            index_io: index_meter.snapshot(),
        })
    }
}

/// Whether a published `IndexMeta` binds the request's resolved mount,
/// source, schema and table snapshot. Only matching records are admitted into
/// the index-meta cache so stale or mismatched heads never hide a fresh
/// index publication.
fn meta_matches_mount(meta: &tarn_index::meta::IndexMeta, mount: &ResolvedMount) -> bool {
    let expected_snapshot = mount.snapshot_id.map(|id| id.to_string());
    let actual_snapshot = meta.binding.snapshot.as_ref().map(|snap| snap.id.as_str());
    meta.index_id == mount.index_id
        && meta.binding.mount_path == mount.mount_path
        && meta.binding.mount_revision == mount.mount_revision
        && meta.binding.source_name == mount.source_name
        && meta.binding.source_revision == mount.source_revision
        && meta.binding.table_identity == mount.table_identity
        && meta.binding.schema_identity == mount.schema_identity
        && actual_snapshot == expected_snapshot.as_deref()
}

/// The declared vector column must be a `list<float>` field of the table
/// schema, or the mount cannot serve searches.
fn validate_vector_column(spec: &MountSpec, snapshot: &TableSnapshot) -> Result<(), ResolveFault> {
    let field = snapshot.schema.field_by_name(&spec.vector_schema.column);
    let is_float_list = field.map(|field| &field.data_type).is_some_and(|data_type| {
        matches!(data_type, DataType::List { element } if **element == DataType::Float32)
    });
    if !is_float_list {
        return Err(ResolveFault::InvalidMount(format!(
            "vector column `{}` must be a list<float32> field of the table schema",
            spec.vector_schema.column
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tarn_core::clock::unix_now;
    use tarn_core::mount::{CachePolicy, DistanceMetric, VectorSchema};
    use tarn_core::source::SourceSpec;
    use tarn_core::vault::Vault;
    use tarn_format_iceberg::fixtures::{DeleteShape, sample_table, sample_table_with_deletes};
    use tarn_storage::opendal::ObjectStore;

    async fn ram_service() -> MountService {
        let catalog = Catalog::new(
            ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap(),
            Vault::Noop,
        );
        catalog.init("epoch-test").await.unwrap();
        MountService::new(catalog, ObjectStoreCache::new())
    }

    async fn register_iceberg_mount(service: &MountService, column: &str) -> MountPath {
        let source = service
            .catalog
            .sources()
            .put(
                &SourceName::new("lake").unwrap(),
                SourceSpec::Ram,
                unix_now(),
            )
            .await
            .unwrap();
        assert!(source.created);
        let spec = MountSpec {
            source: SourceName::new("lake").unwrap(),
            subpath: "table".into(),
            format: TableFormat::Iceberg,
            vector_schema: VectorSchema {
                column: column.into(),
                metric: DistanceMetric::Cosine,
                dimension: 3,
            },
            id_column: None,
            cache_policy: CachePolicy {
                metadata_ttl_seconds: 300,
            },
        };
        service
            .catalog
            .mounts()
            .put(
                &MountPath::new("/finance/reports").unwrap(),
                spec,
                unix_now(),
            )
            .await
            .unwrap();
        MountPath::new("/finance/reports").unwrap()
    }

    fn query(vector: &[f32]) -> SearchQuery {
        SearchQuery {
            vector: vector.to_vec(),
            top_k: std::num::NonZeroUsize::new(1).unwrap(),
            filter: None,
            columns: Vec::new(),
            mode: None,
            ann: None,
            consistency: None,
        }
    }

    #[tokio::test]
    async fn non_finite_query_vectors_fail_before_resolution() {
        let service = SearchService::with_index_cache(
            ram_service().await,
            ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap(),
            None,
        );
        let path = MountPath::new("/absent").unwrap();
        // No mount exists under this path, so the error can only be the
        // vector check: a move of the check below the catalog read would
        // turn this into `NotFound` and fail the assertion.
        let Err(error) = service.search(&path, &query(&[0.1, f32::NAN])).await else {
            panic!("a NaN query coordinate must fail the request");
        };
        assert!(
            matches!(error, SearchServiceError::NonFiniteVector { index: 1 }),
            "{error}"
        );

        let Err(error) = service.search(&path, &query(&[f32::INFINITY, 0.0])).await else {
            panic!("an inf query coordinate must fail the request");
        };
        assert!(
            matches!(error, SearchServiceError::NonFiniteVector { index: 0 }),
            "{error}"
        );
    }

    #[tokio::test]
    async fn resolves_snapshot_schema_and_statistics() {
        let service = ram_service().await;
        let store = service.test_store(&SourceSpec::Ram).unwrap();
        sample_table().await.seed(&store).await;
        let path = register_iceberg_mount(&service, "embedding").await;

        let view = service.view(&path).await.unwrap();
        let snapshot = view.observation.unwrap().unwrap();
        assert_eq!(snapshot.snapshot_id, Some(1));
        assert_eq!(snapshot.total_records(), 3);
    }

    /// The query side checks a published generation against the identity it
    /// resolved (search design §14.1), so the view must carry the mount and
    /// source records it actually read, the table location and the digest
    /// of the pinned schema.
    #[tokio::test]
    async fn the_resolved_view_carries_the_binding_identity() {
        let service = ram_service().await;
        let store = service.test_store(&SourceSpec::Ram).unwrap();
        sample_table().await.seed(&store).await;
        let path = register_iceberg_mount(&service, "embedding").await;

        let view = service
            .resolve_search(
                &path,
                &query(&[0.1, 0.2, 0.3]),
                Arc::new(ReadMeter::default()),
            )
            .await
            .unwrap();
        let mount = service.catalog.mounts().get(&path).await.unwrap();
        let source = service
            .catalog
            .sources()
            .get(&SourceName::new("lake").unwrap())
            .await
            .unwrap();

        assert_eq!(view.mount_path, "/finance/reports");
        assert_eq!(view.mount_revision, mount.revision);
        assert_eq!(view.source_name, "lake");
        assert_eq!(view.source_revision, source.revision);
        assert_eq!(view.table_identity, "table");
        // The digest is taken over the pinned schema, and the canonical form
        // covers the field's nullability: flipping it moves the digest.
        assert_eq!(
            view.schema_identity,
            tarn_index::meta::schema_identity(&view.schema)
        );
        assert_eq!(view.schema_identity.len(), 64);
        let mut changed = view.schema.clone();
        changed.fields[0].nullable = !changed.fields[0].nullable;
        assert_ne!(
            view.schema_identity,
            tarn_index::meta::schema_identity(&changed)
        );
    }

    #[tokio::test]
    async fn rejects_vector_columns_that_are_not_float_lists() {
        let service = ram_service().await;
        let store = service.test_store(&SourceSpec::Ram).unwrap();
        sample_table().await.seed(&store).await;
        let path = register_iceberg_mount(&service, "id").await;

        let error = service.view(&path).await.unwrap().observation.unwrap_err();
        assert!(matches!(error, MountError::InvalidMount(_)), "{error}");
    }

    #[tokio::test]
    async fn missing_table_and_missing_source_map_to_distinct_errors() {
        let service = ram_service().await;
        // The mount references a table that was never seeded.
        let path = register_iceberg_mount(&service, "embedding").await;
        let error = service.view(&path).await.unwrap().observation.unwrap_err();
        assert!(matches!(error, MountError::TableNotFound(_)), "{error}");

        // Deleting the Source breaks the mount at resolution time.
        service
            .catalog
            .sources()
            .delete(&SourceName::new("lake").unwrap(), unix_now())
            .await
            .unwrap();
        let error = service.view(&path).await.unwrap().observation.unwrap_err();
        assert!(matches!(error, MountError::SourceMissing(_)), "{error}");
    }

    #[tokio::test]
    async fn unknown_mounts_are_not_found() {
        let service = ram_service().await;
        let error = service
            .view(&MountPath::new("/nowhere").unwrap())
            .await
            .unwrap_err();
        assert!(matches!(error, MountError::NotFound), "{error}");
    }

    #[tokio::test]
    async fn wrong_dimension_queries_fail_before_the_source_is_touched() {
        let service = ram_service().await;
        // The table is deliberately never seeded: a resolution that reached
        // the store would fail with TableNotFound first, so DimensionMismatch
        // proves the check runs right after the mount-record read.
        let path = register_iceberg_mount(&service, "embedding").await;

        let Err(error) = service
            .resolve_search(&path, &query(&[0.1, 0.2]), Arc::new(ReadMeter::default()))
            .await
        else {
            panic!("a wrong-length query must fail resolution");
        };
        assert!(
            matches!(
                error,
                MountError::DimensionMismatch {
                    declared: 3,
                    query: 2
                }
            ),
            "{error}"
        );
        // An empty vector is a dimension mismatch too, not a scan-time fault.
        let Err(error) = service
            .resolve_search(&path, &query(&[]), Arc::new(ReadMeter::default()))
            .await
        else {
            panic!("an empty query vector must fail resolution");
        };
        assert!(
            matches!(
                error,
                MountError::DimensionMismatch {
                    declared: 3,
                    query: 0
                }
            ),
            "{error}"
        );
    }

    #[tokio::test]
    async fn tables_with_equality_deletes_fail_search_resolution() {
        let service = ram_service().await;
        let store = service.test_store(&SourceSpec::Ram).unwrap();
        sample_table_with_deletes(DeleteShape::AliveEqualityDeletes)
            .await
            .seed(&store)
            .await;
        let path = register_iceberg_mount(&service, "embedding").await;

        // The mount GET publishes the failure under `status`…
        let error = service.view(&path).await.unwrap().observation.unwrap_err();
        assert!(matches!(error, MountError::Unsupported(_)), "{error}");
        // …while search refuses the request instead of returning deleted rows.
        let Err(error) = service
            .resolve_search(
                &path,
                &query(&[0.1, 0.2, 0.3]),
                Arc::new(ReadMeter::default()),
            )
            .await
        else {
            panic!("search must refuse tables with equality deletes");
        };
        assert!(matches!(error, MountError::Unsupported(_)), "{error}");
    }

    #[tokio::test]
    async fn position_deletes_resolve_onto_the_search_view() {
        let service = ram_service().await;
        let store = service.test_store(&SourceSpec::Ram).unwrap();
        sample_table_with_deletes(DeleteShape::AlivePositionDeletes)
            .await
            .seed(&store)
            .await;
        let path = register_iceberg_mount(&service, "embedding").await;

        let mount = service
            .resolve_search(
                &path,
                &query(&[0.1, 0.2, 0.3]),
                Arc::new(ReadMeter::default()),
            )
            .await
            .unwrap();
        assert_eq!(mount.position_deletes.len(), 1);
        assert_eq!(
            mount.position_deletes[0].path,
            "table/data/deletes-1.parquet"
        );
        assert_eq!(mount.position_deletes[0].record_count, 1);
        // The data file keeps its metadata URI so delete entries can match it.
        assert_eq!(mount.files.len(), 1);
        assert_eq!(
            mount.files[0].uri,
            "s3://fixture-bucket/table/data/part-a.parquet"
        );
    }

    async fn register_mount_with_ttl(
        service: &MountService,
        path: &str,
        format: TableFormat,
        ttl: i64,
    ) -> MountPath {
        service
            .catalog
            .sources()
            .put(
                &SourceName::new("lake").unwrap(),
                SourceSpec::Ram,
                unix_now(),
            )
            .await
            .unwrap();
        let spec = MountSpec {
            source: SourceName::new("lake").unwrap(),
            subpath: "table".into(),
            format,
            vector_schema: VectorSchema {
                column: "embedding".into(),
                metric: DistanceMetric::Cosine,
                dimension: 3,
            },
            id_column: None,
            cache_policy: CachePolicy {
                metadata_ttl_seconds: ttl,
            },
        };
        let path = MountPath::new(path).unwrap();
        service
            .catalog
            .mounts()
            .put(&path, spec, unix_now())
            .await
            .unwrap();
        path
    }

    async fn backdate_snapshot_cache(service: &MountService, path: &MountPath, age: Duration) {
        let mount = service.catalog.mounts().get(path).await.unwrap();
        let source = service
            .catalog
            .sources()
            .get(&SourceName::new("lake").unwrap())
            .await
            .unwrap();
        let key = SnapshotCacheKey {
            tenant: mount.tenant,
            mount_path: mount.path.to_string(),
            mount_revision: mount.revision,
            source_revision: source.revision,
        };
        let mut entry = service.snapshot_cache.get(&key).expect("cached entry");
        entry.cached_at = Instant::now()
            .checked_sub(age)
            .expect("monotonic clock exceeds test age");
        service.snapshot_cache.insert(key, entry);
    }

    #[tokio::test]
    async fn snapshot_cache_reuses_and_expires_positive_ttl() {
        let service = ram_service().await;
        let store = service.test_store(&SourceSpec::Ram).unwrap();
        sample_table().await.seed(&store).await;

        // Positive TTL: view warms the cache and resolve_search reuses it with
        // zero source object reads.
        let cached_path =
            register_mount_with_ttl(&service, "/cached", TableFormat::Iceberg, 300).await;
        let view = service.view(&cached_path).await.unwrap();
        assert_eq!(view.observation.unwrap().unwrap().snapshot_id, Some(1));

        let warm_meter = Arc::new(ReadMeter::default());
        let resolved = service
            .resolve_search(
                &cached_path,
                &query(&[0.1, 0.2, 0.3]),
                Arc::clone(&warm_meter),
            )
            .await
            .unwrap();
        assert_eq!(resolved.snapshot_id, Some(1));
        assert_eq!(
            warm_meter.snapshot().object_gets,
            0,
            "search must reuse the cached table snapshot warmed by mount GET"
        );

        // Expiring the entry's timestamp forces a fresh object-store read.
        backdate_snapshot_cache(&service, &cached_path, Duration::from_secs(301)).await;

        let refresh_meter = Arc::new(ReadMeter::default());
        service
            .resolve_search(
                &cached_path,
                &query(&[0.1, 0.2, 0.3]),
                Arc::clone(&refresh_meter),
            )
            .await
            .unwrap();
        assert!(
            refresh_meter.snapshot().object_gets >= 2,
            "expired snapshot entry must refresh from the store"
        );
    }

    #[tokio::test]
    async fn snapshot_cache_honors_zero_and_pinned_ttl() {
        let service = ram_service().await;
        let store = service.test_store(&SourceSpec::Ram).unwrap();
        sample_table().await.seed(&store).await;

        // TTL = 0 disables caching completely: every resolution reads fresh.
        let uncached_path =
            register_mount_with_ttl(&service, "/uncached", TableFormat::Iceberg, 0).await;
        for _ in 0..2 {
            let meter = Arc::new(ReadMeter::default());
            service
                .resolve_search(&uncached_path, &query(&[0.1, 0.2, 0.3]), Arc::clone(&meter))
                .await
                .unwrap();
            assert!(
                meter.snapshot().object_gets >= 2,
                "ttl=0 must never serve from the snapshot cache"
            );
        }

        // TTL = -1 pins the snapshot regardless of elapsed time.
        let pinned_path =
            register_mount_with_ttl(&service, "/pinned", TableFormat::Iceberg, -1).await;
        service
            .resolve_search(
                &pinned_path,
                &query(&[0.1, 0.2, 0.3]),
                Arc::new(ReadMeter::default()),
            )
            .await
            .unwrap();
        backdate_snapshot_cache(&service, &pinned_path, Duration::from_secs(3600)).await;

        let pin_meter = Arc::new(ReadMeter::default());
        service
            .resolve_search(
                &pinned_path,
                &query(&[0.1, 0.2, 0.3]),
                Arc::clone(&pin_meter),
            )
            .await
            .unwrap();
        assert_eq!(
            pin_meter.snapshot().object_gets,
            0,
            "ttl=-1 must remain cached until a revision change or eviction"
        );
    }

    #[tokio::test]
    async fn snapshot_cache_invalidates_on_revision_change_and_skips_errors() {
        let service = ram_service().await;
        let path = register_mount_with_ttl(&service, "/evolving", TableFormat::Auto, 300).await;

        // Pending table must not be negatively cached.
        let pending = service.view(&path).await.unwrap();
        assert!(pending.observation.unwrap().is_none());

        let store = service.test_store(&SourceSpec::Ram).unwrap();
        sample_table().await.seed(&store).await;

        let ready = service.view(&path).await.unwrap();
        assert_eq!(ready.observation.unwrap().unwrap().snapshot_id, Some(1));

        // Warm hit on the same revisions.
        let warm_meter = Arc::new(ReadMeter::default());
        service
            .resolve_search(&path, &query(&[0.1, 0.2, 0.3]), Arc::clone(&warm_meter))
            .await
            .unwrap();
        assert_eq!(warm_meter.snapshot().object_gets, 0);

        // Updating the mount mints a new mount_revision, immediately missing
        // the cache without waiting for TTL expiry.
        let mut updated = service.catalog.mounts().get(&path).await.unwrap().spec;
        updated.cache_policy.metadata_ttl_seconds = 600;
        service
            .catalog
            .mounts()
            .put(&path, updated, unix_now())
            .await
            .unwrap();

        let post_update_meter = Arc::new(ReadMeter::default());
        service
            .resolve_search(
                &path,
                &query(&[0.1, 0.2, 0.3]),
                Arc::clone(&post_update_meter),
            )
            .await
            .unwrap();
        assert!(
            post_update_meter.snapshot().object_gets >= 2,
            "a mount revision change must bypass stale cached observations"
        );
    }
}
