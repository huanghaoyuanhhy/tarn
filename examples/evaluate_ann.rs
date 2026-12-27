//! Build and measure the real ANN executor over a prepared search-eval suite.
//!
//! This isolates execution: catalog/snapshot resolution and HTTP are excluded.
//! The index is built with the real driver and published through its meta chain.
//! A work directory binds one immutable suite/configuration and may be reused.
//! Per-query scanner timings are sums across concurrent calls, not phase wall
//! times. Use `--profile` for the executor's separate phase wall-time events.

#![allow(clippy::cast_precision_loss, clippy::too_many_lines)]
// The clap `Args` struct collects the harness's independent flags; the
// cache flags are switches, not states of one machine.
#![allow(clippy::struct_excessive_bools)]

use std::error::Error;
use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Write};
use std::num::NonZeroUsize;
use std::ops::Range;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use bytes::Bytes;
use clap::Parser;
use serde::Deserialize;
use serde_json::{Value, json};
use tarn_catalog::repository::Catalog;
use tarn_core::clock::unix_now;
use tarn_core::data::{DataFileInfo, DeleteFileInfo, FileStatistics, PositionDelete};
use tarn_core::mount::{
    CachePolicy, DistanceMetric, MountPath, MountSpec, TableFormat, VectorSchema,
};
use tarn_core::query::{AnnParams, SearchMode, SearchQuery};
use tarn_core::schema::{Field, Schema};
use tarn_core::source::{
    FsProviderConfig, GcsCredentials, GcsProviderConfig, SourceName, SourceSpec,
};
use tarn_format_iceberg::TableSnapshot;
use tarn_format_parquet::{ParquetFileScanner, ParquetMetaCache, ParquetScannerFactory};
use tarn_index::meta::{
    IndexMeta, index_meta_head_from_keys, index_meta_version_key, index_meta_versions_prefix,
};
use tarn_index_build::{
    BuildDriver, BuildResolveError, BuildResolver, BuildState, DriverConfig, IndexBuildConfig,
    IndexBuildService, ResolvedBuild,
};
use tarn_query::batch::VectorRows;
use tarn_query::scan::FileLayout;
use tarn_query::{
    AnnMetaCache, ByteLimiter, Execution, FileScanner, FileScannerFactory, IndexSource,
    ProjectionBatch, PublishedIndex, RowBatch, ScanColumns, ScanError, ScanSource, SearchExecutor,
    SearchLimits,
};
use tarn_storage::cache::{
    CacheEngine, CacheError, CacheLayout, IndexCacheConfig, IndexObjectCache,
};
use tarn_storage::opendal::{ObjectStore, ReadMeter};
use tarn_storage::store_cache::ObjectStoreCache;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Parser)]
#[command(about = "Build/reuse a real ANN index and record per-query measurements")]
struct Args {
    #[arg(long)]
    suite: PathBuf,
    #[arg(long)]
    work_dir: PathBuf,
    #[arg(long)]
    output: PathBuf,
    /// Optional array of {vector, neighbors:[string IDs]} held-out queries.
    #[arg(long)]
    queries: Option<PathBuf>,
    /// Query-only physical-layout experiment. Requires an existing index;
    /// the caller must verify identical rows, order, paths and schema.
    #[arg(long)]
    source_root_override: Option<PathBuf>,
    /// Defaults to the first metric in the suite.
    #[arg(long, value_parser = ["l2", "cosine", "ip"])]
    metric: Option<String>,
    #[arg(long, default_value_t = 256)]
    clusters: u32,
    #[arg(long, default_value_t = 8)]
    segments: u32,
    #[arg(long, default_value_t = 16384)]
    sample_rows: usize,
    #[arg(long, value_delimiter = ',', default_value = "1,4,16,64")]
    nprobes: Vec<NonZeroUsize>,
    #[arg(long, value_delimiter = ',', default_value = "32,128,512")]
    candidate_limits: Vec<NonZeroUsize>,
    #[arg(long, default_value = "10")]
    top_k: NonZeroUsize,
    #[arg(long, default_value_t = 100)]
    limit: usize,
    #[arg(long, default_value_t = 5)]
    warmup: usize,
    #[arg(long, default_value = "8")]
    max_file_tasks: NonZeroUsize,
    #[arg(long, default_value = "8")]
    worker_threads: NonZeroUsize,
    /// Measure exact scan only, using the same source layout and query list.
    #[arg(long)]
    exact: bool,
    /// Emit phase wall times to stderr; use separate runs for latency results.
    #[arg(long)]
    profile: bool,
    /// Build/publish and exit without query measurements.
    #[arg(long)]
    build_only: bool,
    /// Index read-through cache layout: `none|mem|hybrid|disk_all`.
    #[arg(long, default_value = "none", value_parser = ["none", "mem", "hybrid", "disk_all"])]
    cache_layout: String,
    /// Disk engine behind the hybrid layouts: psync|uring.
    #[arg(long, default_value = "psync", value_parser = ["psync", "uring"])]
    cache_engine: String,
    /// Open the cache devices with `O_DIRECT` (hybrid layouts only).
    #[arg(long)]
    cache_direct: bool,
    /// Cache root directory; required unless the layout is none.
    #[arg(long)]
    cache_dir: Option<PathBuf>,
    /// The metadata tier's memory budget (training artifact, routing
    /// sections).
    #[arg(long, default_value_t = 256 * 1024 * 1024)]
    cache_meta_memory_bytes: usize,
    /// The data tier's memory budget (chunk extents).
    #[arg(long, default_value_t = 64 * 1024 * 1024)]
    cache_data_memory_bytes: usize,
    /// Each hybrid tier's device capacity.
    #[arg(long, default_value_t = 4 * 1024 * 1024 * 1024)]
    cache_disk_bytes: usize,
    /// Optional Google Cloud Storage bucket to host both the source Parquet
    /// files and the published TIDX index (uses ADC credentials).
    #[arg(long)]
    gcs_bucket: Option<String>,
    /// Prefix inside `--gcs-bucket` where the prepared suite's `data/*.parquet`
    /// files live.
    #[arg(long, default_value = "")]
    gcs_source_prefix: String,
    /// Prefix inside `--gcs-bucket` where Tarn stores its catalog, staging,
    /// and published `.tidx` index artifacts.
    #[arg(long, default_value = "")]
    gcs_index_prefix: String,
    /// Concurrent in-flight queries for throughput benchmarking (1 = serial).
    #[arg(long, default_value = "1")]
    concurrency: NonZeroUsize,
    /// Disable the process-wide Parquet and ANN metadata caches (for A/B
    /// comparison against the uncached path).
    #[arg(long)]
    no_meta_cache: bool,
}

#[derive(Deserialize)]
struct Suite {
    version: u32,
    dimension: u32,
    schema: Schema,
    files: Vec<SuiteFile>,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct SuiteFile {
    path: String,
    file_size_in_bytes: u64,
    record_count: u64,
    #[serde(default)]
    statistics: FileStatistics,
}

#[derive(Deserialize)]
struct Case {
    metric: DistanceMetric,
    query: SearchQuery,
}

#[derive(Deserialize)]
struct Query {
    vector: Vec<f32>,
    #[serde(default)]
    neighbors: Vec<String>,
}

#[derive(Clone)]
struct Resolver(ResolvedBuild);

impl BuildResolver for Resolver {
    fn resolve_build(
        &self,
        path: &MountPath,
    ) -> impl std::future::Future<Output = std::result::Result<ResolvedBuild, BuildResolveError>> + Send
    {
        if path != &self.0.mount.path {
            return std::future::ready(Err(BuildResolveError::MountMissing));
        }
        std::future::ready(Ok(self.0.clone()))
    }
}

#[derive(Default)]
#[allow(clippy::struct_field_names)] // Units are explicit for accumulated timers.
struct Timings {
    metadata_ns: AtomicU64,
    vectors_ns: AtomicU64,
    projection_ns: AtomicU64,
    scan_ns: AtomicU64,
    index_ns: AtomicU64,
}

fn add_time(counter: &AtomicU64, started: Instant) {
    counter.fetch_add(
        u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX),
        Ordering::Relaxed,
    );
}

impl Timings {
    fn json(&self) -> Value {
        let ms = |counter: &AtomicU64| counter.load(Ordering::Relaxed) as f64 / 1_000_000.0;
        json!({
            "metadata": ms(&self.metadata_ns),
            "fetch_vectors": ms(&self.vectors_ns),
            "fetch_rows": ms(&self.projection_ns),
            "scan_batch": ms(&self.scan_ns),
            "index_read": ms(&self.index_ns),
        })
    }
}

struct TimedFactory {
    inner: ParquetScannerFactory,
    timings: Arc<Timings>,
}

struct TimedScanner {
    inner: ParquetFileScanner,
    timings: Arc<Timings>,
}

impl FileScannerFactory for TimedFactory {
    type Scanner = TimedScanner;

    fn open(&self, file: &DataFileInfo) -> std::result::Result<Self::Scanner, ScanError> {
        Ok(TimedScanner {
            inner: self.inner.open(file)?,
            timings: Arc::clone(&self.timings),
        })
    }

    async fn read_position_deletes(
        &self,
        file: &DeleteFileInfo,
    ) -> std::result::Result<Vec<PositionDelete>, ScanError> {
        self.inner.read_position_deletes(file).await
    }
}

impl FileScanner for TimedScanner {
    async fn metadata(&mut self) -> std::result::Result<FileLayout, ScanError> {
        let started = Instant::now();
        let result = self.inner.metadata().await;
        add_time(&self.timings.metadata_ns, started);
        result
    }

    async fn scan_batch(
        &mut self,
        row_group: usize,
        rows: Range<usize>,
        columns: &ScanColumns,
    ) -> std::result::Result<RowBatch, ScanError> {
        let started = Instant::now();
        let result = self.inner.scan_batch(row_group, rows, columns).await;
        add_time(&self.timings.scan_ns, started);
        result
    }

    fn recycle_batch(&mut self, batch: RowBatch) {
        self.inner.recycle_batch(batch);
    }

    fn finish_scan(&mut self) {
        self.inner.finish_scan();
    }

    async fn fetch_rows(
        &mut self,
        row_group: usize,
        rows: &[usize],
        fields: &[Field],
    ) -> std::result::Result<ProjectionBatch, ScanError> {
        let started = Instant::now();
        let result = self.inner.fetch_rows(row_group, rows, fields).await;
        add_time(&self.timings.projection_ns, started);
        result
    }

    async fn fetch_vectors(
        &mut self,
        row_group: usize,
        rows: &[usize],
    ) -> std::result::Result<VectorRows, ScanError> {
        let started = Instant::now();
        let result = self.inner.fetch_vectors(row_group, rows).await;
        add_time(&self.timings.vectors_ns, started);
        result
    }
}

#[derive(Clone)]
struct TimedIndex {
    store: ObjectStore,
    limiter: ByteLimiter,
    cache: Option<Arc<IndexObjectCache>>,
    timings: Arc<Timings>,
}

/// Map a cache fault onto the seam's error vocabulary: a missing artifact
/// keeps its dedicated detail, every other fault reports itself.
fn index_fault(key: &str, err: CacheError) -> ScanError {
    let detail = match err {
        CacheError::Missing { .. } => "missing published index object".to_owned(),
        other => other.to_string(),
    };
    ScanError::Store {
        key: key.to_owned(),
        detail,
    }
}

impl IndexSource for TimedIndex {
    async fn read(&self, key: &str) -> std::result::Result<Bytes, ScanError> {
        let started = Instant::now();
        let _permit = self.limiter.acquire(u64::MAX).await?;
        let result = match &self.cache {
            Some(cache) => cache
                .read_plain(&self.store, key)
                .await
                .map_err(|err| index_fault(key, err)),
            None => self
                .store
                .read_plain(key)
                .await
                .map_err(|err| ScanError::Store {
                    key: key.into(),
                    detail: err.to_string(),
                })?
                .ok_or_else(|| ScanError::Store {
                    key: key.into(),
                    detail: "missing published index object".into(),
                }),
        };
        add_time(&self.timings.index_ns, started);
        result
    }

    async fn read_range(
        &self,
        key: &str,
        start: u64,
        end: u64,
    ) -> std::result::Result<Bytes, ScanError> {
        let started = Instant::now();
        let _permit = self.limiter.acquire(end.saturating_sub(start)).await?;
        let result = match &self.cache {
            Some(cache) => cache
                .read_range(&self.store, key, start, end)
                .await
                .map_err(|err| index_fault(key, err)),
            None => self
                .store
                .read_range(key, start, end)
                .await
                .map_err(|err| ScanError::Store {
                    key: key.into(),
                    detail: err.to_string(),
                }),
        };
        add_time(&self.timings.index_ns, started);
        result
    }
}

fn fs_spec(root: &Path) -> Result<SourceSpec> {
    Ok(SourceSpec::Fs(FsProviderConfig {
        root: root.to_str().ok_or("filesystem root must be UTF-8")?.into(),
    }))
}

fn gcs_spec(bucket: &str, base_path: &str) -> SourceSpec {
    SourceSpec::Gcs(GcsProviderConfig {
        bucket: bucket.to_owned(),
        base_path: base_path.to_owned(),
        endpoint: None,
        scope: None,
        cred: GcsCredentials::Adc {
            service_account: None,
        },
    })
}

fn write_new_json(path: &Path, value: &Value) -> Result<()> {
    let file = OpenOptions::new().write(true).create_new(true).open(path)?;
    serde_json::to_writer_pretty(BufWriter::new(file), value)?;
    Ok(())
}

fn load_suite(path: &Path) -> Result<(Suite, Vec<u8>)> {
    let bytes = std::fs::read(path)?;
    let suite: Suite = serde_json::from_slice(&bytes)?;
    if suite.version != 1
        || suite.dimension == 0
        || suite.files.is_empty()
        || suite.cases.is_empty()
    {
        return Err("suite must be version 1 with positive dimension, files and cases".into());
    }
    for file in &suite.files {
        if file.path.is_empty()
            || file.path.contains('\\')
            || !Path::new(&file.path)
                .components()
                .all(|part| matches!(part, Component::Normal(_)))
        {
            return Err(format!("unsafe suite path {:?}", file.path).into());
        }
    }
    Ok((suite, bytes))
}

fn make_source(resolved: &ResolvedBuild) -> Result<ScanSource> {
    let mount = &resolved.mount;
    Ok(ScanSource {
        spec: mount.spec.clone(),
        tenant: mount.tenant.clone(),
        index_id: mount.index_id.clone(),
        mount_path: mount.path.to_string(),
        mount_revision: mount.revision.clone(),
        source_name: resolved.source.name.to_string(),
        source_revision: resolved.source.revision.clone(),
        table_identity: mount.spec.subpath.clone(),
        schema_identity: tarn_index::meta::schema_identity(&resolved.snapshot.schema),
        vector_field_id: resolved
            .snapshot
            .schema
            .field_by_name("embedding")
            .ok_or("embedding missing")?
            .id
            .0,
        snapshot_id: resolved.snapshot.snapshot_id,
        schema: resolved.snapshot.schema.clone(),
        files: resolved.snapshot.data_files.clone(),
        position_deletes: Vec::new(),
    })
}

async fn read_meta(store: &ObjectStore, source: &ScanSource) -> Result<Option<IndexMeta>> {
    let prefix = index_meta_versions_prefix(&source.tenant, &source.index_id);
    let keys = store.list(&prefix).await?;
    let Some(version) = index_meta_head_from_keys(&source.tenant, &source.index_id, &keys) else {
        return Ok(None);
    };
    let key = index_meta_version_key(&source.tenant, &source.index_id, version)
        .ok_or("invalid meta version")?;
    let bytes = store
        .read_plain(&key)
        .await?
        .ok_or("published meta missing")?;
    Ok(Some(serde_json::from_slice(&bytes)?))
}

async fn prepare(
    args: &Args,
    suite: &Suite,
    suite_path: &Path,
    suite_bytes: &[u8],
    metric: DistanceMetric,
) -> Result<(ScanSource, ObjectStore, ObjectStore, Option<IndexMeta>)> {
    std::fs::create_dir_all(&args.work_dir)?;
    let work_dir = args.work_dir.canonicalize()?;
    let config = json!({
        "suite": suite_path, "suite_crc32c": tarn_index::crc32c::crc32c(suite_bytes),
        "metric": metric, "clusters": args.clusters, "segments": args.segments,
        "sample_rows": args.sample_rows, "training_seed": 0,
        "gcs_bucket": args.gcs_bucket,
        "gcs_source_prefix": args.gcs_source_prefix,
        "gcs_index_prefix": args.gcs_index_prefix,
    });
    let config_path = work_dir.join("inputs.json");
    if config_path.exists() {
        let old: Value = serde_json::from_reader(File::open(&config_path)?)?;
        if old != config {
            return Err(
                "work-dir is bound to different inputs/build parameters; use a new directory"
                    .into(),
            );
        }
    } else {
        write_new_json(&config_path, &config)?;
    }
    let (index_store, source_spec) = if let Some(bucket) = &args.gcs_bucket {
        let index_store = ObjectStore::from_source_spec(&gcs_spec(bucket, &args.gcs_index_prefix))?;
        let source_spec = gcs_spec(bucket, &args.gcs_source_prefix);
        (index_store, source_spec)
    } else {
        let index_root = work_dir.join("store");
        std::fs::create_dir_all(&index_root)?;
        let index_store = ObjectStore::from_source_spec(&fs_spec(&index_root)?)?;
        let root = suite_path
            .parent()
            .ok_or("suite must have parent directory")?;
        (index_store, fs_spec(root)?)
    };
    let catalog = Catalog::new(index_store.clone(), tarn_core::vault::Vault::Noop);
    catalog.init("ann-evaluation").await?;
    let source_name = SourceName::new("evaluation")?;
    catalog
        .sources()
        .put(&source_name, source_spec.clone(), unix_now())
        .await?;
    let path = MountPath::new("/evaluation")?;
    catalog
        .mounts()
        .put(
            &path,
            MountSpec {
                source: source_name.clone(),
                subpath: "prepared-suite".into(),
                format: TableFormat::Iceberg,
                vector_schema: VectorSchema {
                    column: "embedding".into(),
                    metric,
                    dimension: suite.dimension,
                },
                id_column: Some("id".into()),
                cache_policy: CachePolicy {
                    metadata_ttl_seconds: 300,
                },
            },
            unix_now(),
        )
        .await?;
    let files = suite
        .files
        .iter()
        .map(|file| DataFileInfo {
            path: file.path.clone(),
            uri: file.path.clone(),
            file_size_in_bytes: file.file_size_in_bytes,
            record_count: file.record_count,
            sequence_number: 0,
            statistics: file.statistics.clone(),
        })
        .collect();
    let resolved = ResolvedBuild {
        mount: catalog.mounts().get(&path).await?,
        source: catalog.sources().get(&source_name).await?,
        snapshot: TableSnapshot {
            snapshot_id: Some(1),
            schema: suite.schema.clone(),
            data_files: files,
            position_deletes: Vec::new(),
            metadata_location: "prepared-suite/suite.json".into(),
        },
    };
    let source = make_source(&resolved)?;
    let mut source_store = ObjectStore::from_source_spec(&source_spec)?;
    let mut meta = read_meta(&index_store, &source).await?;
    if let Some(root) = &args.source_root_override {
        if meta.is_none() || args.build_only {
            return Err(
                "source-root-override requires an existing published index and query execution"
                    .into(),
            );
        }
        source_store = ObjectStore::from_source_spec(&fs_spec(&root.canonicalize()?)?)?;
    }
    if meta.is_none() && !args.exact {
        let started = Instant::now();
        let mut driver_config = DriverConfig::default();
        driver_config.sample_budget.max_sample_rows = args.sample_rows;
        driver_config.max_stage_concurrency = 4;
        let service =
            IndexBuildService::new(catalog.clone(), Resolver(resolved), ObjectStoreCache::new());
        let driver = BuildDriver::new(catalog, service, driver_config);
        let outcome = driver
            .run(
                &path,
                IndexBuildConfig {
                    num_clusters: args.clusters,
                    num_segments: args.segments,
                    training_seed: 0,
                    segment_target_bytes: 64 * 1024 * 1024,
                    max_segments: args.segments,
                    chunk_payload_target_bytes: 1024 * 1024,
                },
            )
            .await?;
        if !matches!(outcome.state, BuildState::Published { .. }) {
            return Err(format!("build did not publish: {:?}", outcome.state).into());
        }
        let build = json!({ "elapsed_seconds": started.elapsed().as_secs_f64(), "index_generation": outcome.index_generation,
            "state": format!("{:?}", outcome.state), "plan_id": outcome.plan_id });
        write_new_json(&work_dir.join("build.json"), &build)?;
        eprintln!("build: {build}");
        meta = read_meta(&index_store, &source).await?;
    }
    Ok((source, source_store, index_store, meta))
}

fn load_queries(args: &Args, suite: &Suite, metric: DistanceMetric) -> Result<Vec<Query>> {
    let mut queries: Vec<Query> = if let Some(path) = &args.queries {
        serde_json::from_reader(BufReader::new(File::open(path)?))?
    } else {
        suite
            .cases
            .iter()
            .filter(|case| {
                case.metric == metric
                    && case.query.filter.is_none()
                    && case.query.top_k == args.top_k
            })
            .map(|case| Query {
                vector: case.query.vector.clone(),
                neighbors: Vec::new(),
            })
            .collect()
    };
    queries.truncate(args.limit);
    if queries.is_empty() {
        return Err("no evaluation queries selected".into());
    }
    for query in &queries {
        if query.vector.len() != suite.dimension as usize
            || query.vector.iter().any(|value| !value.is_finite())
        {
            return Err("query dimensions/nonfinite values do not match suite".into());
        }
        if !query.neighbors.is_empty() && query.neighbors.len() < args.top_k.get() {
            return Err("query has fewer ground-truth neighbors than requested top_k".into());
        }
    }
    Ok(queries)
}

fn percentile(samples: &[f64], fraction: f64) -> f64 {
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let rank = (fraction * sorted.len() as f64).ceil() as usize;
    sorted[rank.saturating_sub(1).min(sorted.len() - 1)]
}

/// Map the layout flag: `none` selects no cache, the validated values map
/// one-to-one.
fn parse_layout(value: &str) -> Option<CacheLayout> {
    match value {
        "none" => None,
        "mem" => Some(CacheLayout::Mem),
        "hybrid" => Some(CacheLayout::Hybrid),
        "disk_all" => Some(CacheLayout::DiskAll),
        _ => unreachable!("clap validates cache layouts"),
    }
}

fn parse_engine(value: &str) -> CacheEngine {
    match value {
        "psync" => CacheEngine::Psync,
        "uring" => CacheEngine::Uring,
        _ => unreachable!("clap validates cache engines"),
    }
}

async fn build_cache(args: &Args) -> Result<Option<Arc<IndexObjectCache>>> {
    let Some(layout) = parse_layout(&args.cache_layout) else {
        return Ok(None);
    };
    let dir = args
        .cache_dir
        .clone()
        .ok_or("--cache-dir is required when --cache-layout is not none")?;
    let config = IndexCacheConfig {
        layout,
        engine: parse_engine(&args.cache_engine),
        direct: args.cache_direct,
        dir,
        meta_memory_bytes: args.cache_meta_memory_bytes,
        data_memory_bytes: args.cache_data_memory_bytes,
        disk_bytes: args.cache_disk_bytes,
    };
    let cache = IndexObjectCache::build(config)
        .await
        .map_err(|err| format!("cache build failed: {err}"))?;
    Ok(Some(Arc::new(cache)))
}

async fn run(args: Args) -> Result<()> {
    if args.profile {
        tracing_subscriber::fmt()
            .with_env_filter(tracing_subscriber::EnvFilter::new(
                "tarn::ann_profile=debug",
            ))
            .without_time()
            .with_ansi(false)
            .with_writer(std::io::stderr)
            .init();
    }
    let suite_path = args.suite.canonicalize()?;
    let (suite, bytes) = load_suite(&suite_path)?;
    let metric = match args.metric.as_deref() {
        Some("l2") => DistanceMetric::L2,
        Some("cosine") => DistanceMetric::Cosine,
        Some("ip") => DistanceMetric::Ip,
        None => suite.cases[0].metric,
        Some(_) => unreachable!("clap validates metrics"),
    };
    let queries = load_queries(&args, &suite, metric)?;
    let output = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args.output)?;
    let mut output = BufWriter::new(output);
    let (source, source_store, index_store, meta) =
        prepare(&args, &suite, &suite_path, &bytes, metric).await?;
    if args.build_only {
        return Ok(());
    }
    let cache = build_cache(&args).await?;
    let limits = SearchLimits {
        max_file_tasks: args.max_file_tasks.get(),
        ..SearchLimits::default()
    };
    let vector_field = source
        .schema
        .field_by_name("embedding")
        .ok_or("embedding missing")?
        .clone();
    let source_limiter = ByteLimiter::new(limits.inflight_bytes);
    let index_limiter = ByteLimiter::new(limits.inflight_bytes);
    let parquet_meta_cache = (!args.no_meta_cache).then(ParquetMetaCache::new);
    let ann_meta_cache = (!args.no_meta_cache).then(AnnMetaCache::new);
    let configs: Vec<(usize, usize)> = if args.exact {
        vec![(0, 0)]
    } else {
        args.nprobes
            .iter()
            .flat_map(|probe| {
                args.candidate_limits
                    .iter()
                    .map(move |limit| (probe.get(), limit.get()))
            })
            .collect()
    };
    let source = Arc::new(source);
    let meta = meta.map(Arc::new);
    let queries = Arc::new(queries);
    let concurrency = args.concurrency.get();
    for (nprobe, candidate_limit) in configs {
        // Warmup runs serially before timed execution so caches populate
        // deterministically without polluting measured samples.
        for iteration in 0..args.warmup {
            let query_idx = iteration % queries.len();
            let _ = execute_one(
                &args,
                metric,
                nprobe,
                candidate_limit,
                query_idx,
                &queries[query_idx],
                &source,
                &source_store,
                &index_store,
                &source_limiter,
                &index_limiter,
                &vector_field,
                cache.as_ref(),
                parquet_meta_cache.as_ref(),
                ann_meta_cache.as_ref(),
                meta.as_deref(),
                limits,
            )
            .await?;
        }

        let batch_started = Instant::now();
        let outcomes = if concurrency == 1 {
            let mut out = Vec::with_capacity(queries.len());
            for (query_idx, query) in queries.iter().enumerate() {
                out.push(
                    execute_one(
                        &args,
                        metric,
                        nprobe,
                        candidate_limit,
                        query_idx,
                        query,
                        &source,
                        &source_store,
                        &index_store,
                        &source_limiter,
                        &index_limiter,
                        &vector_field,
                        cache.as_ref(),
                        parquet_meta_cache.as_ref(),
                        ann_meta_cache.as_ref(),
                        meta.as_deref(),
                        limits,
                    )
                    .await?,
                );
            }
            out
        } else {
            let next_idx = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let mut tasks = tokio::task::JoinSet::new();
            let top_k = args.top_k;
            let exact = args.exact;
            let source_root_override = args.source_root_override.clone();
            for _ in 0..concurrency {
                let next_idx = Arc::clone(&next_idx);
                let queries = Arc::clone(&queries);
                let source = Arc::clone(&source);
                let source_store = source_store.clone();
                let index_store = index_store.clone();
                let source_limiter = source_limiter.clone();
                let index_limiter = index_limiter.clone();
                let vector_field = vector_field.clone();
                let cache = cache.clone();
                let parquet_meta_cache = parquet_meta_cache.clone();
                let ann_meta_cache = ann_meta_cache.clone();
                let meta = meta.clone();
                let source_root_override = source_root_override.clone();
                tasks.spawn(async move {
                    let mut worker_out = Vec::new();
                    loop {
                        let query_idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        if query_idx >= queries.len() {
                            break;
                        }
                        let res = execute_one_parts(
                            top_k,
                            exact,
                            source_root_override.as_ref(),
                            metric,
                            nprobe,
                            candidate_limit,
                            query_idx,
                            &queries[query_idx],
                            &source,
                            &source_store,
                            &index_store,
                            &source_limiter,
                            &index_limiter,
                            &vector_field,
                            cache.as_ref(),
                            parquet_meta_cache.as_ref(),
                            ann_meta_cache.as_ref(),
                            meta.as_deref(),
                            limits,
                        )
                        .await
                        .map_err(|err| err.to_string())?;
                        worker_out.push(res);
                    }
                    Ok::<_, String>(worker_out)
                });
            }
            let mut out = Vec::with_capacity(queries.len());
            while let Some(joined) = tasks.join_next().await {
                let part = joined??;
                out.extend(part);
            }
            out.sort_by_key(|item| item.query_idx);
            out
        };
        let batch_secs = batch_started.elapsed().as_secs_f64();

        let mut latency = Vec::with_capacity(outcomes.len());
        let mut recalls = Vec::with_capacity(outcomes.len());
        for outcome in outcomes {
            latency.push(outcome.wall_ms);
            recalls.extend(outcome.recall);
            serde_json::to_writer(&mut output, &outcome.record)?;
            writeln!(output)?;
        }
        output.flush()?;

        let mean_recall = if recalls.is_empty() {
            None
        } else {
            Some(recalls.iter().sum::<f64>() / recalls.len() as f64)
        };
        println!(
            "{}",
            json!({
                "nprobe": nprobe,
                "candidate_limit": candidate_limit,
                "concurrency": concurrency,
                "queries": latency.len(),
                "recall": mean_recall,
                "p50_ms": percentile(&latency, 0.50),
                "p95_ms": percentile(&latency, 0.95),
                "p99_ms": percentile(&latency, 0.99),
                "mean_ms": latency.iter().sum::<f64>() / latency.len() as f64,
                "serial_qps": latency.len() as f64 * 1000.0 / latency.iter().sum::<f64>(),
                "wall_qps": latency.len() as f64 / batch_secs,
                "batch_secs": batch_secs,
            })
        );
    }
    if let Some(cache) = &cache {
        cache
            .close()
            .await
            .map_err(|err| format!("cache close failed: {err}"))?;
    }
    Ok(())
}

struct QueryOutcome {
    query_idx: usize,
    wall_ms: f64,
    recall: Option<f64>,
    record: Value,
}

#[allow(clippy::too_many_arguments)]
async fn execute_one(
    args: &Args,
    metric: DistanceMetric,
    nprobe: usize,
    candidate_limit: usize,
    query_idx: usize,
    query: &Query,
    source: &ScanSource,
    source_store: &ObjectStore,
    index_store: &ObjectStore,
    source_limiter: &ByteLimiter,
    index_limiter: &ByteLimiter,
    vector_field: &Field,
    cache: Option<&Arc<IndexObjectCache>>,
    parquet_meta_cache: Option<&ParquetMetaCache>,
    ann_meta_cache: Option<&AnnMetaCache>,
    meta: Option<&IndexMeta>,
    limits: SearchLimits,
) -> Result<QueryOutcome> {
    execute_one_parts(
        args.top_k,
        args.exact,
        args.source_root_override.as_ref(),
        metric,
        nprobe,
        candidate_limit,
        query_idx,
        query,
        source,
        source_store,
        index_store,
        source_limiter,
        index_limiter,
        vector_field,
        cache,
        parquet_meta_cache,
        ann_meta_cache,
        meta,
        limits,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn execute_one_parts(
    top_k: NonZeroUsize,
    exact: bool,
    source_root_override: Option<&PathBuf>,
    metric: DistanceMetric,
    nprobe: usize,
    candidate_limit: usize,
    query_idx: usize,
    query: &Query,
    source: &ScanSource,
    source_store: &ObjectStore,
    index_store: &ObjectStore,
    source_limiter: &ByteLimiter,
    index_limiter: &ByteLimiter,
    vector_field: &Field,
    cache: Option<&Arc<IndexObjectCache>>,
    parquet_meta_cache: Option<&ParquetMetaCache>,
    ann_meta_cache: Option<&AnnMetaCache>,
    meta: Option<&IndexMeta>,
    limits: SearchLimits,
) -> Result<QueryOutcome> {
    let request = SearchQuery {
        vector: query.vector.clone(),
        top_k,
        filter: None,
        columns: Vec::new(),
        mode: Some(if exact {
            SearchMode::Exact
        } else {
            SearchMode::Auto
        }),
        ann: if exact {
            None
        } else {
            Some(AnnParams {
                nprobe: NonZeroUsize::new(nprobe),
                candidate_limit: NonZeroUsize::new(candidate_limit),
            })
        },
        consistency: None,
    };
    let source_meter = Arc::new(ReadMeter::default());
    let index_meter = Arc::new(ReadMeter::default());
    let timings = Arc::new(Timings::default());
    let metered_source = source_store.with_meter(Arc::clone(&source_meter));
    let inner_factory = match parquet_meta_cache {
        Some(meta_cache) => ParquetScannerFactory::with_meta_cache(
            metered_source,
            source_limiter.clone(),
            vector_field.clone(),
            meta_cache.clone(),
        ),
        None => {
            ParquetScannerFactory::new(metered_source, source_limiter.clone(), vector_field.clone())
        }
    };
    let factory = TimedFactory {
        inner: inner_factory,
        timings: Arc::clone(&timings),
    };
    let index = TimedIndex {
        store: index_store.with_meter(Arc::clone(&index_meter)),
        limiter: index_limiter.clone(),
        cache: cache.cloned(),
        timings: Arc::clone(&timings),
    };
    let mut executor = SearchExecutor::with_limits(factory, index, limits);
    if let Some(meta_cache) = ann_meta_cache {
        executor = executor.with_ann_meta_cache(meta_cache.clone());
    }
    let published = if exact {
        PublishedIndex::NotConsulted
    } else {
        PublishedIndex::Parsed(meta.ok_or("no published index")?)
    };
    let started = Instant::now();
    let response = executor.search(source, &request, &published).await?;
    let wall_ms = started.elapsed().as_secs_f64() * 1000.0;
    if !exact && response.execution != Execution::Ann {
        return Err(format!("ANN fell back: {:?}", response.plan_reason).into());
    }
    if response
        .ann
        .as_ref()
        .is_some_and(|ann| ann.supplement_files != 0)
    {
        return Err("benchmark requires fully indexed data, found supplement scan".into());
    }
    if response.returned_hits != top_k.get() {
        return Err("query returned fewer than top_k hits".into());
    }
    let recall = if query.neighbors.is_empty() {
        None
    } else {
        let matches = query
            .neighbors
            .iter()
            .take(top_k.get())
            .filter(|id| response.hits.iter().any(|hit| &hit.id == *id))
            .count();
        Some(matches as f64 / top_k.get() as f64)
    };
    let ann = response.ann.as_ref().map(|ann| {
        json!({
            "probed_clusters": ann.probed_clusters, "empty_clusters": ann.empty_clusters,
            "segments_opened": ann.segments_opened, "chunks_read": ann.chunks_read,
            "rows_scored": ann.rows_scored, "candidates_kept": ann.candidates_kept,
            "rerank_rows": ann.rerank_rows, "rerank_row_groups": ann.rerank_row_groups,
            "supplement_files": ann.supplement_files,
        })
    });
    let cache_stats = cache.map(|cache| {
        let stats = cache.snapshot();
        json!({
            "meta_hits": stats.meta_hits, "meta_misses": stats.meta_misses,
            "data_hits": stats.data_hits, "data_misses": stats.data_misses,
            "fetched_bytes": stats.fetched_bytes, "stored_bytes": stats.stored_bytes,
        })
    });
    let record = json!({
        "query": query_idx, "metric": metric, "execution": if exact { "scan" } else { "ann" },
        "nprobe": nprobe, "candidate_limit": candidate_limit, "top_k": top_k,
        "wall_ms": wall_ms, "took_ms": response.took_ms, "recall": recall, "hits": response.hits,
        "source_root_override": source_root_override,
        "ann": ann, "source_io": source_meter.snapshot(), "index_io": index_meter.snapshot(),
        "cache": cache_stats, "call_time_sum_ms": timings.json(), "generation": response.index_generation,
        "scan": { "rows_scanned": response.counters.rows_scanned, "row_groups_scanned": response.counters.row_groups_scanned },
    });
    Ok(QueryOutcome {
        query_idx,
        wall_ms,
        recall,
        record,
    })
}

fn main() -> Result<()> {
    let args = Args::parse();
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(args.worker_threads.get())
        .enable_all()
        .build()?
        .block_on(run(args))
}
