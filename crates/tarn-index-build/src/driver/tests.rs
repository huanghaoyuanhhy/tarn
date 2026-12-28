//! The driver tests, split out of the module body.

use super::*;
use crate::manifest::{
    AcceptedManifest, AcceptedScanFile, AcceptedSpill, AcceptedTask, accepted_manifest_key,
    accepted_prefix,
};
use crate::map::{
    MAP_ASSIGNMENT_RULE, MAP_ASSIGNMENT_SCHEMA_VERSION, MAP_RECORD_SCHEMA_VERSION, MapFileDecision,
    SpillDescriptor, map_assignment_key, spill_part_key,
};
use crate::meta::{
    IndexMeta, PublishIntent, PublishResult, publish_intent_key, publish_result_key,
};
use crate::plan::{
    PLAN_SCHEMA_VERSION, PlanBinding, PlanDeleteFile, PlanInputFile, PlanRouting, PublishCondition,
    plan_key,
};
use crate::reduce::read_segment_whole;
use crate::resolve::ResolvedBuild;
use tarn_catalog::RepoError;
use tarn_core::mount::{
    CachePolicy, DistanceMetric, MountPath, MountSpec, TableFormat, VectorSchema,
};
use tarn_core::schema::{DataType, Field, FieldId, Schema};
use tarn_core::source::{SourceName, SourceSpec};
use tarn_core::tenant::TenantId;
use tarn_core::vault::Vault;
use tarn_format_iceberg::ReaderError;
use tarn_format_iceberg::fixtures::{DeleteShape, sample_table_with_deletes_at};
use tarn_format_iceberg::{IcebergReader, PathResolver};
use tarn_format_parquet::fixtures::{FixtureColumn, FixtureVector, ParquetFixture, ScalarValues};
use tarn_index::identity::{
    ChunkId, GlobalClusterId, IndexGeneration, InputFileId, PhysicalRowOffset, PlanId, SegmentId,
    SegmentOrdinal, TrainingId,
};
use tarn_index::meta::{
    index_meta_head_from_keys, index_meta_version_key, index_meta_versions_prefix, indexes_prefix,
    staging_root,
};
use tarn_index::plan::BITS_PER_DIM;
use tarn_index::routing::{RANGE_UNIFORM, ROUTING_VERSION};
use tarn_index::spill::{SpillBinding, SpillLimits, SpillReader, record_len};
use tarn_index::training::{Training, TrainingLimits};
use tarn_storage::store_cache::ObjectStoreCache;

/// A fixed minted-identity spelling for the persisted plan fixtures; the
/// key composition and `validate`'s UUID checks both consume it as-is.
const DIMENSION: u32 = 3;

fn default_tenant() -> TenantId {
    TenantId::default_tenant()
}

#[derive(Clone)]
struct TestResolver {
    catalog: Catalog,
    store_cache: ObjectStoreCache,
}

impl BuildResolver for TestResolver {
    async fn resolve_build(
        &self,
        path: &MountPath,
    ) -> Result<ResolvedBuild, crate::resolve::BuildResolveError> {
        let mount = self
            .catalog
            .get_mount(path)
            .await
            .map_err(|err| match err {
                RepoError::NotFound => crate::resolve::BuildResolveError::MountMissing,
                other => crate::resolve::BuildResolveError::Repo(other),
            })?;
        let source =
            self.catalog
                .get_source(&mount.spec.source)
                .await
                .map_err(|err| match err {
                    RepoError::NotFound => {
                        crate::resolve::BuildResolveError::SourceMissing(mount.spec.source.clone())
                    }
                    other => crate::resolve::BuildResolveError::Repo(other),
                })?;
        let store = self.store_cache.get(&source.spec)?;
        let resolver = PathResolver::from_source_spec(&source.spec).map_err(map_reader_error)?;
        let snapshot = IcebergReader::new(store, resolver)
            .current_snapshot(&mount.spec.subpath)
            .await
            .map_err(map_reader_error)?;
        Ok(ResolvedBuild {
            mount,
            source,
            snapshot,
        })
    }
}

fn map_reader_error(err: ReaderError) -> crate::resolve::BuildResolveError {
    use crate::resolve::BuildResolveError;
    match err {
        ReaderError::TableNotFound(root) => BuildResolveError::TableNotFound(root),
        ReaderError::ObjectNotFound(key) => {
            BuildResolveError::CorruptTable(format!("missing object `{key}`"))
        }
        ReaderError::Corrupt(detail) => BuildResolveError::CorruptTable(detail),
        ReaderError::Unsupported(detail) => BuildResolveError::Unsupported(detail),
        ReaderError::Store(err) => BuildResolveError::Store(err),
    }
}

/// One build environment over one `ram` Source: the catalog, the store cache,
/// the resolver and the driver share one cache, because recovery reads the
/// pinned inputs through it.
struct Fixture {
    catalog: Catalog,
    store_cache: ObjectStoreCache,
    driver: BuildDriver<TestResolver>,
}

impl Fixture {
    async fn new() -> Self {
        Self::with_config(DriverConfig::default()).await
    }

    async fn with_config(config: DriverConfig) -> Self {
        let catalog = Catalog::new(
            ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap(),
            Vault::Noop,
        );
        catalog.init("epoch-test").await.unwrap();
        let store_cache = ObjectStoreCache::new();
        let resolver = TestResolver {
            catalog: catalog.clone(),
            store_cache: store_cache.clone(),
        };
        let service = IndexBuildService::new(catalog.clone(), resolver, store_cache.clone());
        let driver = BuildDriver::new(catalog.clone(), service, config);
        Self {
            catalog,
            store_cache,
            driver,
        }
    }

    /// A fixture whose durable build state lives on the local
    /// filesystem: the crash-window and reconciliation tests delete
    /// individual objects (a result record, an intent) the way a real
    /// crash would leave them missing.
    async fn new_fs(root: &std::path::Path) -> Self {
        let catalog = Catalog::new(
            ObjectStore::from_source_spec(&SourceSpec::Fs(tarn_core::source::FsProviderConfig {
                root: root.to_string_lossy().to_string(),
            }))
            .unwrap(),
            Vault::Noop,
        );
        catalog.init("epoch-test").await.unwrap();
        let store_cache = ObjectStoreCache::new();
        let resolver = TestResolver {
            catalog: catalog.clone(),
            store_cache: store_cache.clone(),
        };
        let service = IndexBuildService::new(catalog.clone(), resolver, store_cache.clone());
        let driver = BuildDriver::new(catalog.clone(), service, DriverConfig::default());
        Self {
            catalog,
            store_cache,
            driver,
        }
    }

    fn source_store(&self) -> ObjectStore {
        self.store_cache.get(&SourceSpec::Ram).unwrap()
    }

    fn state_store(&self) -> ObjectStore {
        self.catalog.store().clone()
    }
}

fn build_config() -> IndexBuildConfig {
    IndexBuildConfig {
        num_clusters: 4,
        num_segments: 2,
        training_seed: 42,
        segment_target_bytes: 256 * 1024 * 1024,
        max_segments: 64,
        chunk_payload_target_bytes: 2 * 1024 * 1024,
    }
}

fn mount_spec() -> MountSpec {
    MountSpec {
        source: SourceName::new("lake").unwrap(),
        subpath: "table".into(),
        format: TableFormat::Iceberg,
        vector_schema: VectorSchema {
            column: "embedding".into(),
            metric: DistanceMetric::Cosine,
            dimension: DIMENSION,
        },
        id_column: None,
        cache_policy: CachePolicy {
            metadata_ttl_seconds: 300,
        },
    }
}

fn mount_path() -> MountPath {
    MountPath::new("/finance/reports").unwrap()
}

// The fixture rows are Option-shaped by the Parquet fixture model, so
// the helper must wrap even an always-usable row; the synthetic
// coordinates are small integers, exact in f32.
#[allow(
    clippy::unnecessary_wraps,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation
)]
fn usable_row(i: usize) -> Option<Vec<Option<f32>>> {
    Some(vec![Some(i as f32), Some(1.0), Some(0.5)])
}

/// One hand-written source file: fixture rows plus row-group boundaries.
struct TestFile {
    rows: Vec<Option<Vec<Option<f32>>>>,
    row_groups: Vec<usize>,
}

impl TestFile {
    fn uniform(count: usize, row_groups: &[usize]) -> Self {
        Self {
            rows: (0..count).map(usable_row).collect(),
            row_groups: row_groups.to_vec(),
        }
    }

    fn with_rows(rows: Vec<Option<Vec<Option<f32>>>>, row_groups: &[usize]) -> Self {
        Self {
            rows,
            row_groups: row_groups.to_vec(),
        }
    }
}

// usize row indices widen into i64 ids for the synthetic fixture only.
#[allow(clippy::cast_possible_wrap)]
async fn write_parquet(fixture: &Fixture, key: &str, file: &TestFile) {
    let parquet = ParquetFixture {
        columns: vec![FixtureColumn {
            id: 1,
            name: "id".into(),
            values: ScalarValues::Int64((0..file.rows.len()).map(|i| Some(i as i64)).collect()),
            nullable: false,
        }],
        vector: Some(FixtureVector {
            id: 3,
            name: "embedding".into(),
            rows: file.rows.clone(),
        }),
        row_groups: file.row_groups.clone(),
        ..ParquetFixture::default()
    }
    .write();
    fixture
        .source_store()
        .create_new(key, parquet)
        .await
        .unwrap();
}

async fn register_lake(fixture: &Fixture) {
    fixture
        .catalog
        .put_source(&SourceName::new("lake").unwrap(), SourceSpec::Ram, 1)
        .await
        .unwrap();
    fixture
        .catalog
        .put_mount(&mount_path(), mount_spec(), 1)
        .await
        .unwrap();
}

/// Write a position-delete parquet targeting one data file's URI and
/// return the plan descriptor for it.
// usize row indices widen into i64 ids for the synthetic fixture only.
#[allow(clippy::cast_possible_wrap)]
async fn write_delete_file(
    fixture: &Fixture,
    index: usize,
    target_uri: &str,
    positions: &[usize],
) -> PlanDeleteFile {
    let parquet = ParquetFixture {
        columns: vec![
            FixtureColumn {
                id: 1,
                name: "file_path".into(),
                values: ScalarValues::String(
                    positions
                        .iter()
                        .map(|_| Some(target_uri.to_owned()))
                        .collect(),
                ),
                nullable: false,
            },
            FixtureColumn {
                id: 2,
                name: "pos".into(),
                values: ScalarValues::Int64(
                    positions.iter().map(|pos| Some(*pos as i64)).collect(),
                ),
                nullable: false,
            },
        ],
        vector: None,
        row_groups: vec![positions.len()],
        ..ParquetFixture::default()
    }
    .write();
    let key = format!("table/data/deletes-{index}.parquet");
    let file_size_in_bytes = u64::try_from(parquet.len()).unwrap();
    fixture
        .source_store()
        .create_new(&key, parquet)
        .await
        .unwrap();
    PlanDeleteFile {
        path: key,
        file_size_in_bytes,
        record_count: positions.len() as u64,
        // One past the data files' sequence 0: the deletes apply.
        sequence_number: 1,
    }
}

/// Hand-craft a pinned plan over the given files, bind it to the live
/// catalog revisions, persist it under a fresh plan id, and return it.
/// `resume` is the entry point that drives it.
async fn persist_plan(
    fixture: &Fixture,
    files: &[TestFile],
    deletes: &[(usize, Vec<usize>)],
) -> BuildPlanRecord {
    persist_plan_at(fixture, "table/data", files, deletes).await
}

/// `persist_plan` under an explicit key prefix, so two plans can share
/// one fixture store without colliding on parquet keys.
async fn persist_plan_at(
    fixture: &Fixture,
    prefix: &str,
    files: &[TestFile],
    deletes: &[(usize, Vec<usize>)],
) -> BuildPlanRecord {
    register_lake(fixture).await;
    for (index, file) in files.iter().enumerate() {
        write_parquet(fixture, &format!("{prefix}/part-{index}.parquet"), file).await;
    }
    let mut position_deletes = Vec::new();
    for (index, (target, positions)) in deletes.iter().enumerate() {
        let uri = format!("s3://fixture-bucket/{prefix}/part-{target}.parquet");
        position_deletes.push(write_delete_file(fixture, index, &uri, positions).await);
    }
    let mount = fixture.catalog.get_mount(&mount_path()).await.unwrap();
    let source = fixture
        .catalog
        .get_source(&SourceName::new("lake").unwrap())
        .await
        .unwrap();
    let config = build_config();
    let n_plan = files.iter().map(|file| file.rows.len() as u64).sum();
    let plan = BuildPlanRecord {
        schema_version: PLAN_SCHEMA_VERSION,
        tenant: default_tenant(),
        plan_id: uuid::Uuid::new_v4().to_string(),
        index_generation: uuid::Uuid::new_v4().to_string(),
        index_id: mount.index_id.clone(),
        binding: PlanBinding {
            mount_path: "/finance/reports".to_owned(),
            mount_revision: mount.revision.clone(),
            source_name: "lake".to_owned(),
            source_revision: source.revision.clone(),
        },
        table_root: "table".to_owned(),
        metadata_location: "table/metadata/v1.metadata.json".to_owned(),
        snapshot_id: Some(1),
        schema: Schema {
            fields: vec![Field {
                id: FieldId(3),
                name: "embedding".to_owned(),
                data_type: DataType::List {
                    element: Box::new(DataType::Float32),
                },
                nullable: true,
            }],
        },
        vector_column: "embedding".to_owned(),
        vector_field_id: FieldId(3),
        dimension: DIMENSION,
        metric: DistanceMetric::Cosine,
        bits_per_dim: BITS_PER_DIM,
        routing: PlanRouting {
            version: ROUTING_VERSION,
            strategy: RANGE_UNIFORM.to_owned(),
            num_clusters: config.num_clusters,
            num_segments: config.num_segments,
        },
        config,
        n_plan,
        input_files: files
            .iter()
            .enumerate()
            .map(|(index, file)| PlanInputFile {
                input_file_id: u32::try_from(index).expect("file count fits u32"),
                uri: format!("s3://fixture-bucket/{prefix}/part-{index}.parquet"),
                path: format!("{prefix}/part-{index}.parquet"),
                file_size_in_bytes: 1024,
                record_count: file.rows.len() as u64,
                sequence_number: 0,
            })
            .collect(),
        position_deletes,
        publish_condition: PublishCondition::CreateNew,
    };
    plan.validate().expect("fixture plan validates");
    let bytes = serde_json::to_vec(&plan).unwrap();
    fixture
        .state_store()
        .create_new(
            &plan_key(&default_tenant(), &plan.index_id, &plan.plan_id),
            bytes,
        )
        .await
        .unwrap();
    plan
}

/// Seed the sample Iceberg table plus the Parquet data file its
/// manifest promises, then register the `lake` Source and the
/// `/finance/reports` mount over it.
// usize row indices widen into i64 ids and f32 coordinates for the
// synthetic fixture only.
#[allow(clippy::cast_possible_wrap)]
async fn seed_searchable_table(
    fixture: &Fixture,
    rows: &[Option<Vec<Option<f32>>>],
    row_groups: &[usize],
) {
    sample_table_with_deletes_at("s3://fixture-bucket", DeleteShape::None)
        .await
        .seed(&fixture.source_store())
        .await;
    let parquet = ParquetFixture {
        columns: vec![FixtureColumn {
            id: 1,
            name: "id".into(),
            values: ScalarValues::Int64(
                rows.iter()
                    .enumerate()
                    .map(|(i, _)| Some(i as i64))
                    .collect(),
            ),
            nullable: false,
        }],
        vector: Some(FixtureVector {
            id: 3,
            name: "embedding".into(),
            rows: rows.to_vec(),
        }),
        row_groups: row_groups.to_vec(),
        ..ParquetFixture::default()
    }
    .write();
    fixture
        .source_store()
        .create_new("table/data/part-a.parquet", parquet)
        .await
        .unwrap();
    register_lake(fixture).await;
}

async fn capture(fixture: &Fixture) -> crate::plan::CapturedPlan {
    fixture
        .driver
        .service
        .capture_plan(&mount_path(), build_config())
        .await
        .unwrap()
}

async fn overwrite(store: &ObjectStore, key: &str, bytes: impl Into<tarn_storage::Bytes>) {
    store.put(key, bytes).await.unwrap();
}

/// The head of an index's meta chain, if anything was published. The
/// `Result<Option>` shape mirrors `read_plain` so the call sites keep
/// their `.unwrap().expect(...)` chains.
async fn meta_head_bytes(
    store: &ObjectStore,
    tenant: &TenantId,
    index_id: &str,
) -> Result<Option<tarn_storage::Bytes>, tarn_storage::opendal::StoreError> {
    let keys = store
        .list(&index_meta_versions_prefix(tenant, index_id))
        .await?;
    let Some(head) = index_meta_head_from_keys(tenant, index_id, &keys) else {
        return Ok(None);
    };
    store
        .read_plain(&index_meta_version_key(tenant, index_id, head).unwrap())
        .await
}

/// Seed one meta version into an index's chain.
async fn seed_meta(
    store: &ObjectStore,
    tenant: &TenantId,
    index_id: &str,
    version: u64,
    bytes: impl Into<tarn_storage::Bytes>,
) {
    store
        .create_new(
            &index_meta_version_key(tenant, index_id, version).unwrap(),
            bytes,
        )
        .await
        .unwrap();
}

async fn record_keys(fixture: &Fixture, plan: &BuildPlanRecord) -> Vec<String> {
    fixture
        .state_store()
        .list(&training_results_prefix(
            &default_tenant(),
            &plan.index_id,
            &plan.plan_id,
        ))
        .await
        .unwrap()
}

async fn map_record_keys(fixture: &Fixture, plan: &BuildPlanRecord, task: u32) -> Vec<String> {
    fixture
        .state_store()
        .list(&map_results_prefix(
            &default_tenant(),
            &plan.index_id,
            &plan.plan_id,
            task,
        ))
        .await
        .unwrap()
}

async fn manifest_ids(fixture: &Fixture, plan: &BuildPlanRecord) -> Vec<String> {
    fixture
        .state_store()
        .list(&accepted_prefix(
            &default_tenant(),
            &plan.index_id,
            &plan.plan_id,
        ))
        .await
        .unwrap()
}

async fn read_manifest(
    fixture: &Fixture,
    plan: &BuildPlanRecord,
    manifest_id: &str,
) -> AcceptedManifest {
    let bytes = fixture
        .state_store()
        .read_plain(&accepted_manifest_key(
            &default_tenant(),
            &plan.index_id,
            &plan.plan_id,
            manifest_id,
        ))
        .await
        .unwrap()
        .expect("manifest persisted");
    serde_json::from_slice(&bytes).unwrap()
}

/// A checkpoint that always passes — the worker-level tests below own
/// the gates they need.
struct PassCheckpoint;

#[allow(clippy::unused_async_trait_impl)] // the trait's contract is async
impl StageCheckpoint for PassCheckpoint {
    async fn checkpoint(&self) -> Result<(), StageStop> {
        Ok(())
    }
}

/// A checkpoint with a scripted verdict per call, for crash-window and
/// invalidation tests.
struct ScriptedCheckpoint {
    /// `Ok(())` until this many calls have passed, then this verdict.
    fail_from: u32,
    verdict: StageStop,
    calls: AtomicU32,
}

#[allow(clippy::unused_async_trait_impl)] // the trait's contract is async
impl StageCheckpoint for ScriptedCheckpoint {
    async fn checkpoint(&self) -> Result<(), StageStop> {
        if self.calls.fetch_add(1, Ordering::Relaxed) >= self.fail_from {
            return Err(self.verdict.clone());
        }
        Ok(())
    }
}

/// Read the build's accepted training binding: the parsed artifact, its
/// id, and the actual frozen routing (training attempt 1).
async fn accepted_training(
    fixture: &Fixture,
    plan: &BuildPlanRecord,
) -> (Training, String, MapRouting) {
    let bytes = fixture
        .state_store()
        .read_plain(&training_record_key(
            &default_tenant(),
            &plan.index_id,
            &plan.plan_id,
            1,
        ))
        .await
        .unwrap()
        .expect("training record persisted");
    let record: TrainingRecord = serde_json::from_slice(&bytes).unwrap();
    let TrainingOutcome::Trained {
        training_id,
        artifact_key,
        actual_clusters,
        actual_segments,
        ..
    } = record.outcome
    else {
        panic!("expected a trained attempt")
    };
    let artifact = fixture
        .state_store()
        .read_plain(&artifact_key)
        .await
        .unwrap()
        .expect("artifact persisted");
    let training = Training::read(&artifact, &TrainingLimits::default()).unwrap();
    (
        training,
        training_id,
        MapRouting {
            num_clusters: actual_clusters,
            num_segments: actual_segments,
        },
    )
}

/// Run one Map worker directly, the way the driver dispatches it but
/// with a caller-supplied checkpoint.
async fn run_map_worker(
    fixture: &Fixture,
    plan: &BuildPlanRecord,
    task: MapTaskAssignment,
    attempt: u32,
    checkpoint: Arc<impl StageCheckpoint + 'static>,
) -> Result<MapAttemptSuccess, StageStop> {
    let (training, training_id, routing) = accepted_training(fixture, plan).await;
    let worker = MapWorker {
        plan: plan.clone(),
        source: fixture.source_store(),
        state: fixture.state_store(),
        training,
        training_id,
        routing,
        task,
        attempt,
        budget: MapBudget::default(),
        checkpoint,
    };
    worker.run().await
}

/// Complete the training stage without running Map: the worker persists
/// artifact and record, the driver accepts them. `resume` then enters
/// the Map stage.
async fn capture_and_train(fixture: &Fixture, plan: &BuildPlanRecord) {
    let attempt = fixture
        .driver
        .run_training_attempt(plan, &fixture.source_store(), &fixture.state_store(), 1)
        .await
        .unwrap();
    fixture
        .driver
        .accept_record(&fixture.state_store(), plan, &attempt.record)
        .await
        .unwrap();
}

/// The spill binding every audit read checks parts against.
fn audit_binding(
    plan: &BuildPlanRecord,
    training_id: &str,
    routing: crate::map::MapRouting,
    ordinal: u32,
) -> SpillBinding {
    SpillBinding {
        index_generation: IndexGeneration::from_uuid(
            uuid::Uuid::parse_str(&plan.index_generation).unwrap(),
        ),
        training_id: TrainingId::from_uuid(uuid::Uuid::parse_str(training_id).unwrap()),
        plan_id: PlanId::from_uuid(uuid::Uuid::parse_str(&plan.plan_id).unwrap()),
        target_ordinal: SegmentOrdinal::new(ordinal),
        dimension: plan.dimension,
        num_clusters: routing.num_clusters,
        num_segments: routing.num_segments,
    }
}

/// Independent audit: decode every accepted spill part, filter records
/// down to the manifest's indexed files, and return the accepted source
/// rows exactly once. This is the Reduce-side view of the manifest.
async fn audit_accepted_rows(
    fixture: &Fixture,
    plan: &BuildPlanRecord,
    manifest: &AcceptedManifest,
) -> std::collections::BTreeSet<(u32, u32)> {
    let routing = manifest.routing.expect("audited manifests are trained");
    let training_id = manifest.training_id.as_deref().expect("trained manifest");
    let accepted: std::collections::BTreeSet<u32> = manifest
        .indexed_files
        .iter()
        .map(|file| file.input_file_id)
        .collect();
    let mut rows = std::collections::BTreeSet::new();
    for spill in &manifest.spills {
        let bytes = fixture
            .state_store()
            .read_plain(&spill.key)
            .await
            .unwrap()
            .expect("accepted part exists");
        assert_eq!(
            u64::try_from(bytes.len()).unwrap(),
            spill.length,
            "part length matches the descriptor"
        );
        let reader = SpillReader::open(
            &bytes,
            &audit_binding(plan, training_id, routing, spill.target_ordinal),
            &SpillLimits::default(),
        )
        .expect("accepted part decodes");
        assert_eq!(reader.record_count(), spill.record_count);
        assert_eq!(reader.identity().task_id, spill.task_id);
        assert_eq!(reader.identity().attempt_id, spill.attempt);
        for record in reader.records() {
            if accepted.contains(&record.input_file_id.get()) {
                assert!(
                    rows.insert((record.input_file_id.get(), record.physical_row_offset.get())),
                    "an accepted row appears more than once"
                );
            }
        }
    }
    rows
}

/// The rows a set of files should contribute: every physical row minus
/// the deleted and NULL ones.
fn expected_rows(files: &[(u32, &TestFile, &[usize])]) -> std::collections::BTreeSet<(u32, u32)> {
    let mut rows = std::collections::BTreeSet::new();
    for (file_id, file, deleted) in files {
        for (row, value) in file.rows.iter().enumerate() {
            if deleted.contains(&row) || value.is_none() {
                continue;
            }
            rows.insert((*file_id, u32::try_from(row).expect("row ids fit u32")));
        }
    }
    rows
}

// ------------------------------------------------------------------
// The closed loop: capture → training → Map → accepted manifest.
// ------------------------------------------------------------------

#[tokio::test]
async fn the_closed_loop_freezes_the_accepted_manifest() {
    let fixture = Fixture::new().await;
    // The sample Iceberg table pins record_count 3 for its data file;
    // the seeded parquet must carry exactly those rows.
    let rows: Vec<_> = (0..3).map(usable_row).collect();
    seed_searchable_table(&fixture, &rows, &[3]).await;

    let outcome = fixture
        .driver
        .run(&mount_path(), build_config())
        .await
        .unwrap();
    // The captured identity is the mount's engine-minted system binding.
    let mount = fixture.catalog.get_mount(&mount_path()).await.unwrap();
    assert_eq!(outcome.index_id, mount.index_id);
    let plan_view = captured_plan(&outcome);
    let BuildState::Published {
        created: _,
        manifest_id,
        training_id,
        actual_routing,
        indexed_files,
        indexed_rows,
        scan_files,
        sample,
        segments,
        empty_ordinals,
    } = outcome.state
    else {
        panic!("expected the accepted manifest: {outcome:?}")
    };
    assert_eq!(indexed_files, 1);
    assert_eq!(indexed_rows, 3);
    assert_eq!(scan_files, 0);
    let sample = sample.expect("the sample summary is reported");
    assert_eq!(sample.rows_sampled, 3);
    assert_eq!(empty_ordinals, Vec::<u32>::new());
    // With K=S=2 the three rows spread across both clusters: every
    // ordinal produces one nonempty segment, and the segment row counts
    // sum to the accepted input count.
    assert_eq!(segments.len(), 2);
    let segment_rows: u64 = segments.iter().map(|segment| segment.total_vectors).sum();
    assert_eq!(segment_rows, 3);
    assert!(segments.iter().all(|segment| segment.total_vectors >= 1));
    let (actual_k, actual_s) = actual_routing.expect("trained outcome carries routing");
    // A 3-row sample caps K at floor_power_of_two(3) = 2.
    assert_eq!(actual_k, 2);
    assert_eq!(actual_s, 2);
    let training_id = training_id.expect("trained outcome carries a training id");

    // The manifest exists under the documented key and describes the
    // whole build: one task (one file), the ordinals exactly partitioned.
    let manifest = read_manifest(&fixture, &plan_view, &manifest_id).await;
    assert_eq!(manifest.index_id, plan_view.index_id);
    assert_eq!(manifest.training_id.as_deref(), Some(training_id.as_str()));
    assert_eq!(manifest.tasks.len(), 1);
    assert_eq!(manifest.indexed_files.len(), 1);
    assert_eq!(manifest.indexed_files[0].indexed_row_count, 3);
    assert_eq!(manifest.scan_files, Vec::<AcceptedScanFile>::new());
    assert_ordinal_partition(&manifest);

    // The training artifact exists under the documented key and parses
    // against the plan's bindings.
    let artifact_key = training_artifact_key(
        &default_tenant(),
        &outcome.index_id,
        &outcome.index_generation,
        &training_id,
    );
    let bytes = fixture
        .state_store()
        .read_plain(&artifact_key)
        .await
        .unwrap()
        .expect("training artifact persisted");
    let training = Training::read(&bytes, &TrainingLimits::default()).unwrap();
    assert_eq!(training.num_clusters(), 2);

    // The completion records persist; the status document reports the
    // map stage's completion, but the durable truth above is what
    // recovery re-derives.
    let record_bytes = fixture
        .state_store()
        .read_plain(&training_record_key(
            &default_tenant(),
            &outcome.index_id,
            &outcome.plan_id,
            1,
        ))
        .await
        .unwrap()
        .expect("completion record persisted");
    let record: TrainingRecord = serde_json::from_slice(&record_bytes).unwrap();
    assert_eq!(record.sample, sample);
    assert_eq!(map_record_keys(&fixture, &plan_view, 0).await.len(), 1);
    let status_bytes = fixture
        .state_store()
        .read_plain(&status_key(
            &default_tenant(),
            &outcome.index_id,
            &outcome.plan_id,
        ))
        .await
        .unwrap()
        .expect("status persisted");
    let status: BuildStatus = serde_json::from_slice(&status_bytes).unwrap();
    // The chain now runs through validating and publishing; the last
    // status write records the publication outcome.
    assert_eq!(status.outcome, "published");
    assert_eq!(status.stage, "publishing");
}

/// The captured plan behind a `run` outcome, for manifest reads.
fn captured_plan(outcome: &BuildOutcome) -> BuildPlanRecord {
    // The plan is recoverable by identity; the manifest helpers only
    // need its identity fields, which the outcome carries.
    BuildPlanRecord {
        index_id: outcome.index_id.clone(),
        plan_id: outcome.plan_id.clone(),
        index_generation: outcome.index_generation.clone(),
        ..plan_stub()
    }
}

fn plan_stub() -> BuildPlanRecord {
    let config = build_config();
    BuildPlanRecord {
        schema_version: PLAN_SCHEMA_VERSION,
        tenant: default_tenant(),
        plan_id: String::new(),
        index_generation: String::new(),
        index_id: String::new(),
        binding: PlanBinding {
            mount_path: String::new(),
            mount_revision: String::new(),
            source_name: String::new(),
            source_revision: String::new(),
        },
        table_root: "table".to_owned(),
        metadata_location: "table/metadata/v1.metadata.json".to_owned(),
        snapshot_id: Some(1),
        schema: Schema {
            fields: vec![Field {
                id: FieldId(3),
                name: "embedding".to_owned(),
                data_type: DataType::List {
                    element: Box::new(DataType::Float32),
                },
                nullable: true,
            }],
        },
        vector_column: "embedding".to_owned(),
        vector_field_id: FieldId(3),
        dimension: DIMENSION,
        metric: DistanceMetric::Cosine,
        bits_per_dim: BITS_PER_DIM,
        routing: PlanRouting {
            version: ROUTING_VERSION,
            strategy: RANGE_UNIFORM.to_owned(),
            num_clusters: config.num_clusters,
            num_segments: config.num_segments,
        },
        config,
        n_plan: 0,
        input_files: Vec::new(),
        position_deletes: Vec::new(),
        publish_condition: PublishCondition::CreateNew,
    }
}

/// Resuming a completed build reuses the frozen manifest without
/// re-running anything: same manifest id, no new objects.
#[tokio::test]
async fn resume_reuses_a_frozen_manifest() {
    let fixture = Fixture::new().await;
    let plan = persist_plan(&fixture, &[TestFile::uniform(8, &[8])], &[]).await;
    capture_and_train(&fixture, &plan).await;
    let first = fixture
        .driver
        .resume(&default_tenant(), &plan.index_id, &plan.plan_id)
        .await
        .unwrap();
    let BuildState::Published {
        created: _,
        manifest_id,
        training_id: Some(id),
        segments,
        empty_ordinals,
        ..
    } = first.state
    else {
        panic!("expected completion: {first:?}")
    };
    let first_record_keys = map_record_keys(&fixture, &plan, 0).await;
    // The output list is frozen at the documented key: one selected
    // output per ordinal, bound to the manifest and the training.
    let outputs_bytes = fixture
        .state_store()
        .read_plain(&completed_outputs_key(
            &default_tenant(),
            &plan.index_id,
            &plan.plan_id,
        ))
        .await
        .unwrap()
        .expect("output list persisted");
    let outputs: OutputsManifest = serde_json::from_slice(&outputs_bytes).unwrap();
    assert_eq!(outputs.manifest_id, manifest_id);
    assert_eq!(outputs.training_id.as_deref(), Some(id.as_str()));
    assert_eq!(outputs.outputs.len(), segments.len() + empty_ordinals.len());
    let segment_outcomes = outputs
        .outputs
        .iter()
        .filter(|output| matches!(output.outcome, ReduceOutcome::Segment { .. }))
        .count();
    assert_eq!(segment_outcomes, segments.len());
    let segments_before = segment_objects(&fixture, &plan).await;

    let second = fixture
        .driver
        .resume(&default_tenant(), &plan.index_id, &plan.plan_id)
        .await
        .unwrap();
    let BuildState::Published {
        created: _,
        manifest_id: again,
        training_id: Some(again_id),
        segments: again_segments,
        ..
    } = second.state
    else {
        panic!("expected a recovered completion: {second:?}")
    };
    assert_eq!(again, manifest_id);
    assert_eq!(again_id, id);
    assert_eq!(again_segments, segments);
    assert_eq!(manifest_ids(&fixture, &plan).await.len(), 1);
    assert_eq!(map_record_keys(&fixture, &plan, 0).await, first_record_keys);
    assert_eq!(segment_objects(&fixture, &plan).await, segments_before);
    assert_eq!(
        fixture
            .state_store()
            .read_plain(&completed_outputs_key(
                &default_tenant(),
                &plan.index_id,
                &plan.plan_id
            ))
            .await
            .unwrap()
            .unwrap(),
        outputs_bytes,
        "the frozen output list is byte-stable across resumes"
    );
}

/// Every segment object under the build's generation prefix.
async fn segment_objects(fixture: &Fixture, plan: &BuildPlanRecord) -> Vec<String> {
    fixture
        .state_store()
        .list(&format!(
            "{}/{}/generations/{}/segments/",
            indexes_prefix(&default_tenant()),
            plan.index_id,
            plan.index_generation
        ))
        .await
        .unwrap()
}

/// Complete training and the Map stage directly, leaving the build at
/// the Reduce boundary with the frozen accepted manifest in hand — the
/// interposition point the recovery-window tests need.
async fn complete_map_stage(
    fixture: &Fixture,
    plan: &BuildPlanRecord,
) -> (AcceptedManifest, AcceptedTraining) {
    let attempt = fixture
        .driver
        .run_training_attempt(plan, &fixture.source_store(), &fixture.state_store(), 1)
        .await
        .unwrap();
    let training = fixture
        .driver
        .accept_record(&fixture.state_store(), plan, &attempt.record)
        .await
        .unwrap();
    match fixture
        .driver
        .map_stage(
            plan,
            &fixture.source_store(),
            &fixture.state_store(),
            &training,
        )
        .await
        .unwrap()
    {
        MapEnd::Complete(manifest) => (manifest, training),
        MapEnd::Terminal(state) => panic!("map stage ended early: {state:?}"),
    }
}

/// Run one Reduce worker directly the way the driver dispatches it.
#[allow(clippy::too_many_arguments)]
async fn run_reduce_worker(
    fixture: &Fixture,
    plan: &BuildPlanRecord,
    manifest: &AcceptedManifest,
    training: &AcceptedTraining,
    ordinal: u32,
    attempt: u32,
    checkpoint: Arc<impl StageCheckpoint + 'static>,
) -> Result<crate::reduce::ReduceAttemptSuccess, StageStop> {
    let (training_id, routing) = training
        .map_binding()
        .expect("a trained outcome carries the reduce binding");
    let worker = ReduceWorker {
        plan: plan.clone(),
        state: fixture.state_store(),
        manifest: Arc::new(manifest.clone()),
        training: training.training.clone().expect("trained"),
        training_id,
        routing,
        ordinal,
        attempt,
        budget: fixture.driver.config.reduce_budget.clone(),
        checkpoint,
    };
    worker.run().await
}

/// A Reduce completion record persisted by a worker whose success
/// report never reached the driver recovers as the accepted output for
/// its ordinal: the record is the authority, and no new attempt runs.
#[tokio::test]
async fn a_persisted_reduce_record_recovers_without_a_new_attempt() {
    let fixture = Fixture::new().await;
    let plan = persist_plan(&fixture, &[TestFile::uniform(8, &[8])], &[]).await;
    let (manifest, training) = complete_map_stage(&fixture, &plan).await;
    run_reduce_worker(
        &fixture,
        &plan,
        &manifest,
        &training,
        0,
        1,
        Arc::new(PassCheckpoint),
    )
    .await
    .unwrap();
    // The record exists; the driver has not accepted anything yet.
    assert!(
        fixture
            .state_store()
            .read_plain(&reduce_record_key(
                &default_tenant(),
                &plan.index_id,
                &plan.plan_id,
                0,
                1
            ))
            .await
            .unwrap()
            .is_some()
    );
    assert!(
        fixture
            .state_store()
            .read_plain(&completed_outputs_key(
                &default_tenant(),
                &plan.index_id,
                &plan.plan_id
            ))
            .await
            .unwrap()
            .is_none()
    );

    let outcome = fixture
        .driver
        .resume(&default_tenant(), &plan.index_id, &plan.plan_id)
        .await
        .unwrap();
    let BuildState::Published {
        created: _,
        manifest_id,
        ..
    } = outcome.state
    else {
        panic!("expected completion: {outcome:?}")
    };
    assert_eq!(manifest_id, manifest.manifest_id);
    // Ordinal 0's output is attempt 1's record; ordinal 1 completed in
    // the same resume. Exactly one record per ordinal exists.
    let outputs: OutputsManifest = serde_json::from_slice(
        &fixture
            .state_store()
            .read_plain(&completed_outputs_key(
                &default_tenant(),
                &plan.index_id,
                &plan.plan_id,
            ))
            .await
            .unwrap()
            .unwrap(),
    )
    .unwrap();
    let first = &outputs.outputs[0];
    assert_eq!(first.ordinal, 0);
    assert_eq!(first.attempt, 1);
    assert!(outputs.outputs.iter().all(|output| output.attempt == 1));
}

/// An uploaded segment without a completion record is an inert orphan:
/// recovery retries the ordinal, the retry's record wins, and the
/// orphan object stays for reclamation.
#[tokio::test]
async fn an_orphan_segment_without_a_record_retries_with_a_fresh_identity() {
    let fixture = Fixture::new().await;
    let plan = persist_plan(&fixture, &[TestFile::uniform(8, &[8])], &[]).await;
    let (manifest, training) = complete_map_stage(&fixture, &plan).await;
    // Attempt 1 uploads and validates its segment but dies before the
    // record: one part-read gate + the pre-upload gate pass, the
    // pre-record gate fails.
    let err = run_reduce_worker(
        &fixture,
        &plan,
        &manifest,
        &training,
        0,
        1,
        Arc::new(ScriptedCheckpoint {
            fail_from: 3,
            verdict: StageStop::Failed("crashed before the record".to_owned()),
            calls: AtomicU32::new(0),
        }),
    )
    .await
    .unwrap_err();
    assert!(
        err.to_string().contains("crashed before the record"),
        "{err}"
    );
    assert_eq!(segment_objects(&fixture, &plan).await.len(), 1);

    let outcome = fixture
        .driver
        .resume(&default_tenant(), &plan.index_id, &plan.plan_id)
        .await
        .unwrap();
    let BuildState::Published {
        created: _,
        segments,
        ..
    } = outcome.state
    else {
        panic!("expected completion: {outcome:?}")
    };
    assert!(
        segments.iter().any(|segment| segment.ordinal == 0),
        "ordinal 0 completed on retry"
    );
    assert_eq!(
        segment_objects(&fixture, &plan).await.len(),
        3,
        "the orphan stays; the retry and the other ordinal each minted their own object"
    );
    let outputs: OutputsManifest = serde_json::from_slice(
        &fixture
            .state_store()
            .read_plain(&completed_outputs_key(
                &default_tenant(),
                &plan.index_id,
                &plan.plan_id,
            ))
            .await
            .unwrap()
            .unwrap(),
    )
    .unwrap();
    let ordinals: Vec<u32> = outputs
        .outputs
        .iter()
        .map(|output| output.ordinal)
        .collect();
    let routing = outputs.routing.as_ref().expect("a trained build routes");
    assert_eq!(
        ordinals,
        (0..routing.num_segments).collect::<Vec<_>>(),
        "exactly one selected output per ordinal, ascending, explicit empties included"
    );
}

/// The frozen output list is protected like the accepted manifest: a
/// tampered list fails validation instead of being re-derived or
/// replaced.
#[tokio::test]
async fn a_frozen_output_list_is_reused_and_protected() {
    let fixture = Fixture::new().await;
    let plan = persist_plan(&fixture, &[TestFile::uniform(8, &[8])], &[]).await;
    let first = fixture
        .driver
        .resume(&default_tenant(), &plan.index_id, &plan.plan_id)
        .await
        .unwrap();
    let BuildState::Published {
        created: _,
        manifest_id,
        ..
    } = first.state
    else {
        panic!("expected completion: {first:?}")
    };

    let key = completed_outputs_key(&default_tenant(), &plan.index_id, &plan.plan_id);
    let mut outputs: OutputsManifest = serde_json::from_slice(
        &fixture
            .state_store()
            .read_plain(&key)
            .await
            .unwrap()
            .unwrap(),
    )
    .unwrap();
    // Drift the frozen content away from what its records derive.
    outputs.outputs[0].attempt = 9;
    overwrite(
        &fixture.state_store(),
        &key,
        serde_json::to_vec_pretty(&outputs).unwrap(),
    )
    .await;

    let outcome = fixture
        .driver
        .resume(&default_tenant(), &plan.index_id, &plan.plan_id)
        .await
        .unwrap();
    let BuildState::Failed { reason, .. } = outcome.state else {
        panic!("expected a validation failure: {outcome:?}")
    };
    assert!(reason.contains("output list failed validation"), "{reason}");
    let stored: OutputsManifest = serde_json::from_slice(
        &fixture
            .state_store()
            .read_plain(&key)
            .await
            .unwrap()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(stored.outputs[0].attempt, 9, "the list is never replaced");
    let _ = manifest_id;
}

/// Reduce consumes only staging, the frozen plan and the frozen
/// training: with every source Parquet object corrupted after Map froze,
/// the resume still completes — a source read would fail the build.
#[tokio::test]
async fn resume_completes_reduce_without_reading_the_source() {
    let fixture = Fixture::new().await;
    let plan = persist_plan(&fixture, &[TestFile::uniform(8, &[8])], &[]).await;
    let (manifest, _training) = complete_map_stage(&fixture, &plan).await;
    let _ = manifest;

    // Destroy every source data file. Training and Map recover from
    // their durable records; Reduce reads only accepted spills.
    for file in &plan.input_files {
        fixture
            .source_store()
            .put(&file.path, b"garbage".as_slice())
            .await
            .unwrap();
    }

    let outcome = fixture
        .driver
        .resume(&default_tenant(), &plan.index_id, &plan.plan_id)
        .await
        .unwrap();
    let BuildState::Published {
        created: _,
        indexed_rows,
        segments,
        ..
    } = outcome.state
    else {
        panic!("expected completion without source reads: {outcome:?}")
    };
    assert_eq!(indexed_rows, 8);
    let total: u64 = segments.iter().map(|segment| segment.total_vectors).sum();
    assert_eq!(total, 8);
}

/// A training completion record written but never accepted recovers as
/// a completed training stage, and the chain continues into Map.
#[tokio::test]
async fn a_training_record_without_acceptance_recovers_into_map() {
    let fixture = Fixture::new().await;
    let plan = persist_plan(&fixture, &[TestFile::uniform(6, &[6])], &[]).await;
    let attempt = fixture
        .driver
        .run_training_attempt(&plan, &fixture.source_store(), &fixture.state_store(), 1)
        .await
        .unwrap();

    let resumed = fixture
        .driver
        .resume(&default_tenant(), &plan.index_id, &plan.plan_id)
        .await
        .unwrap();
    let BuildState::Published {
        created: _,
        training_id: Some(training_id),
        ..
    } = resumed.state
    else {
        panic!("expected recovery through map: {resumed:?}")
    };
    let TrainingOutcome::Trained {
        training_id: recorded,
        ..
    } = &attempt.record.outcome
    else {
        panic!("expected a trained attempt")
    };
    assert_eq!(training_id, *recorded);
}

/// §4.1: a revision change ends the build as invalidated; the record
/// attempt 1 persisted is never accepted afterwards.
#[tokio::test]
async fn invalidation_ends_the_build_and_refuses_its_record() {
    let fixture = Fixture::new().await;
    let rows: Vec<_> = (0..6).map(usable_row).collect();
    seed_searchable_table(&fixture, &rows, &[6]).await;
    let captured = capture(&fixture).await;
    run_training_worker(&fixture, &captured.record, 1).await;
    let mut changed = mount_spec();
    changed.cache_policy.metadata_ttl_seconds = 600;
    fixture
        .catalog
        .put_mount(&mount_path(), changed, 2)
        .await
        .unwrap();

    let resumed = fixture
        .driver
        .resume(
            &default_tenant(),
            &captured.record.index_id,
            &captured.record.plan_id,
        )
        .await
        .unwrap();
    let BuildState::Invalidated { reason, stage } = resumed.state else {
        panic!("expected invalidation: {resumed:?}")
    };
    assert_eq!(stage, "training");
    assert!(matches!(
        reason,
        InvalidationReason::MountRevisionChanged { .. }
    ));
    let status_bytes = fixture
        .state_store()
        .read_plain(&status_key(
            &default_tenant(),
            &captured.record.index_id,
            &captured.record.plan_id,
        ))
        .await
        .unwrap()
        .expect("status persisted");
    let status: BuildStatus = serde_json::from_slice(&status_bytes).unwrap();
    assert_eq!(status.outcome, "invalidated");
}

/// A mid-training-stage revision change surfaces through the worker's
/// checkpoint and stops the attempt before anything is persisted.
#[tokio::test]
async fn a_mid_stage_invalidation_stops_the_worker() {
    let fixture = Fixture::new().await;
    // Two row groups so the sampling loop reaches its checkpoint twice.
    let rows: Vec<_> = (0..12).map(usable_row).collect();
    seed_searchable_table(&fixture, &rows, &[6, 6]).await;
    let captured = capture(&fixture).await;
    let worker = TrainingWorker {
        plan: captured.record.clone(),
        source: fixture.source_store(),
        state: fixture.state_store(),
        budget: SampleBudget::default(),
        checkpoint: Arc::new(ScriptedCheckpoint {
            fail_from: 1,
            verdict: StageStop::Invalidated(InvalidationReason::MountRevisionChanged {
                mount_path: "/finance/reports".to_owned(),
                planned: "planned".to_owned(),
                current: "current".to_owned(),
            }),
            calls: AtomicU32::new(0),
        }),
        attempt: 1,
    };
    let err = worker.run().await.unwrap_err();
    let StageStop::Invalidated(reason) = err else {
        panic!("expected invalidation, got {err}")
    };
    assert!(matches!(
        reason,
        InvalidationReason::MountRevisionChanged { .. }
    ));
    assert_eq!(
        record_keys(&fixture, &captured.record).await,
        Vec::<String>::new()
    );
}

/// Cooperative cancellation surfaces as a Cancelled outcome before any
/// work runs.
#[tokio::test]
async fn cancellation_stops_the_build() {
    let fixture = Fixture::new().await;
    let plan = persist_plan(&fixture, &[TestFile::uniform(6, &[6])], &[]).await;
    capture_and_train(&fixture, &plan).await;
    fixture.driver.cancel();
    let resumed = fixture
        .driver
        .resume(&default_tenant(), &plan.index_id, &plan.plan_id)
        .await
        .unwrap();
    assert!(
        matches!(resumed.state, BuildState::Cancelled { .. }),
        "{resumed:?}"
    );
    assert_eq!(
        map_record_keys(&fixture, &plan, 0).await,
        Vec::<String>::new()
    );
}

/// Budgeted sampling fails explicitly when no row group fits.
#[tokio::test]
async fn a_budget_that_fits_nothing_fails_explicitly() {
    let fixture = Fixture::new().await;
    let rows: Vec<_> = (0..6).map(usable_row).collect();
    seed_searchable_table(&fixture, &rows, &[6]).await;
    let captured = capture(&fixture).await;
    let config = DriverConfig {
        sample_budget: SampleBudget {
            max_read_bytes: 1,
            ..SampleBudget::default()
        },
        ..DriverConfig::default()
    };
    let resolver = TestResolver {
        catalog: fixture.catalog.clone(),
        store_cache: fixture.store_cache.clone(),
    };
    let service = IndexBuildService::new(
        fixture.catalog.clone(),
        resolver,
        fixture.store_cache.clone(),
    );
    let driver = BuildDriver::new(fixture.catalog.clone(), service, config);
    let outcome = driver
        .resume(
            &default_tenant(),
            &captured.record.index_id,
            &captured.record.plan_id,
        )
        .await
        .unwrap();
    let BuildState::Failed {
        reason, attempts, ..
    } = outcome.state
    else {
        panic!("expected a budget failure: {outcome:?}")
    };
    assert!(reason.contains("budget"), "{reason}");
    assert_eq!(attempts, 3, "the whole retry budget was spent");
    assert_eq!(
        record_keys(&fixture, &captured.record).await,
        Vec::<String>::new()
    );
}

/// An empty pinned input declares scan-only and freezes an empty
/// accepted manifest (design §5).
#[tokio::test]
async fn an_empty_input_declares_scan_only() {
    let fixture = Fixture::new().await;
    let table = sample_table_with_deletes_at("s3://fixture-bucket", DeleteShape::None).await;
    let mut metadata = table.metadata.clone();
    metadata["current-snapshot-id"] = serde_json::Value::Null;
    metadata["snapshots"] = serde_json::Value::Array(Vec::new());
    let store = fixture.source_store();
    for (key, bytes) in table.objects {
        store.create_new(&key, bytes).await.unwrap();
    }
    store
        .create_new(
            "table/metadata/v1.metadata.json",
            serde_json::to_vec(&metadata).unwrap(),
        )
        .await
        .unwrap();
    register_lake(&fixture).await;

    let outcome = fixture
        .driver
        .run(&mount_path(), build_config())
        .await
        .unwrap();
    let plan_view = captured_plan(&outcome);
    let BuildState::Published {
        created: _,
        manifest_id,
        training_id,
        actual_routing,
        indexed_files,
        indexed_rows,
        scan_files,
        ..
    } = outcome.state
    else {
        panic!("expected a completed (scan-only) build: {outcome:?}")
    };
    assert!(training_id.is_none());
    assert!(actual_routing.is_none());
    assert_eq!(indexed_files, 0);
    assert_eq!(indexed_rows, 0);
    assert_eq!(scan_files, 0);
    let manifest = read_manifest(&fixture, &plan_view, &manifest_id).await;
    assert_eq!(manifest.tasks, Vec::<AcceptedTask>::new());
    assert_eq!(manifest.spills, Vec::<AcceptedSpill>::new());
    assert_eq!(manifest.empty_ordinals, Vec::<u32>::new());
    let record_bytes = fixture
        .state_store()
        .read_plain(&training_record_key(
            &default_tenant(),
            &outcome.index_id,
            &outcome.plan_id,
            1,
        ))
        .await
        .unwrap()
        .unwrap();
    let record: TrainingRecord = serde_json::from_slice(&record_bytes).unwrap();
    assert!(matches!(record.outcome, TrainingOutcome::ScanOnly { .. }));
}

/// A sample of only NULL vectors fails explicitly — an empty sample
/// over nonempty inputs is never a completion, and the retry budget is
/// spent before the build reports failure.
#[tokio::test]
async fn null_only_inputs_fail_explicitly() {
    let fixture = Fixture::new().await;
    let rows = vec![None, None, None];
    seed_searchable_table(&fixture, &rows, &[3]).await;
    let outcome = fixture
        .driver
        .run(&mount_path(), build_config())
        .await
        .unwrap();
    let BuildState::Failed {
        reason, attempts, ..
    } = outcome.state
    else {
        panic!("expected an explicit failure: {outcome:?}")
    };
    assert!(reason.contains("no usable vectors"), "{reason}");
    assert_eq!(attempts, 3);
}

/// One process drives one build at a time.
#[tokio::test]
async fn a_second_concurrent_drive_is_refused() {
    let fixture = Fixture::new().await;
    let plan = persist_plan(&fixture, &[TestFile::uniform(6, &[6])], &[]).await;
    capture_and_train(&fixture, &plan).await;
    let guard = acquire_drive_guard(&plan.index_id, &plan.plan_id).unwrap();
    let err = acquire_drive_guard(&plan.index_id, &plan.plan_id).unwrap_err();
    assert!(matches!(err, DriverError::AlreadyDriving(_)));
    drop(guard);
    acquire_drive_guard(&plan.index_id, &plan.plan_id).unwrap();
}

async fn run_training_worker(
    fixture: &Fixture,
    plan: &BuildPlanRecord,
    attempt: u32,
) -> TrainingAttemptSuccess {
    fixture
        .driver
        .run_training_attempt(
            plan,
            &fixture.source_store(),
            &fixture.state_store(),
            attempt,
        )
        .await
        .unwrap()
}

/// A record bound to another identity cannot be accepted.
#[tokio::test]
async fn records_bound_to_other_identities_cannot_be_accepted() {
    let fixture = Fixture::new().await;
    let rows: Vec<_> = (0..6).map(usable_row).collect();
    seed_searchable_table(&fixture, &rows, &[6]).await;
    let captured = capture(&fixture).await;
    let attempt = run_training_worker(&fixture, &captured.record, 1).await;
    let mut record = attempt.record.clone();
    record.index_generation = uuid::Uuid::new_v4().to_string();
    let failure = fixture
        .driver
        .accept_record(&fixture.state_store(), &captured.record, &record)
        .await
        .unwrap_err();
    let AcceptFailure(detail) = failure;
    assert!(detail.contains("index_generation"), "{detail}");
}

async fn read_map_record(
    fixture: &Fixture,
    plan: &BuildPlanRecord,
    task: u32,
    attempt: u32,
) -> MapTaskRecord {
    let bytes = fixture
        .state_store()
        .read_plain(&map_record_key(
            &default_tenant(),
            &plan.index_id,
            &plan.plan_id,
            task,
            attempt,
        ))
        .await
        .unwrap()
        .expect("map record persisted");
    serde_json::from_slice(&bytes).unwrap()
}

/// The spilled ordinals and declared empties of a manifest must
/// exactly partition `[0, S)` — the structural shape Reduce relies on.
fn assert_ordinal_partition(manifest: &AcceptedManifest) {
    let segments = manifest.routing.expect("trained manifest").num_segments;
    let spilled: std::collections::BTreeSet<u32> = manifest
        .spills
        .iter()
        .map(|spill| spill.target_ordinal)
        .collect();
    let empty: std::collections::BTreeSet<u32> = manifest.empty_ordinals.iter().copied().collect();
    assert!(
        spilled.is_disjoint(&empty),
        "an ordinal cannot be both spilled and empty"
    );
    let mut all = spilled;
    all.extend(empty);
    assert_eq!(
        all,
        (0..segments).collect::<std::collections::BTreeSet<_>>()
    );
}

/// NULL, position-deleted and usable rows land in the spills with the
/// correct physical row offsets across multiple row groups.
#[tokio::test]
async fn nulls_deletes_and_physical_rows_are_correct() {
    let fixture = Fixture::new().await;
    let mut rows: Vec<_> = (0..12).map(usable_row).collect();
    rows[3] = None;
    rows[10] = None;
    let file = TestFile::with_rows(rows, &[4, 4, 4]);
    let plan = persist_plan(&fixture, &[file], &[(0, vec![1, 7])]).await;
    capture_and_train(&fixture, &plan).await;

    let outcome = fixture
        .driver
        .resume(&default_tenant(), &plan.index_id, &plan.plan_id)
        .await
        .unwrap();
    let BuildState::Published {
        created: _,
        manifest_id,
        indexed_rows,
        indexed_files,
        scan_files,
        segments,
        ..
    } = outcome.state
    else {
        panic!("expected completion: {outcome:?}")
    };
    assert_eq!(indexed_rows, 8);
    assert_eq!(indexed_files, 1);
    assert_eq!(scan_files, 0);
    assert_ne!(segments.len(), 0, "no segments were produced");

    let record = read_map_record(&fixture, &plan, 0, 1).await;
    assert_eq!(record.rows_null, 2);
    assert_eq!(record.rows_deleted, 2);
    assert_eq!(record.files[0].indexed_rows, 8);

    let manifest = read_manifest(&fixture, &plan, &manifest_id).await;
    assert_ordinal_partition(&manifest);
    let audited = audit_accepted_rows(&fixture, &plan, &manifest).await;
    let file_view = TestFile {
        rows: {
            let mut rows: Vec<_> = (0..12).map(usable_row).collect();
            rows[3] = None;
            rows[10] = None;
            rows
        },
        row_groups: vec![4, 4, 4],
    };
    assert_eq!(audited, expected_rows(&[(0, &file_view, &[1, 7])]));

    // The independent final audit: read every uploaded segment with the
    // whole-object reader and verify the output locators correspond
    // exactly to the accepted input rows — every accepted row exactly
    // once, nothing else.
    let mut located = std::collections::BTreeSet::new();
    for segment in &segments {
        let bytes = fixture
            .state_store()
            .read_plain(&segment.key)
            .await
            .unwrap()
            .expect("segment persisted");
        let reader = read_segment_whole(
            &bytes,
            IndexGeneration::from_uuid(uuid::Uuid::parse_str(&plan.index_generation).unwrap()),
            SegmentId::from_uuid(uuid::Uuid::parse_str(&segment.segment_id).unwrap()),
        )
        .expect("the segment reads independently");
        // The segment-local FileManifest binds local ids to plan URIs.
        let local_to_input: Vec<u32> = reader
            .file_manifest()
            .iter()
            .map(|entry| {
                plan.input_files
                    .iter()
                    .find(|file| file.uri == entry.uri)
                    .expect("the manifest names a plan file")
                    .input_file_id
            })
            .collect();
        for chunk_index in 0..reader.chunk_directory().len() {
            let chunk = reader
                .read_chunk(ChunkId::new(
                    u32::try_from(chunk_index).expect("chunk count fits u32"),
                ))
                .unwrap();
            for (file_id, offset) in chunk.locators {
                assert!(
                    located.insert((
                        local_to_input[usize::try_from(file_id.get()).expect("file id fits usize")],
                        offset.get()
                    )),
                    "a locator appears more than once"
                );
            }
        }
    }
    assert_eq!(located, audited, "locators correspond exactly to the input");
}

/// Multi-file, multi-task builds: the frozen assignment splits files
/// into disjoint tasks, a task whose files carry no indexable rows
/// declares its ordinals explicitly empty, and the manifest covers the
/// complete planned input.
#[tokio::test]
async fn multi_file_multi_task_and_explicit_empty_contributions() {
    let config = DriverConfig {
        map_files_per_task: 2,
        max_stage_concurrency: 2,
        ..DriverConfig::default()
    };
    let fixture = Fixture::with_config(config).await;
    // Files 0 and 1 (task 0) are fully position-deleted: the task
    // succeeds with two zero-row indexed decisions and both ordinals
    // explicitly empty.
    let files = vec![
        TestFile::uniform(4, &[4]),
        TestFile::uniform(4, &[4]),
        TestFile::uniform(6, &[6]),
        TestFile::uniform(6, &[6]),
        TestFile::uniform(6, &[6]),
        TestFile::uniform(6, &[6]),
    ];
    let plan = persist_plan(
        &fixture,
        &files,
        &[(0, vec![0, 1, 2, 3]), (1, vec![0, 1, 2, 3])],
    )
    .await;
    capture_and_train(&fixture, &plan).await;

    let outcome = fixture
        .driver
        .resume(&default_tenant(), &plan.index_id, &plan.plan_id)
        .await
        .unwrap();
    let BuildState::Published {
        created: _,
        manifest_id,
        indexed_files,
        indexed_rows,
        ..
    } = outcome.state
    else {
        panic!("expected completion: {outcome:?}")
    };
    assert_eq!(indexed_files, 6);
    assert_eq!(indexed_rows, 24);

    let task0 = read_map_record(&fixture, &plan, 0, 1).await;
    assert_eq!(task0.task_id, 0);
    assert!(
        task0.spills.is_empty(),
        "a fully deleted task spills nothing"
    );
    assert_eq!(task0.empty_ordinals, vec![0, 1]);
    for decision in &task0.files {
        assert!(decision.indexed);
        assert_eq!(decision.indexed_rows, 0);
    }

    let manifest = read_manifest(&fixture, &plan, &manifest_id).await;
    assert_eq!(manifest.tasks.len(), 3);
    assert_ordinal_partition(&manifest);
    let audited = audit_accepted_rows(&fixture, &plan, &manifest).await;
    let views: Vec<(u32, &TestFile, &[usize])> = vec![
        (0, &files[0], &[0, 1, 2, 3]),
        (1, &files[1], &[0, 1, 2, 3]),
        (2, &files[2], &[]),
        (3, &files[3], &[]),
        (4, &files[4], &[]),
        (5, &files[5], &[]),
    ];
    assert_eq!(audited, expected_rows(&views));

    // Multiple tasks' spills feed the same ordinal: each ordinal's
    // accepted parts name more than one task, and Reduce merged them.
    let ordinal0_tasks: std::collections::BTreeSet<u32> = manifest
        .spills
        .iter()
        .filter(|spill| spill.target_ordinal == 0)
        .map(|spill| spill.task_id)
        .collect();
    assert!(
        ordinal0_tasks.len() >= 2,
        "ordinal 0 consumed parts from several tasks: {ordinal0_tasks:?}"
    );
}

/// A file whose last row is unencodable falls back whole-file: its
/// earlier contributions stay in the mixed spill but the manifest's
/// accepted-file set excludes them, and the task's other files are
/// still processed.
#[tokio::test]
#[allow(clippy::too_many_lines)] // the fixture is part of the proof
async fn a_last_row_fallback_excludes_the_file_and_continues() {
    let config = DriverConfig {
        map_files_per_task: 2,
        ..DriverConfig::default()
    };
    let fixture = Fixture::with_config(config).await;
    // File 0: six usable rows, then a non-finite last row.
    let mut nan_rows: Vec<_> = (0..6).map(usable_row).collect();
    nan_rows.push(Some(vec![Some(f32::NAN), Some(1.0), Some(0.5)]));
    let files = vec![
        TestFile::with_rows(nan_rows, &[7]),
        TestFile::uniform(5, &[5]),
        TestFile::uniform(5, &[5]),
        TestFile::uniform(5, &[5]),
    ];
    let plan = persist_plan(&fixture, &files, &[]).await;
    capture_and_train(&fixture, &plan).await;

    let outcome = fixture
        .driver
        .resume(&default_tenant(), &plan.index_id, &plan.plan_id)
        .await
        .unwrap();
    let BuildState::Published {
        created: _,
        manifest_id,
        indexed_files,
        indexed_rows,
        scan_files,
        segments,
        ..
    } = outcome.state
    else {
        panic!("expected completion: {outcome:?}")
    };
    assert_eq!(indexed_files, 3);
    assert_eq!(indexed_rows, 15);
    assert_eq!(scan_files, 1);

    let task0 = read_map_record(&fixture, &plan, 0, 1).await;
    assert!(!task0.files[0].indexed);
    assert_eq!(
        task0.files[0].fallback_reason.as_deref(),
        Some("the vector norm is zero or non-finite under cosine normalization")
    );
    assert_eq!(task0.files[0].indexed_rows, 0);
    assert!(task0.files[1].indexed);
    assert_eq!(task0.files[1].indexed_rows, 5);
    assert_eq!(task0.rows_unencodable, 1);

    // The mixed spill is retained: the six earlier records of the
    // fallback file are still inside the task's parts.
    let (training, training_id, routing) = accepted_training(&fixture, &plan).await;
    let _ = training;
    let mut fallback_rows_in_parts = 0;
    for spill in &task0.spills {
        let bytes = fixture
            .state_store()
            .read_plain(&spill.key)
            .await
            .unwrap()
            .expect("part exists");
        let reader = SpillReader::open(
            &bytes,
            &audit_binding(&plan, &training_id, routing, spill.target_ordinal),
            &SpillLimits::default(),
        )
        .unwrap();
        for record in reader.records() {
            if record.input_file_id == InputFileId::new(0) {
                fallback_rows_in_parts += 1;
            }
        }
    }
    assert_eq!(fallback_rows_in_parts, 6, "mixed spill keeps the records");

    // The audit — the Reduce view — accepts only the manifest's files:
    // the fallback file's records are fully excluded.
    let manifest = read_manifest(&fixture, &plan, &manifest_id).await;
    assert_ordinal_partition(&manifest);
    assert_eq!(manifest.scan_files.len(), 1);
    assert_eq!(manifest.scan_files[0].input_file_id, 0);
    let audited = audit_accepted_rows(&fixture, &plan, &manifest).await;
    let views: Vec<(u32, &TestFile, &[usize])> = vec![
        (1, &files[1], &[]),
        (2, &files[2], &[]),
        (3, &files[3], &[]),
    ];
    assert_eq!(audited, expected_rows(&views));

    // The final segments agree: neither the FileManifest nor any
    // locator references the fallback file.
    assert_ne!(segments.len(), 0, "no segments were produced");
    for segment in &segments {
        let bytes = fixture
            .state_store()
            .read_plain(&segment.key)
            .await
            .unwrap()
            .expect("segment persisted");
        let reader = read_segment_whole(
            &bytes,
            IndexGeneration::from_uuid(uuid::Uuid::parse_str(&plan.index_generation).unwrap()),
            SegmentId::from_uuid(uuid::Uuid::parse_str(&segment.segment_id).unwrap()),
        )
        .expect("the segment reads independently");
        let fallback_uri = plan.input_files[0].uri.clone();
        assert!(
            reader
                .file_manifest()
                .iter()
                .all(|entry| entry.uri != fallback_uri),
            "the fallback file is not in the segment manifest"
        );
        for chunk_index in 0..reader.chunk_directory().len() {
            let chunk = reader
                .read_chunk(ChunkId::new(
                    u32::try_from(chunk_index).expect("chunk count fits u32"),
                ))
                .unwrap();
            assert!(
                chunk.locators.iter().all(|(file_id, _)| {
                    reader.file_manifest()
                        [usize::try_from(file_id.get()).expect("file id fits usize")]
                    .uri != fallback_uri
                }),
                "no locator references the fallback file"
            );
        }
    }
}

/// Repeated attempts of one task stay distinct and exactly one — the
/// highest — completion record is accepted into the manifest.
#[tokio::test]
async fn duplicate_attempts_accept_the_highest_once() {
    let fixture = Fixture::new().await;
    let plan = persist_plan(&fixture, &[TestFile::uniform(6, &[6])], &[]).await;
    capture_and_train(&fixture, &plan).await;
    let task = MapTaskAssignment {
        task_id: 0,
        input_file_ids: vec![0],
    };
    run_map_worker(&fixture, &plan, task.clone(), 1, Arc::new(PassCheckpoint))
        .await
        .unwrap();
    run_map_worker(&fixture, &plan, task, 2, Arc::new(PassCheckpoint))
        .await
        .unwrap();
    assert_eq!(map_record_keys(&fixture, &plan, 0).await.len(), 2);

    let outcome = fixture
        .driver
        .resume(&default_tenant(), &plan.index_id, &plan.plan_id)
        .await
        .unwrap();
    let BuildState::Published {
        created: _,
        manifest_id,
        ..
    } = outcome.state
    else {
        panic!("expected completion: {outcome:?}")
    };
    let manifest = read_manifest(&fixture, &plan, &manifest_id).await;
    assert_eq!(
        manifest.tasks,
        vec![AcceptedTask {
            task_id: 0,
            attempt: 2
        }]
    );
    // Every referenced spill belongs to the winning attempt.
    for spill in &manifest.spills {
        assert!(spill.key.contains("from_task_0_2_"), "{}", spill.key);
    }
}

/// Parts uploaded without a completion record are orphans: the attempt
/// never happened, and recovery retries the task with a fresh attempt
/// whose keys never collide with the orphans.
#[tokio::test]
async fn parts_uploaded_without_a_record_retry_with_a_fresh_attempt() {
    let fixture = Fixture::new().await;
    let plan = persist_plan(&fixture, &[TestFile::uniform(6, &[6])], &[]).await;
    capture_and_train(&fixture, &plan).await;
    // Worker call sequence for one file and one row group: the file
    // gate, the row-group gate, then the gate before the record. Failing
    // from the third call uploads parts but never writes the record.
    let result = run_map_worker(
        &fixture,
        &plan,
        MapTaskAssignment {
            task_id: 0,
            input_file_ids: vec![0],
        },
        1,
        Arc::new(ScriptedCheckpoint {
            fail_from: 2,
            verdict: StageStop::Failed("boom".to_owned()),
            calls: AtomicU32::new(0),
        }),
    )
    .await
    .unwrap_err();
    assert!(matches!(result, StageStop::Failed(_)));
    assert_eq!(
        map_record_keys(&fixture, &plan, 0).await,
        Vec::<String>::new()
    );
    let staging = fixture
        .state_store()
        .list(&format!(
            "{}{}/",
            staging_root(&default_tenant()),
            plan.index_id
        ))
        .await
        .unwrap();
    assert!(
        staging.iter().any(|key| key.contains("from_task_0_1_")),
        "the orphan parts of the dead attempt exist"
    );

    let outcome = fixture
        .driver
        .resume(&default_tenant(), &plan.index_id, &plan.plan_id)
        .await
        .unwrap();
    let BuildState::Published {
        created: _,
        manifest_id,
        ..
    } = outcome.state
    else {
        panic!("expected completion: {outcome:?}")
    };
    let manifest = read_manifest(&fixture, &plan, &manifest_id).await;
    assert_eq!(manifest.tasks[0].attempt, 2);
    for spill in &manifest.spills {
        assert!(!spill.key.contains("from_task_0_1_"), "{}", spill.key);
    }
    // The orphan parts stay in place — durable staging is reclaimed by
    // policy, never by acceptance.
    let staging = fixture
        .state_store()
        .list(&format!(
            "{}{}/",
            staging_root(&default_tenant()),
            plan.index_id
        ))
        .await
        .unwrap();
    assert!(
        staging.iter().any(|key| key.contains("from_task_0_1_")),
        "orphans are not deleted"
    );
}

/// A task result persisted after the driver stopped recovering recovers
/// as an accepted task: the record is the authority.
#[tokio::test]
async fn a_record_persisted_without_a_return_recovers() {
    let fixture = Fixture::new().await;
    let plan = persist_plan(&fixture, &[TestFile::uniform(6, &[6])], &[]).await;
    capture_and_train(&fixture, &plan).await;
    run_map_worker(
        &fixture,
        &plan,
        MapTaskAssignment {
            task_id: 0,
            input_file_ids: vec![0],
        },
        1,
        Arc::new(PassCheckpoint),
    )
    .await
    .unwrap();

    let outcome = fixture
        .driver
        .resume(&default_tenant(), &plan.index_id, &plan.plan_id)
        .await
        .unwrap();
    let BuildState::Published {
        created: _,
        manifest_id,
        ..
    } = outcome.state
    else {
        panic!("expected completion: {outcome:?}")
    };
    let manifest = read_manifest(&fixture, &plan, &manifest_id).await;
    assert_eq!(
        manifest.tasks,
        vec![AcceptedTask {
            task_id: 0,
            attempt: 1
        }]
    );
    assert_eq!(map_record_keys(&fixture, &plan, 0).await.len(), 1);
}

/// A missing part behind a well-formed record refuses acceptance, and a
/// record whose indexed rows outrun its spill records is refused
/// structurally; both retry with a fresh attempt.
#[tokio::test]
async fn missing_spills_are_refused_and_retried() {
    let fixture = Fixture::new().await;
    let plan = persist_plan(&fixture, &[TestFile::uniform(6, &[6])], &[]).await;
    capture_and_train(&fixture, &plan).await;
    let (training_id, routing) = {
        let (_, training_id, routing) = accepted_training(&fixture, &plan).await;
        (training_id, routing)
    };
    // A structurally valid record whose part was never uploaded.
    let record = MapTaskRecord {
        schema_version: MAP_RECORD_SCHEMA_VERSION,
        index_id: plan.index_id.clone(),
        plan_id: plan.plan_id.clone(),
        index_generation: plan.index_generation.clone(),
        task_id: 0,
        attempt: 1,
        training_id: training_id.clone(),
        routing,
        files: vec![MapFileDecision {
            input_file_id: 0,
            indexed: true,
            indexed_rows: 1,
            fallback_reason: None,
        }],
        spills: vec![SpillDescriptor {
            key: spill_part_key(&default_tenant(), &plan.index_id, &plan.plan_id, 0, 1, 0, 0),
            target_ordinal: 0,
            part_id: 0,
            record_count: 1,
            crc32c: 0,
            length: 128,
        }],
        empty_ordinals: vec![1],
        rows_deleted: 0,
        rows_null: 0,
        rows_unencodable: 0,
        completed_at_unix: 1,
    };
    let bytes = serde_json::to_vec_pretty(&record).unwrap();
    fixture
        .state_store()
        .create_new(
            &map_record_key(&default_tenant(), &plan.index_id, &plan.plan_id, 0, 1),
            bytes,
        )
        .await
        .unwrap();

    let outcome = fixture
        .driver
        .resume(&default_tenant(), &plan.index_id, &plan.plan_id)
        .await
        .unwrap();
    let BuildState::Published {
        created: _,
        manifest_id,
        ..
    } = outcome.state
    else {
        panic!("expected a retried completion: {outcome:?}")
    };
    let manifest = read_manifest(&fixture, &plan, &manifest_id).await;
    assert_eq!(manifest.tasks[0].attempt, 2);
    for spill in &manifest.spills {
        assert!(spill.key.contains("from_task_0_2_"), "{}", spill.key);
    }
}

/// A corrupt accepted part refuses its record; the task retries with a
/// fresh attempt and the manifest binds only the new parts.
#[tokio::test]
async fn a_corrupt_part_refuses_its_record_and_retries() {
    let fixture = Fixture::new().await;
    let plan = persist_plan(&fixture, &[TestFile::uniform(6, &[6])], &[]).await;
    capture_and_train(&fixture, &plan).await;
    let success = run_map_worker(
        &fixture,
        &plan,
        MapTaskAssignment {
            task_id: 0,
            input_file_ids: vec![0],
        },
        1,
        Arc::new(PassCheckpoint),
    )
    .await
    .unwrap();
    let part_key = success.record.spills[0].key.clone();
    let mut corrupted = fixture
        .state_store()
        .read_plain(&part_key)
        .await
        .unwrap()
        .unwrap()
        .to_vec();
    let last = corrupted.len() - 1;
    corrupted[last] ^= 0x01;
    overwrite(&fixture.state_store(), &part_key, corrupted).await;

    let outcome = fixture
        .driver
        .resume(&default_tenant(), &plan.index_id, &plan.plan_id)
        .await
        .unwrap();
    let BuildState::Published {
        created: _,
        manifest_id,
        ..
    } = outcome.state
    else {
        panic!("expected a retried completion: {outcome:?}")
    };
    let manifest = read_manifest(&fixture, &plan, &manifest_id).await;
    assert_eq!(manifest.tasks[0].attempt, 2);
    for spill in &manifest.spills {
        assert!(!spill.key.contains("from_task_0_1_"), "{}", spill.key);
    }
}

/// A revision change stops the build at the first stage boundary a
/// resume enters, and the persisted late task record is refused:
/// nothing enters a manifest after invalidation.
#[tokio::test]
async fn revision_changes_stop_the_build_and_refuse_late_results() {
    let fixture = Fixture::new().await;
    let plan = persist_plan(&fixture, &[TestFile::uniform(6, &[6])], &[]).await;
    capture_and_train(&fixture, &plan).await;
    // A late, fully durable task result — persisted before the change.
    run_map_worker(
        &fixture,
        &plan,
        MapTaskAssignment {
            task_id: 0,
            input_file_ids: vec![0],
        },
        1,
        Arc::new(PassCheckpoint),
    )
    .await
    .unwrap();
    let mut changed = mount_spec();
    changed.cache_policy.metadata_ttl_seconds = 900;
    fixture
        .catalog
        .put_mount(&mount_path(), changed, 2)
        .await
        .unwrap();

    let outcome = fixture
        .driver
        .resume(&default_tenant(), &plan.index_id, &plan.plan_id)
        .await
        .unwrap();
    let BuildState::Invalidated { stage, .. } = outcome.state else {
        panic!("expected invalidation: {outcome:?}")
    };
    // The boundary a resume enters first is the training stage's gate —
    // the stage where the change was observed.
    assert_eq!(stage, "training");
    assert!(
        manifest_ids(&fixture, &plan).await.is_empty(),
        "a late result must not be accepted into a manifest"
    );
    assert_eq!(
        map_record_keys(&fixture, &plan, 0).await.len(),
        1,
        "the durable record stays; it is simply never accepted"
    );
}

/// A mid-scan revision change surfaces through the worker checkpoint
/// and stops the attempt before anything is persisted.
#[tokio::test]
async fn a_mid_map_invalidation_stops_the_worker() {
    let fixture = Fixture::new().await;
    let plan = persist_plan(&fixture, &[TestFile::uniform(6, &[6])], &[]).await;
    capture_and_train(&fixture, &plan).await;
    let result = run_map_worker(
        &fixture,
        &plan,
        MapTaskAssignment {
            task_id: 0,
            input_file_ids: vec![0],
        },
        1,
        Arc::new(ScriptedCheckpoint {
            fail_from: 1,
            verdict: StageStop::Invalidated(InvalidationReason::MountRevisionChanged {
                mount_path: "/finance/reports".to_owned(),
                planned: "planned".to_owned(),
                current: "current".to_owned(),
            }),
            calls: AtomicU32::new(0),
        }),
    )
    .await;
    assert!(matches!(result, Err(StageStop::Invalidated(_))));
    assert_eq!(
        map_record_keys(&fixture, &plan, 0).await,
        Vec::<String>::new()
    );
}

/// The frozen accepted manifest is protected: a task record that no
/// longer derives the manifest's content fails validation instead of
/// being re-derived, and the manifest is never replaced.
#[tokio::test]
async fn a_frozen_manifest_is_reused_and_protected() {
    let fixture = Fixture::new().await;
    let plan = persist_plan(&fixture, &[TestFile::uniform(6, &[6])], &[]).await;
    capture_and_train(&fixture, &plan).await;
    let first = fixture
        .driver
        .resume(&default_tenant(), &plan.index_id, &plan.plan_id)
        .await
        .unwrap();
    let BuildState::Published {
        created: _,
        manifest_id,
        ..
    } = first.state
    else {
        panic!("expected completion: {first:?}")
    };

    // Tamper with the winning record after the freeze.
    let key = map_record_key(&default_tenant(), &plan.index_id, &plan.plan_id, 0, 1);
    let bytes = fixture
        .state_store()
        .read_plain(&key)
        .await
        .unwrap()
        .unwrap();
    let mut record: MapTaskRecord = serde_json::from_slice(&bytes).unwrap();
    record.files[0].indexed_rows = 3;
    overwrite(
        &fixture.state_store(),
        &key,
        serde_json::to_vec_pretty(&record).unwrap(),
    )
    .await;

    let outcome = fixture
        .driver
        .resume(&default_tenant(), &plan.index_id, &plan.plan_id)
        .await
        .unwrap();
    let BuildState::Failed { reason, .. } = outcome.state else {
        panic!("expected a manifest validation failure: {outcome:?}")
    };
    assert!(reason.contains("manifest failed validation"), "{reason}");
    assert_eq!(
        manifest_ids(&fixture, &plan).await.len(),
        1,
        "the frozen manifest is not replaced"
    );
    let manifest = read_manifest(&fixture, &plan, &manifest_id).await;
    assert_eq!(manifest.manifest_id, manifest_id);
}

/// The task assignment is frozen before dispatch and reused verbatim:
/// a persisted assignment wins over the configured packing, and a
/// corrupt one fails the stage instead of being re-partitioned.
#[tokio::test]
async fn the_assignment_is_frozen_and_never_repartitioned() {
    // One file per task: the default rule would make fewer tasks.
    let config = DriverConfig {
        map_files_per_task: 1,
        ..DriverConfig::default()
    };
    let fixture = Fixture::with_config(config).await;
    let plan = persist_plan(
        &fixture,
        &[
            TestFile::uniform(4, &[4]),
            TestFile::uniform(4, &[4]),
            TestFile::uniform(4, &[4]),
        ],
        &[],
    )
    .await;
    capture_and_train(&fixture, &plan).await;
    // Persist a different, structurally valid assignment first.
    let (_, training_id, routing) = accepted_training(&fixture, &plan).await;
    let assignment = MapAssignment {
        schema_version: MAP_ASSIGNMENT_SCHEMA_VERSION,
        index_id: plan.index_id.clone(),
        plan_id: plan.plan_id.clone(),
        index_generation: plan.index_generation.clone(),
        rule: MAP_ASSIGNMENT_RULE.to_owned(),
        files_per_task: 3,
        tasks: vec![MapTaskAssignment {
            task_id: 0,
            input_file_ids: vec![0, 1, 2],
        }],
    };
    let _ = training_id;
    let _ = routing;
    let bytes = serde_json::to_vec_pretty(&assignment).unwrap();
    fixture
        .state_store()
        .create_new(
            &map_assignment_key(&default_tenant(), &plan.index_id, &plan.plan_id),
            bytes,
        )
        .await
        .unwrap();

    let outcome = fixture
        .driver
        .resume(&default_tenant(), &plan.index_id, &plan.plan_id)
        .await
        .unwrap();
    let BuildState::Published {
        created: _,
        manifest_id,
        ..
    } = outcome.state
    else {
        panic!("expected completion: {outcome:?}")
    };
    let manifest = read_manifest(&fixture, &plan, &manifest_id).await;
    assert_eq!(
        manifest.tasks,
        vec![AcceptedTask {
            task_id: 0,
            attempt: 1
        }],
        "the persisted assignment was reused, not re-partitioned"
    );

    // A corrupt assignment fails the stage on a fresh build (own key
    // prefix so the parquet objects do not collide with the first
    // plan's files).
    let plan = persist_plan_at(&fixture, "table/second", &[TestFile::uniform(4, &[4])], &[]).await;
    capture_and_train(&fixture, &plan).await;
    let mut corrupt = MapAssignment::compute(&plan, 1);
    corrupt.rule = "REPARTITIONED".to_owned();
    let bytes = serde_json::to_vec_pretty(&corrupt).unwrap();
    fixture
        .state_store()
        .create_new(
            &map_assignment_key(&default_tenant(), &plan.index_id, &plan.plan_id),
            bytes,
        )
        .await
        .unwrap();
    let outcome = fixture
        .driver
        .resume(&default_tenant(), &plan.index_id, &plan.plan_id)
        .await
        .unwrap();
    let BuildState::Failed { reason, .. } = outcome.state else {
        panic!("expected an assignment failure: {outcome:?}")
    };
    assert!(reason.contains("assignment"), "{reason}");
}

/// Data beyond the buffer and part budgets is processed with bounded
/// parts: each part stays within the byte budget and the union of the
/// parts still covers every eligible row exactly once.
#[tokio::test]
async fn over_budget_data_rotates_parts_and_stays_bounded() {
    let fixture = Fixture::new().await;
    let plan = persist_plan(&fixture, &[TestFile::uniform(12, &[12])], &[]).await;
    capture_and_train(&fixture, &plan).await;
    // The smallest legal part budget: header + one record + trailer.
    // Every part therefore carries exactly one record.
    let uri_len = u64::try_from("s3://fixture-bucket/table/data/part-0.parquet".len())
        .expect("uri length fits u64");
    let smallest = 108u64 + 8 + uri_len + u64::from(record_len(DIMENSION)) + 16;
    let success = {
        let (training, training_id, routing) = accepted_training(&fixture, &plan).await;
        let worker = MapWorker {
            plan: plan.clone(),
            source: fixture.source_store(),
            state: fixture.state_store(),
            training,
            training_id,
            routing,
            task: MapTaskAssignment {
                task_id: 0,
                input_file_ids: vec![0],
            },
            attempt: 1,
            budget: MapBudget {
                max_buffered_records: 2,
                max_part_bytes: smallest,
                max_inflight_uploads: 2,
                max_inflight_decode_bytes: 64 * 1024 * 1024,
                check_every_row_groups: 4,
            },
            checkpoint: Arc::new(PassCheckpoint),
        };
        worker.run().await.unwrap()
    };
    assert!(success.record.spills.len() > 1, "parts rotated");
    let mut total = 0u32;
    for spill in &success.record.spills {
        assert_eq!(spill.record_count, 1, "one record per rotated part");
        assert_eq!(spill.length, smallest, "the byte budget is exact");
        let bytes = fixture
            .state_store()
            .read_plain(&spill.key)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(u64::try_from(bytes.len()).unwrap(), smallest);
        total += spill.record_count;
    }
    assert_eq!(total, 12, "every eligible row was spilled");
}

// ------------------------------------------------------------------
// Stage 4: whole-generation validation and CAS publication (design
// §10–§11). The published meta, the original condition, the audit's
// identity compare, and the crash windows.

/// The full capture → publish chain over one pinned snapshot: the
/// published index meta exists, validates against the plan and the
/// frozen routing, and the intent/result records bind the exact
/// candidate.
#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn the_full_chain_publishes_a_validated_index_meta() {
    let fixture = Fixture::new().await;
    seed_searchable_table(
        &fixture,
        &[usable_row(0), usable_row(1), usable_row(2)],
        &[3],
    )
    .await;
    let captured = capture(&fixture).await;
    let outcome = fixture
        .driver
        .resume(
            &default_tenant(),
            &captured.record.index_id,
            &captured.record.plan_id,
        )
        .await
        .unwrap();
    let BuildState::Published { created: true, .. } = outcome.state else {
        panic!("expected a first publication: {outcome:?}")
    };

    // The meta exists, decodes, and validates against the plan and the
    // frozen routing.
    let plan = captured.record;
    let meta_bytes = meta_head_bytes(&fixture.state_store(), &default_tenant(), &plan.index_id)
        .await
        .unwrap()
        .expect("the index meta was published");
    let meta: IndexMeta = serde_json::from_slice(&meta_bytes).unwrap();
    let (_, _, routing) = accepted_training(&fixture, &plan).await;
    crate::meta::validate(
        &meta,
        &plan,
        Some((routing.num_clusters, routing.num_segments)),
    )
    .expect("the published meta validates");
    assert_eq!(meta.index_generation, plan.index_generation);
    assert_eq!(meta.binding.mount_path, "/finance/reports");
    assert_eq!(meta.binding.source_revision, plan.binding.source_revision);
    assert_eq!(
        meta.binding
            .snapshot
            .as_ref()
            .map(|snapshot| snapshot.id.clone()),
        plan.snapshot_id.map(|id| id.to_string())
    );
    assert_eq!(meta.query_config.dimension, plan.dimension);
    // The segments' footer hints match the objects' real trailers.
    for segment in &meta.segments {
        let trailer = fixture
            .state_store()
            .read_suffix(&segment.object_key, tarn_index::tidx::TRAILER_LEN)
            .await
            .unwrap();
        let tail = tarn_index::tidx::verify::parse_tail(
            &trailer,
            Some(segment.file_len.parse::<u64>().unwrap()),
        )
        .expect("the published trailer parses");
        assert_eq!(
            tail.footer_offset,
            segment.footer_offset.parse::<u64>().unwrap()
        );
        assert_eq!(tail.footer_len, segment.footer_len.parse::<u64>().unwrap());
    }

    // The intent and the result bind the exact candidate bytes.
    let intent: PublishIntent = serde_json::from_slice(
        &fixture
            .state_store()
            .read_plain(&publish_intent_key(
                &default_tenant(),
                &plan.index_id,
                &plan.plan_id,
            ))
            .await
            .unwrap()
            .expect("intent persisted"),
    )
    .unwrap();
    let result: PublishResult = serde_json::from_slice(
        &fixture
            .state_store()
            .read_plain(&publish_result_key(
                &default_tenant(),
                &plan.index_id,
                &plan.plan_id,
            ))
            .await
            .unwrap()
            .expect("result persisted"),
    )
    .unwrap();
    assert_eq!(intent.condition, PublishCondition::CreateNew);
    assert_eq!(result.condition, PublishCondition::CreateNew);
    assert_eq!(intent.candidate_len, meta_bytes.len() as u64);
    assert_eq!(
        intent.candidate_crc32c,
        tarn_index::crc32c::crc32c(&meta_bytes)
    );
    assert_eq!(result.candidate_crc32c, intent.candidate_crc32c);
}

/// A second build over the same mount publishes a replacement through
/// the token its plan captured: the first publication was a create,
/// the second a compare-and-swap replace.
#[tokio::test]
async fn a_replacement_publication_uses_the_captured_token() {
    let fixture = Fixture::new().await;
    seed_searchable_table(
        &fixture,
        &[usable_row(0), usable_row(1), usable_row(2)],
        &[3],
    )
    .await;
    let first = fixture
        .driver
        .run(&mount_path(), build_config())
        .await
        .unwrap();
    let BuildState::Published { created: true, .. } = first.state else {
        panic!("expected a first publication: {:?}", first.state)
    };
    let first_meta = meta_head_bytes(&fixture.state_store(), &default_tenant(), &first.index_id)
        .await
        .unwrap()
        .expect("meta published");
    assert_eq!(
        serde_json::from_slice::<IndexMeta>(&first_meta)
            .unwrap()
            .index_generation,
        first.index_generation
    );
    // The head the next build will capture: version 1, read before
    // anything replaces it.
    let chain = index_meta_versions_prefix(&default_tenant(), &first.index_id);
    let first_head = index_meta_head_from_keys(
        &default_tenant(),
        &first.index_id,
        &fixture.state_store().list(&chain).await.unwrap(),
    )
    .expect("the first publication creates version 1");
    assert_eq!(first_head, 1);

    let second = fixture
        .driver
        .run(&mount_path(), build_config())
        .await
        .unwrap();
    let BuildState::Published { created: false, .. } = second.state else {
        panic!("expected a replacement: {:?}", second.state)
    };
    let second_meta = meta_head_bytes(&fixture.state_store(), &default_tenant(), &second.index_id)
        .await
        .unwrap()
        .expect("meta replaced");
    assert_eq!(
        serde_json::from_slice::<IndexMeta>(&second_meta)
            .unwrap()
            .index_generation,
        second.index_generation
    );
    assert_ne!(first.index_generation, second.index_generation);
    // The second plan's intent carries the captured head (the first
    // meta's version), verbatim. Both builds share one index identity —
    // the same minted id, since the mount was never recreated.
    assert_eq!(first.index_id, second.index_id);
    let intent: PublishIntent = serde_json::from_slice(
        &fixture
            .state_store()
            .read_plain(&publish_intent_key(
                &default_tenant(),
                &second.index_id,
                &second.plan_id,
            ))
            .await
            .unwrap()
            .expect("second intent"),
    )
    .unwrap();
    let PublishCondition::Replace { base_version } = intent.condition else {
        panic!("expected a replace condition")
    };
    // The captured head is the first meta's version, verbatim.
    assert_eq!(first_head, base_version);
}

/// Two builds captured against the same pre-existing meta race: the
/// first to publish wins through the captured head, the loser ends
/// in conflict and never overwrites the winner — and a repeated
/// resume of the loser reports the unprovable history without
/// refreshing anything.
#[tokio::test]
async fn a_conflicting_build_preserves_the_winner() {
    let fixture = Fixture::new().await;

    let mut first =
        persist_plan_at(&fixture, "table/data-a", &[TestFile::uniform(6, &[6])], &[]).await;
    let mut second =
        persist_plan_at(&fixture, "table/data-b", &[TestFile::uniform(6, &[6])], &[]).await;
    // A pre-existing meta both plans capture as their replace condition —
    // seeded under the identity both fixture plans carry.
    let seeded = b"{\"seeded\":true}".as_slice();
    seed_meta(
        &fixture.state_store(),
        &default_tenant(),
        &first.index_id,
        1,
        seeded,
    )
    .await;
    for plan in [&mut first, &mut second] {
        plan.publish_condition = PublishCondition::Replace { base_version: 1 };
        let bytes = serde_json::to_vec(&*plan).unwrap();
        overwrite(
            &fixture.state_store(),
            &plan_key(&default_tenant(), &plan.index_id, &plan.plan_id),
            bytes,
        )
        .await;
    }

    let winner = fixture
        .driver
        .resume(&default_tenant(), &first.index_id, &first.plan_id)
        .await
        .unwrap();
    let BuildState::Published { created: false, .. } = winner.state else {
        panic!("expected the winner to replace the seeded meta: {winner:?}")
    };
    let winner_meta = meta_head_bytes(&fixture.state_store(), &default_tenant(), &first.index_id)
        .await
        .unwrap()
        .expect("winner meta");

    let loser = fixture
        .driver
        .resume(&default_tenant(), &second.index_id, &second.plan_id)
        .await
        .unwrap();
    let BuildState::PublishConflict = loser.state else {
        panic!("expected a conflict: {loser:?}")
    };
    // The winner's meta is untouched.
    assert_eq!(
        meta_head_bytes(&fixture.state_store(), &default_tenant(), &first.index_id)
            .await
            .unwrap()
            .expect("winner meta survives"),
        winner_meta
    );
    // The loser's intent carries its original token, never refreshed.
    let intent: PublishIntent = serde_json::from_slice(
        &fixture
            .state_store()
            .read_plain(&publish_intent_key(
                &default_tenant(),
                &second.index_id,
                &second.plan_id,
            ))
            .await
            .unwrap()
            .expect("loser intent"),
    )
    .unwrap();
    assert_eq!(
        intent.condition,
        PublishCondition::Replace { base_version: 1 }
    );
    // A repeated resume of the conflicted build cannot prove its
    // history — and preserves the winner all the same.
    let again = fixture
        .driver
        .resume(&default_tenant(), &second.index_id, &second.plan_id)
        .await
        .unwrap();
    let BuildState::PublishUnknown { .. } = again.state else {
        panic!("a repeated resume of a conflicted build cannot prove its history: {again:?}")
    };
    assert_eq!(
        meta_head_bytes(&fixture.state_store(), &default_tenant(), &first.index_id)
            .await
            .unwrap()
            .expect("winner meta survives the resume"),
        winner_meta
    );
}

/// A spill whose records duplicate one source row while omitting
/// another — every total intact — fails the exact source-row audit,
/// and the published meta is preserved untouched.
#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn the_audit_detects_a_duplicate_paired_with_an_omission() {
    let fixture = Fixture::new().await;
    let plan = persist_plan(&fixture, &[TestFile::uniform(6, &[6])], &[]).await;
    let outcome = fixture
        .driver
        .resume(&default_tenant(), &plan.index_id, &plan.plan_id)
        .await
        .unwrap();
    let BuildState::Published { manifest_id, .. } = outcome.state else {
        panic!("expected a published build: {outcome:?}")
    };
    let published_meta = meta_head_bytes(&fixture.state_store(), &default_tenant(), &plan.index_id)
        .await
        .unwrap()
        .expect("published meta");

    // Doctor one spill part: rename record 0's source row onto record
    // 1's identity — one duplicate, one omission, same count and
    // length. Rewrite the part, then keep the map record and the
    // accepted manifest consistent (they pin the part's checksum).
    let mut manifest = read_manifest(&fixture, &plan, &manifest_id).await;
    let target = manifest
        .spills
        .iter()
        .max_by_key(|spill| spill.record_count)
        .expect("the manifest names spill parts")
        .clone();
    let routing = manifest.routing.expect("trained manifest");
    let training_id = manifest.training_id.clone().expect("trained manifest");
    let binding = SpillBinding {
        index_generation: IndexGeneration::from_uuid(
            uuid::Uuid::parse_str(&plan.index_generation).unwrap(),
        ),
        training_id: TrainingId::from_uuid(uuid::Uuid::parse_str(&training_id).unwrap()),
        plan_id: PlanId::from_uuid(uuid::Uuid::parse_str(&plan.plan_id).unwrap()),
        target_ordinal: SegmentOrdinal::new(target.target_ordinal),
        dimension: plan.dimension,
        num_clusters: routing.num_clusters,
        num_segments: routing.num_segments,
    };
    let bytes = fixture
        .state_store()
        .read_plain(&target.key)
        .await
        .unwrap()
        .expect("part exists");
    let reader = SpillReader::open(&bytes, &binding, &SpillLimits::default()).unwrap();
    let input_files: Vec<tarn_index::spill::InputFile> = reader.input_files().to_vec();
    let mut records: Vec<tarn_index::spill::SpillRecord> = reader
        .records()
        .map(|view| tarn_index::spill::SpillRecord {
            global_cluster_id: GlobalClusterId::new(view.global_cluster_id.get()),
            input_file_id: InputFileId::new(view.input_file_id.get()),
            physical_row_offset: PhysicalRowOffset::new(view.physical_row_offset.get()),
            bias: view.bias,
            multiplier: view.multiplier,
            refine_scale: view.refine_scale,
            code: view.code.to_vec(),
            refine_code: view.refine_code.to_vec(),
        })
        .collect();
    assert!(records.len() >= 2, "the doctored part needs two records");
    records[0].physical_row_offset = PhysicalRowOffset::new(records[1].physical_row_offset.get());
    let mut writer =
        tarn_index::spill::SpillWriter::new(Vec::<u8>::new(), *reader.identity(), &input_files)
            .unwrap();
    for record in &records {
        writer.push(record).unwrap();
    }
    let (doctored, summary) = writer.finish().unwrap();
    overwrite(&fixture.state_store(), &target.key, doctored).await;
    // The rewritten part's CRC differs from the pinned descriptor.
    assert_ne!(summary.crc32c, target.crc32c);

    // Keep the map record and the manifest consistent with the new
    // bytes — every count and length still matches, only the checksum
    // moves, so the audit's identity compare is the only gate that
    // can catch the swap.
    let task_id = target.task_id;
    let attempt = target.attempt;
    let mut record: crate::map::MapTaskRecord = serde_json::from_slice(
        &fixture
            .state_store()
            .read_plain(&map_record_key(
                &default_tenant(),
                &plan.index_id,
                &plan.plan_id,
                task_id,
                attempt,
            ))
            .await
            .unwrap()
            .expect("map record"),
    )
    .unwrap();
    for spill in &mut record.spills {
        if spill.key == target.key {
            spill.crc32c = summary.crc32c;
        }
    }
    overwrite(
        &fixture.state_store(),
        &map_record_key(
            &default_tenant(),
            &plan.index_id,
            &plan.plan_id,
            task_id,
            attempt,
        ),
        serde_json::to_vec(&record).unwrap(),
    )
    .await;
    for spill in &mut manifest.spills {
        if spill.key == target.key {
            spill.crc32c = summary.crc32c;
        }
    }
    overwrite(
        &fixture.state_store(),
        &accepted_manifest_key(
            &default_tenant(),
            &plan.index_id,
            &plan.plan_id,
            &manifest_id,
        ),
        serde_json::to_vec(&manifest).unwrap(),
    )
    .await;

    let tampered = fixture
        .driver
        .resume(&default_tenant(), &plan.index_id, &plan.plan_id)
        .await
        .unwrap();
    let BuildState::Failed {
        stage: "validating",
        reason,
        ..
    } = tampered.state
    else {
        panic!("the identity audit must fail the build: {tampered:?}")
    };
    assert!(
        reason.contains("ordinal"),
        "the failure names the ordinal: {reason}"
    );
    // The published meta is preserved — validation never re-publishes
    // over a failed audit.
    assert_eq!(
        meta_head_bytes(&fixture.state_store(), &default_tenant(), &plan.index_id)
            .await
            .unwrap()
            .expect("meta preserved"),
        published_meta
    );
}

/// A corrupt segment object fails the validation stage's envelope
/// recheck on resume; the published meta stays exactly as it was.
#[tokio::test]
async fn a_corrupt_segment_fails_validation_and_preserves_the_meta() {
    let fixture = Fixture::new().await;
    let plan = persist_plan(&fixture, &[TestFile::uniform(6, &[6])], &[]).await;
    let outcome = fixture
        .driver
        .resume(&default_tenant(), &plan.index_id, &plan.plan_id)
        .await
        .unwrap();
    let BuildState::Published { segments, .. } = outcome.state else {
        panic!("expected a published build: {outcome:?}")
    };
    let published_meta = meta_head_bytes(&fixture.state_store(), &default_tenant(), &plan.index_id)
        .await
        .unwrap()
        .expect("published meta");
    let victim = segments.first().expect("at least one segment");
    let garbage = vec![0u8; usize::try_from(victim.length).expect("length fits usize")];
    fixture
        .state_store()
        .put(&victim.key, garbage)
        .await
        .unwrap();

    let tampered = fixture
        .driver
        .resume(&default_tenant(), &plan.index_id, &plan.plan_id)
        .await
        .unwrap();
    // The frozen output list's recovery verification (the reduce
    // stage) rechecks every named envelope, so the corruption fails
    // there; the build is failed either way and nothing is
    // re-published.
    let BuildState::Failed { stage, reason, .. } = tampered.state else {
        panic!("corruption must fail the resume: {tampered:?}")
    };
    assert_eq!(
        stage, "reduce",
        "corruption fails the frozen output recheck: {reason}"
    );
    assert_eq!(
        meta_head_bytes(&fixture.state_store(), &default_tenant(), &plan.index_id)
            .await
            .unwrap()
            .expect("meta preserved"),
        published_meta
    );
}

/// Swapping two segment objects — each a valid TIDX — fails the frozen
/// output list's record binding: the swapped object's trailer carries
/// the other segment's footer checksum, so the cheap recheck refuses it
/// before any identity comparison.
#[tokio::test]
async fn swapped_segment_bytes_fail_the_record_binding() {
    let fixture = Fixture::new().await;
    let plan = persist_plan(&fixture, &[TestFile::uniform(8, &[4, 4])], &[]).await;
    let outcome = fixture
        .driver
        .resume(&default_tenant(), &plan.index_id, &plan.plan_id)
        .await
        .unwrap();
    let BuildState::Published { segments, .. } = outcome.state else {
        panic!("expected a published build: {outcome:?}")
    };
    assert!(segments.len() >= 2, "the fixture produces two segments");
    let first = fixture
        .state_store()
        .read_plain(&segments[0].key)
        .await
        .unwrap()
        .expect("segment 0");
    let second = fixture
        .state_store()
        .read_plain(&segments[1].key)
        .await
        .unwrap()
        .expect("segment 1");
    fixture
        .state_store()
        .put(&segments[0].key, second)
        .await
        .unwrap();
    fixture
        .state_store()
        .put(&segments[1].key, first)
        .await
        .unwrap();

    let tampered = fixture
        .driver
        .resume(&default_tenant(), &plan.index_id, &plan.plan_id)
        .await
        .unwrap();
    let BuildState::Failed { stage, reason, .. } = tampered.state else {
        panic!("swapped identities must fail the resume: {tampered:?}")
    };
    assert_eq!(
        stage, "reduce",
        "the swapped bytes fail the record's footer checksum: {reason}"
    );
}

/// A Source revision change after publication invalidates the build:
/// the resume ends invalidated and never re-publishes.
#[tokio::test]
async fn a_revision_change_invalidates_the_resume() {
    let fixture = Fixture::new().await;
    let plan = persist_plan(&fixture, &[TestFile::uniform(6, &[6])], &[]).await;
    let outcome = fixture
        .driver
        .resume(&default_tenant(), &plan.index_id, &plan.plan_id)
        .await
        .unwrap();
    let BuildState::Published { .. } = outcome.state else {
        panic!("expected a published build: {outcome:?}")
    };
    let published_meta = meta_head_bytes(&fixture.state_store(), &default_tenant(), &plan.index_id)
        .await
        .unwrap()
        .expect("published meta");

    let mut changed = mount_spec();
    changed.cache_policy.metadata_ttl_seconds = 900;
    fixture
        .catalog
        .put_mount(&mount_path(), changed, unix_now())
        .await
        .unwrap();

    let resumed = fixture
        .driver
        .resume(&default_tenant(), &plan.index_id, &plan.plan_id)
        .await
        .unwrap();
    let BuildState::Invalidated { reason, .. } = resumed.state else {
        panic!("a revision change invalidates the resume: {resumed:?}")
    };
    assert!(
        matches!(reason, InvalidationReason::MountRevisionChanged { .. }),
        "{reason}"
    );
    assert_eq!(
        meta_head_bytes(&fixture.state_store(), &default_tenant(), &plan.index_id)
            .await
            .unwrap()
            .expect("meta preserved"),
        published_meta
    );
}

/// An empty pinned input publishes the null contract: no training, no
/// routing, no segments — with the coverage still explicit.
#[tokio::test]
async fn scan_only_publication_uses_the_null_contract() {
    let fixture = Fixture::new().await;
    let plan = persist_plan(&fixture, &[], &[]).await;
    let outcome = fixture
        .driver
        .resume(&default_tenant(), &plan.index_id, &plan.plan_id)
        .await
        .unwrap();
    let BuildState::Published {
        created: true,
        training_id: None,
        ..
    } = outcome.state
    else {
        panic!("expected a scan-only publication: {outcome:?}")
    };
    let meta: IndexMeta = serde_json::from_slice(
        &meta_head_bytes(&fixture.state_store(), &default_tenant(), &plan.index_id)
            .await
            .unwrap()
            .expect("published meta"),
    )
    .unwrap();
    assert!(meta.training.is_none());
    assert!(meta.cluster_routing.is_none());
    assert_eq!(meta.segments.len(), 0);
    assert_eq!(meta.indexed_files.len(), 0);
    assert_eq!(meta.scan_files.len(), 0);
    crate::meta::validate(&meta, &plan, None).expect("the null meta validates");
}

/// On a filesystem-backed store the crash windows are real: a result
/// record lost after a successful CAS reconciles as published on the
/// next resume, through the current meta's content.
#[tokio::test]
async fn a_lost_result_record_reconciles_as_published() {
    let root = std::env::temp_dir().join(format!(
        "tarn-publish-crash-{}",
        uuid::Uuid::new_v4().simple()
    ));
    let fixture = Fixture::new_fs(&root).await;
    let plan = persist_plan(&fixture, &[TestFile::uniform(6, &[6])], &[]).await;
    let outcome = fixture
        .driver
        .resume(&default_tenant(), &plan.index_id, &plan.plan_id)
        .await
        .unwrap();
    let BuildState::Published { created: true, .. } = outcome.state else {
        panic!("expected a first publication: {outcome:?}")
    };
    let published_meta = meta_head_bytes(&fixture.state_store(), &default_tenant(), &plan.index_id)
        .await
        .unwrap()
        .expect("published meta");

    // The crash: the result record never made it to disk.
    let result_path = root.join(publish_result_key(
        &default_tenant(),
        &plan.index_id,
        &plan.plan_id,
    ));
    std::fs::remove_file(&result_path).expect("the fs store keeps objects as files");

    let resumed = fixture
        .driver
        .resume(&default_tenant(), &plan.index_id, &plan.plan_id)
        .await
        .unwrap();
    let BuildState::Published { created: true, .. } = resumed.state else {
        panic!("the resume confirms through the current meta: {resumed:?}")
    };
    // The meta was never rewritten, and the result record is back.
    assert_eq!(
        meta_head_bytes(&fixture.state_store(), &default_tenant(), &plan.index_id)
            .await
            .unwrap()
            .expect("meta unchanged"),
        published_meta
    );
    assert!(result_path.exists(), "the result record is re-persisted");
    std::fs::remove_dir_all(&root).ok();
}

/// A build published, then superseded by a newer generation, with its
/// result record lost: the resume reports unknown — it cannot prove
/// its own history — and never overwrites the winner.
#[tokio::test]
async fn a_superseded_build_without_evidence_reports_unknown() {
    let root = std::env::temp_dir().join(format!(
        "tarn-publish-super-{}",
        uuid::Uuid::new_v4().simple()
    ));
    let fixture = Fixture::new_fs(&root).await;
    seed_searchable_table(
        &fixture,
        &[usable_row(0), usable_row(1), usable_row(2)],
        &[3],
    )
    .await;
    let first = persist_plan(&fixture, &[TestFile::uniform(6, &[6])], &[]).await;
    let outcome = fixture
        .driver
        .resume(&default_tenant(), &first.index_id, &first.plan_id)
        .await
        .unwrap();
    let BuildState::Published { created: true, .. } = outcome.state else {
        panic!("expected a first publication: {outcome:?}")
    };

    // The winner's result record is lost, then a newer build wins.
    std::fs::remove_file(root.join(publish_result_key(
        &default_tenant(),
        &first.index_id,
        &first.plan_id,
    )))
    .expect("result record is a file");
    let successor = fixture
        .driver
        .run(&mount_path(), build_config())
        .await
        .unwrap();
    let BuildState::Published { created: false, .. } = successor.state else {
        panic!("expected the successor to replace: {:?}", successor.state)
    };
    let winner_meta = meta_head_bytes(&fixture.state_store(), &default_tenant(), &first.index_id)
        .await
        .unwrap()
        .expect("successor meta");
    assert_eq!(
        serde_json::from_slice::<IndexMeta>(&winner_meta)
            .unwrap()
            .index_generation,
        successor.index_generation
    );

    let resumed = fixture
        .driver
        .resume(&default_tenant(), &first.index_id, &first.plan_id)
        .await
        .unwrap();
    let BuildState::PublishUnknown { detail } = resumed.state else {
        panic!("the superseded build cannot prove its history: {resumed:?}")
    };
    assert_ne!(detail, "");
    // The winner is preserved, byte for byte.
    assert_eq!(
        meta_head_bytes(&fixture.state_store(), &default_tenant(), &first.index_id)
            .await
            .unwrap()
            .expect("winner meta"),
        winner_meta
    );
    std::fs::remove_dir_all(&root).ok();
}

/// A superseded build whose result record survives keeps its own
/// history: the resume reports published — from the record, not from
/// the current meta — and still never touches the winner.
#[tokio::test]
async fn a_superseded_build_with_a_result_record_keeps_its_history() {
    let root = std::env::temp_dir().join(format!(
        "tarn-publish-history-{}",
        uuid::Uuid::new_v4().simple()
    ));
    let fixture = Fixture::new_fs(&root).await;
    seed_searchable_table(
        &fixture,
        &[usable_row(0), usable_row(1), usable_row(2)],
        &[3],
    )
    .await;
    let first = persist_plan(&fixture, &[TestFile::uniform(6, &[6])], &[]).await;
    let outcome = fixture
        .driver
        .resume(&default_tenant(), &first.index_id, &first.plan_id)
        .await
        .unwrap();
    let BuildState::Published { .. } = outcome.state else {
        panic!("expected a first publication: {outcome:?}")
    };

    let successor = fixture
        .driver
        .run(&mount_path(), build_config())
        .await
        .unwrap();
    let BuildState::Published { created: false, .. } = successor.state else {
        panic!("expected the successor to replace: {:?}", successor.state)
    };
    let winner_meta = meta_head_bytes(&fixture.state_store(), &default_tenant(), &first.index_id)
        .await
        .unwrap()
        .expect("successor meta");

    let resumed = fixture
        .driver
        .resume(&default_tenant(), &first.index_id, &first.plan_id)
        .await
        .unwrap();
    let BuildState::Published { created: true, .. } = resumed.state else {
        panic!("the result record proves the build's own history: {resumed:?}")
    };
    assert_eq!(
        meta_head_bytes(&fixture.state_store(), &default_tenant(), &first.index_id)
            .await
            .unwrap()
            .expect("winner meta"),
        winner_meta
    );
    std::fs::remove_dir_all(&root).ok();
}
