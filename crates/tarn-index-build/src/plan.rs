//! Persistent index build plans and their revision checks (index build
//! design §4, §4.1, §12).
//!
//! Stage 0 resolves the mount chain once through [`BuildResolver`],
//! pins every physical input into a [`BuildPlanRecord`], and persists it as
//! one immutable object under the index plane's prefix beside the catalog
//! (`_tarn/v1/tenants/<tenant>/staging/<index>/<plan>/plan.json`). The plan
//! is the build's fixed-input contract:
//!
//! - it carries no credentials and no storage configuration — recovery
//!   re-reads the current catalog records, requires both revisions to match
//!   the plan, and re-acquires access from those records through the
//!   process-wide data plane (§4). A `ram` Source is process-local memory,
//!   so only plans over durable Sources (`s3`, `fs`) survive a restart;
//! - recovery never re-resolves `current_snapshot`: a table that advanced
//!   past the pinned snapshot keeps building against the plan's inputs,
//!   because a snapshot advance is not a catalog revision change (§4.1);
//! - any revision change, deletion or delete-and-recreate of the bound
//!   Source/Mount invalidates the build; a catalog that cannot be read is
//!   neither valid nor invalidated — the gate refuses to answer (§4.1).
//!
//! The plan freezes what Stage 0 honestly owns: the binding, the pinned
//! table/snapshot/schema/file identities with stable `input_file_id`s, the
//! `RANGE_UNIFORM` routing parameters, the algorithm seed and resource
//! budgets, and the publication condition captured from the index-meta key.
//! Preprocessing, zero-vector and transform vocabulary freeze into the
//! training artifact in Stage 1; Map task assignment lands with the Map
//! stage. This module is the phase-2 recovery contract's first slice:
//! capture, persistence, load validation and the revision gate.

// Stage-0 planning and recovery are the first durable build slice. Later
// Map/Reduce drivers consume these public library contracts.

use serde::{Deserialize, Serialize};
use tarn_catalog::repository::{Catalog, RepoError, SourceEntity};
use tarn_core::mount::{DistanceMetric, MountPath};
use tarn_core::schema::{FieldId, Schema};
use tarn_format_iceberg::TableSnapshot;
use tarn_index::identity::{IndexGeneration, PlanId};
use tarn_index::plan::{BITS_PER_DIM, sum_plan_rows};
use tarn_index::routing::{ClusterRouting, RANGE_UNIFORM, ROUTING_VERSION};
use tarn_storage::data_plane::DataPlane;
use tarn_storage::opendal::{ObjectStore, StoreError};

use crate::resolve::{BuildResolveError, BuildResolver, ResolvedBuild};

/// Plan record schema version. Changing the layout changes the version.
pub const PLAN_SCHEMA_VERSION: u32 = 3;

/// The index plane's per-tenant prefixes in the shared Tarn-owned storage,
/// and the published-meta key the plan's CAS condition targets (TIDX design
/// §9.4). Both live in `tarn-index::meta` so the query side derives the same
/// key; the build workspace composes from [`staging_prefix`].
pub use tarn_index::meta::{
    index_meta_head_from_keys, index_meta_versions_prefix, indexes_prefix, staging_root,
};

/// Root of one build's staging workspace: every intermediate artifact of the
/// build — the plan, the stage records and the spill parts — lives under it.
/// Nothing a published meta chain references, so the whole workspace is
/// reclaimable by age once the build is over.
#[must_use]
pub fn staging_prefix(tenant: &str, index_id: &str, plan_id: &str) -> String {
    format!("{}{index_id}/{plan_id}/", staging_root(tenant))
}

/// Object key of one build's immutable plan.
#[must_use]
pub fn plan_key(tenant: &str, index_id: &str, plan_id: &str) -> String {
    format!("{}plan.json", staging_prefix(tenant, index_id, plan_id))
}

/// The build's configuration beyond the pinned inputs (index build design
/// §4): frozen routing parameters, algorithm seed and resource budgets.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct IndexBuildConfig {
    /// Frozen global cluster count `K`. Explicit for now: the default
    /// heuristic needs accepted samples (Stage 1), so the single-process
    /// plan freezes explicit values instead of pretending to sample.
    pub num_clusters: u32,
    /// Frozen logical partition count `S`, `1 <= S <= K`.
    pub num_segments: u32,
    /// Seed for rotation generation and any sampling/training randomness.
    pub training_seed: u64,
    /// `T_seg`, the segment byte target — a capacity estimate, never a hard
    /// limit on segment or reducer memory.
    pub segment_target_bytes: u64,
    /// `S_max`, the configured upper bound on logical partitions.
    pub max_segments: u32,
    /// `P_target`, the chunk payload target.
    pub chunk_payload_target_bytes: u64,
}

/// The plan's binding to the catalog records it was resolved from: names,
/// paths and the two revisions every later stage re-verifies (§4.1).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct PlanBinding {
    pub mount_path: String,
    pub mount_revision: String,
    pub source_name: String,
    pub source_revision: String,
}

/// One data file pinned into the plan under its stable `input_file_id`
/// (design §2: the plan-relative id spill records carry; it is not a
/// segment-local `FileManifest` index).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct PlanInputFile {
    pub input_file_id: u32,
    /// The file's URI as written in table metadata — the exact string
    /// position-delete entries reference.
    pub uri: String,
    /// The storage key the data plane reads the object from.
    pub path: String,
    pub file_size_in_bytes: u64,
    /// Physical row count; the plan's `n_plan` sums these.
    pub record_count: u64,
    /// The snapshot sequence the file belongs to; delete application uses it.
    pub sequence_number: i64,
}

/// One supported position-delete file pinned into the plan, with the
/// sequence information delete application needs. Equality deletes never
/// reach a plan: capture refuses them explicitly (design §5).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct PlanDeleteFile {
    /// The storage key of the delete file.
    pub path: String,
    pub file_size_in_bytes: u64,
    pub record_count: u64,
    /// The snapshot sequence the delete file belongs to; it applies only to
    /// data files with a lower sequence number (Iceberg v2).
    pub sequence_number: i64,
}

/// The frozen `K -> S` routing parameters and their vocabulary version.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct PlanRouting {
    pub version: u16,
    pub strategy: String,
    pub num_clusters: u32,
    pub num_segments: u32,
}

/// The publication precondition captured at build start (TIDX design
/// §9.4): the meta-chain head a successful publication must extend, or the
/// explicit first-publication "chain is empty" condition.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum PublishCondition {
    /// First publication: create meta version 1 on an empty chain.
    CreateNew,
    /// The chain head is `base_version`; publication creates exactly
    /// `base_version + 1`. Never refreshed: a conflict is a verdict, not a
    /// reason to re-derive the condition.
    Replace { base_version: u64 },
}

/// The persisted build plan (index build design §4): one immutable JSON
/// object. It deliberately has no field that could carry credentials or a
/// storage configuration — recovery always re-derives access from the
/// current catalog records.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BuildPlanRecord {
    pub schema_version: u32,
    /// The tenant subtree every stage's keys hang under. Recovery re-derives
    /// every key from the record, so the tenant travels with the plan.
    pub tenant: String,
    /// This plan's identity; spill headers and accepted manifests carry it.
    pub plan_id: String,
    /// The generation this build will publish.
    pub index_generation: String,
    /// The stable logical index identity: the mount's engine-minted,
    /// write-once system binding (a `UUIDv7` string).
    pub index_id: String,
    pub binding: PlanBinding,
    /// The table root (the mount's subpath) and the exact metadata document
    /// the pinned snapshot was read from. Metadata documents are immutable,
    /// so this pins the table state without re-resolving anything.
    pub table_root: String,
    pub metadata_location: String,
    /// The pinned snapshot; `None` when the table had never been written.
    pub snapshot_id: Option<i64>,
    /// The schema as resolved at plan time, keyed by stable field ids.
    pub schema: Schema,
    pub vector_column: String,
    pub vector_field_id: FieldId,
    /// The declared query dimension of the vector column.
    pub dimension: u32,
    /// The logical metric declared by the mount.
    pub metric: DistanceMetric,
    /// One bit per dimension (`RaBitQ`), frozen by the first implementation.
    pub bits_per_dim: u8,
    pub routing: PlanRouting,
    pub config: IndexBuildConfig,
    /// `N_plan`: the overflow-checked sum of the pinned files' physical row
    /// counts — a capacity input, not a promise of indexed rows.
    pub n_plan: u64,
    pub input_files: Vec<PlanInputFile>,
    pub position_deletes: Vec<PlanDeleteFile>,
    pub publish_condition: PublishCondition,
}

impl BuildPlanRecord {
    /// Structural self-checks a loaded plan must pass before any stage
    /// consumes it: identity shapes, the routing vocabulary, the
    /// `input_file_id` mapping and the pinned vector identity.
    ///
    /// # Errors
    /// A description of the first violated invariant.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != PLAN_SCHEMA_VERSION {
            return Err(format!(
                "plan schema version {} is not supported",
                self.schema_version
            ));
        }
        if tarn_catalog::layout::TenantId::new(&self.tenant).is_err() {
            return Err("tenant is not a valid path-segment id".to_owned());
        }
        for (what, id) in [
            ("index_id", &self.index_id),
            ("plan_id", &self.plan_id),
            ("index_generation", &self.index_generation),
        ] {
            uuid::Uuid::parse_str(id).map_err(|_| format!("{what} is not a UUID"))?;
        }
        if self.index_id.is_empty() || self.binding.mount_path.is_empty() {
            return Err("index identity or mount path is empty".to_owned());
        }
        if self.metadata_location.is_empty() {
            return Err("the pinned metadata location is empty".to_owned());
        }
        if self.routing.version != ROUTING_VERSION || self.routing.strategy != RANGE_UNIFORM {
            return Err(format!(
                "routing vocabulary {:?} v{} is not {RANGE_UNIFORM} v{ROUTING_VERSION}",
                self.routing.strategy, self.routing.version
            ));
        }
        ClusterRouting::new(self.routing.num_clusters, self.routing.num_segments)
            .map_err(|err| format!("routing is invalid: {err}"))?;
        if self.config.num_clusters != self.routing.num_clusters
            || self.config.num_segments != self.routing.num_segments
        {
            return Err("routing and configuration disagree on K/S".to_owned());
        }
        if self.config.segment_target_bytes == 0
            || self.config.chunk_payload_target_bytes == 0
            || self.config.max_segments == 0
        {
            return Err("resource budgets must be positive".to_owned());
        }
        if self.bits_per_dim != BITS_PER_DIM {
            return Err(format!(
                "bits_per_dim {} is not {BITS_PER_DIM}",
                self.bits_per_dim
            ));
        }
        let mut ids: Vec<u32> = self
            .input_files
            .iter()
            .map(|file| file.input_file_id)
            .collect();
        ids.sort_unstable();
        ids.dedup();
        let mapping_ok = ids.len() == self.input_files.len()
            && ids.iter().zip(0u32..).all(|(id, expected)| *id == expected);
        if !mapping_ok {
            return Err("input_file_id values are not exactly 0..n".to_owned());
        }
        let row_sum = sum_plan_rows(self.input_files.iter().map(|file| file.record_count))
            .map_err(|err| err.to_string())?;
        if row_sum != self.n_plan {
            return Err("n_plan does not equal the pinned files' row sum".to_owned());
        }
        let field = self
            .schema
            .field_by_name(&self.vector_column)
            .ok_or_else(|| {
                format!(
                    "vector column `{}` is not in the pinned schema",
                    self.vector_column
                )
            })?;
        if field.id != self.vector_field_id {
            return Err(format!(
                "vector_field_id {} does not match the pinned schema's field id {}",
                self.vector_field_id.0, field.id.0
            ));
        }
        Ok(())
    }
}

/// Failures of plan capture, loading and recovery. Catalog/store faults
/// surface as `Store`/`Repo` — the revision gate maps them to "uncertain",
/// never to a verdict.
#[derive(Debug, thiserror::Error)]
pub enum PlanError {
    #[error("mount {0} is not registered; nothing to plan")]
    MountMissing(String),
    #[error("source {0} is not registered; the mount cannot be resolved")]
    SourceMissing(String),
    #[error("the mount cannot serve index builds: {0}")]
    InvalidMount(String),
    #[error("table cannot be indexed: {0}")]
    Unsupported(String),
    #[error("no table metadata found under `{0}`")]
    TableNotFound(String),
    #[error("table metadata is corrupt: {0}")]
    CorruptTable(String),
    #[error("invalid build configuration: {0}")]
    InvalidConfig(String),
    #[error("capacity arithmetic overflow: {0}")]
    Overflow(String),
    #[error("an index plan already exists at `{0}`")]
    PlanExists(String),
    #[error("build plan `{0}` is missing")]
    PlanMissing(String),
    #[error("build plan at `{key}` is invalid: {detail}")]
    Corrupt { key: String, detail: String },
    #[error("build plan could not be encoded: {0}")]
    Encode(String),
    #[error(transparent)]
    Store(#[from] StoreError),
    #[error(transparent)]
    Repo(#[from] RepoError),
}

/// Why a plan no longer matches the live catalog (design §4.1): any
/// revision change, deletion or delete-and-recreate ends the build as
/// `invalidated`. Identical-spec no-op PUTs keep the same revision and do
/// not appear here.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum InvalidationReason {
    #[error("mount {mount_path} is missing")]
    MountMissing { mount_path: String },
    #[error("mount {mount_path} revision changed: planned {planned}, current {current}")]
    MountRevisionChanged {
        mount_path: String,
        planned: String,
        current: String,
    },
    #[error("mount {mount_path} no longer names source {source_name}")]
    SourceUnbound {
        mount_path: String,
        source_name: String,
    },
    #[error("source {name} is missing")]
    SourceMissing { name: String },
    #[error("source {name} revision changed: planned {planned}, current {current}")]
    SourceRevisionChanged {
        name: String,
        planned: String,
        current: String,
    },
}

/// The §4.1 revision gate's verdict over the authoritative catalog records.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PlanValidity {
    /// Both live records match the plan's names/paths and revisions.
    Valid,
    /// The build must end `invalidated` (design §4.1): stop dispatching,
    /// refuse late outputs, never publish.
    Invalidated(InvalidationReason),
}

/// The §4.1 revision gate's answer. The enclosing `Result` carries the
/// third outcome: a catalog read that failed, which is neither a match
/// nor a proven invalidation, so the gate refuses to answer.
enum BindingCheck {
    /// Both live records match the plan's names/paths and revisions.
    Valid(CurrentRecords),
    /// The plan provably no longer binds: the build must stop.
    Invalidated(InvalidationReason),
}

/// A recovered build: the pinned plan plus access re-acquired from the
/// current Source record after the revision gate passed (design §4 — no
/// stored handle or credentials are ever reused).
#[derive(Clone)]
pub struct RecoveredBuild {
    pub plan: BuildPlanRecord,
    /// The process data plane's operator for the current Source
    /// configuration — access re-acquired from the current record, never
    /// restored from the plan.
    pub store: ObjectStore,
}

/// The recovery outcome: either the build continues against the pinned
/// inputs, or it must end `invalidated` (§4.1). Catalog and store faults
/// are `Err` — "cannot read" is neither valid nor invalidated.
#[derive(Clone)]
pub enum Recovery {
    Ready(Box<RecoveredBuild>),
    Invalidated(InvalidationReason),
}

impl std::fmt::Debug for Recovery {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            // The store handle has no Debug form; the plan identity says
            // which build recovered.
            Self::Ready(build) => f.debug_tuple("Ready").field(&build.plan.plan_id).finish(),
            Self::Invalidated(reason) => f.debug_tuple("Invalidated").field(reason).finish(),
        }
    }
}

/// A freshly persisted plan plus the keys later stages need.
#[derive(Clone, Debug)]
pub struct CapturedPlan {
    pub record: BuildPlanRecord,
    pub plan_key: String,
    /// The index meta chain prefix the captured condition targets.
    pub index_meta_versions: String,
}

/// The live catalog records matching a plan's binding, returned when the
/// §4.1 gate passes so recovery can re-acquire access from them.
struct CurrentRecords {
    source: SourceEntity,
}

/// Stage-0 planning and plan recovery over one catalog (index build design
/// §4). Plans persist as immutable objects in the catalog's shared
/// Tarn-owned store; access always re-derives from current records.
pub struct IndexBuildService<R> {
    catalog: Catalog,
    resolver: R,
    data_plane: DataPlane,
}

impl<R: BuildResolver> IndexBuildService<R> {
    /// Compose over the process's one data plane. Recovery re-acquires Source
    /// access through this plane, so it must be the plane the resolver (and
    /// every other service) reads the Source with: a `ram` Source is
    /// process-local memory, and a private plane would hand recovery an
    /// empty store that capture never wrote.
    #[must_use]
    pub fn new(catalog: Catalog, resolver: R, data_plane: DataPlane) -> Self {
        Self {
            catalog,
            resolver,
            data_plane,
        }
    }

    /// Stage 0 (index build design §4): resolve the mount chain once, pin
    /// every physical input, and persist the immutable plan under a fresh
    /// plan id. The publication condition is captured from the index-meta
    /// key before any build work starts (TIDX design §9.4.1).
    ///
    /// # Errors
    /// Request-level failures (missing mount or Source, a format without an
    /// index reader), observed table failures — including equality deletes,
    /// which are refused explicitly instead of silently ignored — an
    /// invalid configuration, and catalog or store faults. A plan already
    /// persisted under the minted key fails with [`PlanError::PlanExists`].
    pub async fn capture_plan(
        &self,
        path: &MountPath,
        config: IndexBuildConfig,
    ) -> Result<CapturedPlan, PlanError> {
        validate_config(&config)?;
        let ResolvedBuild {
            mount,
            source,
            snapshot,
        } = self
            .resolver
            .resolve_build(path)
            .await
            .map_err(|err| map_resolution_error(err, path))?;

        let vector_field = snapshot
            .schema
            .field_by_name(&mount.spec.vector_schema.column)
            .ok_or_else(|| {
                PlanError::InvalidMount(format!(
                    "vector column `{}` is not in the table schema",
                    mount.spec.vector_schema.column
                ))
            })?;
        let input_files = plan_input_files(&snapshot)?;
        let position_deletes = plan_delete_files(&snapshot);
        let n_plan = sum_plan_rows(input_files.iter().map(|file| file.record_count))
            .map_err(|err| PlanError::Overflow(err.to_string()))?;

        // The tenant and the engine-minted index identity, both carried by
        // the resolved mount. The id was minted once at the mount's first
        // creation and is write-once, so delete-and-recreate of the mount —
        // which invalidates the build through the revision gate regardless —
        // can never publish into this index again.
        let tenant = mount.tenant.clone();
        let index_id = mount.index_id.clone();
        let meta_versions = index_meta_versions_prefix(&tenant, &index_id);
        let keys = self.catalog.store().list(&meta_versions).await?;
        let publish_condition = match index_meta_head_from_keys(&tenant, &index_id, &keys) {
            Some(base_version) => PublishCondition::Replace { base_version },
            None => PublishCondition::CreateNew,
        };

        let plan_id = PlanId::generate();
        let record = BuildPlanRecord {
            schema_version: PLAN_SCHEMA_VERSION,
            tenant: tenant.clone(),
            plan_id: plan_id.to_string(),
            index_generation: IndexGeneration::generate().to_string(),
            index_id: index_id.clone(),
            binding: PlanBinding {
                mount_path: path.as_str().to_owned(),
                mount_revision: mount.revision.clone(),
                source_name: source.name.to_string(),
                source_revision: source.revision.clone(),
            },
            table_root: mount.spec.subpath.clone(),
            metadata_location: snapshot.metadata_location.clone(),
            snapshot_id: snapshot.snapshot_id,
            schema: snapshot.schema.clone(),
            vector_column: mount.spec.vector_schema.column.clone(),
            vector_field_id: vector_field.id,
            dimension: mount.spec.vector_schema.dimension,
            metric: mount.spec.vector_schema.metric,
            bits_per_dim: BITS_PER_DIM,
            routing: PlanRouting {
                version: ROUTING_VERSION,
                strategy: RANGE_UNIFORM.to_owned(),
                num_clusters: config.num_clusters,
                num_segments: config.num_segments,
            },
            config,
            n_plan,
            input_files,
            position_deletes,
            publish_condition,
        };
        record.validate().map_err(PlanError::Encode)?;

        let plan_id = plan_id.to_string();
        let key = plan_key(&tenant, &index_id, &plan_id);
        let bytes =
            serde_json::to_vec(&record).map_err(|err| PlanError::Encode(err.to_string()))?;
        match self.catalog.store().create_new(&key, &bytes).await {
            Ok(()) => {}
            // The plan id is fresh, so a conflict means the key exists
            // through some other means; refuse instead of overwriting.
            Err(StoreError::ConditionNotMatch) => return Err(PlanError::PlanExists(key)),
            Err(err) => return Err(PlanError::Store(err)),
        }
        Ok(CapturedPlan {
            record,
            plan_key: key,
            index_meta_versions: meta_versions,
        })
    }

    /// Read a persisted plan object and validate it structurally. Reusable
    /// by later stages that need the pinned inputs without the revision
    /// gate (the gate itself never skips it).
    ///
    /// # Errors
    /// [`PlanError::PlanMissing`] when no plan is persisted under the key,
    /// [`PlanError::Corrupt`] for undecodable or structurally invalid
    /// records, and store faults.
    pub async fn load_plan(
        &self,
        tenant: &str,
        index_id: &str,
        plan_id: &str,
    ) -> Result<BuildPlanRecord, PlanError> {
        let key = plan_key(tenant, index_id, plan_id);
        let Some(bytes) = self.catalog.store().read_plain(&key).await? else {
            return Err(PlanError::PlanMissing(key));
        };
        let plan: BuildPlanRecord =
            serde_json::from_slice(&bytes).map_err(|err| PlanError::Corrupt {
                key: key.clone(),
                detail: err.to_string(),
            })?;
        for (field, stored, requested) in [
            ("index_id", &plan.index_id, index_id),
            ("plan_id", &plan.plan_id, plan_id),
        ] {
            if stored != requested {
                return Err(PlanError::Corrupt {
                    key: key.clone(),
                    detail: format!(
                        "record claims {field} `{stored}` but is stored under `{requested}`"
                    ),
                });
            }
        }
        plan.validate().map_err(|detail| PlanError::Corrupt {
            key: key.clone(),
            detail,
        })?;
        Ok(plan)
    }

    /// The §4.1 revision gate: read the current Mount and Source records
    /// from the authoritative catalog store and compare names, paths and
    /// revisions against the plan. Reusable at every stage boundary and
    /// before publication. The gate never uses cached specs or stale
    /// catalogs as evidence.
    ///
    /// # Errors
    /// Catalog or store faults: "cannot read" is neither a match nor a
    /// proven invalidation (design §4.1), so the gate refuses to answer.
    pub async fn check_validity(&self, plan: &BuildPlanRecord) -> Result<PlanValidity, PlanError> {
        Ok(match self.current_binding(plan).await? {
            BindingCheck::Valid(_) => PlanValidity::Valid,
            BindingCheck::Invalidated(reason) => PlanValidity::Invalidated(reason),
        })
    }

    /// Load a plan and either re-acquire access under the revision gate or
    /// report the invalidation. The recovered build's inputs are exactly
    /// the plan's pinned ones: recovery does not re-resolve
    /// `current_snapshot`, so a table that advanced past the pinned
    /// snapshot keeps building against the plan (§4.1).
    ///
    /// # Errors
    /// Missing or invalid plan objects, and catalog/store faults — the
    /// gate's "uncertain" category, never a verdict.
    pub async fn recover(
        &self,
        tenant: &str,
        index_id: &str,
        plan_id: &str,
    ) -> Result<Recovery, PlanError> {
        let plan = self.load_plan(tenant, index_id, plan_id).await?;
        let records = match self.current_binding(&plan).await? {
            BindingCheck::Valid(records) => records,
            BindingCheck::Invalidated(reason) => return Ok(Recovery::Invalidated(reason)),
        };
        // Re-acquire access from the current record (design §4): the plan
        // carries no storage configuration, so the operator is resolved from
        // what the catalog reports now, through the shared data plane.
        let store = self.data_plane.store(&records.source.spec)?;
        Ok(Recovery::Ready(Box::new(RecoveredBuild { plan, store })))
    }

    /// Compare the plan's binding against fresh reads of both live records.
    /// [`BindingCheck::Valid`] is the §4.1 "both match" row;
    /// [`BindingCheck::Invalidated`] is the "invalidated" row; store/catalog
    /// faults propagate as `Err(PlanError)` — the "retry or fail, never skip
    /// the gate" row.
    async fn current_binding(&self, plan: &BuildPlanRecord) -> Result<BindingCheck, PlanError> {
        let path =
            MountPath::new(plan.binding.mount_path.clone()).map_err(|_| PlanError::Corrupt {
                key: plan_key(&plan.tenant, &plan.index_id, &plan.plan_id),
                detail: format!(
                    "`{}` is not a canonical mount path",
                    plan.binding.mount_path
                ),
            })?;
        // One snapshot for both records: the gate compares the plan's
        // binding against a single committed catalog version, so the mount
        // and Source can never disagree with each other mid-check.
        let catalog = self.catalog.snapshot().await.map_err(PlanError::from)?;
        let Some((_, mount_entry)) = catalog.mounts.get_key_value(path.as_str()) else {
            return Ok(BindingCheck::Invalidated(
                InvalidationReason::MountMissing {
                    mount_path: plan.binding.mount_path.clone(),
                },
            ));
        };
        let mount = tarn_catalog::repository::mount_from_snapshot(
            &self.catalog.tenant(),
            &path,
            mount_entry,
        );
        if mount.revision != plan.binding.mount_revision {
            return Ok(BindingCheck::Invalidated(
                InvalidationReason::MountRevisionChanged {
                    mount_path: plan.binding.mount_path.clone(),
                    planned: plan.binding.mount_revision.clone(),
                    current: mount.revision,
                },
            ));
        }
        // The revision comparison already covers re-binding, but the name
        // identity is the gate's contract, not an inference.
        if mount.spec.source.to_string() != plan.binding.source_name {
            return Ok(BindingCheck::Invalidated(
                InvalidationReason::SourceUnbound {
                    mount_path: plan.binding.mount_path.clone(),
                    source_name: plan.binding.source_name.clone(),
                },
            ));
        }
        let name = tarn_core::source::SourceName::new(&plan.binding.source_name).map_err(|_| {
            PlanError::Corrupt {
                key: plan_key(&plan.tenant, &plan.index_id, &plan.plan_id),
                detail: format!("`{}` is not a valid source name", plan.binding.source_name),
            }
        })?;
        let Some((_, source_entry)) = catalog.sources.get_key_value(name.as_str()) else {
            return Ok(BindingCheck::Invalidated(
                InvalidationReason::SourceMissing {
                    name: plan.binding.source_name.clone(),
                },
            ));
        };
        let source = tarn_catalog::repository::source_from_snapshot(&name, source_entry);
        if source.revision != plan.binding.source_revision {
            return Ok(BindingCheck::Invalidated(
                InvalidationReason::SourceRevisionChanged {
                    name: plan.binding.source_name.clone(),
                    planned: plan.binding.source_revision.clone(),
                    current: source.revision,
                },
            ));
        }
        Ok(BindingCheck::Valid(CurrentRecords { source }))
    }
}

/// Pin the snapshot's data files in deterministic `input_file_id` order:
/// the same snapshot always plans the same ids.
///
/// # Errors
/// A snapshot listing one data file URI twice is a corrupt reference —
/// every row would appear under two locators.
fn plan_input_files(snapshot: &TableSnapshot) -> Result<Vec<PlanInputFile>, PlanError> {
    let mut files = snapshot.data_files.clone();
    files.sort_by(|a, b| a.uri.cmp(&b.uri));
    let mut input_files = Vec::with_capacity(files.len());
    for (index, file) in files.iter().enumerate() {
        if index > 0 && files[index - 1].uri == file.uri {
            return Err(PlanError::CorruptTable(format!(
                "snapshot lists data file `{}` more than once",
                file.uri
            )));
        }
        let input_file_id =
            u32::try_from(index).map_err(|_| PlanError::Overflow("input file count".to_owned()))?;
        input_files.push(PlanInputFile {
            input_file_id,
            uri: file.uri.clone(),
            path: file.path.clone(),
            file_size_in_bytes: file.file_size_in_bytes,
            record_count: file.record_count,
            sequence_number: file.sequence_number,
        });
    }
    Ok(input_files)
}

/// Pin the snapshot's position-delete files in deterministic order.
fn plan_delete_files(snapshot: &TableSnapshot) -> Vec<PlanDeleteFile> {
    let mut deletes = snapshot.position_deletes.clone();
    deletes.sort_by(|a, b| (&a.path, a.sequence_number).cmp(&(&b.path, b.sequence_number)));
    deletes
        .into_iter()
        .map(|file| PlanDeleteFile {
            path: file.path,
            file_size_in_bytes: file.file_size_in_bytes,
            record_count: file.record_count,
            sequence_number: file.sequence_number,
        })
        .collect()
}

/// Validate the build configuration before anything is resolved: routing
/// shape, budget positivity and the `S_max` bound.
///
/// # Errors
/// A description of the invalid parameter.
fn validate_config(config: &IndexBuildConfig) -> Result<(), PlanError> {
    ClusterRouting::new(config.num_clusters, config.num_segments).map_err(|err| {
        PlanError::InvalidConfig(format!("routing parameters are invalid: {err}"))
    })?;
    if config.segment_target_bytes == 0
        || config.chunk_payload_target_bytes == 0
        || config.max_segments == 0
    {
        return Err(PlanError::InvalidConfig(
            "resource budgets must be positive".to_owned(),
        ));
    }
    if config.num_segments > config.max_segments {
        return Err(PlanError::InvalidConfig(format!(
            "explicit S {} exceeds S_max {}",
            config.num_segments, config.max_segments
        )));
    }
    Ok(())
}

/// Map the composition-layer resolution error onto the plan taxonomy,
/// retaining the requested path for a missing mount.
fn map_resolution_error(err: BuildResolveError, path: &MountPath) -> PlanError {
    match err {
        BuildResolveError::MountMissing => PlanError::MountMissing(path.as_str().to_owned()),
        BuildResolveError::SourceMissing(name) => PlanError::SourceMissing(name.to_string()),
        BuildResolveError::InvalidMount(detail) => PlanError::InvalidMount(detail),
        BuildResolveError::TableNotFound(root) => PlanError::TableNotFound(root),
        BuildResolveError::CorruptTable(detail) => PlanError::CorruptTable(detail),
        BuildResolveError::Unsupported(detail) => PlanError::Unsupported(detail),
        BuildResolveError::Store(err) => PlanError::Store(err),
        BuildResolveError::Repo(err) => PlanError::Repo(err),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};
    use tarn_core::mount::{CachePolicy, MountSpec, TableFormat, VectorSchema};
    use tarn_core::source::{Credentials, S3ProviderConfig, SourceName, SourceSpec};
    use tarn_core::vault::Vault;
    use tarn_format_iceberg::fixtures::{DeleteShape, sample_table, sample_table_with_deletes};
    use tarn_format_iceberg::{IcebergReader, PathResolver, ReaderError};

    /// A fixed identity for tests that compose plan keys without a captured
    /// mount; the UUID shape keeps `validate`'s id checks honest.
    const INDEX: &str = "01927441-8ea5-7f47-a2b5-6f42a2f79c1f";

    #[derive(Clone)]
    struct TestResolver {
        catalog: Catalog,
        data_plane: DataPlane,
    }

    impl TestResolver {
        fn new(catalog: Catalog, data_plane: DataPlane) -> Self {
            Self {
                catalog,
                data_plane,
            }
        }

        fn store(&self) -> ObjectStore {
            self.data_plane.store(&SourceSpec::Ram).unwrap()
        }
    }

    impl BuildResolver for TestResolver {
        async fn resolve_build(
            &self,
            path: &MountPath,
        ) -> Result<ResolvedBuild, BuildResolveError> {
            let mount = self
                .catalog
                .mounts()
                .get(path)
                .await
                .map_err(|err| match err {
                    RepoError::NotFound => BuildResolveError::MountMissing,
                    other => BuildResolveError::Repo(other),
                })?;
            let source = self
                .catalog
                .sources()
                .get(&mount.spec.source)
                .await
                .map_err(|err| match err {
                    RepoError::NotFound => {
                        BuildResolveError::SourceMissing(mount.spec.source.clone())
                    }
                    other => BuildResolveError::Repo(other),
                })?;
            let store = self.data_plane.store(&source.spec)?;
            let resolver =
                PathResolver::from_source_spec(&source.spec).map_err(map_reader_error)?;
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

    fn map_reader_error(err: ReaderError) -> BuildResolveError {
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

    fn catalog_service(catalog: Catalog) -> IndexBuildService<TestResolver> {
        // One plane for the resolver and the service: recovery reads the
        // Source through it, so a second plane would recover into an empty
        // `ram` store (`capture_persists_the_plan_and_recovery_round_trips`
        // reads the pinned inputs back to catch that).
        let data_plane = DataPlane::new();
        let resolver = TestResolver::new(catalog.clone(), data_plane.clone());
        IndexBuildService::new(catalog, resolver, data_plane)
    }

    async fn ram_service() -> IndexBuildService<TestResolver> {
        let catalog = Catalog::new(
            ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap(),
            Vault::Noop,
        );
        catalog.init("epoch-test").await.unwrap();
        catalog_service(catalog)
    }

    fn build_config() -> IndexBuildConfig {
        IndexBuildConfig {
            num_clusters: 8,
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
                dimension: 3,
            },
            id_column: None,
            cache_policy: CachePolicy {
                metadata_ttl_seconds: 300,
            },
        }
    }

    fn unix_now() -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock after epoch")
            .as_secs()
    }

    fn mount_path() -> MountPath {
        MountPath::new("/finance/reports").unwrap()
    }

    /// Register the `lake` Source and the `/finance/reports` mount over the
    /// sample Iceberg table, which the caller must have seeded already.
    async fn register_mount(service: &IndexBuildService<TestResolver>) {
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
        service
            .catalog
            .mounts()
            .put(&mount_path(), mount_spec(), unix_now())
            .await
            .unwrap();
    }

    async fn seed_sample_table(service: &IndexBuildService<TestResolver>) {
        sample_table().await.seed(&service.resolver.store()).await;
    }

    /// A fixed plan id for tests that persist tampered records under a
    /// fresh key; the real UUID shape keeps `validate`'s id checks honest.
    fn plan_id(constant: u8) -> String {
        uuid::Uuid::from_bytes([constant; 16]).to_string()
    }

    #[tokio::test]
    async fn capture_persists_the_plan_and_recovery_round_trips() {
        let service = ram_service().await;
        seed_sample_table(&service).await;
        register_mount(&service).await;

        let captured = service
            .capture_plan(&mount_path(), build_config())
            .await
            .unwrap();
        let plan = &captured.record;
        assert_eq!(plan.binding.mount_path, "/finance/reports");
        assert_eq!(plan.binding.source_name, "lake");
        // The identity is the mount's engine-minted system binding — capture
        // consumes it verbatim instead of deriving anything from the path.
        let mount = service.catalog.mounts().get(&mount_path()).await.unwrap();
        assert_eq!(plan.index_id, mount.index_id);
        assert_eq!(plan.table_root, "table");
        assert_eq!(plan.metadata_location, "table/metadata/v1.metadata.json");
        assert_eq!(plan.snapshot_id, Some(1));
        assert_eq!(plan.vector_column, "embedding");
        assert_eq!(plan.vector_field_id, FieldId(3));
        assert_eq!(plan.dimension, 3);
        assert_eq!(plan.metric, DistanceMetric::Cosine);
        assert_eq!(plan.routing.num_clusters, 8);
        assert_eq!(plan.routing.num_segments, 2);
        assert_eq!(plan.n_plan, 3);
        assert_eq!(plan.input_files.len(), 1);
        assert_eq!(plan.input_files[0].input_file_id, 0);
        assert_eq!(
            plan.input_files[0].uri,
            "s3://fixture-bucket/table/data/part-a.parquet"
        );
        assert_eq!(plan.input_files[0].path, "table/data/part-a.parquet");
        assert_eq!(plan.input_files[0].record_count, 3);
        assert_eq!(plan.publish_condition, PublishCondition::CreateNew);
        // The revisions match the catalog records the capture resolved.
        let source = service
            .catalog
            .sources()
            .get(&SourceName::new("lake").unwrap())
            .await
            .unwrap();
        assert_eq!(plan.binding.mount_revision, mount.revision);
        assert_eq!(plan.binding.source_revision, source.revision);

        // The persisted object decodes to the same record.
        let reloaded = service
            .load_plan("default", &captured.record.index_id, &plan.plan_id)
            .await
            .unwrap();
        assert_eq!(reloaded, *plan);

        // The metadata-only fixture seeds no data bytes; write the pinned
        // file's object through the resolving store. Recovery must read this
        // back, which an empty store cannot.
        let pinned = plan.input_files[0].path.clone();
        service
            .resolver
            .store()
            .create_new(&pinned, b"pinned-data")
            .await
            .unwrap();

        // Recovery passes the gate and returns the pinned inputs untouched.
        let Recovery::Ready(recovered) = service
            .recover("default", &captured.record.index_id, &plan.plan_id)
            .await
            .unwrap()
        else {
            panic!("a fresh plan must recover");
        };
        assert_eq!(recovered.plan, *plan);
        // The re-acquired handle addresses the store the capture resolved
        // against: the pinned metadata document reads back identically and the
        // pinned data object reads back at all. A private data plane would
        // leave this `ram` store empty and both reads would return `None`.
        let seeded_metadata = service
            .resolver
            .store()
            .read_plain(&plan.metadata_location)
            .await
            .unwrap()
            .expect("the seeded table carries metadata");
        assert_eq!(
            recovered
                .store
                .read_plain(&plan.metadata_location)
                .await
                .unwrap(),
            Some(seeded_metadata)
        );
        let data = recovered
            .store
            .read_plain(&pinned)
            .await
            .unwrap()
            .expect("the recovered store reads the pinned data file");
        assert_eq!(data, b"pinned-data");
    }

    /// The version gate is validate's first check: a record written by a
    /// different schema generation is refused before any field is read.
    #[tokio::test]
    async fn a_plan_with_a_wrong_schema_version_is_refused() {
        let service = ram_service().await;
        seed_sample_table(&service).await;
        register_mount(&service).await;
        let captured = service
            .capture_plan(&mount_path(), build_config())
            .await
            .unwrap();
        let mut plan = captured.record.clone();
        plan.schema_version = 99;
        assert_eq!(
            plan.validate(),
            Err("plan schema version 99 is not supported".to_owned())
        );
    }

    /// §4.1: re-publishing the identical spec is a no-op and does not
    /// invalidate the plan.
    #[tokio::test]
    async fn identical_spec_put_keeps_the_plan_valid() {
        let service = ram_service().await;
        seed_sample_table(&service).await;
        register_mount(&service).await;
        let captured = service
            .capture_plan(&mount_path(), build_config())
            .await
            .unwrap();

        let outcome = service
            .catalog
            .mounts()
            .put(&mount_path(), mount_spec(), unix_now())
            .await
            .unwrap();
        assert!(!outcome.created);
        assert_eq!(
            outcome.entity.revision,
            captured.record.binding.mount_revision
        );

        match service
            .recover(
                "default",
                &captured.record.index_id,
                &captured.record.plan_id,
            )
            .await
            .unwrap()
        {
            Recovery::Ready(recovered) => assert_eq!(recovered.plan, captured.record),
            Recovery::Invalidated(reason) => panic!("a no-op put must not invalidate: {reason}"),
        }
    }

    /// §4.1: any mount revision change — including delete-and-recreate —
    /// invalidates the plan.
    #[tokio::test]
    async fn mount_changes_delete_and_recreate_invalidate_the_plan() {
        let service = ram_service().await;
        seed_sample_table(&service).await;
        register_mount(&service).await;
        let captured = service
            .capture_plan(&mount_path(), build_config())
            .await
            .unwrap();

        // A spec change mints a new revision.
        let mut changed = mount_spec();
        changed.cache_policy.metadata_ttl_seconds = 600;
        service
            .catalog
            .mounts()
            .put(&mount_path(), changed, unix_now())
            .await
            .unwrap();
        let verdict = service.check_validity(&captured.record).await.unwrap();
        assert!(matches!(
            verdict,
            PlanValidity::Invalidated(InvalidationReason::MountRevisionChanged { .. })
        ));

        // Delete, then recreate the same path under the same spec: the fresh
        // incarnation still carries a new revision.
        service
            .catalog
            .mounts()
            .delete(&mount_path(), unix_now())
            .await
            .unwrap();
        let verdict = service.check_validity(&captured.record).await.unwrap();
        assert_eq!(
            verdict,
            PlanValidity::Invalidated(InvalidationReason::MountMissing {
                mount_path: "/finance/reports".to_owned()
            })
        );
        service
            .catalog
            .mounts()
            .put(&mount_path(), mount_spec(), unix_now())
            .await
            .unwrap();
        let verdict = service.check_validity(&captured.record).await.unwrap();
        assert!(matches!(
            verdict,
            PlanValidity::Invalidated(InvalidationReason::MountRevisionChanged { .. })
        ));
    }

    /// §4.1: source deletion and delete-and-recreate invalidate the plan.
    #[tokio::test]
    async fn source_changes_delete_and_recreate_invalidate_the_plan() {
        let service = ram_service().await;
        seed_sample_table(&service).await;
        register_mount(&service).await;
        let captured = service
            .capture_plan(&mount_path(), build_config())
            .await
            .unwrap();
        let lake = SourceName::new("lake").unwrap();

        service
            .catalog
            .sources()
            .delete(&lake, unix_now())
            .await
            .unwrap();
        let verdict = service.check_validity(&captured.record).await.unwrap();
        assert_eq!(
            verdict,
            PlanValidity::Invalidated(InvalidationReason::SourceMissing {
                name: "lake".to_owned()
            })
        );

        // The recreated incarnation has a new revision; the plan stays dead.
        service
            .catalog
            .sources()
            .put(&lake, SourceSpec::Ram, unix_now())
            .await
            .unwrap();
        let verdict = service.check_validity(&captured.record).await.unwrap();
        assert!(matches!(
            verdict,
            PlanValidity::Invalidated(InvalidationReason::SourceRevisionChanged { .. })
        ));
    }

    /// §4.1: a snapshot advance is not a catalog revision change — the plan
    /// stays valid and recovery keeps the pinned inputs, never re-resolving
    /// the table's new current snapshot.
    #[tokio::test]
    async fn recovery_keeps_pinned_inputs_after_the_table_advances() {
        let service = ram_service().await;
        seed_sample_table(&service).await;
        register_mount(&service).await;
        let captured = service
            .capture_plan(&mount_path(), build_config())
            .await
            .unwrap();

        // Advance the table in place: a new metadata version whose current
        // snapshot carries a different id. No catalog record changes.
        let store = service.resolver.store();
        let v1_bytes = store
            .read_plain("table/metadata/v1.metadata.json")
            .await
            .unwrap()
            .expect("seeded metadata document");
        let mut v2: Value = serde_json::from_slice(&v1_bytes).unwrap();
        v2["current-snapshot-id"] = json!(2);
        v2["snapshots"][0]["snapshot-id"] = json!(2);
        store
            .create_new(
                "table/metadata/v2.metadata.json",
                &serde_json::to_vec(&v2).unwrap(),
            )
            .await
            .unwrap();

        // The table's current snapshot did advance past the plan.
        let current = service.resolver.resolve_build(&mount_path()).await.unwrap();
        assert_eq!(current.snapshot.snapshot_id, Some(2));

        // Recovery stays valid and returns the pinned inputs exactly.
        match service
            .recover(
                "default",
                &captured.record.index_id,
                &captured.record.plan_id,
            )
            .await
            .unwrap()
        {
            Recovery::Ready(recovered) => {
                assert_eq!(recovered.plan.snapshot_id, Some(1));
                assert_eq!(
                    recovered.plan.metadata_location,
                    "table/metadata/v1.metadata.json"
                );
                assert_eq!(recovered.plan.input_files, captured.record.input_files);
                assert_eq!(
                    recovered.plan.position_deletes,
                    captured.record.position_deletes
                );
            }
            Recovery::Invalidated(reason) => {
                panic!("a snapshot advance must not invalidate: {reason}")
            }
        }
    }

    /// §4.1: a catalog that cannot be read is neither a match nor a proven
    /// invalidation — the gate refuses to answer, and recovery errors
    /// instead of reporting a verdict.
    #[tokio::test]
    async fn catalog_read_failure_is_neither_valid_nor_invalidated() {
        let service = ram_service().await;
        seed_sample_table(&service).await;
        register_mount(&service).await;
        let captured = service
            .capture_plan(&mount_path(), build_config())
            .await
            .unwrap();

        // A catalog over a store that always fails to answer: an S3
        // endpoint on a closed port. Operator construction is offline, so
        // only the reads fail.
        let broken = Catalog::new(
            ObjectStore::from_source_spec(&SourceSpec::S3(S3ProviderConfig {
                bucket: "unreachable".to_owned(),
                base_path: String::new(),
                region: Some("us-east-1".to_owned()),
                endpoint: Some("http://127.0.0.1:1".to_owned()),
                force_path_style: true,
                cred: Credentials::Anonymous,
            }))
            .unwrap(),
            Vault::Noop,
        );
        let gated = catalog_service(broken);

        // Both entry points must stay in the uncertain category: a backend
        // fault reaches the gate as a store/repo error — through the
        // catalog's own wrapping for the gate, directly for plan loads —
        // and never as a verdict.
        let err = gated.check_validity(&captured.record).await.unwrap_err();
        assert!(
            matches!(err, PlanError::Store(_) | PlanError::Repo(_)),
            "catalog faults must stay store/repo faults: {err}"
        );
        let err = gated
            .recover(
                "default",
                &captured.record.index_id,
                &captured.record.plan_id,
            )
            .await
            .unwrap_err();
        assert!(
            matches!(err, PlanError::Store(_) | PlanError::Repo(_)),
            "catalog faults must stay store/repo faults: {err}"
        );
    }

    /// Missing, undecodable and structurally invalid plan objects are
    /// explicit errors — the gate never consumes a plan that fails its
    /// self-checks.
    #[tokio::test]
    #[allow(clippy::too_many_lines)] // one invariant table, walked once
    async fn missing_or_invalid_plan_objects_are_explicit_errors() {
        /// Persist a doctored record under a fresh plan key.
        async fn persist(
            service: &IndexBuildService<TestResolver>,
            index_id: &str,
            id: &str,
            bytes: &[u8],
        ) {
            let key = plan_key("default", index_id, id);
            service
                .catalog
                .store()
                .create_new(&key, bytes)
                .await
                .unwrap();
        }
        let service = ram_service().await;
        seed_sample_table(&service).await;
        register_mount(&service).await;
        let captured = service
            .capture_plan(&mount_path(), build_config())
            .await
            .unwrap();
        let store = service.catalog.store().clone();

        let missing = service
            .load_plan("default", INDEX, &plan_id(0))
            .await
            .unwrap_err();
        assert!(matches!(missing, PlanError::PlanMissing(_)), "{missing}");

        // Undecodable bytes under a plan key.
        let garbage = plan_key("default", INDEX, &plan_id(1));
        store.create_new(&garbage, b"not json").await.unwrap();
        let corrupt = service
            .load_plan("default", INDEX, &plan_id(1))
            .await
            .unwrap_err();
        assert!(matches!(corrupt, PlanError::Corrupt { .. }), "{corrupt}");

        // Persist a doctored record whose plan_id matches its key, so the
        // case under test is the first (and only) violated invariant.
        let mutate_for = |id: &str, mutate: &dyn Fn(&mut Value)| -> Vec<u8> {
            let mut value = serde_json::to_value(&captured.record).unwrap();
            value["plan_id"] = json!(id);
            mutate(&mut value);
            serde_json::to_vec(&value).unwrap()
        };
        // The record-derived cases persist under the captured identity, so
        // the key/record index_id match holds and each case under test is
        // the first (and only) violated invariant.
        let index_id = &captured.record.index_id;
        // Broken input_file_id mapping.
        let id = plan_id(2);
        let bytes = mutate_for(&id, &|value| {
            value["input_files"][0]["input_file_id"] = json!(7);
        });
        persist(&service, index_id, &id, &bytes).await;
        let err = service
            .load_plan("default", index_id, &id)
            .await
            .unwrap_err();
        assert!(
            matches!(err, PlanError::Corrupt { ref detail, .. } if detail.contains("input_file_id")),
            "{err}"
        );
        // Vector identity contradicting the pinned schema.
        let id = plan_id(3);
        let bytes = mutate_for(&id, &|value| value["vector_field_id"] = json!(99));
        persist(&service, index_id, &id, &bytes).await;
        let err = service
            .load_plan("default", index_id, &id)
            .await
            .unwrap_err();
        assert!(
            matches!(err, PlanError::Corrupt { ref detail, .. } if detail.contains("vector_field_id")),
            "{err}"
        );
        // A plan id that is not a UUID, stored under the key it names so
        // the key/record match holds and `validate` owns the rejection.
        let id = "deadbeef";
        let bytes = mutate_for(id, &|_value| {});
        persist(&service, index_id, id, &bytes).await;
        let err = service
            .load_plan("default", index_id, id)
            .await
            .unwrap_err();
        assert!(
            matches!(err, PlanError::Corrupt { ref detail, .. } if detail.contains("not a UUID")),
            "{err}"
        );
        // n_plan inconsistent with the pinned files.
        let id = plan_id(5);
        let bytes = mutate_for(&id, &|value| value["n_plan"] = json!(999));
        persist(&service, index_id, &id, &bytes).await;
        let err = service
            .load_plan("default", index_id, &id)
            .await
            .unwrap_err();
        assert!(
            matches!(err, PlanError::Corrupt { ref detail, .. } if detail.contains("n_plan")),
            "{err}"
        );
        // A record stored under a different index identity.
        let key = plan_key("default", "other-index", &captured.record.plan_id);
        let bytes = serde_json::to_vec(&captured.record).unwrap();
        store.create_new(&key, &bytes).await.unwrap();
        let err = service
            .load_plan("default", "other-index", &captured.record.plan_id)
            .await
            .unwrap_err();
        assert!(
            matches!(err, PlanError::Corrupt { ref detail, .. } if detail.contains("index_id")),
            "{err}"
        );
        // A record whose plan_id contradicts the key it is stored under.
        let other_plan_id = plan_id(9);
        let key = plan_key("default", &captured.record.index_id, &other_plan_id);
        let bytes = serde_json::to_vec(&captured.record).unwrap();
        store.create_new(&key, &bytes).await.unwrap();
        let err = service
            .load_plan("default", &captured.record.index_id, &other_plan_id)
            .await
            .unwrap_err();
        assert!(
            matches!(err, PlanError::Corrupt { ref detail, .. } if detail.contains("plan_id")),
            "{err}"
        );
    }

    /// Capture keeps the existing delete semantics: equality deletes are an
    /// explicit refusal (the capture-level mapping of the reader's
    /// `Unsupported`, which the format crate's own tests cannot pin),
    /// position deletes are pinned with their sequence information.
    #[tokio::test]
    async fn delete_semantics_are_preserved_in_capture() {
        let service = ram_service().await;
        let store = service.resolver.store();
        sample_table_with_deletes(DeleteShape::AliveEqualityDeletes)
            .await
            .seed(&store)
            .await;
        register_mount(&service).await;
        let err = service
            .capture_plan(&mount_path(), build_config())
            .await
            .unwrap_err();
        assert!(matches!(err, PlanError::Unsupported(_)), "{err}");

        let service = ram_service().await;
        let store = service.resolver.store();
        sample_table_with_deletes(DeleteShape::AlivePositionDeletes)
            .await
            .seed(&store)
            .await;
        register_mount(&service).await;
        let captured = service
            .capture_plan(&mount_path(), build_config())
            .await
            .unwrap();
        assert_eq!(captured.record.position_deletes.len(), 1);
        assert_eq!(
            captured.record.position_deletes[0].path,
            "table/data/deletes-1.parquet"
        );
        assert_eq!(captured.record.position_deletes[0].record_count, 1);
        match service
            .recover(
                "default",
                &captured.record.index_id,
                &captured.record.plan_id,
            )
            .await
            .unwrap()
        {
            Recovery::Ready(recovered) => assert_eq!(recovered.plan, captured.record),
            Recovery::Invalidated(reason) => panic!("position deletes must recover: {reason}"),
        }
    }

    /// The plan artifact's key set is closed and credential-free: no
    /// storage configuration can hide inside it.
    #[tokio::test]
    async fn the_persisted_plan_carries_no_credentials() {
        let service = ram_service().await;
        seed_sample_table(&service).await;
        register_mount(&service).await;
        let captured = service
            .capture_plan(&mount_path(), build_config())
            .await
            .unwrap();
        let bytes = service
            .catalog
            .store()
            .read_plain(&captured.plan_key)
            .await
            .unwrap()
            .unwrap();
        let value: Value = serde_json::from_slice(&bytes).unwrap();
        let text = serde_json::to_string(&value).unwrap();
        // Storage-configuration vocabulary must not appear. The pinned
        // data-file URIs legitimately carry their table-metadata bucket in
        // the `s3://` scheme — that is content identity, not access config.
        for banned in [
            "access_key",
            "secret",
            "credential",
            "session_token",
            "endpoint",
            "provider_config",
        ] {
            assert!(
                !text.to_ascii_lowercase().contains(banned),
                "plan JSON leaks `{banned}`: {text}"
            );
        }
        // The closed key set, sorted as serde_json's BTreeMap emits it.
        let keys: Vec<&str> = value
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(
            keys,
            vec![
                "binding",
                "bits_per_dim",
                "config",
                "dimension",
                "index_generation",
                "index_id",
                "input_files",
                "metadata_location",
                "metric",
                "n_plan",
                "plan_id",
                "position_deletes",
                "publish_condition",
                "routing",
                "schema",
                "schema_version",
                "snapshot_id",
                "table_root",
                "tenant",
                "vector_column",
                "vector_field_id",
            ]
        );
    }

    /// Configuration validation runs before anything is resolved: an
    /// invalid budget fails as `InvalidConfig` even on a missing mount.
    #[tokio::test]
    async fn invalid_configurations_are_rejected_before_resolution() {
        let service = ram_service().await;
        let path = MountPath::new("/nowhere").unwrap();

        let mut config = build_config();
        config.num_segments = 9; // S > K
        let err = service.capture_plan(&path, config).await.unwrap_err();
        assert!(matches!(err, PlanError::InvalidConfig(_)), "{err}");

        let mut config = build_config();
        config.segment_target_bytes = 0;
        let err = service.capture_plan(&path, config).await.unwrap_err();
        assert!(matches!(err, PlanError::InvalidConfig(_)), "{err}");

        let mut config = build_config();
        config.max_segments = 1; // explicit S above S_max
        let err = service.capture_plan(&path, config).await.unwrap_err();
        assert!(matches!(err, PlanError::InvalidConfig(_)), "{err}");

        // A valid configuration on a missing mount is a resolution failure.
        let err = service
            .capture_plan(&path, build_config())
            .await
            .unwrap_err();
        assert!(matches!(err, PlanError::MountMissing(_)), "{err}");
    }
}
