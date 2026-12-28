//! The single-process build Driver (index build design §7, §12).
//!
//! The Driver advances durable stage boundaries. Each stage follows the
//! coordination protocol of [`crate::stage`]: worker tasks are dispatched
//! through a `JoinSet` under a concurrency budget, a worker persists its
//! artifacts before its completion record and only then reports success,
//! and the Driver accepts a result only after an independent verification
//! of the durable truth plus a fresh §4.1 revision gate. Task success,
//! artifact acceptance and stage completion stay three distinct milestones.
//!
//! The implemented chain is plan → training → Map → frozen accepted
//! manifest → Reduce → frozen output list. Training runs one attempt at a
//! time; Map dispatches its tasks through the same loop with one accepted
//! attempt per task, then freezes an immutable accepted manifest once every
//! file decision is in; Reduce dispatches its `S` ordinal tasks over that
//! manifest the same way — one selected completion per ordinal, explicit
//! empties included — and freezes the output list (`completed-outputs.json`)
//! as the stage's durable endpoint.
//!
//! Recovery is record-driven: the highest attempt whose completion record
//! validates against its artifacts is accepted without re-running the
//! stage; anything else retries with a fresh attempt and artifact identity.
//! A frozen accepted manifest and a frozen output list are verified and
//! reused as wholes. Revision changes end the build as
//! `invalidated`; in-flight work is cancelled cooperatively and late
//! results are refused. One process drives one build at a time — the
//! in-process registry refuses a second `drive` of the same build, and no
//! distributed lease is claimed.

use std::collections::{HashMap, HashSet, VecDeque};
use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use tarn_catalog::Catalog;
use tarn_core::mount::MountPath;
use tarn_core::tenant::TenantId;
use tarn_index::crc32c::crc32c;
use tarn_index::training::{Training, TrainingLimits};
use tarn_storage::opendal::ObjectStore;
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

use crate::audit::{AuditBudget, AuditWorker};
use crate::manifest::{AcceptedManifest, accepted_manifest_key, accepted_prefix};
use crate::map::{
    MapAssignment, MapAttemptSuccess, MapBudget, MapRouting, MapTaskAssignment, MapTaskRecord,
    MapWorker, map_assignment_key, map_record_key, map_results_prefix, verify_spill_part,
};
use crate::meta::{IndexMeta, MetaSegmentInput};
use crate::plan::{
    BuildPlanRecord, CapturedPlan, IndexBuildConfig, IndexBuildService, InvalidationReason,
    PlanError, PlanValidity, Recovery,
};
use crate::publish::{PublicationOutcome, attempt_publication};
use crate::reduce::{
    AcceptedOutput, OutputsManifest, ReduceAttemptSuccess, ReduceBudget, ReduceFileCount,
    ReduceOutcome, ReduceTaskRecord, ReduceWorker, SegmentTailInfo, completed_outputs_key,
    reduce_ordinal_prefix, reduce_record_key, verify_segment_envelope,
};
use crate::resolve::BuildResolver;
use crate::sampling::{SampleBudget, SampleError, sample_vectors};
use crate::stage::{
    BuildStatus, STATUS_SCHEMA_VERSION, SampleSummary, StageCheckpoint, StageStop,
    TRAINING_RECORD_SCHEMA_VERSION, TrainingAttemptSuccess, TrainingOutcome, TrainingRecord,
    elapsed_ms, status_key, training_artifact_key, training_record_key, training_results_prefix,
    unix_now,
};
use crate::train::train;

/// Driver configuration: the sampling budgets and the retry/parallelism
/// knobs of the implemented stages.
#[derive(Clone, Debug)]
pub struct DriverConfig {
    pub sample_budget: SampleBudget,
    /// The Map stage's scan/spill/upload budgets.
    pub map_budget: MapBudget,
    /// The Reduce stage's merge/upload budgets.
    pub reduce_budget: ReduceBudget,
    /// The generation-wide validation audit's sort/merge budgets.
    pub audit_budget: AuditBudget,
    /// Whole files per Map task for the frozen assignment (design §7: tasks
    /// own disjoint sets of whole files). Recorded in the assignment record;
    /// a resumed build reuses the persisted assignment regardless of this
    /// value.
    pub map_files_per_task: u32,
    /// Retry budget of one stage. Each attempt gets a fresh attempt number
    /// and, through it, fresh artifact identities (design §12). The Map
    /// stage applies the budget per task; Reduce applies it per ordinal.
    pub max_stage_attempts: u32,
    /// Concurrency budget for stage task dispatch. Training runs one
    /// attempt; Map dispatches its `M` tasks and Reduce its `S` ordinal
    /// tasks through the `JoinSet` under this budget.
    pub max_stage_concurrency: usize,
}

impl Default for DriverConfig {
    fn default() -> Self {
        Self {
            sample_budget: SampleBudget::default(),
            map_budget: MapBudget::default(),
            reduce_budget: ReduceBudget::default(),
            audit_budget: AuditBudget::default(),
            map_files_per_task: 4,
            max_stage_attempts: 3,
            max_stage_concurrency: 1,
        }
    }
}

impl DriverConfig {
    /// Validate against the plan before any stage runs.
    ///
    /// # Errors
    /// A description of the invalid parameter.
    pub fn validate(&self, plan: &BuildPlanRecord) -> Result<(), String> {
        self.sample_budget.validate(plan.dimension)?;
        self.map_budget.validate(plan.dimension)?;
        self.reduce_budget.validate(plan)?;
        self.audit_budget.validate()?;
        if self.map_files_per_task == 0 {
            return Err("map_files_per_task must be positive".to_owned());
        }
        if self.max_stage_attempts == 0 {
            return Err("max_stage_attempts must be positive".to_owned());
        }
        if self.max_stage_concurrency == 0 {
            return Err("max_stage_concurrency must be positive".to_owned());
        }
        Ok(())
    }
}

/// One nonempty ordinal's immutable segment output, as the completed-build
/// outcome reports it.
#[derive(Clone, Debug, PartialEq)]
pub struct SegmentSummary {
    pub ordinal: u32,
    pub segment_id: String,
    pub key: String,
    pub length: u64,
    pub total_vectors: u64,
}

/// One nonempty ordinal's fully validated segment facts: what the
/// publication meta needs beyond the summary — the footer placement the
/// freshly checked envelope pinned, and the contributing files whose
/// identities the meta lists as the segment's references.
#[derive(Clone, Debug, PartialEq)]
struct SegmentDetail {
    ordinal: u32,
    segment_id: String,
    key: String,
    length: u64,
    footer_offset: u64,
    footer_len: u64,
    files: Vec<ReduceFileCount>,
}

/// The identity triple every outcome reports, plus the observed build
/// state. Terminal build states are outcomes, not errors: an invalidated or
/// exhausted build is a valid answer to "drive this build", while request
/// level faults (missing plan, store down, duplicate drive) are
/// `DriverError`s.
#[derive(Clone, Debug)]
pub struct BuildOutcome {
    pub index_id: String,
    pub plan_id: String,
    pub index_generation: String,
    pub state: BuildState,
}

/// The observed states a drive can end in.
#[derive(Clone, Debug)]
pub enum BuildState {
    /// The implemented chain finished: every Map task has one accepted
    /// attempt, the accepted manifest is frozen and durable, and every
    /// ordinal completed Reduce with exactly one selected output — an
    /// immutable validated segment or an explicit empty result. The frozen
    /// output list is the durable endpoint. `training_id` is `None` for a
    /// declared scan-only generation, which has no outputs at all.
    ReduceComplete {
        manifest_id: String,
        training_id: Option<String>,
        actual_routing: Option<(u32, u32)>,
        /// Files whose records the accepted manifest admitted to Reduce.
        indexed_files: u32,
        /// Their total encoded row count (`N_indexed`).
        indexed_rows: u64,
        /// Files the manifest hands to the scan path instead.
        scan_files: u32,
        /// One entry per nonempty ordinal's segment output.
        segments: Vec<SegmentSummary>,
        /// Ordinals whose selected output is the explicit empty result.
        empty_ordinals: Vec<u32>,
        sample: Option<SampleSummary>,
    },
    /// The complete generation passed the whole-generation validation and
    /// its index meta is visible through the original CAS condition: the
    /// publication boundary of design §11. `created` distinguishes a first
    /// publication (create-on-absent) from a token replacement.
    Published {
        manifest_id: String,
        training_id: Option<String>,
        actual_routing: Option<(u32, u32)>,
        indexed_files: u32,
        indexed_rows: u64,
        scan_files: u32,
        segments: Vec<SegmentSummary>,
        empty_ordinals: Vec<u32>,
        sample: Option<SampleSummary>,
        created: bool,
    },
    /// The index-meta CAS lost to another writer. The winning generation is
    /// preserved untouched; the original condition was never refreshed and
    /// this build never overwrites (design §11). Artifacts stay in place.
    PublishConflict,
    /// The publication's outcome is not provable from the durable evidence:
    /// the CAS ended ambiguously and the current meta neither carries this
    /// candidate nor answers the reconciliation read. No retry may refresh
    /// the token or overwrite another generation (§11); a resume
    /// reconciles again from the persisted intent.
    PublishUnknown { detail: String },
    /// The §4.1 gate observed a revision change; the build is terminal and
    /// late results were refused. Artifacts stay in place for reclamation.
    Invalidated {
        stage: &'static str,
        reason: InvalidationReason,
    },
    /// Cooperative cancellation observed before the stage completed.
    Cancelled { stage: &'static str, attempts: u32 },
    /// The stage exhausted its retry budget or hit an unrecoverable read
    /// failure; the reason reports the last failure. Resuming the build
    /// retries the stage with fresh attempts.
    Failed {
        stage: &'static str,
        attempts: u32,
        reason: String,
    },
}

/// Request-level drive failures; observed build states are outcomes.
#[derive(Debug, thiserror::Error)]
pub enum DriverError {
    #[error("build {0} is already being driven in this process")]
    AlreadyDriving(String),
    #[error("driver configuration is invalid: {0}")]
    Config(String),
    #[error(transparent)]
    Plan(#[from] PlanError),
    #[error(transparent)]
    Store(#[from] tarn_storage::opendal::StoreError),
}

/// Why an acceptance failed: the durable truth disagreed with the record,
/// so the attempt counts as failed. Never a request fault.
#[derive(Debug)]
struct AcceptFailure(String);

/// What the driver accepted after verifying the durable truth: the training
/// record plus the parsed artifact the Map workers encode with.
#[derive(Debug)]
struct AcceptedTraining {
    record: TrainingRecord,
    actual_routing: Option<(u32, u32)>,
    /// The parsed training artifact; `None` for a declared scan-only
    /// generation, whose build has no Map tasks at all.
    training: Option<Training>,
}

impl AcceptedTraining {
    fn training_id(&self) -> Option<String> {
        match &self.record.outcome {
            TrainingOutcome::Trained { training_id, .. } => Some(training_id.clone()),
            TrainingOutcome::ScanOnly { .. } => None,
        }
    }

    /// The binding every Map record must carry: the frozen training id and
    /// the actual `K`/`S`. `None` for a scan-only training.
    fn map_binding(&self) -> Option<(String, MapRouting)> {
        let training_id = self.training_id()?;
        let (num_clusters, num_segments) = self.actual_routing?;
        Some((
            training_id,
            MapRouting {
                num_clusters,
                num_segments,
            },
        ))
    }
}

/// The revision gate a long stage polls: a cheap cancellation probe per
/// call, one authoritative catalog read per `check_every` calls (design
/// §4.1's bounded periodic check).
struct RevisionCheckpoint<R: BuildResolver> {
    service: Arc<IndexBuildService<R>>,
    plan: BuildPlanRecord,
    check_every: u32,
    calls: AtomicU32,
    cancel: Arc<AtomicBool>,
}

impl<R: BuildResolver> StageCheckpoint for RevisionCheckpoint<R>
where
    IndexBuildService<R>: Send + Sync + 'static,
{
    fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    async fn checkpoint(&self) -> Result<(), StageStop> {
        if self.cancelled() {
            return Err(StageStop::Cancelled);
        }
        let call = self.calls.fetch_add(1, Ordering::Relaxed);
        if !call.is_multiple_of(self.check_every) {
            return Ok(());
        }
        match self.service.check_validity(&self.plan).await {
            Ok(PlanValidity::Valid) => Ok(()),
            Ok(PlanValidity::Invalidated(reason)) => Err(StageStop::Invalidated(reason)),
            Err(err) => Err(StageStop::Failed(format!(
                "revision gate read failed: {err}"
            ))),
        }
    }
}

/// One training attempt's worker, following the persistence contract of
/// [`crate::stage`]: artifact first, completion record second, success
/// report last. Any stop before the record leaves no record — recovery
/// retries the stage; an orphaned artifact is inert and reclaimed later.
struct TrainingWorker<C: StageCheckpoint> {
    plan: BuildPlanRecord,
    /// The Source store the sample reads through (pinned data files).
    source: ObjectStore,
    /// The catalog store the build's durable state lives in (index plane
    /// objects never land in the Source bucket).
    state: ObjectStore,
    budget: SampleBudget,
    checkpoint: Arc<C>,
    attempt: u32,
}

impl<C: StageCheckpoint> TrainingWorker<C> {
    async fn run(self) -> Result<TrainingAttemptSuccess, StageStop> {
        let started = std::time::Instant::now();
        // Stage 1a: budgeted sampling over the pinned inputs (§5).
        let sample = sample_vectors(&self.plan, &self.source, &self.budget, &self.checkpoint).await;

        // Empty sample: a provably empty pinned input declares scan-only
        // (design §5); anything else fails the attempt with a diagnostic —
        // an empty sample never proves zero searchable rows (§5), so it is
        // never accepted as a completion over a nonempty input.
        let sample = match sample {
            Ok(sample) if !sample.vectors.is_empty() => sample,
            Ok(sample) if self.plan.n_plan == 0 => {
                let record = self.scan_only_record(sample.summary);
                self.persist_record(&record).await?;
                return Ok(TrainingAttemptSuccess { record });
            }
            Ok(sample) => {
                return Err(StageStop::Failed(format!(
                    "sampling kept no usable vectors: {} physical rows across {} selected row \
                     groups produced 0 usable vectors ({} deleted, {} NULL, {} unencodable); \
                     the pinned data cannot seed a vector index",
                    sample.summary.rows_total,
                    sample.summary.row_groups_selected,
                    sample.summary.rows_deleted,
                    sample.summary.rows_null,
                    sample.summary.rows_unencodable,
                )));
            }
            Err(err) => return Err(map_sampling_stop(err)),
        };
        tracing::info!(
            plan = %self.plan.plan_id,
            attempt = self.attempt,
            rows = sample.vectors.len(),
            rows_total = sample.summary.rows_total,
            rows_deleted = sample.summary.rows_deleted,
            rows_null = sample.summary.rows_null,
            rows_unencodable = sample.summary.rows_unencodable,
            row_groups = sample.summary.row_groups_selected,
            row_groups_total = sample.summary.row_groups_total,
            read_bytes = sample.summary.read_bytes,
            elapsed_ms = elapsed_ms(started),
            "training sample collected"
        );

        // Stage 1b: deterministic training and the frozen artifact (§6).
        let trained =
            train(&self.plan, &sample).map_err(|err| StageStop::Failed(err.to_string()))?;
        let artifact_key = training_artifact_key(
            &self.plan.tenant,
            &self.plan.index_id,
            &self.plan.index_generation,
            &trained.training_id.to_string(),
        );
        // A gate between training and the first durable write keeps an
        // invalidated build from minting artifacts at all.
        self.checkpoint.checkpoint().await?;
        self.state
            .create_new(&artifact_key, trained.artifact.clone())
            .await
            .map_err(|err| StageStop::Failed(format!("artifact persistence failed: {err}")))?;
        tracing::info!(
            plan = %self.plan.plan_id,
            attempt = self.attempt,
            training_id = %trained.training_id,
            key = %artifact_key,
            bytes = trained.artifact.len(),
            crc32c = %format!("{:#010x}", trained.artifact_crc32c),
            elapsed_ms = elapsed_ms(started),
            "training artifact persisted"
        );
        // The gate between the artifact and its record decides which shape
        // a mid-write invalidation takes: no record means "stage did not
        // complete", never "stage completed with a missing artifact".
        self.checkpoint.checkpoint().await?;
        let record = self.trained_record(&trained, sample.summary);
        self.persist_record(&record).await?;
        Ok(TrainingAttemptSuccess { record })
    }

    fn trained_record(
        &self,
        trained: &crate::train::TrainedParameters,
        summary: SampleSummary,
    ) -> TrainingRecord {
        TrainingRecord {
            schema_version: TRAINING_RECORD_SCHEMA_VERSION,
            index_id: self.plan.index_id.clone(),
            plan_id: self.plan.plan_id.clone(),
            index_generation: self.plan.index_generation.clone(),
            attempt: self.attempt,
            outcome: TrainingOutcome::Trained {
                training_id: trained.training_id.to_string(),
                artifact_key: training_artifact_key(
                    &self.plan.tenant,
                    &self.plan.index_id,
                    &self.plan.index_generation,
                    &trained.training_id.to_string(),
                ),
                artifact_len: trained.artifact.len() as u64,
                artifact_crc32c: trained.artifact_crc32c,
                actual_clusters: trained.actual_clusters,
                actual_segments: trained.actual_segments,
            },
            sample: summary,
            diagnostics: trained.diagnostics.clone(),
            completed_at_unix: unix_now(),
        }
    }

    fn scan_only_record(&self, summary: SampleSummary) -> TrainingRecord {
        TrainingRecord {
            schema_version: TRAINING_RECORD_SCHEMA_VERSION,
            index_id: self.plan.index_id.clone(),
            plan_id: self.plan.plan_id.clone(),
            index_generation: self.plan.index_generation.clone(),
            attempt: self.attempt,
            outcome: TrainingOutcome::ScanOnly {
                reason: format!(
                    "the pinned snapshot carries no rows to index (n_plan = {})",
                    self.plan.n_plan
                ),
            },
            sample: summary,
            diagnostics: String::new(),
            completed_at_unix: unix_now(),
        }
    }

    async fn persist_record(&self, record: &TrainingRecord) -> Result<(), StageStop> {
        let bytes = serde_json::to_vec_pretty(record)
            .map_err(|err| StageStop::Failed(format!("record encoding failed: {err}")))?;
        let key = training_record_key(
            &self.plan.tenant,
            &self.plan.index_id,
            &self.plan.plan_id,
            self.attempt,
        );
        let bytes_len = bytes.len();
        self.state
            .create_new(&key, bytes)
            .await
            .map_err(|err| StageStop::Failed(format!("record persistence failed: {err}")))?;
        tracing::info!(
            plan = %self.plan.plan_id,
            attempt = self.attempt,
            key = %key,
            bytes = bytes_len,
            "training completion record persisted"
        );
        Ok(())
    }
}

/// Map a sampling failure onto the stage-stop taxonomy: the checkpoint's
/// own verdicts pass through, everything else is a retryable failure.
fn map_sampling_stop(err: SampleError) -> StageStop {
    match err {
        SampleError::Stop(stop) => stop,
        other => StageStop::Failed(other.to_string()),
    }
}

/// The process-wide registry of builds being driven. One process drives one
/// instance of one build; there is deliberately no lease protocol (design
/// §12). Acquire and release must share this one static, or a guard's drop
/// would release a different registry than the one that recorded it.
static ACTIVE_BUILDS: std::sync::OnceLock<std::sync::Mutex<HashSet<String>>> =
    std::sync::OnceLock::new();

fn acquire_drive_guard(index_id: &str, plan_id: &str) -> Result<DriveGuard, DriverError> {
    let key = format!("{index_id}/{plan_id}");
    let mut guard = ACTIVE_BUILDS
        .get_or_init(|| std::sync::Mutex::new(HashSet::new()))
        .lock()
        .expect("registry lock is not poisoned");
    if !guard.insert(key.clone()) {
        return Err(DriverError::AlreadyDriving(key));
    }
    Ok(DriveGuard(key))
}

#[derive(Debug)]
struct DriveGuard(String);

impl Drop for DriveGuard {
    fn drop(&mut self) {
        ACTIVE_BUILDS
            .get_or_init(|| std::sync::Mutex::new(HashSet::new()))
            .lock()
            .expect("registry lock is not poisoned")
            .remove(&self.0);
    }
}

/// Drives builds through their stages: plan capture or recovery, then the
/// implemented plan → training chain.
pub struct BuildDriver<R: BuildResolver> {
    catalog: Catalog,
    service: Arc<IndexBuildService<R>>,
    config: DriverConfig,
    cancel: Arc<AtomicBool>,
}

impl<R: BuildResolver + Send + Sync + 'static> BuildDriver<R> {
    /// Compose over the process's catalog and build service. The driver
    /// writes durable build state through the catalog's store (the shared
    /// Tarn-owned index plane) and reads pinned source data through the
    /// service's recovered Source store.
    #[must_use]
    pub fn new(catalog: Catalog, service: IndexBuildService<R>, config: DriverConfig) -> Self {
        Self {
            catalog,
            service: Arc::new(service),
            config,
            cancel: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Cooperatively cancel the build this driver is currently running; the
    /// running stage observes it at its next checkpoint.
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    /// Capture a plan (Stage 0) and drive the build through the implemented
    /// chain. The captured plan's identity is the recovery handle.
    ///
    /// # Errors
    /// Plan capture failures, an invalid driver configuration, a duplicate
    /// in-process drive, and store faults; observed build states are
    /// outcomes.
    pub async fn run(
        &self,
        path: &MountPath,
        config: IndexBuildConfig,
    ) -> Result<BuildOutcome, DriverError> {
        let captured: CapturedPlan = self.service.capture_plan(path, config).await?;
        let plan = captured.record;
        // One recovery re-acquires the Source store under the §4.1 gate; the
        // drive loop consumes both.
        match self
            .service
            .recover(&plan.tenant, &plan.index_id, &plan.plan_id)
            .await?
        {
            Recovery::Ready(build) => self.drive(build.plan, build.store).await,
            Recovery::Invalidated(reason) => {
                self.write_status(&plan, "training", "invalidated", 0, None)
                    .await;
                Ok(invalidated_outcome(&plan, "training", reason))
            }
        }
    }

    /// Resume a build by its plan identity: the revision gate first, then
    /// record-driven recovery — completed stages are reused without
    /// re-running, incomplete stages retry with fresh attempts. The report
    /// reflects the real durable stage, never a cached status.
    ///
    /// # Errors
    /// Missing or invalid plan objects, an invalid driver configuration, a
    /// duplicate in-process drive, and store faults.
    pub async fn resume(
        &self,
        tenant: &TenantId,
        index_id: &str,
        plan_id: &str,
    ) -> Result<BuildOutcome, DriverError> {
        // Load once for the identity triple the outcome reports even when
        // the gate below invalidates the build.
        let plan = self.service.load_plan(tenant, index_id, plan_id).await?;
        match self.service.recover(tenant, index_id, plan_id).await? {
            Recovery::Ready(build) => self.drive(build.plan, build.store).await,
            Recovery::Invalidated(reason) => {
                self.write_status(&plan, "training", "invalidated", 0, None)
                    .await;
                Ok(invalidated_outcome(&plan, "training", reason))
            }
        }
    }

    /// The drive loop for one recovered build: acquire the in-process
    /// guard, validate the configuration, then run the implemented chain
    /// plan → training → Map → Reduce → whole-generation validation → CAS
    /// publication.
    async fn drive(
        &self,
        plan: BuildPlanRecord,
        source: ObjectStore,
    ) -> Result<BuildOutcome, DriverError> {
        let _guard = acquire_drive_guard(&plan.index_id, &plan.plan_id)?;
        self.config.validate(&plan).map_err(DriverError::Config)?;
        // The stage's durable state lives in the catalog store; the Source
        // store recovery re-acquired reads only pinned source data.
        let state = self.catalog.store().clone();
        tracing::info!(
            index = %plan.index_id,
            plan = %plan.plan_id,
            generation = %plan.index_generation,
            input_files = plan.input_files.len(),
            rows = plan.n_plan,
            clusters = plan.routing.num_clusters,
            segments = plan.routing.num_segments,
            "index build started"
        );
        let training_started = std::time::Instant::now();
        match self.training_stage(&plan, &source, &state).await? {
            TrainingEnd::Terminal(state) => Ok(build_outcome(&plan, state)),
            TrainingEnd::Complete(training) => {
                let routing = training.actual_routing;
                let training_id = training.training_id();
                tracing::info!(
                    plan = %plan.plan_id,
                    clusters = routing.map(|(clusters, _)| clusters),
                    segments = routing.map(|(_, segments)| segments),
                    training_id = %training_id.as_deref().unwrap_or("scan-only"),
                    elapsed_ms = elapsed_ms(training_started),
                    "training stage completed"
                );
                let map_started = std::time::Instant::now();
                match self.map_stage(&plan, &source, &state, &training).await? {
                    MapEnd::Terminal(state) => Ok(build_outcome(&plan, state)),
                    MapEnd::Complete(manifest) => {
                        tracing::info!(
                            plan = %plan.plan_id,
                            manifest_id = %manifest.manifest_id,
                            tasks = manifest.tasks.len(),
                            indexed_files = manifest.indexed_files.len(),
                            scan_files = manifest.scan_files.len(),
                            spills = manifest.spills.len(),
                            elapsed_ms = elapsed_ms(map_started),
                            "map stage completed"
                        );
                        let reduce_started = std::time::Instant::now();
                        let reduced = self
                            .reduce_stage(&plan, &state, &manifest, &training)
                            .await?;
                        if !matches!(reduced.state, BuildState::ReduceComplete { .. }) {
                            return Ok(reduced);
                        }
                        tracing::info!(
                            plan = %plan.plan_id,
                            elapsed_ms = elapsed_ms(reduce_started),
                            "reduce stage completed"
                        );
                        // Stage 4 (design §3, §10–§11): the generation-wide
                        // validation and the CAS publication of the index meta.
                        self.validate_stage(&plan, &state, &manifest, &training)
                            .await
                    }
                }
            }
        }
    }

    /// The training stage: record-driven recovery, then fresh attempts
    /// under the retry budget. Every dispatch and acceptance is gated by
    /// §4.1; terminal outcomes carry the real durable state. A completed
    /// stage hands the parsed training artifact to the Map stage.
    #[allow(clippy::too_many_lines)] // the retry loop, spelled out once
    async fn training_stage(
        &self,
        plan: &BuildPlanRecord,
        source: &ObjectStore,
        state: &ObjectStore,
    ) -> Result<TrainingEnd, DriverError> {
        let mut attempts_used = 0u32;
        let end = |state: BuildState| TrainingEnd::Terminal(state);

        // Stage boundary: the gate answers before anything is dispatched or
        // accepted. A read that cannot answer stops the build ("retry or
        // fail; do not advance past the gate", design §4.1).
        if let Err(stop) = self.gate(plan).await {
            return Ok(end(self
                .gate_outcome(plan, "training", stop, attempts_used)
                .await));
        }

        // Record-driven recovery: the highest attempt whose completion
        // record validates against its artifact is the stage's durable
        // answer. A record the artifact cannot support is retryable noise
        // (design §12: validate identity, length, checksum, then reuse).
        let records = self.list_training_records(state, plan).await?;
        if let Some(accepted) = self.accept_recovered(state, plan, &records).await {
            self.write_status(plan, "training", "completed", accepted.record.attempt, None)
                .await;
            return Ok(TrainingEnd::Complete(Box::new(accepted)));
        }

        // Fresh attempts, each with its own attempt number and artifact
        // identities. `next` continues the numbering the durable records
        // already used.
        let next = records.first().map_or(1, |(attempt, _)| attempt + 1);
        let mut last_failure = String::from("no attempt completed");
        for offset in 0..self.config.max_stage_attempts {
            let attempt = next + offset;
            // Stage boundary before every dispatch.
            if let Err(stop) = self.gate(plan).await {
                return Ok(end(self
                    .gate_outcome(plan, "training", stop, attempts_used)
                    .await));
            }
            attempts_used += 1;
            self.write_status(plan, "training", "in_progress", attempts_used, None)
                .await;
            match self
                .run_training_attempt(plan, source, state, attempt)
                .await
            {
                Ok(success) => {
                    // Acceptance: the gate again, then independent
                    // verification of the durable truth. A result arriving
                    // after invalidation is refused here — the late-result
                    // rule of §4.1.
                    if let Err(stop) = self.gate(plan).await {
                        return Ok(end(self
                            .gate_outcome(plan, "training", stop, attempts_used)
                            .await));
                    }
                    match self.accept_record(state, plan, &success.record).await {
                        Ok(accepted) => {
                            self.write_status(
                                plan,
                                "training",
                                "completed",
                                accepted.record.attempt,
                                None,
                            )
                            .await;
                            return Ok(TrainingEnd::Complete(Box::new(accepted)));
                        }
                        Err(AcceptFailure(detail)) => {
                            // The worker reported success but the durable
                            // objects disagree: treat as a failed attempt.
                            tracing::warn!(
                                plan = %plan.plan_id,
                                attempt,
                                detail = %detail,
                                "worker result was not accepted"
                            );
                            last_failure = detail;
                        }
                    }
                }
                Err(StageStop::Invalidated(reason)) => {
                    self.write_status(plan, "training", "invalidated", attempts_used, None)
                        .await;
                    return Ok(end(BuildState::Invalidated {
                        stage: "training",
                        reason,
                    }));
                }
                Err(StageStop::Cancelled) => {
                    self.write_status(plan, "training", "cancelled", attempts_used, None)
                        .await;
                    return Ok(end(BuildState::Cancelled {
                        stage: "training",
                        attempts: attempts_used,
                    }));
                }
                Err(StageStop::Failed(detail)) => {
                    tracing::warn!(
                        plan = %plan.plan_id,
                        attempt,
                        detail = %detail,
                        "training attempt failed"
                    );
                    last_failure = detail;
                }
            }
        }
        let reason =
            format!("training failed after {attempts_used} attempts; last failure: {last_failure}");
        self.write_status(
            plan,
            "training",
            "failed",
            attempts_used,
            Some(reason.clone()),
        )
        .await;
        Ok(end(BuildState::Failed {
            stage: "training",
            attempts: attempts_used,
            reason,
        }))
    }

    /// The Map stage (design §3 Stage 2, §7): freeze the task assignment,
    /// recover accepted task records, dispatch the remaining tasks under
    /// the concurrency budget, and — once every file decision is in —
    /// freeze the immutable accepted manifest. That manifest is the stage's
    /// durable endpoint and the Reduce stage's binding.
    #[allow(clippy::too_many_lines)] // the recovery rules, spelled out once
    async fn map_stage(
        &self,
        plan: &BuildPlanRecord,
        source: &ObjectStore,
        state: &ObjectStore,
        training: &AcceptedTraining,
    ) -> Result<MapEnd, DriverError> {
        let end = |state: BuildState| MapEnd::Terminal(state);
        self.write_status(plan, "map", "in_progress", 0, None).await;

        if let Err(stop) = self.gate(plan).await {
            return Ok(end(self.gate_outcome(plan, "map", stop, 0).await));
        }

        // A scan-only training has no Map tasks at all; anything else over
        // a scan-only training is an internal inconsistency.
        let binding = training.map_binding();
        if binding.is_none() && plan.n_plan != 0 {
            let reason = "scan-only training over a nonempty pinned input".to_owned();
            self.write_status(plan, "map", "failed", 0, Some(reason.clone()))
                .await;
            return Ok(end(BuildState::Failed {
                stage: "map",
                attempts: 0,
                reason,
            }));
        }
        let scan_only = binding.is_none();
        let (training_id, routing, parsed_training) = match binding {
            Some((training_id, routing)) => (
                training_id,
                routing,
                Some(
                    training
                        .training
                        .clone()
                        .expect("a trained outcome carries its artifact"),
                ),
            ),
            None => (
                String::new(),
                MapRouting {
                    num_clusters: 0,
                    num_segments: 0,
                },
                None,
            ),
        };

        // The frozen assignment: load the persisted record, or compute and
        // persist it once. Recovery never re-partitions (design §7).
        let assignment = match self.load_or_freeze_assignment(state, plan).await {
            Ok(assignment) => assignment,
            Err(stop) => return Ok(end(self.gate_outcome(plan, "map", stop, 0).await)),
        };

        // A frozen accepted manifest is the stage's durable endpoint: an
        // existing one is verified and reused, never replaced or re-derived.
        // This runs before any freeze, so a crash between a previous
        // freeze and its outcome report cannot mint a second manifest.
        if let Some(manifest) = self.load_accepted_manifest(state, plan).await? {
            match self
                .validate_manifest(state, plan, &assignment, training, &manifest)
                .await
            {
                Ok(()) => {
                    self.write_status(plan, "map", "completed", 0, None).await;
                    return Ok(MapEnd::Complete(manifest));
                }
                Err(detail) => {
                    let reason =
                        format!("the frozen accepted manifest failed validation: {detail}");
                    self.write_status(plan, "map", "failed", 0, Some(reason.clone()))
                        .await;
                    return Ok(end(BuildState::Failed {
                        stage: "map",
                        attempts: 0,
                        reason,
                    }));
                }
            }
        }

        // Record-driven recovery per task: the highest attempt whose
        // record validates against the durable parts is that task's
        // accepted answer. Tasks without one run fresh attempts.
        let task_count = assignment.tasks.len();
        let mut accepted: Vec<Option<MapTaskRecord>> = vec![None; task_count];
        let mut next_attempt: HashMap<u32, u32> = HashMap::new();
        for task in &assignment.tasks {
            let records = self.list_map_records(state, plan, task.task_id).await?;
            let highest = records.first().map_or(1, |(attempt, _)| attempt + 1);
            next_attempt.insert(task.task_id, highest);
            for (attempt, record) in records {
                match self
                    .accept_map_record(state, plan, task, &training_id, routing, &record)
                    .await
                {
                    Ok(()) => {
                        tracing::info!(
                            plan = %plan.plan_id,
                            task = task.task_id,
                            attempt,
                            "map task recovered from its completion record"
                        );
                        accepted[task.task_id as usize] = Some(record);
                        break;
                    }
                    Err(AcceptFailure(detail)) => {
                        tracing::warn!(
                            plan = %plan.plan_id,
                            task = task.task_id,
                            attempt,
                            detail = %detail,
                            "map completion record cannot be accepted; the task will retry"
                        );
                    }
                }
            }
        }

        match self
            .dispatch_map_tasks(MapDispatchContext {
                plan,
                source,
                state,
                assignment: &assignment,
                training: parsed_training,
                training_id: &training_id,
                routing,
                accepted,
                next_attempt,
            })
            .await?
        {
            MapDispatch::Settled { accepted, attempts } => {
                // Every planned task has exactly one accepted attempt. The
                // records move into the freeze, which derives, persists and
                // reports the manifest — the Reduce boundary.
                let owned: Vec<(u32, u32, MapTaskRecord)> = accepted
                    .into_iter()
                    .enumerate()
                    .map(|(task_id, record)| {
                        let record = record.expect("every task accepted");
                        (
                            u32::try_from(task_id).expect("task count fits u32"),
                            record.attempt,
                            record,
                        )
                    })
                    .collect();
                let binding = if scan_only {
                    (None, None)
                } else {
                    (Some(training_id.clone()), Some(routing))
                };
                self.freeze_accepted_manifest(plan, state, binding, owned, attempts)
                    .await
            }
            MapDispatch::Terminal(state) => Ok(end(state)),
        }
    }

    /// Freeze the accepted manifest of a settled Map stage: derive it from
    /// the accepted task records, gate once more, and persist it as the
    /// immutable boundary Reduce consumes. A scan-only build freezes the
    /// empty manifest here.
    async fn freeze_accepted_manifest(
        &self,
        plan: &BuildPlanRecord,
        state: &ObjectStore,
        binding: (Option<String>, Option<MapRouting>),
        accepted: Vec<(u32, u32, MapTaskRecord)>,
        attempts_used: u32,
    ) -> Result<MapEnd, DriverError> {
        let accepted_refs: Vec<(u32, u32, &MapTaskRecord)> = accepted
            .iter()
            .map(|(task, attempt, record)| (*task, *attempt, record))
            .collect();
        let manifest =
            AcceptedManifest::derive(plan, binding.0.as_deref(), binding.1, &accepted_refs)
                .map_err(|err| {
                    DriverError::Config(format!("accepted manifest cannot be derived: {err}"))
                })?;
        let end = |state: BuildState| MapEnd::Terminal(state);
        if let Err(stop) = self.gate(plan).await {
            return Ok(end(self
                .gate_outcome(plan, "map", stop, attempts_used)
                .await));
        }
        let bytes = serde_json::to_vec_pretty(&manifest)
            .map_err(|err| DriverError::Config(format!("manifest encoding failed: {err}")))?;
        let key = accepted_manifest_key(
            &plan.tenant,
            &plan.index_id,
            &plan.plan_id,
            &manifest.manifest_id,
        );
        if let Err(err) = state.create_new(&key, bytes).await {
            let reason = format!("accepted manifest persistence failed: {err}");
            self.write_status(plan, "map", "failed", attempts_used, Some(reason.clone()))
                .await;
            return Ok(end(BuildState::Failed {
                stage: "map",
                attempts: attempts_used,
                reason,
            }));
        }
        self.write_status(plan, "map", "completed", attempts_used, None)
            .await;
        Ok(MapEnd::Complete(manifest))
    }

    /// The Reduce stage (design §3 Stage 3, §8): one task per ordinal over
    /// the frozen accepted manifest. Record-driven recovery per ordinal,
    /// dispatch under the concurrency budget, exactly one selected
    /// completion per ordinal including explicit empties, and — once every
    /// ordinal has one — the frozen output list (`completed-outputs.json`)
    /// as the stage's durable endpoint.
    #[allow(clippy::too_many_lines)] // the recovery rules, spelled out once
    async fn reduce_stage(
        &self,
        plan: &BuildPlanRecord,
        state: &ObjectStore,
        manifest: &AcceptedManifest,
        training: &AcceptedTraining,
    ) -> Result<BuildOutcome, DriverError> {
        self.write_status(plan, "reduce", "in_progress", 0, None)
            .await;
        if let Err(stop) = self.gate(plan).await {
            return Ok(build_outcome(
                plan,
                self.gate_outcome(plan, "reduce", stop, 0).await,
            ));
        }
        let training_id = training.training_id();
        let routing = training.actual_routing.map(|(k, s)| MapRouting {
            num_clusters: k,
            num_segments: s,
        });
        // A frozen output list is the stage's durable endpoint: an existing
        // one is verified and reused, never replaced or re-derived. This
        // runs before any freeze, so a crash between a previous freeze and
        // its outcome report cannot mint a second output list.
        if let Some(outputs) = self.load_completed_outputs(state, plan).await? {
            match self
                .validate_outputs(
                    state,
                    plan,
                    manifest,
                    training_id.as_deref(),
                    routing,
                    &outputs,
                )
                .await
            {
                Ok(details) => {
                    self.write_status(plan, "reduce", "completed", 0, None)
                        .await;
                    let segments = details
                        .iter()
                        .map(|detail| SegmentSummary {
                            ordinal: detail.ordinal,
                            segment_id: detail.segment_id.clone(),
                            key: detail.key.clone(),
                            length: detail.length,
                            total_vectors: detail.files.iter().map(|file| file.rows).sum(),
                        })
                        .collect::<Vec<SegmentSummary>>();
                    return Ok(build_outcome(
                        plan,
                        Self::reduce_complete_state(
                            manifest,
                            training,
                            training_id.as_deref(),
                            routing,
                            &segments,
                        ),
                    ));
                }
                Err(detail) => {
                    let reason = format!("the frozen output list failed validation: {detail}");
                    self.write_status(plan, "reduce", "failed", 0, Some(reason.clone()))
                        .await;
                    return Ok(build_outcome(
                        plan,
                        BuildState::Failed {
                            stage: "reduce",
                            attempts: 0,
                            reason,
                        },
                    ));
                }
            }
        }

        // Record-driven recovery per ordinal: the highest attempt whose
        // record validates against the durable object is that ordinal's
        // accepted answer. Ordinals without one run fresh attempts.
        let ordinal_count = routing.map_or(0, |r| r.num_segments);
        let mut accepted: Vec<Option<ReduceTaskRecord>> = vec![None; ordinal_count as usize];
        let mut next_attempt: HashMap<u32, u32> = HashMap::new();
        for ordinal in 0..ordinal_count {
            let records = self.list_reduce_records(state, plan, ordinal).await?;
            let highest = records.first().map_or(1, |(attempt, _)| attempt + 1);
            next_attempt.insert(ordinal, highest);
            for (attempt, record) in records {
                match self
                    .accept_reduce_record(
                        state,
                        plan,
                        manifest,
                        training_id.as_deref(),
                        routing,
                        &record,
                    )
                    .await
                {
                    Ok(_) => {
                        tracing::info!(
                            plan = %plan.plan_id,
                            ordinal,
                            attempt,
                            "reduce ordinal recovered from its completion record"
                        );
                        accepted[ordinal as usize] = Some(record);
                        break;
                    }
                    Err(AcceptFailure(detail)) => {
                        tracing::warn!(
                            plan = %plan.plan_id,
                            ordinal,
                            attempt,
                            detail = %detail,
                            "reduce completion record cannot be accepted; the ordinal will retry"
                        );
                    }
                }
            }
        }

        match self
            .dispatch_reduce_ordinals(ReduceDispatchContext {
                plan,
                state,
                manifest,
                training,
                training_id: &training_id,
                routing,
                accepted,
                next_attempt,
            })
            .await?
        {
            ReduceDispatch::Settled { accepted, attempts } => {
                let owned: Vec<(u32, u32, ReduceTaskRecord)> = accepted
                    .into_iter()
                    .enumerate()
                    .map(|(ordinal, record)| {
                        let record = record.expect("every ordinal accepted");
                        (
                            u32::try_from(ordinal).expect("ordinal count fits u32"),
                            record.attempt,
                            record,
                        )
                    })
                    .collect();
                self.freeze_outputs_manifest(
                    plan,
                    state,
                    manifest,
                    training,
                    training_id.as_deref(),
                    routing,
                    owned,
                    attempts,
                )
                .await
            }
            ReduceDispatch::Terminal(state) => Ok(build_outcome(plan, state)),
        }
    }

    /// Freeze the output list of a settled Reduce stage: derive it from the
    /// accepted records (which cross-checks the per-file accounting against
    /// the accepted manifest), gate once more, and persist it as the
    /// stage's immutable endpoint.
    #[allow(clippy::too_many_arguments)] // the freeze inputs, spelled out
    async fn freeze_outputs_manifest(
        &self,
        plan: &BuildPlanRecord,
        state: &ObjectStore,
        manifest: &AcceptedManifest,
        training: &AcceptedTraining,
        training_id: Option<&str>,
        routing: Option<MapRouting>,
        accepted: Vec<(u32, u32, ReduceTaskRecord)>,
        attempts_used: u32,
    ) -> Result<BuildOutcome, DriverError> {
        let accepted_refs: Vec<(u32, u32, &ReduceTaskRecord)> = accepted
            .iter()
            .map(|(ordinal, attempt, record)| (*ordinal, *attempt, record))
            .collect();
        let outputs = OutputsManifest::derive(plan, manifest, training_id, routing, &accepted_refs)
            .map_err(|err| DriverError::Config(format!("output list cannot be derived: {err}")))?;
        if let Err(stop) = self.gate(plan).await {
            return Ok(build_outcome(
                plan,
                self.gate_outcome(plan, "reduce", stop, attempts_used).await,
            ));
        }
        let bytes = serde_json::to_vec_pretty(&outputs)
            .map_err(|err| DriverError::Config(format!("output list encoding failed: {err}")))?;
        let key = completed_outputs_key(&plan.tenant, &plan.index_id, &plan.plan_id);
        if let Err(err) = state.create_new(&key, bytes).await {
            let reason = format!("output list persistence failed: {err}");
            self.write_status(
                plan,
                "reduce",
                "failed",
                attempts_used,
                Some(reason.clone()),
            )
            .await;
            return Ok(build_outcome(
                plan,
                BuildState::Failed {
                    stage: "reduce",
                    attempts: attempts_used,
                    reason,
                },
            ));
        }
        self.write_status(plan, "reduce", "completed", attempts_used, None)
            .await;
        let segments = segments_of(&outputs);
        Ok(build_outcome(
            plan,
            Self::reduce_complete_state(manifest, training, training_id, routing, &segments),
        ))
    }

    /// The whole-generation validation stage (design §3 Stage 4, §10): every
    /// referenced artifact's identity binding, length and checksum
    /// re-verified fresh from the store, the frozen output list re-derived
    /// from its records, and the exact per-row source identity audit over
    /// accepted spills versus final TIDX locators. Only a fully validated
    /// generation reaches the publication stage; anything else — failure,
    /// cancellation, invalidation, an uncertain artifact — stops before it.
    ///
    /// The evidence rules reuse Reduce's trusted verification where it
    /// exists (the worker's full payload readback, the driver's envelope
    /// recheck) and add what only publication can prove: the exact
    /// spill-record ↔ locator identity match per ordinal.
    async fn validate_stage(
        &self,
        plan: &BuildPlanRecord,
        state: &ObjectStore,
        manifest: &AcceptedManifest,
        training: &AcceptedTraining,
    ) -> Result<BuildOutcome, DriverError> {
        self.write_status(plan, "validating", "in_progress", 0, None)
            .await;
        if let Err(stop) = self.gate(plan).await {
            return Ok(build_outcome(
                plan,
                self.gate_outcome(plan, "validating", stop, 0).await,
            ));
        }

        // The training artifact, re-verified independently: the record the
        // build accepted re-read fresh, its artifact re-read and
        // re-checksummed, its bindings re-parsed (design §3: "verify that
        // every Reduce result used the same accepted manifest, training and
        // finalized plan").
        if let Err(reason) = self.verify_training_artifact(state, plan, training).await {
            self.write_status(plan, "validating", "failed", 0, Some(reason.clone()))
                .await;
            return Ok(build_outcome(
                plan,
                BuildState::Failed {
                    stage: "validating",
                    attempts: 0,
                    reason,
                },
            ));
        }

        // The frozen output list: the Reduce stage's durable endpoint and
        // the audit's binding. Its records are re-read, re-accepted
        // (envelope recheck) and the content re-derived — the same
        // validation recovery runs, so a resumed validation sees exactly
        // what a first pass saw.
        let Some(outputs) = self.load_completed_outputs(state, plan).await? else {
            let reason = "the frozen output list is missing; the Reduce stage's endpoint is \
                          absent and nothing can be validated or published"
                .to_owned();
            self.write_status(plan, "validating", "failed", 0, Some(reason.clone()))
                .await;
            return Ok(build_outcome(
                plan,
                BuildState::Failed {
                    stage: "validating",
                    attempts: 0,
                    reason,
                },
            ));
        };
        let training_id = training.training_id();
        let routing = training.actual_routing.map(|(k, s)| MapRouting {
            num_clusters: k,
            num_segments: s,
        });
        let details = match self
            .validate_outputs(
                state,
                plan,
                manifest,
                training_id.as_deref(),
                routing,
                &outputs,
            )
            .await
        {
            Ok(details) => details,
            Err(reason) => {
                self.write_status(plan, "validating", "failed", 0, Some(reason.clone()))
                    .await;
                return Ok(build_outcome(
                    plan,
                    BuildState::Failed {
                        stage: "validating",
                        attempts: 0,
                        reason,
                    },
                ));
            }
        };

        // The per-ordinal source-row identity audit: accepted spill records
        // versus final locators, exact match per ordinal. A count-only
        // generation-wide check cannot catch a duplicate paired with an
        // omission; this can.
        if let Err(stop) = self
            .dispatch_audit_ordinals(plan, state, manifest, training, &outputs)
            .await
        {
            return Ok(build_outcome(
                plan,
                self.gate_outcome(plan, "validating", stop, 0).await,
            ));
        }

        self.write_status(plan, "validating", "completed", 0, None)
            .await;
        tracing::info!(
            plan = %plan.plan_id,
            segments = details.len(),
            "validation stage completed"
        );
        self.publish_stage(plan, state, manifest, training, &outputs, &details)
            .await
    }

    /// Dispatch the per-ordinal identity audits through a `JoinSet` under
    /// the concurrency budget. The audit is read-only over immutable
    /// artifacts: a retry re-runs the same ordinal with fresh local runs
    /// and no new identities. An invalidated or cancelled audit is terminal
    /// for the build; an ordinal that exhausts its budget fails the stage.
    /// Returns the attempts the dispatch consumed; a stop carries the
    /// stage's stop taxonomy, which the caller maps to the outcome.
    #[allow(clippy::too_many_lines)] // the dispatch rules, spelled out once
    async fn dispatch_audit_ordinals(
        &self,
        plan: &BuildPlanRecord,
        state: &ObjectStore,
        manifest: &AcceptedManifest,
        training: &AcceptedTraining,
        outputs: &OutputsManifest,
    ) -> Result<u32, StageStop> {
        let Some(routing) = outputs.routing else {
            // A declared scan-only generation has no ordinals and no
            // segments; its coverage was validated above from the empty
            // output list and the empty plan inputs.
            return Ok(0);
        };
        let training_id = training
            .training_id()
            .expect("a routed output list binds training");
        let selected: HashMap<u32, AcceptedOutput> = outputs
            .outputs
            .iter()
            .map(|output| (output.ordinal, output.clone()))
            .collect();
        let mut pending: VecDeque<u32> = (0..routing.num_segments).collect();
        let mut used: HashMap<u32, u32> = HashMap::new();
        let mut set: JoinSet<(u32, Result<u64, StageStop>)> = JoinSet::new();
        let mut running = 0usize;
        let mut attempts_used = 0u32;
        loop {
            while running < self.config.max_stage_concurrency {
                let Some(ordinal) = pending.pop_front() else {
                    break;
                };
                if let Err(stop) = self.gate(plan).await {
                    set.abort_all();
                    return Err(stop);
                }
                // The per-ordinal attempt count feeds the retry-cap check
                // when a worker reports Failed below.
                used.entry(ordinal).and_modify(|c| *c += 1).or_insert(1);
                let worker = AuditWorker {
                    plan: plan.clone(),
                    state: state.clone(),
                    manifest: Arc::new(manifest.clone()),
                    training_id: training_id.clone(),
                    ordinal,
                    output: selected.get(&ordinal).cloned(),
                    budget: self.config.audit_budget.clone(),
                    checkpoint: Arc::new(RevisionCheckpoint {
                        service: Arc::clone(&self.service),
                        plan: plan.clone(),
                        check_every: self.config.audit_budget.check_every_objects,
                        calls: AtomicU32::new(0),
                        cancel: Arc::clone(&self.cancel),
                    }),
                };
                set.spawn(async move {
                    let result = worker.run().await;
                    (ordinal, result)
                });
                running += 1;
                attempts_used += 1;
            }
            if running == 0 {
                break;
            }
            let Some(joined) = set.join_next().await else {
                break;
            };
            running -= 1;
            let (ordinal, result) = match joined {
                Ok(pair) => pair,
                Err(err) => {
                    set.abort_all();
                    return Err(StageStop::Failed(format!("audit worker failed: {err}")));
                }
            };
            match result {
                Ok(rows) => {
                    tracing::info!(
                        plan = %plan.plan_id,
                        ordinal,
                        rows,
                        "ordinal's source-row identity audit passed"
                    );
                }
                Err(StageStop::Invalidated(reason)) => {
                    set.abort_all();
                    return Err(StageStop::Invalidated(reason));
                }
                Err(StageStop::Cancelled) => {
                    set.abort_all();
                    return Err(StageStop::Cancelled);
                }
                Err(StageStop::Failed(detail)) => {
                    tracing::warn!(
                        plan = %plan.plan_id,
                        ordinal,
                        detail = %detail,
                        "ordinal identity audit failed"
                    );
                    let used_count = used.get(&ordinal).copied().unwrap_or(0);
                    if used_count >= self.config.max_stage_attempts {
                        set.abort_all();
                        return Err(StageStop::Failed(format!(
                            "ordinal {ordinal}'s identity audit failed after {used_count} \
                             attempts: {detail}"
                        )));
                    }
                    pending.push_back(ordinal);
                }
            }
        }
        Ok(attempts_used)
    }

    /// Re-verify the frozen training artifact end to end: the accepted
    /// attempt's record re-read fresh, its artifact re-read, re-checksummed
    /// and re-parsed against the plan. The training stage's own acceptance
    /// did this once; the publication gate does it again because only the
    /// store's current bytes count.
    async fn verify_training_artifact(
        &self,
        state: &ObjectStore,
        plan: &BuildPlanRecord,
        training: &AcceptedTraining,
    ) -> Result<(), String> {
        let key = training_record_key(
            &plan.tenant,
            &plan.index_id,
            &plan.plan_id,
            training.record.attempt,
        );
        let Some(bytes) = state
            .read_plain(&key)
            .await
            .map_err(|err| err.to_string())?
        else {
            return Err(format!(
                "the accepted training record `{key}` is missing from the store"
            ));
        };
        let record: TrainingRecord = serde_json::from_slice(&bytes)
            .map_err(|err| format!("the training record `{key}` is corrupt: {err}"))?;
        if record != training.record {
            return Err(format!(
                "the training record at `{key}` differs from the attempt the build accepted"
            ));
        }
        self.accept_record(state, plan, &record)
            .await
            .map(|_| ())
            .map_err(|failure| failure.0)
    }

    /// The publication stage (design §11, TIDX design §9.4): construct the
    /// complete index meta from the validated facts, persist the publish
    /// intent binding the candidate and the original condition, re-run the
    /// §4.1 gate immediately before the CAS, then publish through exactly
    /// one conditional write with the condition captured at build start.
    /// A conflict preserves the winner; an ambiguous ending is reported as
    /// unknown and never resolved by refreshing or overwriting.
    #[allow(clippy::too_many_lines)] // the publication rules, spelled out once
    async fn publish_stage(
        &self,
        plan: &BuildPlanRecord,
        state: &ObjectStore,
        manifest: &AcceptedManifest,
        training: &AcceptedTraining,
        outputs: &OutputsManifest,
        details: &[SegmentDetail],
    ) -> Result<BuildOutcome, DriverError> {
        self.write_status(plan, "publishing", "in_progress", 0, None)
            .await;
        if let Err(stop) = self.gate(plan).await {
            return Ok(build_outcome(
                plan,
                self.gate_outcome(plan, "publishing", stop, 0).await,
            ));
        }
        let meta = match Self::construct_meta(plan, manifest, training, outputs, details) {
            Ok(meta) => meta,
            Err(reason) => {
                self.write_status(plan, "publishing", "failed", 0, Some(reason.clone()))
                    .await;
                return Ok(build_outcome(
                    plan,
                    BuildState::Failed {
                        stage: "publishing",
                        attempts: 0,
                        reason: format!("the publication candidate cannot be built: {reason}"),
                    },
                ));
            }
        };
        if let Err(reason) = crate::meta::validate(&meta, plan, training.actual_routing) {
            let reason = format!("the constructed index meta fails its own validation: {reason}");
            self.write_status(plan, "publishing", "failed", 0, Some(reason.clone()))
                .await;
            return Ok(build_outcome(
                plan,
                BuildState::Failed {
                    stage: "publishing",
                    attempts: 0,
                    reason,
                },
            ));
        }
        let bytes = match serde_json::to_vec_pretty(&meta) {
            Ok(bytes) => bytes,
            Err(err) => {
                let reason = format!("the index meta cannot be encoded: {err}");
                self.write_status(plan, "publishing", "failed", 0, Some(reason.clone()))
                    .await;
                return Ok(build_outcome(
                    plan,
                    BuildState::Failed {
                        stage: "publishing",
                        attempts: 0,
                        reason,
                    },
                ));
            }
        };

        // The gate immediately before the CAS (design §11): a change ends
        // the build as invalidated; a read error does not authorize
        // publication. The window between this check and the conditional
        // write is real and acknowledged — Source, Mount and index meta are
        // separate objects, and the published binding is what lets a later
        // query reject a late write.
        if let Err(stop) = self.gate(plan).await {
            return Ok(build_outcome(
                plan,
                self.gate_outcome(plan, "publishing", stop, 0).await,
            ));
        }
        let verdict = match attempt_publication(state, plan, bytes).await {
            Ok((verdict, _intent)) => verdict,
            Err(stop) => {
                return Ok(build_outcome(
                    plan,
                    self.gate_outcome(plan, "publishing", stop, 0).await,
                ));
            }
        };
        let outcome = match verdict {
            PublicationOutcome::Published { created } => {
                self.write_status(plan, "publishing", "published", 0, None)
                    .await;
                tracing::info!(
                    plan = %plan.plan_id,
                    generation = %plan.index_generation,
                    created,
                    "index meta published"
                );
                let summaries = details
                    .iter()
                    .map(|detail| SegmentSummary {
                        ordinal: detail.ordinal,
                        segment_id: detail.segment_id.clone(),
                        key: detail.key.clone(),
                        length: detail.length,
                        total_vectors: detail.files.iter().map(|file| file.rows).sum(),
                    })
                    .collect();
                BuildState::Published {
                    manifest_id: manifest.manifest_id.clone(),
                    training_id: training.training_id(),
                    actual_routing: training.actual_routing,
                    indexed_files: u32::try_from(manifest.indexed_files.len())
                        .expect("file count fits u32"),
                    indexed_rows: manifest
                        .indexed_files
                        .iter()
                        .map(|file| file.indexed_row_count)
                        .sum(),
                    scan_files: u32::try_from(manifest.scan_files.len())
                        .expect("file count fits u32"),
                    segments: summaries,
                    empty_ordinals: outputs
                        .outputs
                        .iter()
                        .filter(|output| matches!(output.outcome, ReduceOutcome::Empty { .. }))
                        .map(|output| output.ordinal)
                        .collect(),
                    sample: Some(training.record.sample.clone()),
                    created,
                }
            }
            PublicationOutcome::Conflict => {
                self.write_status(plan, "publishing", "conflict", 0, None)
                    .await;
                BuildState::PublishConflict
            }
            PublicationOutcome::Unknown { detail } => {
                self.write_status(plan, "publishing", "unknown", 0, Some(detail.clone()))
                    .await;
                BuildState::PublishUnknown { detail }
            }
        };
        Ok(build_outcome(plan, outcome))
    }

    /// Construct the publication candidate from the validated facts. Every
    /// input here has already been proven: the accepted manifest's file
    /// partition, the output list's selected completions, the re-verified
    /// training descriptor, and each segment's freshly checked envelope
    /// (which pinned the footer placement the meta references).
    fn construct_meta(
        plan: &BuildPlanRecord,
        manifest: &AcceptedManifest,
        training: &AcceptedTraining,
        outputs: &OutputsManifest,
        details: &[SegmentDetail],
    ) -> Result<IndexMeta, String> {
        let total_indexed: u64 = manifest
            .indexed_files
            .iter()
            .map(|file| file.indexed_row_count)
            .sum();
        let indexed_rows: Vec<(u32, u64)> = manifest
            .indexed_files
            .iter()
            .map(|file| (file.input_file_id, file.indexed_row_count))
            .collect();
        let scan_files: Vec<u32> = manifest
            .scan_files
            .iter()
            .map(|file| file.input_file_id)
            .collect();
        // The zero-indexed-vector contract (§5): any generation with no
        // indexed rows — a scan-only training over an empty pinned input, or
        // a trained build whose every ordinal came out empty — publishes
        // without training, routing or segments. Build artifacts may retain
        // the training result; the published generation omits it.
        let trained = match &training.record.outcome {
            TrainingOutcome::Trained {
                training_id,
                artifact_key,
                artifact_len,
                artifact_crc32c,
                ..
            } if total_indexed > 0 => Some((
                training_id.clone(),
                artifact_key.clone(),
                *artifact_len,
                *artifact_crc32c,
            )),
            _ => None,
        };
        let routing = training
            .actual_routing
            .filter(|_| total_indexed > 0)
            .map(|(k, s)| MapRouting {
                num_clusters: k,
                num_segments: s,
            });
        let empty_ordinals: Vec<u32> = outputs
            .outputs
            .iter()
            .filter(|output| matches!(output.outcome, ReduceOutcome::Empty { .. }))
            .map(|output| output.ordinal)
            .collect();
        let segments = details
            .iter()
            .map(|detail| MetaSegmentInput {
                ordinal: detail.ordinal,
                segment_id: detail.segment_id.clone(),
                object_key: detail.key.clone(),
                length: detail.length,
                footer_offset: detail.footer_offset,
                footer_len: detail.footer_len,
                referenced_files: detail.files.iter().map(|file| file.input_file_id).collect(),
            })
            .collect::<Vec<MetaSegmentInput>>();
        crate::meta::build(
            plan,
            trained,
            routing,
            &empty_ordinals,
            &segments,
            &indexed_rows,
            &scan_files,
        )
    }

    /// The terminal `ReduceComplete` outcome for a frozen output list.
    fn reduce_complete_state(
        manifest: &AcceptedManifest,
        training: &AcceptedTraining,
        training_id: Option<&str>,
        routing: Option<MapRouting>,
        segments: &[SegmentSummary],
    ) -> BuildState {
        let empty_ordinals = outputs_empty_ordinals(segments, routing);
        BuildState::ReduceComplete {
            manifest_id: manifest.manifest_id.clone(),
            training_id: training_id.map(str::to_owned),
            actual_routing: routing.map(|r| (r.num_clusters, r.num_segments)),
            indexed_files: u32::try_from(manifest.indexed_files.len())
                .expect("file count fits u32"),
            indexed_rows: manifest
                .indexed_files
                .iter()
                .map(|file| file.indexed_row_count)
                .sum(),
            scan_files: u32::try_from(manifest.scan_files.len()).expect("file count fits u32"),
            segments: segments.to_vec(),
            empty_ordinals,
            sample: Some(training.record.sample.clone()),
        }
    }

    /// The Reduce dispatch loop: run the remaining ordinals through a
    /// `JoinSet` under the concurrency budget, retrying each under the
    /// per-ordinal budget until one attempt is accepted or the stage stops.
    #[allow(clippy::too_many_lines)] // the dispatch rules, spelled out once
    async fn dispatch_reduce_ordinals(
        &self,
        ctx: ReduceDispatchContext<'_>,
    ) -> Result<ReduceDispatch, DriverError> {
        let ReduceDispatchContext {
            plan,
            state,
            manifest,
            training,
            training_id,
            routing,
            mut accepted,
            mut next_attempt,
        } = ctx;
        let ordinal_count = routing.map_or(0, |r| r.num_segments);
        let mut attempts_used = 0u32;
        let end = |state: BuildState| ReduceDispatch::Terminal(state);
        let mut pending: VecDeque<u32> = (0..ordinal_count)
            .filter(|ordinal| accepted[*ordinal as usize].is_none())
            .collect();
        let mut per_ordinal_attempts: HashMap<u32, u32> = HashMap::new();
        let mut set: JoinSet<(u32, Result<ReduceAttemptSuccess, StageStop>)> = JoinSet::new();
        let mut running = 0usize;
        loop {
            while running < self.config.max_stage_concurrency {
                let Some(ordinal) = pending.pop_front() else {
                    break;
                };
                if let Err(stop) = self.gate(plan).await {
                    set.abort_all();
                    return Ok(end(self
                        .gate_outcome(plan, "reduce", stop, attempts_used)
                        .await));
                }
                let attempt = next_attempt[&ordinal];
                next_attempt.insert(ordinal, attempt + 1);
                attempts_used += 1;
                per_ordinal_attempts
                    .entry(ordinal)
                    .and_modify(|count| *count += 1)
                    .or_insert(1);
                let worker = ReduceWorker {
                    plan: plan.clone(),
                    state: state.clone(),
                    manifest: Arc::new(manifest.clone()),
                    training: training
                        .training
                        .clone()
                        .expect("reduce only dispatches over a trained outcome"),
                    training_id: training_id
                        .clone()
                        .expect("reduce only dispatches over a trained outcome"),
                    routing: routing.expect("reduce only dispatches over a trained outcome"),
                    ordinal,
                    attempt,
                    budget: self.config.reduce_budget.clone(),
                    checkpoint: Arc::new(RevisionCheckpoint {
                        service: Arc::clone(&self.service),
                        plan: plan.clone(),
                        check_every: self.config.reduce_budget.check_every_parts,
                        calls: AtomicU32::new(0),
                        cancel: Arc::clone(&self.cancel),
                    }),
                };
                set.spawn(async move {
                    let result = worker.run().await;
                    (ordinal, result)
                });
                running += 1;
            }
            if running == 0 {
                break;
            }
            let Some(joined) = set.join_next().await else {
                break;
            };
            running -= 1;
            let (ordinal, result) = match joined {
                Ok(pair) => pair,
                Err(err) => {
                    // A panicked worker is a stage failure: no record was
                    // written, so recovery retries the ordinal.
                    set.abort_all();
                    let reason = format!("reduce worker failed: {err}");
                    self.write_status(
                        plan,
                        "reduce",
                        "failed",
                        attempts_used,
                        Some(reason.clone()),
                    )
                    .await;
                    return Ok(end(BuildState::Failed {
                        stage: "reduce",
                        attempts: attempts_used,
                        reason,
                    }));
                }
            };
            match result {
                Ok(success) => {
                    // Acceptance: the gate again, then independent
                    // verification of the durable object envelope. A result
                    // arriving after invalidation is refused — the
                    // late-result rule.
                    if let Err(stop) = self.gate(plan).await {
                        set.abort_all();
                        return Ok(end(self
                            .gate_outcome(plan, "reduce", stop, attempts_used)
                            .await));
                    }
                    if success.ordinal != ordinal || success.record.ordinal != ordinal {
                        set.abort_all();
                        let reason = format!(
                            "reduce worker for ordinal {ordinal} returned a result for ordinal {}",
                            success.record.ordinal
                        );
                        self.write_status(
                            plan,
                            "reduce",
                            "failed",
                            attempts_used,
                            Some(reason.clone()),
                        )
                        .await;
                        return Ok(end(BuildState::Failed {
                            stage: "reduce",
                            attempts: attempts_used,
                            reason,
                        }));
                    }
                    match self
                        .accept_reduce_record(
                            state,
                            plan,
                            manifest,
                            training_id.as_deref(),
                            routing,
                            &success.record,
                        )
                        .await
                    {
                        Ok(_) => {
                            match &success.record.outcome {
                                ReduceOutcome::Segment {
                                    segment_id,
                                    length,
                                    total_vectors,
                                    chunk_count,
                                    nonempty_clusters,
                                    ..
                                } => tracing::info!(
                                    plan = %plan.plan_id,
                                    ordinal,
                                    attempt = success.attempt,
                                    segment = %segment_id,
                                    vectors = *total_vectors,
                                    chunks = *chunk_count,
                                    nonempty_clusters = *nonempty_clusters,
                                    bytes = *length,
                                    "reduce segment accepted"
                                ),
                                ReduceOutcome::Empty { reason } => tracing::info!(
                                    plan = %plan.plan_id,
                                    ordinal,
                                    attempt = success.attempt,
                                    reason = %reason,
                                    "reduce ordinal accepted as empty"
                                ),
                            }
                            accepted[ordinal as usize] = Some(success.record);
                        }
                        Err(AcceptFailure(detail)) => {
                            tracing::warn!(
                                plan = %plan.plan_id,
                                ordinal,
                                attempt = success.attempt,
                                detail = %detail,
                                "reduce worker result was not accepted"
                            );
                            pending.push_back(ordinal);
                        }
                    }
                }
                Err(StageStop::Invalidated(reason)) => {
                    set.abort_all();
                    return Ok(end(BuildState::Invalidated {
                        stage: "reduce",
                        reason,
                    }));
                }
                Err(StageStop::Cancelled) => {
                    set.abort_all();
                    self.write_status(plan, "reduce", "cancelled", attempts_used, None)
                        .await;
                    return Ok(end(BuildState::Cancelled {
                        stage: "reduce",
                        attempts: attempts_used,
                    }));
                }
                Err(StageStop::Failed(detail)) => {
                    pending.push_back(ordinal);
                    tracing::warn!(
                        plan = %plan.plan_id,
                        ordinal,
                        detail = %detail,
                        "reduce attempt failed"
                    );
                }
            }
            // Budget check after every settled result: an ordinal that has
            // used up its retries while still unaccepted fails the stage.
            for &ordinal in &pending {
                let used = per_ordinal_attempts.get(&ordinal).copied().unwrap_or(0);
                let index = usize::try_from(ordinal).expect("ordinals fit usize");
                if used >= self.config.max_stage_attempts && accepted[index].is_none() {
                    set.abort_all();
                    let reason = format!(
                        "reduce ordinal {ordinal} failed after {used} attempts without an \
                         accepted completion record"
                    );
                    self.write_status(
                        plan,
                        "reduce",
                        "failed",
                        attempts_used,
                        Some(reason.clone()),
                    )
                    .await;
                    return Ok(end(BuildState::Failed {
                        stage: "reduce",
                        attempts: attempts_used,
                        reason,
                    }));
                }
            }
        }
        Ok(ReduceDispatch::Settled {
            accepted,
            attempts: attempts_used,
        })
    }

    /// List one ordinal's completion records, highest attempt first.
    /// Undecodable objects are retryable garbage a later attempt supersedes.
    async fn list_reduce_records(
        &self,
        state: &ObjectStore,
        plan: &BuildPlanRecord,
        ordinal: u32,
    ) -> Result<Vec<(u32, ReduceTaskRecord)>, DriverError> {
        let prefix = reduce_ordinal_prefix(&plan.tenant, &plan.index_id, &plan.plan_id, ordinal);
        let keys = state.list(&prefix).await?;
        let mut records = Vec::new();
        for key in keys {
            let name = key.rsplit('/').next().unwrap_or(&key);
            let Some(stem) = name.strip_suffix(".json") else {
                continue;
            };
            let Ok(attempt) = stem.parse::<u32>() else {
                continue;
            };
            let Some(bytes) = state.read_plain(&key).await? else {
                continue;
            };
            match serde_json::from_slice::<ReduceTaskRecord>(&bytes) {
                Ok(record) => records.push((attempt, record)),
                Err(err) => tracing::warn!(
                    key = %key,
                    error = %err,
                    "ignoring an undecodable reduce record"
                ),
            }
        }
        records.sort_by_key(|(attempt, _)| std::cmp::Reverse(*attempt));
        Ok(records)
    }

    /// Verify one Reduce completion record against durable truth:
    /// structural validation against the plan, the accepted manifest and
    /// the frozen training, then — for a segment outcome — the remote
    /// object's envelope read fresh from the store (identity, length,
    /// checksum). Returns the footer placement the validated envelope
    /// pinned; `None` for an explicit empty outcome.
    async fn accept_reduce_record(
        &self,
        state: &ObjectStore,
        plan: &BuildPlanRecord,
        manifest: &AcceptedManifest,
        training_id: Option<&str>,
        routing: Option<MapRouting>,
        record: &ReduceTaskRecord,
    ) -> Result<Option<SegmentTailInfo>, AcceptFailure> {
        let Some(training_id) = training_id else {
            return Err(AcceptFailure(
                "the build has no frozen training binding".to_owned(),
            ));
        };
        let Some(routing) = routing else {
            return Err(AcceptFailure("the build has no frozen routing".to_owned()));
        };
        record
            .validate(plan, manifest, training_id, routing)
            .map_err(AcceptFailure)?;
        if let ReduceOutcome::Segment {
            segment_id,
            key,
            length,
            footer_crc32c,
            ..
        } = &record.outcome
        {
            let generation = uuid::Uuid::parse_str(&plan.index_generation)
                .map_err(|_| AcceptFailure("plan generation is not a UUID".to_owned()))?;
            let segment = uuid::Uuid::parse_str(segment_id)
                .map_err(|_| AcceptFailure("record segment id is not a UUID".to_owned()))?;
            return verify_segment_envelope(
                state,
                key,
                *length,
                generation,
                segment,
                *footer_crc32c,
            )
            .await
            .map(Some)
            .map_err(AcceptFailure);
        }
        Ok(None)
    }

    /// Load the build's frozen output list, if one exists.
    async fn load_completed_outputs(
        &self,
        state: &ObjectStore,
        plan: &BuildPlanRecord,
    ) -> Result<Option<OutputsManifest>, DriverError> {
        let key = completed_outputs_key(&plan.tenant, &plan.index_id, &plan.plan_id);
        let Some(bytes) = state.read_plain(&key).await? else {
            return Ok(None);
        };
        let outputs: OutputsManifest = serde_json::from_slice(&bytes).map_err(|err| {
            DriverError::Config(format!("output list at `{key}` is corrupt: {err}"))
        })?;
        Ok(Some(outputs))
    }

    /// Verify a frozen output list end to end: every named record must
    /// exist, validate and accept against durable truth, and the list must
    /// equal the content those records derive. Returns the validated
    /// segment facts — including the footer placement each envelope recheck
    /// pinned — the publication meta references.
    #[allow(clippy::too_many_arguments)] // the verification inputs, spelled out
    async fn validate_outputs(
        &self,
        state: &ObjectStore,
        plan: &BuildPlanRecord,
        manifest: &AcceptedManifest,
        training_id: Option<&str>,
        routing: Option<MapRouting>,
        outputs: &OutputsManifest,
    ) -> Result<Vec<SegmentDetail>, String> {
        let mut records: Vec<(u32, u32, ReduceTaskRecord)> = Vec::new();
        let mut tails: HashMap<u32, SegmentTailInfo> = HashMap::new();
        for output in &outputs.outputs {
            let key = reduce_record_key(
                &plan.tenant,
                &plan.index_id,
                &plan.plan_id,
                output.ordinal,
                output.attempt,
            );
            let Some(bytes) = state
                .read_plain(&key)
                .await
                .map_err(|err| err.to_string())?
            else {
                return Err(format!(
                    "output ordinal {}'s record `{key}` is missing",
                    output.ordinal
                ));
            };
            let record: ReduceTaskRecord = serde_json::from_slice(&bytes)
                .map_err(|err| format!("output record `{key}` is corrupt: {err}"))?;
            if record.attempt != output.attempt || record.ordinal != output.ordinal {
                return Err(format!(
                    "output record `{key}` does not match the output's identity"
                ));
            }
            if record.outcome != output.outcome {
                return Err(format!(
                    "output ordinal {}'s recorded outcome differs from the frozen list",
                    output.ordinal
                ));
            }
            let tail = self
                .accept_reduce_record(state, plan, manifest, training_id, routing, &record)
                .await
                .map_err(|AcceptFailure(detail)| detail)?;
            if let Some(tail) = tail {
                tails.insert(output.ordinal, tail);
            }
            records.push((output.ordinal, output.attempt, record));
        }
        let accepted_refs: Vec<(u32, u32, &ReduceTaskRecord)> = records
            .iter()
            .map(|(ordinal, attempt, record)| (*ordinal, *attempt, record))
            .collect();
        outputs
            .validate(plan, manifest, training_id, routing, &accepted_refs)
            .map_err(|detail| {
                format!("output list content does not match its records: {detail}")
            })?;
        // (The content equality above already re-derived the list from its
        // records, cross-checking the per-file accounting against the
        // accepted manifest.)
        // Pair each segment outcome's identity facts with the footer
        // placement its envelope recheck pinned.
        let mut details = Vec::new();
        for output in &outputs.outputs {
            let ReduceOutcome::Segment {
                segment_id,
                key,
                length,
                files,
                ..
            } = &output.outcome
            else {
                continue;
            };
            let tail = tails.get(&output.ordinal).ok_or_else(|| {
                format!(
                    "output ordinal {}'s envelope was not rechecked",
                    output.ordinal
                )
            })?;
            details.push(SegmentDetail {
                ordinal: output.ordinal,
                segment_id: segment_id.clone(),
                key: key.clone(),
                length: *length,
                footer_offset: tail.footer_offset,
                footer_len: tail.footer_len,
                files: files.clone(),
            });
        }
        Ok(details)
    }

    /// The Map dispatch loop: run the remaining tasks through a `JoinSet`
    /// under the concurrency budget, retrying each under the per-task
    /// budget until one attempt is accepted or the stage stops. Returns the
    /// accepted records of every task, or the terminal state that ended the
    /// stage early.
    #[allow(clippy::too_many_lines)] // the dispatch rules, spelled out once
    async fn dispatch_map_tasks(
        &self,
        ctx: MapDispatchContext<'_>,
    ) -> Result<MapDispatch, DriverError> {
        let MapDispatchContext {
            plan,
            source,
            state,
            assignment,
            training,
            training_id,
            routing,
            mut accepted,
            mut next_attempt,
        } = ctx;
        let mut attempts_used = 0u32;
        let end = |state: BuildState| MapDispatch::Terminal(state);
        let mut pending: VecDeque<u32> = assignment
            .tasks
            .iter()
            .filter(|task| accepted[task.task_id as usize].is_none())
            .map(|task| task.task_id)
            .collect();
        let mut per_task_attempts: HashMap<u32, u32> = HashMap::new();
        let mut set: JoinSet<(u32, Result<MapAttemptSuccess, StageStop>)> = JoinSet::new();
        let mut running = 0usize;
        loop {
            while running < self.config.max_stage_concurrency {
                let Some(task_id) = pending.pop_front() else {
                    break;
                };
                if let Err(stop) = self.gate(plan).await {
                    set.abort_all();
                    return Ok(end(self
                        .gate_outcome(plan, "map", stop, attempts_used)
                        .await));
                }
                let attempt = next_attempt[&task_id];
                next_attempt.insert(task_id, attempt + 1);
                attempts_used += 1;
                per_task_attempts
                    .entry(task_id)
                    .and_modify(|count| *count += 1)
                    .or_insert(1);
                let worker = MapWorker {
                    plan: plan.clone(),
                    source: source.clone(),
                    state: state.clone(),
                    training: training
                        .clone()
                        .expect("a task is only dispatched over a trained outcome"),
                    training_id: training_id.to_owned(),
                    routing,
                    task: assignment.tasks[task_id as usize].clone(),
                    attempt,
                    budget: self.config.map_budget.clone(),
                    checkpoint: Arc::new(RevisionCheckpoint {
                        service: Arc::clone(&self.service),
                        plan: plan.clone(),
                        check_every: self.config.map_budget.check_every_row_groups,
                        calls: AtomicU32::new(0),
                        cancel: Arc::clone(&self.cancel),
                    }),
                };
                set.spawn(async move {
                    let result = worker.run().await;
                    (task_id, result)
                });
                running += 1;
            }
            if running == 0 {
                break;
            }
            let Some(joined) = set.join_next().await else {
                break;
            };
            running -= 1;
            let (task_id, result) = match joined {
                Ok(pair) => pair,
                Err(err) => {
                    // A panicked worker is a stage failure: no record was
                    // written, so recovery retries the task.
                    set.abort_all();
                    let reason = format!("map worker failed: {err}");
                    self.write_status(plan, "map", "failed", attempts_used, Some(reason.clone()))
                        .await;
                    return Ok(end(BuildState::Failed {
                        stage: "map",
                        attempts: attempts_used,
                        reason,
                    }));
                }
            };
            match result {
                Ok(success) => {
                    // Acceptance: the gate again, then independent
                    // verification of the durable parts. A result arriving
                    // after invalidation is refused — the late-result rule.
                    if let Err(stop) = self.gate(plan).await {
                        set.abort_all();
                        return Ok(end(self
                            .gate_outcome(plan, "map", stop, attempts_used)
                            .await));
                    }
                    if success.task_id != task_id || success.record.task_id != task_id {
                        set.abort_all();
                        let reason = format!(
                            "map worker for task {task_id} returned a result for task {}",
                            success.record.task_id
                        );
                        self.write_status(
                            plan,
                            "map",
                            "failed",
                            attempts_used,
                            Some(reason.clone()),
                        )
                        .await;
                        return Ok(end(BuildState::Failed {
                            stage: "map",
                            attempts: attempts_used,
                            reason,
                        }));
                    }
                    match self
                        .accept_map_record(
                            state,
                            plan,
                            &assignment.tasks[task_id as usize],
                            training_id,
                            routing,
                            &success.record,
                        )
                        .await
                    {
                        Ok(()) => {
                            let record = &success.record;
                            tracing::info!(
                                plan = %plan.plan_id,
                                task = task_id,
                                attempt = success.attempt,
                                files = record.files.len(),
                                indexed_files =
                                    record.files.iter().filter(|file| file.indexed).count(),
                                indexed_rows =
                                    record.files.iter().map(|file| file.indexed_rows).sum::<u64>(),
                                spill_parts = record.spills.len(),
                                "map task accepted"
                            );
                            accepted[task_id as usize] = Some(success.record);
                        }
                        Err(AcceptFailure(detail)) => {
                            tracing::warn!(
                                plan = %plan.plan_id,
                                task = task_id,
                                attempt = success.attempt,
                                detail = %detail,
                                "map worker result was not accepted"
                            );
                            pending.push_back(task_id);
                        }
                    }
                }
                Err(StageStop::Invalidated(reason)) => {
                    set.abort_all();
                    return Ok(end(BuildState::Invalidated {
                        stage: "map",
                        reason,
                    }));
                }
                Err(StageStop::Cancelled) => {
                    set.abort_all();
                    self.write_status(plan, "map", "cancelled", attempts_used, None)
                        .await;
                    return Ok(end(BuildState::Cancelled {
                        stage: "map",
                        attempts: attempts_used,
                    }));
                }
                Err(StageStop::Failed(detail)) => {
                    pending.push_back(task_id);
                    tracing::warn!(
                        plan = %plan.plan_id,
                        task = task_id,
                        detail = %detail,
                        "map attempt failed"
                    );
                }
            }
            // Budget check after every settled result: a task that has used
            // up its retries while still unaccepted fails the stage.
            for &task_id in &pending {
                let used = per_task_attempts.get(&task_id).copied().unwrap_or(0);
                let index = usize::try_from(task_id).expect("task ids fit usize");
                if used >= self.config.max_stage_attempts && accepted[index].is_none() {
                    set.abort_all();
                    let reason = format!(
                        "map task {task_id} failed after {used} attempts without an accepted \
                         completion record"
                    );
                    self.write_status(plan, "map", "failed", attempts_used, Some(reason.clone()))
                        .await;
                    return Ok(end(BuildState::Failed {
                        stage: "map",
                        attempts: attempts_used,
                        reason,
                    }));
                }
            }
        }
        Ok(MapDispatch::Settled {
            accepted,
            attempts: attempts_used,
        })
    }

    /// Load the persisted Map assignment, or compute and persist it once.
    /// An existing assignment is validated against the plan and reused; a
    /// corrupt one fails the stage instead of being re-partitioned.
    async fn load_or_freeze_assignment(
        &self,
        state: &ObjectStore,
        plan: &BuildPlanRecord,
    ) -> Result<MapAssignment, StageStop> {
        let key = map_assignment_key(&plan.tenant, &plan.index_id, &plan.plan_id);
        let assignment = if let Some(bytes) = state
            .read_plain(&key)
            .await
            .map_err(|err| StageStop::Failed(format!("assignment read failed: {err}")))?
        {
            let assignment: MapAssignment = serde_json::from_slice(&bytes).map_err(|err| {
                StageStop::Failed(format!("assignment at `{key}` is corrupt: {err}"))
            })?;
            assignment.validate(plan).map_err(|detail| {
                StageStop::Failed(format!("assignment at `{key}` is invalid: {detail}"))
            })?;
            assignment
        } else {
            let assignment = MapAssignment::compute(plan, self.config.map_files_per_task);
            assignment.validate(plan).map_err(StageStop::Failed)?;
            let bytes = serde_json::to_vec_pretty(&assignment)
                .map_err(|err| StageStop::Failed(format!("assignment encoding failed: {err}")))?;
            state.create_new(&key, bytes).await.map_err(|err| {
                StageStop::Failed(format!("assignment persistence failed: {err}"))
            })?;
            assignment
        };
        Ok(assignment)
    }

    /// List one task's completion records, highest attempt first.
    /// Undecodable objects are retryable garbage a later attempt supersedes.
    async fn list_map_records(
        &self,
        state: &ObjectStore,
        plan: &BuildPlanRecord,
        task_id: u32,
    ) -> Result<Vec<(u32, MapTaskRecord)>, DriverError> {
        let prefix = map_results_prefix(&plan.tenant, &plan.index_id, &plan.plan_id, task_id);
        let keys = state.list(&prefix).await?;
        let mut records = Vec::new();
        for key in keys {
            let name = key.rsplit('/').next().unwrap_or(&key);
            let Some(stem) = name.strip_suffix(".json") else {
                continue;
            };
            let Ok(attempt) = stem.parse::<u32>() else {
                continue;
            };
            let Some(bytes) = state.read_plain(&key).await? else {
                continue;
            };
            match serde_json::from_slice::<MapTaskRecord>(&bytes) {
                Ok(record) => records.push((attempt, record)),
                Err(err) => tracing::warn!(
                    key = %key,
                    error = %err,
                    "ignoring an undecodable map record"
                ),
            }
        }
        records.sort_by_key(|(attempt, _)| std::cmp::Reverse(*attempt));
        Ok(records)
    }

    /// Verify one Map completion record against durable truth: structural
    /// validation against the plan, the assignment slice and the frozen
    /// training, then every named spill part read fresh from the store —
    /// identity, length, checksum and format binding (design §12).
    async fn accept_map_record(
        &self,
        state: &ObjectStore,
        plan: &BuildPlanRecord,
        task: &MapTaskAssignment,
        training_id: &str,
        routing: MapRouting,
        record: &MapTaskRecord,
    ) -> Result<(), AcceptFailure> {
        record
            .validate(plan, &task.input_file_ids, training_id, routing)
            .map_err(AcceptFailure)?;
        for spill in &record.spills {
            verify_spill_part(state, plan, record, &task.input_file_ids, spill)
                .await
                .map_err(AcceptFailure)?;
        }
        Ok(())
    }

    /// Load the build's frozen accepted manifest, if one exists. More than
    /// one manifest object under the prefix is a corruption the caller must
    /// refuse: manifests are immutable and a build freezes exactly one.
    async fn load_accepted_manifest(
        &self,
        state: &ObjectStore,
        plan: &BuildPlanRecord,
    ) -> Result<Option<AcceptedManifest>, DriverError> {
        let keys = state
            .list(&accepted_prefix(
                &plan.tenant,
                &plan.index_id,
                &plan.plan_id,
            ))
            .await?;
        let mut manifest = None;
        for key in keys {
            let is_json = std::path::Path::new(&key)
                .extension()
                .is_some_and(|extension| extension == "json");
            if !is_json {
                continue;
            }
            if manifest.is_some() {
                return Err(DriverError::Config(format!(
                    "more than one accepted manifest exists under `{}`",
                    accepted_prefix(&plan.tenant, &plan.index_id, &plan.plan_id)
                )));
            }
            let Some(bytes) = state.read_plain(&key).await? else {
                continue;
            };
            manifest = Some(
                serde_json::from_slice::<AcceptedManifest>(&bytes).map_err(|err| {
                    DriverError::Config(format!("accepted manifest at `{key}` is corrupt: {err}"))
                })?,
            );
        }
        Ok(manifest)
    }

    /// Verify a frozen accepted manifest end to end: every selected task
    /// record must exist, validate and accept against durable truth, and
    /// the manifest must equal the content those records derive.
    async fn validate_manifest(
        &self,
        state: &ObjectStore,
        plan: &BuildPlanRecord,
        assignment: &MapAssignment,
        training: &AcceptedTraining,
        manifest: &AcceptedManifest,
    ) -> Result<(), String> {
        let (training_id, routing) = training
            .map_binding()
            .ok_or_else(|| "the build has no frozen training binding".to_owned())?;
        let mut records: Vec<MapTaskRecord> = Vec::new();
        for selected in &manifest.tasks {
            let Some(task) = assignment
                .tasks
                .iter()
                .find(|task| task.task_id == selected.task_id)
            else {
                return Err(format!(
                    "manifest selects task {} which the assignment does not define",
                    selected.task_id
                ));
            };
            let key = map_record_key(
                &plan.tenant,
                &plan.index_id,
                &plan.plan_id,
                selected.task_id,
                selected.attempt,
            );
            let Some(bytes) = state
                .read_plain(&key)
                .await
                .map_err(|err| err.to_string())?
            else {
                return Err(format!("selected map record `{key}` is missing"));
            };
            let record: MapTaskRecord = serde_json::from_slice(&bytes)
                .map_err(|err| format!("selected map record `{key}` is corrupt: {err}"))?;
            if record.attempt != selected.attempt {
                return Err(format!(
                    "map record `{key}` names attempt {} but the manifest selects {}",
                    record.attempt, selected.attempt
                ));
            }
            self.accept_map_record(state, plan, task, &training_id, routing, &record)
                .await
                .map_err(|AcceptFailure(detail)| detail)?;
            records.push(record);
        }
        let accepted: Vec<(u32, u32, &MapTaskRecord)> = records
            .iter()
            .enumerate()
            .map(|(index, record)| (manifest.tasks[index].task_id, record.attempt, record))
            .collect();
        manifest
            .validate(plan, Some(&training_id), Some(routing), &accepted)
            .map_err(|detail| format!("manifest content does not match its records: {detail}"))?;
        Ok(())
    }

    /// Record-driven recovery: accept the highest attempt whose completion
    /// record validates against its artifact, without re-running the stage.
    /// `None` when every durable record is retryable noise and the stage
    /// must run fresh attempts.
    async fn accept_recovered(
        &self,
        state: &ObjectStore,
        plan: &BuildPlanRecord,
        records: &[(u32, TrainingRecord)],
    ) -> Option<AcceptedTraining> {
        for (attempt, record) in records {
            match self.accept_record(state, plan, record).await {
                Ok(accepted) => {
                    tracing::info!(
                        plan = %plan.plan_id,
                        attempt,
                        training_id = ?accepted.training_id(),
                        "training stage recovered from its completion record"
                    );
                    return Some(accepted);
                }
                Err(AcceptFailure(detail)) => {
                    tracing::warn!(
                        plan = %plan.plan_id,
                        attempt,
                        detail = %detail,
                        "completion record cannot be accepted; the stage will retry"
                    );
                }
            }
        }
        None
    }

    /// Map a gate stop at a stage boundary onto its terminal outcome. The
    /// status document names the stage the stop was observed in.
    async fn gate_outcome(
        &self,
        plan: &BuildPlanRecord,
        stage: &'static str,
        stop: StageStop,
        attempts: u32,
    ) -> BuildState {
        match stop {
            StageStop::Invalidated(reason) => {
                self.write_status(plan, stage, "invalidated", attempts, None)
                    .await;
                BuildState::Invalidated { stage, reason }
            }
            StageStop::Cancelled => {
                self.write_status(plan, stage, "cancelled", attempts, None)
                    .await;
                BuildState::Cancelled { stage, attempts }
            }
            StageStop::Failed(reason) => {
                self.write_status(plan, stage, "failed", attempts, Some(reason.clone()))
                    .await;
                BuildState::Failed {
                    stage,
                    attempts,
                    reason,
                }
            }
        }
    }

    /// The §4.1 gate at stage boundaries. Cancellation rides the same stop
    /// taxonomy; "cannot read" is neither valid nor invalidated, so it
    /// stops the build as a failure instead of answering.
    async fn gate(&self, plan: &BuildPlanRecord) -> Result<(), StageStop> {
        if self.cancel.load(Ordering::Relaxed) {
            return Err(StageStop::Cancelled);
        }
        match self.service.check_validity(plan).await {
            Ok(PlanValidity::Valid) => Ok(()),
            Ok(PlanValidity::Invalidated(reason)) => Err(StageStop::Invalidated(reason)),
            Err(err) => Err(StageStop::Failed(format!(
                "revision gate read failed: {err}"
            ))),
        }
    }

    /// Dispatch one stage task through the concurrency budget. The `JoinSet`
    /// and semaphore shape is the Map stage's dispatch mechanism in
    /// miniature: results arrive through `join_next`, anything still
    /// running is aborted on a stop, and late results are refused.
    async fn dispatch_task<T, F>(&self, task: F) -> Result<T, StageStop>
    where
        T: Send + 'static,
        F: Future<Output = Result<T, StageStop>> + Send + 'static,
    {
        let permits = Arc::new(Semaphore::new(self.config.max_stage_concurrency));
        let Ok(permit) = permits.acquire_owned().await else {
            return Err(StageStop::Failed("stage task semaphore closed".to_owned()));
        };
        let mut tasks = JoinSet::new();
        tasks.spawn(task);
        let result = match tasks.join_next().await {
            Some(Ok(joined)) => joined,
            Some(Err(err)) => Err(StageStop::Failed(format!("stage task failed: {err}"))),
            None => Err(StageStop::Failed(
                "stage task produced no result".to_owned(),
            )),
        };
        // A stopped stage refuses late results: nothing still running may
        // complete after the verdict, and nothing already finished is read.
        tasks.abort_all();
        drop(permit);
        result
    }

    /// Run one training attempt: checkpoint + worker dispatch. The worker
    /// persists artifact then record; the driver only dispatches and
    /// reports.
    async fn run_training_attempt(
        &self,
        plan: &BuildPlanRecord,
        source: &ObjectStore,
        state: &ObjectStore,
        attempt: u32,
    ) -> Result<TrainingAttemptSuccess, StageStop> {
        let checkpoint = Arc::new(RevisionCheckpoint {
            service: Arc::clone(&self.service),
            plan: plan.clone(),
            check_every: self.config.sample_budget.check_every_row_groups,
            calls: AtomicU32::new(0),
            cancel: Arc::clone(&self.cancel),
        });
        let worker = TrainingWorker {
            plan: plan.clone(),
            source: source.clone(),
            state: state.clone(),
            budget: self.config.sample_budget.clone(),
            checkpoint,
            attempt,
        };
        self.dispatch_task(worker.run()).await
    }

    /// Verify one completion record against durable truth: structural
    /// validation against the plan, then — for a trained outcome — the
    /// artifact's identity, length, checksum and parameter bindings, all
    /// read fresh from the store (design §12 recovery contract).
    async fn accept_record(
        &self,
        state: &ObjectStore,
        plan: &BuildPlanRecord,
        record: &TrainingRecord,
    ) -> Result<AcceptedTraining, AcceptFailure> {
        record.validate(plan).map_err(AcceptFailure)?;
        match &record.outcome {
            TrainingOutcome::Trained {
                training_id: _,
                artifact_key,
                artifact_len,
                artifact_crc32c,
                actual_clusters,
                actual_segments,
            } => {
                let Some(bytes) = state
                    .read_plain(artifact_key)
                    .await
                    .map_err(|err| AcceptFailure(err.to_string()))?
                else {
                    return Err(AcceptFailure(format!(
                        "training artifact `{artifact_key}` named by the record is missing"
                    )));
                };
                if bytes.len() as u64 != *artifact_len {
                    return Err(AcceptFailure(format!(
                        "training artifact is {} bytes but the record pins {artifact_len}",
                        bytes.len()
                    )));
                }
                let crc = crc32c(&bytes);
                if crc != *artifact_crc32c {
                    return Err(AcceptFailure(format!(
                        "training artifact checksum {crc:#010x} does not match the record's \
                         {artifact_crc32c:#010x}"
                    )));
                }
                let training = Training::read(&bytes, &TrainingLimits::default())
                    .map_err(|err| AcceptFailure(format!("training artifact is invalid: {err}")))?;
                let generation = uuid::Uuid::parse_str(&plan.index_generation)
                    .map_err(|_| AcceptFailure("plan generation is not a UUID".to_owned()))?;
                for (matches, field) in [
                    (
                        training.index_generation().as_uuid() == generation,
                        "index_generation",
                    ),
                    (
                        training.vector_field_id() == plan.vector_field_id.0,
                        "vector_field_id",
                    ),
                    (training.dimension() == plan.dimension, "dimension"),
                    (training.num_clusters() == *actual_clusters, "num_clusters"),
                ] {
                    if !matches {
                        return Err(AcceptFailure(format!(
                            "training artifact {field} disagrees with the plan or the record"
                        )));
                    }
                }
                // The parsed artifact verified every binding; Map threads it
                // into the encoding workers.
                Ok(AcceptedTraining {
                    record: record.clone(),
                    actual_routing: Some((*actual_clusters, *actual_segments)),
                    training: Some(training),
                })
            }
            TrainingOutcome::ScanOnly { .. } => Ok(AcceptedTraining {
                record: record.clone(),
                actual_routing: None,
                training: None,
            }),
        }
    }

    /// List the build's completion records, highest attempt first.
    /// Undecodable or misnamed objects under the results prefix are ignored
    /// (retryable garbage a later attempt supersedes), not fatal.
    async fn list_training_records(
        &self,
        state: &ObjectStore,
        plan: &BuildPlanRecord,
    ) -> Result<Vec<(u32, TrainingRecord)>, DriverError> {
        let prefix = training_results_prefix(&plan.tenant, &plan.index_id, &plan.plan_id);
        let keys = state.list(&prefix).await?;
        let mut records = Vec::new();
        for key in keys {
            let name = key.rsplit('/').next().unwrap_or(&key);
            let Some(stem) = name.strip_suffix(".json") else {
                continue;
            };
            let Ok(attempt) = stem.parse::<u32>() else {
                continue;
            };
            let Some(bytes) = state.read_plain(&key).await? else {
                continue;
            };
            match serde_json::from_slice::<TrainingRecord>(&bytes) {
                Ok(record) => records.push((attempt, record)),
                Err(err) => tracing::warn!(
                    key = %key,
                    error = %err,
                    "ignoring an undecodable training record"
                ),
            }
        }
        records.sort_by_key(|(attempt, _)| std::cmp::Reverse(*attempt));
        Ok(records)
    }

    /// Refresh the informational status document. Failures are logged and
    /// never fatal: status is not a second authority (design §3).
    async fn write_status(
        &self,
        plan: &BuildPlanRecord,
        stage: &str,
        outcome: &str,
        attempts: u32,
        detail: Option<String>,
    ) {
        let status = BuildStatus {
            schema_version: STATUS_SCHEMA_VERSION,
            index_id: plan.index_id.clone(),
            plan_id: plan.plan_id.clone(),
            index_generation: plan.index_generation.clone(),
            stage: stage.to_owned(),
            outcome: outcome.to_owned(),
            attempts,
            updated_at_unix: unix_now(),
            detail,
        };
        let Ok(bytes) = serde_json::to_vec_pretty(&status) else {
            return;
        };
        let key = status_key(&plan.tenant, &plan.index_id, &plan.plan_id);
        // Unconditional last-writer-wins put: status is advisory, and a
        // lost race only means a newer status arrived first.
        if let Err(err) = self.catalog.store().put(&key, bytes).await {
            tracing::warn!(
                key = %key,
                error = %err,
                "status write failed; status not refreshed"
            );
        }
    }
}

/// How the training stage ended: a terminal build state, or the accepted
/// training the Map stage continues from.
enum TrainingEnd {
    Terminal(BuildState),
    Complete(Box<AcceptedTraining>),
}

/// How the Map dispatch loop ended: every task accepted and the stage
/// settled (carrying the frozen accepted manifest Reduce consumes), or a
/// terminal state that ended it early.
enum MapEnd {
    Complete(AcceptedManifest),
    Terminal(BuildState),
}

/// How the Reduce dispatch loop ended: every ordinal accepted and the
/// stage settled, or a terminal state that ended it early.
enum ReduceDispatch {
    Settled {
        accepted: Vec<Option<ReduceTaskRecord>>,
        attempts: u32,
    },
    Terminal(BuildState),
}

/// The shared inputs of the Reduce dispatch loop, grouped so the loop's
/// signature stays readable.
struct ReduceDispatchContext<'a> {
    plan: &'a BuildPlanRecord,
    state: &'a ObjectStore,
    manifest: &'a AcceptedManifest,
    training: &'a AcceptedTraining,
    training_id: &'a Option<String>,
    routing: Option<MapRouting>,
    accepted: Vec<Option<ReduceTaskRecord>>,
    next_attempt: HashMap<u32, u32>,
}

/// The segment summaries a frozen output list reports: one per nonempty
/// ordinal, ascending.
fn segments_of(outputs: &OutputsManifest) -> Vec<SegmentSummary> {
    outputs
        .outputs
        .iter()
        .filter_map(|output| match &output.outcome {
            ReduceOutcome::Segment {
                segment_id,
                key,
                length,
                total_vectors,
                ..
            } => Some(SegmentSummary {
                ordinal: output.ordinal,
                segment_id: segment_id.clone(),
                key: key.clone(),
                length: *length,
                total_vectors: *total_vectors,
            }),
            ReduceOutcome::Empty { .. } => None,
        })
        .collect()
}

/// The ordinals whose selected output is the explicit empty result: every
/// ordinal of `[0, S)` that carries no segment. With a scan-only routing
/// there are no ordinals at all. Cross-reference: the Publish-path status
/// and the meta builder read the empty set straight from the output list's
/// Empty entries instead, so a malformed output list cannot silently
/// become a complement.
fn outputs_empty_ordinals(segments: &[SegmentSummary], routing: Option<MapRouting>) -> Vec<u32> {
    let Some(routing) = routing else {
        return Vec::new();
    };
    let covered: std::collections::BTreeSet<u32> =
        segments.iter().map(|segment| segment.ordinal).collect();
    (0..routing.num_segments)
        .filter(|ordinal| !covered.contains(ordinal))
        .collect()
}

/// How the Map dispatch loop ended: every task accepted and the stage
/// settled, or a terminal state that ended it early.
enum MapDispatch {
    Settled {
        accepted: Vec<Option<MapTaskRecord>>,
        attempts: u32,
    },
    Terminal(BuildState),
}

/// The shared inputs of the Map dispatch loop, grouped so the loop's
/// signature stays readable.
struct MapDispatchContext<'a> {
    plan: &'a BuildPlanRecord,
    source: &'a ObjectStore,
    state: &'a ObjectStore,
    assignment: &'a MapAssignment,
    /// The parsed artifact the workers encode with; `None` for a
    /// scan-only build, which dispatches nothing.
    training: Option<Training>,
    training_id: &'a str,
    routing: MapRouting,
    accepted: Vec<Option<MapTaskRecord>>,
    next_attempt: HashMap<u32, u32>,
}

/// The outcome for a plan carrying its identity triple.
fn build_outcome(plan: &BuildPlanRecord, state: BuildState) -> BuildOutcome {
    BuildOutcome {
        index_id: plan.index_id.clone(),
        plan_id: plan.plan_id.clone(),
        index_generation: plan.index_generation.clone(),
        state,
    }
}

/// The invalidated outcome for a plan the gate rejected, carrying the
/// plan's identity triple.
fn invalidated_outcome(
    plan: &BuildPlanRecord,
    stage: &'static str,
    reason: InvalidationReason,
) -> BuildOutcome {
    BuildOutcome {
        index_id: plan.index_id.clone(),
        plan_id: plan.plan_id.clone(),
        index_generation: plan.index_generation.clone(),
        state: BuildState::Invalidated { stage, reason },
    }
}

#[cfg(test)]
mod tests;
