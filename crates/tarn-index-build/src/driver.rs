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

use tarn_catalog::repository::Catalog;
use tarn_core::mount::MountPath;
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
    status_key, training_artifact_key, training_record_key, training_results_prefix, unix_now,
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
            .create_new(&artifact_key, &trained.artifact)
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
        self.state
            .create_new(&key, &bytes)
            .await
            .map_err(|err| StageStop::Failed(format!("record persistence failed: {err}")))?;
        tracing::info!(
            plan = %self.plan.plan_id,
            attempt = self.attempt,
            key = %key,
            bytes = bytes.len(),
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
        tenant: &str,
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
        if let Err(err) = state.create_new(&key, &bytes).await {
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
        if let Err(err) = state.create_new(&key, &bytes).await {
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
        let verdict = match attempt_publication(state, plan, &bytes).await {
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
            state.create_new(&key, &bytes).await.map_err(|err| {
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
        if let Err(err) = self.catalog.store().put(&key, &bytes).await {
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

/// Milliseconds since `started`, saturating instead of wrapping: a log
/// field, never a budget.
fn elapsed_ms(started: std::time::Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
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
/// there are no ordinals at all.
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
mod tests {
    use super::*;
    use crate::manifest::{
        AcceptedManifest, AcceptedScanFile, AcceptedSpill, AcceptedTask, accepted_manifest_key,
        accepted_prefix,
    };
    use crate::map::{
        MAP_ASSIGNMENT_RULE, MAP_ASSIGNMENT_SCHEMA_VERSION, MAP_RECORD_SCHEMA_VERSION,
        MapFileDecision, SpillDescriptor, map_assignment_key, spill_part_key,
    };
    use crate::meta::{
        IndexMeta, PublishIntent, PublishResult, publish_intent_key, publish_result_key,
    };
    use crate::plan::{
        PLAN_SCHEMA_VERSION, PlanBinding, PlanDeleteFile, PlanInputFile, PlanRouting,
        PublishCondition, indexes_prefix, plan_key, staging_root,
    };
    use crate::reduce::read_segment_whole;
    use crate::resolve::ResolvedBuild;
    use tarn_catalog::repository::RepoError;
    use tarn_core::mount::{
        CachePolicy, DistanceMetric, MountPath, MountSpec, TableFormat, VectorSchema,
    };
    use tarn_core::schema::{DataType, Field, FieldId, Schema};
    use tarn_core::source::{SourceName, SourceSpec};
    use tarn_core::vault::Vault;
    use tarn_format_iceberg::ReaderError;
    use tarn_format_iceberg::fixtures::{DeleteShape, sample_table_with_deletes_at};
    use tarn_format_iceberg::{IcebergReader, PathResolver};
    use tarn_format_parquet::fixtures::{
        FixtureColumn, FixtureVector, ParquetFixture, ScalarValues,
    };
    use tarn_index::identity::{
        ChunkId, GlobalClusterId, IndexGeneration, InputFileId, PhysicalRowOffset, PlanId,
        SegmentId, SegmentOrdinal, TrainingId,
    };
    use tarn_index::meta::{
        index_meta_head_from_keys, index_meta_version_key, index_meta_versions_prefix,
    };
    use tarn_index::plan::BITS_PER_DIM;
    use tarn_index::routing::{RANGE_UNIFORM, ROUTING_VERSION};
    use tarn_index::spill::{SpillBinding, SpillLimits, SpillReader, record_len};
    use tarn_index::training::{Training, TrainingLimits};
    use tarn_storage::data_plane::DataPlane;

    /// A fixed minted-identity spelling for the persisted plan fixtures; the
    /// key composition and `validate`'s UUID checks both consume it as-is.
    const DIMENSION: u32 = 3;

    #[derive(Clone)]
    struct TestResolver {
        catalog: Catalog,
        data_plane: DataPlane,
    }

    impl BuildResolver for TestResolver {
        async fn resolve_build(
            &self,
            path: &MountPath,
        ) -> Result<ResolvedBuild, crate::resolve::BuildResolveError> {
            let mount = self
                .catalog
                .mounts()
                .get(path)
                .await
                .map_err(|err| match err {
                    RepoError::NotFound => crate::resolve::BuildResolveError::MountMissing,
                    other => crate::resolve::BuildResolveError::Repo(other),
                })?;
            let source = self
                .catalog
                .sources()
                .get(&mount.spec.source)
                .await
                .map_err(|err| match err {
                    RepoError::NotFound => {
                        crate::resolve::BuildResolveError::SourceMissing(mount.spec.source.clone())
                    }
                    other => crate::resolve::BuildResolveError::Repo(other),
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

    /// One build environment over one `ram` Source: the catalog, the data
    /// plane, the resolver and the driver share one plane, because recovery
    /// reads the pinned inputs through it.
    struct Fixture {
        catalog: Catalog,
        data_plane: DataPlane,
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
            let data_plane = DataPlane::new();
            let resolver = TestResolver {
                catalog: catalog.clone(),
                data_plane: data_plane.clone(),
            };
            let service = IndexBuildService::new(catalog.clone(), resolver, data_plane.clone());
            let driver = BuildDriver::new(catalog.clone(), service, config);
            Self {
                catalog,
                data_plane,
                driver,
            }
        }

        /// A fixture whose durable build state lives on the local
        /// filesystem: the crash-window and reconciliation tests delete
        /// individual objects (a result record, an intent) the way a real
        /// crash would leave them missing.
        async fn new_fs(root: &std::path::Path) -> Self {
            let catalog = Catalog::new(
                ObjectStore::from_source_spec(&SourceSpec::Fs(
                    tarn_core::source::FsProviderConfig {
                        root: root.to_string_lossy().to_string(),
                    },
                ))
                .unwrap(),
                Vault::Noop,
            );
            catalog.init("epoch-test").await.unwrap();
            let data_plane = DataPlane::new();
            let resolver = TestResolver {
                catalog: catalog.clone(),
                data_plane: data_plane.clone(),
            };
            let service = IndexBuildService::new(catalog.clone(), resolver, data_plane.clone());
            let driver = BuildDriver::new(catalog.clone(), service, DriverConfig::default());
            Self {
                catalog,
                data_plane,
                driver,
            }
        }

        fn source_store(&self) -> ObjectStore {
            self.data_plane.store(&SourceSpec::Ram).unwrap()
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
            .create_new(key, &parquet)
            .await
            .unwrap();
    }

    async fn register_lake(fixture: &Fixture) {
        fixture
            .catalog
            .sources()
            .put(&SourceName::new("lake").unwrap(), SourceSpec::Ram, 1)
            .await
            .unwrap();
        fixture
            .catalog
            .mounts()
            .put(&mount_path(), mount_spec(), 1)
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
        fixture
            .source_store()
            .create_new(&key, &parquet)
            .await
            .unwrap();
        PlanDeleteFile {
            path: key,
            file_size_in_bytes: u64::try_from(parquet.len()).unwrap(),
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
        let mount = fixture.catalog.mounts().get(&mount_path()).await.unwrap();
        let source = fixture
            .catalog
            .sources()
            .get(&SourceName::new("lake").unwrap())
            .await
            .unwrap();
        let config = build_config();
        let n_plan = files.iter().map(|file| file.rows.len() as u64).sum();
        let plan = BuildPlanRecord {
            schema_version: PLAN_SCHEMA_VERSION,
            tenant: "default".to_owned(),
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
            .create_new(&plan_key("default", &plan.index_id, &plan.plan_id), &bytes)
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
            .create_new("table/data/part-a.parquet", &parquet)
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

    async fn overwrite(store: &ObjectStore, key: &str, bytes: &[u8]) {
        store.put(key, bytes).await.unwrap();
    }

    /// The head of an index's meta chain, if anything was published. The
    /// `Result<Option>` shape mirrors `read_plain` so the call sites keep
    /// their `.unwrap().expect(...)` chains.
    async fn meta_head_bytes(
        store: &ObjectStore,
        tenant: &str,
        index_id: &str,
    ) -> Result<Option<Vec<u8>>, tarn_storage::opendal::StoreError> {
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
        tenant: &str,
        index_id: &str,
        version: u64,
        bytes: &[u8],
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
                "default",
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
                "default",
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
            .list(&accepted_prefix("default", &plan.index_id, &plan.plan_id))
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
                "default",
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
                "default",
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
    fn expected_rows(
        files: &[(u32, &TestFile, &[usize])],
    ) -> std::collections::BTreeSet<(u32, u32)> {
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
        let mount = fixture.catalog.mounts().get(&mount_path()).await.unwrap();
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
            "default",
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
                "default",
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
            .read_plain(&status_key("default", &outcome.index_id, &outcome.plan_id))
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
            tenant: "default".to_owned(),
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
            .resume("default", &plan.index_id, &plan.plan_id)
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
                "default",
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
            .resume("default", &plan.index_id, &plan.plan_id)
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
                    "default",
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
                indexes_prefix("default"),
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
                    "default",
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
                    "default",
                    &plan.index_id,
                    &plan.plan_id
                ))
                .await
                .unwrap()
                .is_none()
        );

        let outcome = fixture
            .driver
            .resume("default", &plan.index_id, &plan.plan_id)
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
                    "default",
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
            .resume("default", &plan.index_id, &plan.plan_id)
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
                    "default",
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
            .resume("default", &plan.index_id, &plan.plan_id)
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

        let key = completed_outputs_key("default", &plan.index_id, &plan.plan_id);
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
            &serde_json::to_vec_pretty(&outputs).unwrap(),
        )
        .await;

        let outcome = fixture
            .driver
            .resume("default", &plan.index_id, &plan.plan_id)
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
                .put(&file.path, b"garbage")
                .await
                .unwrap();
        }

        let outcome = fixture
            .driver
            .resume("default", &plan.index_id, &plan.plan_id)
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
            .resume("default", &plan.index_id, &plan.plan_id)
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
            .mounts()
            .put(&mount_path(), changed, 2)
            .await
            .unwrap();

        let resumed = fixture
            .driver
            .resume(
                "default",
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
                "default",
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
            .resume("default", &plan.index_id, &plan.plan_id)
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
            data_plane: fixture.data_plane.clone(),
        };
        let service = IndexBuildService::new(
            fixture.catalog.clone(),
            resolver,
            fixture.data_plane.clone(),
        );
        let driver = BuildDriver::new(fixture.catalog.clone(), service, config);
        let outcome = driver
            .resume(
                "default",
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
            store.create_new(&key, &bytes).await.unwrap();
        }
        store
            .create_new(
                "table/metadata/v1.metadata.json",
                &serde_json::to_vec(&metadata).unwrap(),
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
                "default",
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
                "default",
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
        let empty: std::collections::BTreeSet<u32> =
            manifest.empty_ordinals.iter().copied().collect();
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
            .resume("default", &plan.index_id, &plan.plan_id)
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
                            local_to_input
                                [usize::try_from(file_id.get()).expect("file id fits usize")],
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
            .resume("default", &plan.index_id, &plan.plan_id)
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
            .resume("default", &plan.index_id, &plan.plan_id)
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
            .resume("default", &plan.index_id, &plan.plan_id)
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
            .list(&format!("{}{}/", staging_root("default"), plan.index_id))
            .await
            .unwrap();
        assert!(
            staging.iter().any(|key| key.contains("from_task_0_1_")),
            "the orphan parts of the dead attempt exist"
        );

        let outcome = fixture
            .driver
            .resume("default", &plan.index_id, &plan.plan_id)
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
            .list(&format!("{}{}/", staging_root("default"), plan.index_id))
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
            .resume("default", &plan.index_id, &plan.plan_id)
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
                key: spill_part_key("default", &plan.index_id, &plan.plan_id, 0, 1, 0, 0),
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
                &map_record_key("default", &plan.index_id, &plan.plan_id, 0, 1),
                &bytes,
            )
            .await
            .unwrap();

        let outcome = fixture
            .driver
            .resume("default", &plan.index_id, &plan.plan_id)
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
            .unwrap();
        let last = corrupted.len() - 1;
        corrupted[last] ^= 0x01;
        overwrite(&fixture.state_store(), &part_key, &corrupted).await;

        let outcome = fixture
            .driver
            .resume("default", &plan.index_id, &plan.plan_id)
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
            .mounts()
            .put(&mount_path(), changed, 2)
            .await
            .unwrap();

        let outcome = fixture
            .driver
            .resume("default", &plan.index_id, &plan.plan_id)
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
            .resume("default", &plan.index_id, &plan.plan_id)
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
        let key = map_record_key("default", &plan.index_id, &plan.plan_id, 0, 1);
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
            &serde_json::to_vec_pretty(&record).unwrap(),
        )
        .await;

        let outcome = fixture
            .driver
            .resume("default", &plan.index_id, &plan.plan_id)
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
                &map_assignment_key("default", &plan.index_id, &plan.plan_id),
                &bytes,
            )
            .await
            .unwrap();

        let outcome = fixture
            .driver
            .resume("default", &plan.index_id, &plan.plan_id)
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
        let plan =
            persist_plan_at(&fixture, "table/second", &[TestFile::uniform(4, &[4])], &[]).await;
        capture_and_train(&fixture, &plan).await;
        let mut corrupt = MapAssignment::compute(&plan, 1);
        corrupt.rule = "REPARTITIONED".to_owned();
        let bytes = serde_json::to_vec_pretty(&corrupt).unwrap();
        fixture
            .state_store()
            .create_new(
                &map_assignment_key("default", &plan.index_id, &plan.plan_id),
                &bytes,
            )
            .await
            .unwrap();
        let outcome = fixture
            .driver
            .resume("default", &plan.index_id, &plan.plan_id)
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
                "default",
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
        let meta_bytes = meta_head_bytes(&fixture.state_store(), "default", &plan.index_id)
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
                    "default",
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
                    "default",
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
        let first_meta = meta_head_bytes(&fixture.state_store(), "default", &first.index_id)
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
        let chain = index_meta_versions_prefix("default", &first.index_id);
        let first_head = index_meta_head_from_keys(
            "default",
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
        let second_meta = meta_head_bytes(&fixture.state_store(), "default", &second.index_id)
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
                    "default",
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
        let seeded = b"{\"seeded\":true}".to_vec();
        seed_meta(
            &fixture.state_store(),
            "default",
            &first.index_id,
            1,
            &seeded,
        )
        .await;
        for plan in [&mut first, &mut second] {
            plan.publish_condition = PublishCondition::Replace { base_version: 1 };
            let bytes = serde_json::to_vec(&*plan).unwrap();
            overwrite(
                &fixture.state_store(),
                &plan_key("default", &plan.index_id, &plan.plan_id),
                &bytes,
            )
            .await;
        }

        let winner = fixture
            .driver
            .resume("default", &first.index_id, &first.plan_id)
            .await
            .unwrap();
        let BuildState::Published { created: false, .. } = winner.state else {
            panic!("expected the winner to replace the seeded meta: {winner:?}")
        };
        let winner_meta = meta_head_bytes(&fixture.state_store(), "default", &first.index_id)
            .await
            .unwrap()
            .expect("winner meta");

        let loser = fixture
            .driver
            .resume("default", &second.index_id, &second.plan_id)
            .await
            .unwrap();
        let BuildState::PublishConflict = loser.state else {
            panic!("expected a conflict: {loser:?}")
        };
        // The winner's meta is untouched.
        assert_eq!(
            meta_head_bytes(&fixture.state_store(), "default", &first.index_id)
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
                    "default",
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
            .resume("default", &second.index_id, &second.plan_id)
            .await
            .unwrap();
        let BuildState::PublishUnknown { .. } = again.state else {
            panic!("a repeated resume of a conflicted build cannot prove its history: {again:?}")
        };
        assert_eq!(
            meta_head_bytes(&fixture.state_store(), "default", &first.index_id)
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
            .resume("default", &plan.index_id, &plan.plan_id)
            .await
            .unwrap();
        let BuildState::Published { manifest_id, .. } = outcome.state else {
            panic!("expected a published build: {outcome:?}")
        };
        let published_meta = meta_head_bytes(&fixture.state_store(), "default", &plan.index_id)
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
                code: view.code.to_vec(),
            })
            .collect();
        assert!(records.len() >= 2, "the doctored part needs two records");
        records[0].physical_row_offset =
            PhysicalRowOffset::new(records[1].physical_row_offset.get());
        let mut writer =
            tarn_index::spill::SpillWriter::new(Vec::<u8>::new(), *reader.identity(), &input_files)
                .unwrap();
        for record in &records {
            writer.push(record).unwrap();
        }
        let (doctored, summary) = writer.finish().unwrap();
        overwrite(&fixture.state_store(), &target.key, &doctored).await;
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
                    "default",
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
            &map_record_key("default", &plan.index_id, &plan.plan_id, task_id, attempt),
            &serde_json::to_vec(&record).unwrap(),
        )
        .await;
        for spill in &mut manifest.spills {
            if spill.key == target.key {
                spill.crc32c = summary.crc32c;
            }
        }
        overwrite(
            &fixture.state_store(),
            &accepted_manifest_key("default", &plan.index_id, &plan.plan_id, &manifest_id),
            &serde_json::to_vec(&manifest).unwrap(),
        )
        .await;

        let tampered = fixture
            .driver
            .resume("default", &plan.index_id, &plan.plan_id)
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
            meta_head_bytes(&fixture.state_store(), "default", &plan.index_id)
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
            .resume("default", &plan.index_id, &plan.plan_id)
            .await
            .unwrap();
        let BuildState::Published { segments, .. } = outcome.state else {
            panic!("expected a published build: {outcome:?}")
        };
        let published_meta = meta_head_bytes(&fixture.state_store(), "default", &plan.index_id)
            .await
            .unwrap()
            .expect("published meta");
        let victim = segments.first().expect("at least one segment");
        let garbage = vec![0u8; usize::try_from(victim.length).expect("length fits usize")];
        fixture
            .state_store()
            .put(&victim.key, &garbage)
            .await
            .unwrap();

        let tampered = fixture
            .driver
            .resume("default", &plan.index_id, &plan.plan_id)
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
            meta_head_bytes(&fixture.state_store(), "default", &plan.index_id)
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
            .resume("default", &plan.index_id, &plan.plan_id)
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
            .put(&segments[0].key, &second)
            .await
            .unwrap();
        fixture
            .state_store()
            .put(&segments[1].key, &first)
            .await
            .unwrap();

        let tampered = fixture
            .driver
            .resume("default", &plan.index_id, &plan.plan_id)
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
            .resume("default", &plan.index_id, &plan.plan_id)
            .await
            .unwrap();
        let BuildState::Published { .. } = outcome.state else {
            panic!("expected a published build: {outcome:?}")
        };
        let published_meta = meta_head_bytes(&fixture.state_store(), "default", &plan.index_id)
            .await
            .unwrap()
            .expect("published meta");

        let mut changed = mount_spec();
        changed.cache_policy.metadata_ttl_seconds = 900;
        fixture
            .catalog
            .mounts()
            .put(&mount_path(), changed, unix_now())
            .await
            .unwrap();

        let resumed = fixture
            .driver
            .resume("default", &plan.index_id, &plan.plan_id)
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
            meta_head_bytes(&fixture.state_store(), "default", &plan.index_id)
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
            .resume("default", &plan.index_id, &plan.plan_id)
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
            &meta_head_bytes(&fixture.state_store(), "default", &plan.index_id)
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
            .resume("default", &plan.index_id, &plan.plan_id)
            .await
            .unwrap();
        let BuildState::Published { created: true, .. } = outcome.state else {
            panic!("expected a first publication: {outcome:?}")
        };
        let published_meta = meta_head_bytes(&fixture.state_store(), "default", &plan.index_id)
            .await
            .unwrap()
            .expect("published meta");

        // The crash: the result record never made it to disk.
        let result_path = root.join(publish_result_key("default", &plan.index_id, &plan.plan_id));
        std::fs::remove_file(&result_path).expect("the fs store keeps objects as files");

        let resumed = fixture
            .driver
            .resume("default", &plan.index_id, &plan.plan_id)
            .await
            .unwrap();
        let BuildState::Published { created: true, .. } = resumed.state else {
            panic!("the resume confirms through the current meta: {resumed:?}")
        };
        // The meta was never rewritten, and the result record is back.
        assert_eq!(
            meta_head_bytes(&fixture.state_store(), "default", &plan.index_id)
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
            .resume("default", &first.index_id, &first.plan_id)
            .await
            .unwrap();
        let BuildState::Published { created: true, .. } = outcome.state else {
            panic!("expected a first publication: {outcome:?}")
        };

        // The winner's result record is lost, then a newer build wins.
        std::fs::remove_file(root.join(publish_result_key(
            "default",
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
        let winner_meta = meta_head_bytes(&fixture.state_store(), "default", &first.index_id)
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
            .resume("default", &first.index_id, &first.plan_id)
            .await
            .unwrap();
        let BuildState::PublishUnknown { detail } = resumed.state else {
            panic!("the superseded build cannot prove its history: {resumed:?}")
        };
        assert_ne!(detail, "");
        // The winner is preserved, byte for byte.
        assert_eq!(
            meta_head_bytes(&fixture.state_store(), "default", &first.index_id)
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
            .resume("default", &first.index_id, &first.plan_id)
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
        let winner_meta = meta_head_bytes(&fixture.state_store(), "default", &first.index_id)
            .await
            .unwrap()
            .expect("successor meta");

        let resumed = fixture
            .driver
            .resume("default", &first.index_id, &first.plan_id)
            .await
            .unwrap();
        let BuildState::Published { created: true, .. } = resumed.state else {
            panic!("the result record proves the build's own history: {resumed:?}")
        };
        assert_eq!(
            meta_head_bytes(&fixture.state_store(), "default", &first.index_id)
                .await
                .unwrap()
                .expect("winner meta"),
            winner_meta
        );
        std::fs::remove_dir_all(&root).ok();
    }
}
