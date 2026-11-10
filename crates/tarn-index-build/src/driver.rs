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
//! The implemented chain is plan → training completion. Map and Reduce
//! stages will reuse exactly this loop — dispatch M tasks under the
//! concurrency budget, select one successful attempt per task, freeze an
//! accepted manifest, then S Reduce tasks against it — and the joining
//! rules they add are written into the design document rather than coded
//! here.
//!
//! Recovery is record-driven: the highest attempt whose completion record
//! validates against its artifact (identity, length, checksum) is accepted
//! without re-running the stage; anything else retries with a fresh
//! attempt and artifact identity. Revision changes end the build as
//! `invalidated`; in-flight work is cancelled cooperatively and late
//! results are refused. One process drives one build at a time — the
//! in-process registry refuses a second `drive` of the same build, and no
//! distributed lease is claimed.

use std::collections::HashSet;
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

use crate::plan::{
    BuildPlanRecord, CapturedPlan, IndexBuildConfig, IndexBuildService, InvalidationReason,
    PlanError, PlanValidity, Recovery,
};
use crate::resolve::BuildResolver;
use crate::sampling::{SampleBudget, SampleError, sample_vectors};
use crate::stage::{
    BuildStatus, STATUS_SCHEMA_VERSION, SampleSummary, StageCheckpoint, StageStop,
    TRAINING_RECORD_SCHEMA_VERSION, TrainingAttemptSuccess, TrainingOutcome, TrainingRecord,
    status_key, training_artifact_key, training_record_key, training_results_prefix,
};
use crate::train::train;

/// Driver configuration: the sampling budgets and the retry/parallelism
/// knobs of the implemented stages.
#[derive(Clone, Debug)]
pub struct DriverConfig {
    pub sample_budget: SampleBudget,
    /// Retry budget of one stage. Each attempt gets a fresh attempt number
    /// and, through it, fresh artifact identities (design §12).
    pub max_stage_attempts: u32,
    /// Concurrency budget for stage task dispatch. The training stage has
    /// exactly one task; the Map stage will dispatch its `M` tasks under
    /// this budget through the same `JoinSet` mechanism.
    pub max_stage_concurrency: usize,
}

impl Default for DriverConfig {
    fn default() -> Self {
        Self {
            sample_budget: SampleBudget::default(),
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
        if self.max_stage_attempts == 0 {
            return Err("max_stage_attempts must be positive".to_owned());
        }
        if self.max_stage_concurrency == 0 {
            return Err("max_stage_concurrency must be positive".to_owned());
        }
        Ok(())
    }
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
    /// The implemented chain finished: the training stage's completion
    /// record is durable, its artifact was independently verified, and the
    /// revision gate passed at acceptance. `training_id` is `None` for a
    /// declared scan-only generation (empty pinned input). `attempts` is
    /// the accepted attempt's number.
    TrainingComplete {
        training_id: Option<String>,
        actual_routing: Option<(u32, u32)>,
        attempts: u32,
        sample: Option<SampleSummary>,
        diagnostics: Option<String>,
    },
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
struct AcceptFailure(String);

/// What the driver accepted after verifying the durable truth. The parsed
/// training artifact is consumed by verification itself; Map will thread
/// it into the encoding workers once that stage lands.
#[derive(Debug)]
struct AcceptedTraining {
    record: TrainingRecord,
    actual_routing: Option<(u32, u32)>,
}

impl AcceptedTraining {
    fn training_id(&self) -> Option<String> {
        match &self.record.outcome {
            TrainingOutcome::Trained { training_id, .. } => Some(training_id.clone()),
            TrainingOutcome::ScanOnly { .. } => None,
        }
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

        // Stage 1b: deterministic training and the frozen artifact (§6).
        let trained =
            train(&self.plan, &sample).map_err(|err| StageStop::Failed(err.to_string()))?;
        let artifact_key = training_artifact_key(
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
        let key = training_record_key(&self.plan.index_id, &self.plan.plan_id, self.attempt);
        self.state
            .create_new(&key, &bytes)
            .await
            .map_err(|err| StageStop::Failed(format!("record persistence failed: {err}")))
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
        match self.service.recover(&plan.index_id, &plan.plan_id).await? {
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
    pub async fn resume(&self, index_id: &str, plan_id: &str) -> Result<BuildOutcome, DriverError> {
        // Load once for the identity triple the outcome reports even when
        // the gate below invalidates the build.
        let plan = self.service.load_plan(index_id, plan_id).await?;
        match self.service.recover(index_id, plan_id).await? {
            Recovery::Ready(build) => self.drive(build.plan, build.store).await,
            Recovery::Invalidated(reason) => {
                self.write_status(&plan, "training", "invalidated", 0, None)
                    .await;
                Ok(invalidated_outcome(&plan, "training", reason))
            }
        }
    }

    /// The drive loop for one recovered build: acquire the in-process
    /// guard, validate the configuration, then run the implemented chain.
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
        self.training_stage(&plan, &source, &state).await
    }

    /// The training stage: record-driven recovery, then fresh attempts
    /// under the retry budget. Every dispatch and acceptance is gated by
    /// §4.1; terminal outcomes carry the real durable state.
    async fn training_stage(
        &self,
        plan: &BuildPlanRecord,
        source: &ObjectStore,
        state: &ObjectStore,
    ) -> Result<BuildOutcome, DriverError> {
        let mut attempts_used = 0u32;
        let end = |state: BuildState| build_outcome(plan, state);

        // Stage boundary: the gate answers before anything is dispatched or
        // accepted. A read that cannot answer stops the build ("retry or
        // fail; do not advance past the gate", design §4.1).
        if let Err(stop) = self.gate(plan).await {
            return Ok(end(self.gate_outcome(plan, stop, attempts_used).await));
        }

        // Record-driven recovery: the highest attempt whose completion
        // record validates against its artifact is the stage's durable
        // answer. A record the artifact cannot support is retryable noise
        // (design §12: validate identity, length, checksum, then reuse).
        let records = self.list_training_records(state, plan).await?;
        if let Some(state) = self.accept_recovered(state, plan, &records).await {
            return Ok(end(state));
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
                return Ok(end(self.gate_outcome(plan, stop, attempts_used).await));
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
                        return Ok(end(self.gate_outcome(plan, stop, attempts_used).await));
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
                            return Ok(end(completed_state(accepted)));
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

    /// Record-driven recovery: accept the highest attempt whose completion
    /// record validates against its artifact, without re-running the stage.
    /// `None` when every durable record is retryable noise and the stage
    /// must run fresh attempts.
    async fn accept_recovered(
        &self,
        state: &ObjectStore,
        plan: &BuildPlanRecord,
        records: &[(u32, TrainingRecord)],
    ) -> Option<BuildState> {
        for (attempt, record) in records {
            match self.accept_record(state, plan, record).await {
                Ok(accepted) => {
                    tracing::info!(
                        plan = %plan.plan_id,
                        attempt,
                        training_id = ?accepted.training_id(),
                        "training stage recovered from its completion record"
                    );
                    self.write_status(plan, "training", "completed", *attempt, None)
                        .await;
                    return Some(completed_state(accepted));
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

    /// Map a gate stop at a stage boundary onto its terminal outcome.
    async fn gate_outcome(
        &self,
        plan: &BuildPlanRecord,
        stop: StageStop,
        attempts: u32,
    ) -> BuildState {
        match stop {
            StageStop::Invalidated(reason) => {
                self.write_status(plan, "training", "invalidated", attempts, None)
                    .await;
                BuildState::Invalidated {
                    stage: "training",
                    reason,
                }
            }
            StageStop::Cancelled => {
                self.write_status(plan, "training", "cancelled", attempts, None)
                    .await;
                BuildState::Cancelled {
                    stage: "training",
                    attempts,
                }
            }
            StageStop::Failed(reason) => {
                self.write_status(plan, "training", "failed", attempts, Some(reason.clone()))
                    .await;
                BuildState::Failed {
                    stage: "training",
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
                // The parsed artifact verified every binding; it is not
                // carried further until Map consumes it.
                drop(training);
                Ok(AcceptedTraining {
                    record: record.clone(),
                    actual_routing: Some((*actual_clusters, *actual_segments)),
                })
            }
            TrainingOutcome::ScanOnly { .. } => Ok(AcceptedTraining {
                record: record.clone(),
                actual_routing: None,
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
        let prefix = training_results_prefix(&plan.index_id, &plan.plan_id);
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
        let key = status_key(&plan.index_id, &plan.plan_id);
        // Overwrite through the store's conditional vocabulary: read the
        // current token, replace through it; create when absent. A lost
        // race only means a newer status arrived first.
        let existing = match self.catalog.store().read(&key).await {
            Ok(stored) => stored,
            Err(err) => {
                tracing::warn!(key = %key, error = %err, "status read failed; status not refreshed");
                return;
            }
        };
        let result = match existing {
            Some(stored) => {
                self.catalog
                    .store()
                    .compare_and_swap(&key, &stored.token, &bytes)
                    .await
            }
            None => self.catalog.store().create_new(&key, &bytes).await,
        };
        if let Err(err) = result {
            tracing::warn!(
                key = %key,
                error = %err,
                "status write lost its race or failed; status not refreshed"
            );
        }
    }
}

/// The completed-stage state from an accepted result.
fn completed_state(accepted: AcceptedTraining) -> BuildState {
    BuildState::TrainingComplete {
        training_id: accepted.training_id(),
        actual_routing: accepted.actual_routing,
        attempts: accepted.record.attempt,
        sample: Some(accepted.record.sample),
        diagnostics: if accepted.record.diagnostics.is_empty() {
            None
        } else {
            Some(accepted.record.diagnostics)
        },
    }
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

fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock after epoch")
        .as_secs()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::IndexBuildConfig;
    use crate::resolve::ResolvedBuild;
    use tarn_catalog::repository::RepoError;
    use tarn_core::mount::{CachePolicy, DistanceMetric, MountSpec, TableFormat, VectorSchema};
    use tarn_core::source::{SourceName, SourceSpec};
    use tarn_core::vault::Vault;
    use tarn_format_iceberg::ReaderError;
    use tarn_format_iceberg::fixtures::{DeleteShape, sample_table_with_deletes_at};
    use tarn_format_iceberg::{IcebergReader, PathResolver};
    use tarn_format_parquet::fixtures::{
        FixtureColumn, FixtureVector, ParquetFixture, ScalarValues,
    };
    use tarn_index::config::{
        AssignmentRule, Metric as IndexMetric, Normalization, SelectionRule, TransformKind,
        ZeroVectorPolicy,
    };
    use tarn_index::identity::{IndexGeneration, TrainingId};
    use tarn_storage::data_plane::DataPlane;

    const INDEX: &str = "%2Ffinance%2Freports";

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
        fn new() -> Self {
            let catalog = Catalog::new(
                ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap(),
                Vault::Noop,
            );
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
                dimension: 3,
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

    async fn capture(fixture: &Fixture) -> crate::plan::CapturedPlan {
        fixture
            .driver
            .service
            .capture_plan(&mount_path(), build_config())
            .await
            .unwrap()
    }

    async fn run_worker(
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

    async fn overwrite(store: &ObjectStore, key: &str, bytes: &[u8]) {
        match store.read(key).await.unwrap() {
            Some(stored) => store
                .compare_and_swap(key, &stored.token, bytes)
                .await
                .unwrap(),
            None => store.create_new(key, bytes).await.unwrap(),
        }
    }

    async fn record_keys(fixture: &Fixture, plan_id: &str) -> Vec<String> {
        fixture
            .state_store()
            .list(&training_results_prefix(INDEX, plan_id))
            .await
            .unwrap()
    }

    // ------------------------------------------------------------------
    // The real closed loop: capture plan → sample → train → persist.
    // ------------------------------------------------------------------

    #[tokio::test]
    async fn the_closed_loop_trains_and_freezes_parameters() {
        let fixture = Fixture::new();
        let rows: Vec<_> = (0..6).map(usable_row).collect();
        seed_searchable_table(&fixture, &rows, &[6]).await;

        let outcome = fixture
            .driver
            .run(&mount_path(), build_config())
            .await
            .unwrap();
        assert_eq!(outcome.index_id, INDEX);
        let BuildState::TrainingComplete {
            training_id,
            actual_routing,
            attempts,
            sample,
            diagnostics,
        } = outcome.state
        else {
            panic!("expected a completed training stage: {outcome:?}")
        };
        assert_eq!(attempts, 1);
        let sample = sample.expect("the sample summary is reported");
        assert_eq!(sample.rows_sampled, 6);
        assert_eq!(sample.rows_total, 6);
        assert_eq!(sample.rows_null, 0);
        assert_eq!(sample.row_groups_selected, 1);
        assert!(sample.read_bytes > 0);
        assert!(diagnostics.is_some());
        let (actual_k, actual_s) = actual_routing.expect("trained outcome carries routing");
        // A 6-row sample caps K at floor_power_of_two(6) = 4.
        assert_eq!(actual_k, 4);
        assert_eq!(actual_s, 2);
        let training_id = training_id.expect("trained outcome carries a training id");

        // The artifact exists under the documented key and parses against
        // the plan's bindings.
        let artifact_key =
            training_artifact_key(&outcome.index_id, &outcome.index_generation, &training_id);
        let bytes = fixture
            .state_store()
            .read_plain(&artifact_key)
            .await
            .unwrap()
            .expect("training artifact persisted");
        let training = Training::read(&bytes, &TrainingLimits::default()).unwrap();
        assert_eq!(training.num_clusters(), 4);
        assert_eq!(training.dimension(), 3);
        assert_eq!(training.vector_field_id(), 3);
        assert_eq!(
            training.index_generation().to_string(),
            outcome.index_generation
        );

        // The completion record persists under the attempt key and its
        // checksum/length match the artifact bytes.
        let record_bytes = fixture
            .state_store()
            .read_plain(&training_record_key(INDEX, &outcome.plan_id, 1))
            .await
            .unwrap()
            .expect("completion record persisted");
        let record: TrainingRecord = serde_json::from_slice(&record_bytes).unwrap();
        assert_eq!(record.attempt, 1);
        assert_eq!(record.sample, sample);
        let TrainingOutcome::Trained {
            artifact_crc32c,
            artifact_len,
            ..
        } = &record.outcome
        else {
            panic!("expected a trained outcome")
        };
        assert_eq!(u64::try_from(bytes.len()).unwrap(), *artifact_len);
        assert_eq!(crc32c(&bytes), *artifact_crc32c);

        // The trainer's provenance contract froze into the artifact.
        let diagnostics: serde_json::Value = serde_json::from_str(training.diagnostics()).unwrap();
        assert_eq!(diagnostics["trainer"], crate::train::TRAINER_ALGORITHM);
        assert_eq!(diagnostics["rotation"], crate::train::ROTATION_ALGORITHM);
        assert_eq!(diagnostics["seed"], 42);
        assert_eq!(
            diagnostics["sampling"]["algorithm"],
            crate::sampling::SELECTION_ALGORITHM
        );

        // The informational status document reports the completion, but the
        // durable truth above is what recovery re-derives.
        let status = fixture
            .state_store()
            .read_plain(&status_key(INDEX, &outcome.plan_id))
            .await
            .unwrap()
            .expect("status persisted");
        let status: BuildStatus = serde_json::from_slice(&status).unwrap();
        assert_eq!(status.outcome, "completed");
        assert_eq!(status.stage, "training");
    }

    /// Resuming a completed build reuses the durable stage without
    /// re-running it: same training id, no new attempt record.
    #[tokio::test]
    async fn resume_reuses_a_completed_stage() {
        let fixture = Fixture::new();
        let rows: Vec<_> = (0..6).map(usable_row).collect();
        seed_searchable_table(&fixture, &rows, &[6]).await;
        let first = fixture
            .driver
            .run(&mount_path(), build_config())
            .await
            .unwrap();
        let BuildState::TrainingComplete {
            training_id: Some(id),
            ..
        } = first.state
        else {
            panic!("expected completion: {first:?}")
        };

        let second = fixture.driver.resume(INDEX, &first.plan_id).await.unwrap();
        let BuildState::TrainingComplete {
            training_id: Some(again),
            attempts,
            ..
        } = second.state
        else {
            panic!("expected a recovered completion: {second:?}")
        };
        assert_eq!(again, id);
        assert_eq!(attempts, 1);
        assert_eq!(record_keys(&fixture, &first.plan_id).await.len(), 1);
    }

    /// A completion record written but never accepted (the driver crashed
    /// between the worker's record write and its acceptance) recovers as a
    /// completed stage: the record is the authority.
    #[tokio::test]
    async fn a_record_without_acceptance_recovers_as_completed() {
        let fixture = Fixture::new();
        let rows: Vec<_> = (0..6).map(usable_row).collect();
        seed_searchable_table(&fixture, &rows, &[6]).await;
        let captured = capture(&fixture).await;
        // Drive only the worker, skipping the driver's acceptance — the
        // crash window between "record persisted" and "stage accepted".
        let attempt = run_worker(&fixture, &captured.record, 1).await;

        let resumed = fixture
            .driver
            .resume(INDEX, &captured.record.plan_id)
            .await
            .unwrap();
        let BuildState::TrainingComplete {
            training_id,
            attempts,
            ..
        } = resumed.state
        else {
            panic!("expected recovery from the record: {resumed:?}")
        };
        assert_eq!(attempts, 1);
        let TrainingOutcome::Trained {
            training_id: recorded,
            ..
        } = &attempt.record.outcome
        else {
            panic!("expected a trained attempt")
        };
        assert_eq!(training_id.as_deref(), Some(recorded.as_str()));
    }

    /// A record whose artifact never existed cannot be accepted: recovery
    /// retries and completes with a fresh attempt identity.
    #[tokio::test]
    async fn a_record_with_a_missing_artifact_retries() {
        let fixture = Fixture::new();
        let rows: Vec<_> = (0..6).map(usable_row).collect();
        seed_searchable_table(&fixture, &rows, &[6]).await;
        let captured = capture(&fixture).await;
        let fabricated = TrainingId::generate().to_string();
        let record = TrainingRecord {
            schema_version: TRAINING_RECORD_SCHEMA_VERSION,
            index_id: captured.record.index_id.clone(),
            plan_id: captured.record.plan_id.clone(),
            index_generation: captured.record.index_generation.clone(),
            attempt: 1,
            outcome: TrainingOutcome::Trained {
                artifact_key: training_artifact_key(
                    &captured.record.index_id,
                    &captured.record.index_generation,
                    &fabricated,
                ),
                artifact_len: 128,
                artifact_crc32c: 7,
                training_id: fabricated.clone(),
                actual_clusters: 4,
                actual_segments: 2,
            },
            sample: SampleSummary::default(),
            diagnostics: String::new(),
            completed_at_unix: 1,
        };
        let bytes = serde_json::to_vec_pretty(&record).unwrap();
        fixture
            .state_store()
            .create_new(
                &training_record_key(INDEX, &captured.record.plan_id, 1),
                &bytes,
            )
            .await
            .unwrap();

        let resumed = fixture
            .driver
            .resume(INDEX, &captured.record.plan_id)
            .await
            .unwrap();
        let BuildState::TrainingComplete {
            training_id: Some(new_id),
            attempts,
            ..
        } = resumed.state
        else {
            panic!("expected the stage to retry and complete: {resumed:?}")
        };
        assert_ne!(new_id, fabricated, "the fabricated id must not be reused");
        assert_eq!(attempts, 2, "the accepted attempt is a fresh one");
        assert_eq!(
            record_keys(&fixture, &captured.record.plan_id).await.len(),
            2
        );
    }

    /// A corrupt artifact behind a valid record cannot be accepted:
    /// checksum verification fails and a fresh attempt retrains.
    #[tokio::test]
    async fn a_corrupt_artifact_is_not_accepted() {
        let fixture = Fixture::new();
        let rows: Vec<_> = (0..6).map(usable_row).collect();
        seed_searchable_table(&fixture, &rows, &[6]).await;
        let captured = capture(&fixture).await;
        let attempt = run_worker(&fixture, &captured.record, 1).await;
        let TrainingOutcome::Trained {
            artifact_key,
            training_id: old_id,
            ..
        } = &attempt.record.outcome
        else {
            panic!("expected a trained attempt")
        };
        let mut corrupted = fixture
            .state_store()
            .read_plain(artifact_key)
            .await
            .unwrap()
            .unwrap();
        let last = corrupted.len() - 1;
        corrupted[last] ^= 0x01;
        overwrite(&fixture.state_store(), artifact_key, &corrupted).await;

        let resumed = fixture
            .driver
            .resume(INDEX, &captured.record.plan_id)
            .await
            .unwrap();
        let BuildState::TrainingComplete {
            training_id: Some(new_id),
            attempts,
            ..
        } = resumed.state
        else {
            panic!("expected a retrained completion: {resumed:?}")
        };
        assert_ne!(new_id, *old_id);
        assert_eq!(attempts, 2);
    }

    /// §4.1: a revision change ends the build as invalidated; the record
    /// attempt 1 persisted is never accepted afterwards.
    #[tokio::test]
    async fn invalidation_ends_the_build_and_refuses_its_record() {
        let fixture = Fixture::new();
        let rows: Vec<_> = (0..6).map(usable_row).collect();
        seed_searchable_table(&fixture, &rows, &[6]).await;
        let captured = capture(&fixture).await;
        run_worker(&fixture, &captured.record, 1).await;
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
            .resume(INDEX, &captured.record.plan_id)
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
        // The informational status reports the invalidation.
        let status = fixture
            .state_store()
            .read_plain(&status_key(INDEX, &captured.record.plan_id))
            .await
            .unwrap()
            .expect("status persisted");
        let status: BuildStatus = serde_json::from_slice(&status).unwrap();
        assert_eq!(status.outcome, "invalidated");
    }

    /// A mid-stage revision change surfaces through the worker's
    /// checkpoint and stops the attempt before anything is persisted.
    #[tokio::test]
    async fn a_mid_stage_invalidation_stops_the_worker() {
        /// A checkpoint that invalidates from its second call: the first
        /// group passes, the second observes the change.
        struct Invalidating {
            calls: AtomicU32,
        }
        impl StageCheckpoint for Invalidating {
            #[allow(clippy::unused_async_trait_impl)] // the trait's contract is async
            async fn checkpoint(&self) -> Result<(), StageStop> {
                if self.calls.fetch_add(1, Ordering::Relaxed) >= 1 {
                    return Err(StageStop::Invalidated(
                        InvalidationReason::MountRevisionChanged {
                            mount_path: "/finance/reports".to_owned(),
                            planned: "planned".to_owned(),
                            current: "current".to_owned(),
                        },
                    ));
                }
                Ok(())
            }
        }

        let fixture = Fixture::new();
        // Two row groups so the sampling loop reaches its checkpoint twice.
        let rows: Vec<_> = (0..12).map(usable_row).collect();
        seed_searchable_table(&fixture, &rows, &[6, 6]).await;
        let captured = capture(&fixture).await;
        let worker = TrainingWorker {
            plan: captured.record.clone(),
            source: fixture.source_store(),
            state: fixture.state_store(),
            budget: SampleBudget::default(),
            checkpoint: Arc::new(Invalidating {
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
            record_keys(&fixture, &captured.record.plan_id).await,
            Vec::<String>::new()
        );
    }

    /// Cooperative cancellation surfaces as a Cancelled outcome before any
    /// work runs.
    #[tokio::test]
    async fn cancellation_stops_the_build() {
        let fixture = Fixture::new();
        let rows: Vec<_> = (0..6).map(usable_row).collect();
        seed_searchable_table(&fixture, &rows, &[6]).await;
        let captured = capture(&fixture).await;
        fixture.driver.cancel();
        let resumed = fixture
            .driver
            .resume(INDEX, &captured.record.plan_id)
            .await
            .unwrap();
        assert!(
            matches!(resumed.state, BuildState::Cancelled { .. }),
            "{resumed:?}"
        );
        assert_eq!(
            record_keys(&fixture, &captured.record.plan_id).await,
            Vec::<String>::new()
        );
    }

    /// Budgeted sampling fails explicitly when no row group fits.
    #[tokio::test]
    async fn a_budget_that_fits_nothing_fails_explicitly() {
        let fixture = Fixture::new();
        let rows: Vec<_> = (0..6).map(usable_row).collect();
        seed_searchable_table(&fixture, &rows, &[6]).await;
        let captured = capture(&fixture).await;
        let mut config = DriverConfig::default();
        config.sample_budget.max_read_bytes = 1;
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
            .resume(INDEX, &captured.record.plan_id)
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
            record_keys(&fixture, &captured.record.plan_id).await,
            Vec::<String>::new()
        );
    }

    /// An empty pinned input declares scan-only instead of inventing
    /// parameters (design §5).
    #[tokio::test]
    async fn an_empty_input_declares_scan_only() {
        let fixture = Fixture::new();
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

        let outcome = fixture
            .driver
            .run(&mount_path(), build_config())
            .await
            .unwrap();
        let BuildState::TrainingComplete {
            training_id,
            actual_routing,
            ..
        } = outcome.state
        else {
            panic!("expected a completed (scan-only) stage: {outcome:?}")
        };
        assert!(training_id.is_none());
        assert!(actual_routing.is_none());
        let record_bytes = fixture
            .state_store()
            .read_plain(&training_record_key(INDEX, &outcome.plan_id, 1))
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
        let fixture = Fixture::new();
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
        let fixture = Fixture::new();
        let rows: Vec<_> = (0..6).map(usable_row).collect();
        seed_searchable_table(&fixture, &rows, &[6]).await;
        let captured = capture(&fixture).await;
        let guard = acquire_drive_guard(INDEX, &captured.record.plan_id).unwrap();
        let err = acquire_drive_guard(INDEX, &captured.record.plan_id).unwrap_err();
        assert!(matches!(err, DriverError::AlreadyDriving(_)));
        drop(guard);
        acquire_drive_guard(INDEX, &captured.record.plan_id).unwrap();
    }

    /// `resume` reports a missing plan as a request-level error.
    #[tokio::test]
    async fn resume_of_a_missing_plan_is_an_error() {
        let fixture = Fixture::new();
        let err = fixture
            .driver
            .resume(INDEX, "00000000-0000-0000-0000-000000000000")
            .await
            .unwrap_err();
        assert!(matches!(err, DriverError::Plan(PlanError::PlanMissing(_))));
    }

    /// A record bound to another identity cannot be accepted.
    #[tokio::test]
    async fn records_bound_to_other_identities_cannot_be_accepted() {
        let fixture = Fixture::new();
        let rows: Vec<_> = (0..6).map(usable_row).collect();
        seed_searchable_table(&fixture, &rows, &[6]).await;
        let captured = capture(&fixture).await;
        let attempt = run_worker(&fixture, &captured.record, 1).await;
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

    /// The training artifact's identity binding is part of acceptance: an
    /// artifact written with the wrong vector field id is refused even when
    /// its checksum matches its record.
    #[tokio::test]
    async fn artifacts_with_wrong_bindings_cannot_be_accepted() {
        let fixture = Fixture::new();
        let rows: Vec<_> = (0..6).map(usable_row).collect();
        seed_searchable_table(&fixture, &rows, &[6]).await;
        let captured = capture(&fixture).await;
        let training_id = TrainingId::generate();
        let spec = tarn_index::training::TrainingSpec {
            index_generation: IndexGeneration::from_uuid(
                uuid::Uuid::parse_str(&captured.record.index_generation).unwrap(),
            ),
            training_id,
            vector_field_id: 99, // disagrees with the plan
            dimension: 3,
            num_clusters: 2,
            metric: IndexMetric::InnerProduct,
            normalization: Normalization::UnitL2,
            zero_vector_policy: ZeroVectorPolicy::RawScanFallback,
            assignment_rule: AssignmentRule::LowestClusterId,
            selection_rule: SelectionRule::MetricSpecificV1,
            transform_kind: TransformKind::DenseF32RowMajor,
            diagnostics: "forged".to_owned(),
            rotation: vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            centroids: vec![0.0; 2 * 3],
        };
        let artifact = tarn_index::training::Training::new(spec)
            .unwrap()
            .write()
            .unwrap();
        let key = training_artifact_key(
            &captured.record.index_id,
            &captured.record.index_generation,
            &training_id.to_string(),
        );
        fixture
            .state_store()
            .create_new(&key, &artifact)
            .await
            .unwrap();
        let record = TrainingRecord {
            schema_version: TRAINING_RECORD_SCHEMA_VERSION,
            index_id: captured.record.index_id.clone(),
            plan_id: captured.record.plan_id.clone(),
            index_generation: captured.record.index_generation.clone(),
            attempt: 1,
            outcome: TrainingOutcome::Trained {
                artifact_key: key,
                artifact_len: artifact.len() as u64,
                artifact_crc32c: crc32c(&artifact),
                training_id: training_id.to_string(),
                actual_clusters: 2,
                actual_segments: 2,
            },
            sample: SampleSummary::default(),
            diagnostics: String::new(),
            completed_at_unix: 1,
        };
        let failure = fixture
            .driver
            .accept_record(&fixture.state_store(), &captured.record, &record)
            .await
            .unwrap_err();
        let AcceptFailure(detail) = failure;
        assert!(detail.contains("vector_field_id"), "{detail}");
    }
}
