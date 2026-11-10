//! Durable index construction for Tarn.
//!
//! [`plan`] owns the fixed-input build plan and its revision-gated recovery.
//! [`stage`] defines the single-process coordination protocol — worker
//! persistence order, completion records, and the checkpoint vocabulary.
//! [`sampling`] and [`train`] implement the budgeted Stage-1 chain over the
//! plan's pinned inputs; [`driver`] advances the durable stage boundaries.
//! Mount/Source resolution stays at the composition site through
//! [`BuildResolver`]; this crate depends on the catalog, table reader and
//! object-store protocols, never on the server binary. Map/Reduce stages
//! build on the same durable plan without moving these contracts back into
//! transport or configuration code.

mod driver;
mod plan;
mod resolve;
mod rng;
mod sampling;
mod stage;
mod train;

pub use driver::{BuildDriver, BuildOutcome, BuildState, DriverConfig, DriverError};
pub use plan::{
    BuildPlanRecord, CapturedPlan, INDEXES_PREFIX, IndexBuildConfig, IndexBuildService,
    InvalidationReason, PLAN_SCHEMA_VERSION, PlanBinding, PlanDeleteFile, PlanError, PlanInputFile,
    PlanRouting, PlanValidity, PublishCondition, RecoveredBuild, Recovery, index_meta_key,
    plan_key,
};
pub use resolve::{BuildResolveError, BuildResolver, ResolvedBuild};
pub use sampling::{SampleBudget, SampleError};
pub use stage::{
    BuildStatus, SampleSummary, StageCheckpoint, StageStop, TrainingAttemptSuccess,
    TrainingOutcome, TrainingRecord, status_key, training_artifact_key, training_record_key,
    training_results_prefix,
};
pub use train::{TrainError, TrainedParameters, floor_power_of_two, rotate, train};
