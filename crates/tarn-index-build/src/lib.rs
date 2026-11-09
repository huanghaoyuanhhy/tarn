//! Durable index construction for Tarn.
//!
//! [`plan`] owns the fixed-input build plan and its revision-gated recovery.
//! Mount/Source resolution stays at the composition site through
//! [`BuildResolver`]; this crate depends on the catalog, table reader and
//! object-store protocols, never on the server binary. Later Map/Reduce
//! stages build on the same durable plan without moving these contracts back
//! into transport or configuration code.

mod plan;
mod resolve;

pub use plan::{
    BuildPlanRecord, CapturedPlan, INDEXES_PREFIX, IndexBuildConfig, IndexBuildService,
    InvalidationReason, PLAN_SCHEMA_VERSION, PlanBinding, PlanDeleteFile, PlanError, PlanInputFile,
    PlanRouting, PlanValidity, PublishCondition, RecoveredBuild, Recovery, index_meta_key,
    plan_key,
};
pub use resolve::{BuildResolveError, BuildResolver, ResolvedBuild};
