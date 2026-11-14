//! Durable index construction for Tarn.
//!
//! [`plan`] owns the fixed-input build plan and its revision-gated recovery.
//! [`stage`] defines the single-process coordination protocol — worker
//! persistence order, completion records, and the checkpoint vocabulary.
//! [`sampling`] and [`train`] implement the budgeted Stage-1 chain over the
//! plan's pinned inputs; [`map`] implements Stage 2 — the frozen task
//! assignment, the one full scan, bounded spill persistence and per-task
//! completion records; [`manifest`] owns the immutable accepted manifest
//! that binds Reduce; [`reduce`] implements Stage 3 — the bounded merge of
//! accepted spills into immutable TIDX segments with explicit empty results,
//! the bounded upload and remote readback, per-ordinal completion records
//! and the frozen output list; [`audit`] implements the Stage-4
//! generation-wide source-row identity audit; [`meta`] owns the published
//! index-meta record and the publish intent/result records; [`publish`]
//! runs the CAS publication under the plan's original condition; [`driver`]
//! advances the durable stage boundaries. Mount/Source resolution stays at
//! the composition site through [`BuildResolver`]; this crate depends on
//! the catalog, table reader and object-store protocols, never on the
//! server binary.

mod audit;
mod driver;
mod manifest;
mod map;
mod meta;
mod plan;
mod publish;
mod reduce;
mod resolve;
mod rng;
mod sampling;
mod stage;
#[cfg(test)]
mod test_support;
mod train;

pub use audit::{AuditBudget, AuditWorker};
pub use driver::{
    BuildDriver, BuildOutcome, BuildState, DriverConfig, DriverError, SegmentSummary,
};
pub use manifest::{
    AcceptedIndexedFile, AcceptedManifest, AcceptedScanFile, AcceptedSpill, AcceptedTask,
    MANIFEST_SCHEMA_VERSION, accepted_manifest_key, accepted_prefix,
};
pub use map::{
    MAP_ASSIGNMENT_RULE, MAP_ASSIGNMENT_SCHEMA_VERSION, MAP_RECORD_SCHEMA_VERSION, MapAssignment,
    MapBudget, MapFileDecision, MapRouting, MapTaskAssignment, MapTaskRecord, MapWorker,
    SpillDescriptor, map_assignment_key, map_record_key, map_results_prefix, spill_part_key,
};
pub use meta::{
    DELETE_POLICY, IndexMeta, META_SCHEMA_VERSION, MetaBinding, MetaFileRef, MetaIndexedFile,
    MetaQueryConfig, MetaRouting, MetaSegment, MetaSegmentInput, MetaSnapshot, MetaTraining,
    PUBLISH_INTENT_SCHEMA_VERSION, PUBLISH_RESULT_SCHEMA_VERSION, PublishIntent, PublishResult,
    TRAINING_DESCRIPTOR_VERSION, build as build_index_meta, publish_intent_key, publish_result_key,
    schema_identity, validate as validate_index_meta,
};
pub use plan::{
    BuildPlanRecord, CapturedPlan, IndexBuildConfig, IndexBuildService, InvalidationReason,
    PLAN_SCHEMA_VERSION, PlanBinding, PlanDeleteFile, PlanError, PlanInputFile, PlanRouting,
    PlanValidity, PublishCondition, RecoveredBuild, Recovery, plan_key, staging_prefix,
};
pub use publish::{PublicationOutcome, attempt_publication};
pub use reduce::{
    AcceptedOutput, OUTPUTS_SCHEMA_VERSION, OutputsManifest, REDUCE_RECORD_SCHEMA_VERSION,
    ReduceBudget, ReduceFileCount, ReduceOutcome, ReduceTaskRecord, ReduceWorker,
    completed_outputs_key, reduce_ordinal_prefix, reduce_record_key, segment_object_key,
};
pub use resolve::{BuildResolveError, BuildResolver, ResolvedBuild};
pub use sampling::{SampleBudget, SampleError, SampleOutcome};
pub use stage::{
    BuildStatus, SampleSummary, StageCheckpoint, StageStop, TrainingAttemptSuccess,
    TrainingOutcome, TrainingRecord, status_key, training_artifact_key, training_record_key,
    training_results_prefix,
};
pub use tarn_index::meta::{
    index_meta_head_from_keys, index_meta_versions_prefix, indexes_prefix, staging_root,
};
pub use train::{TrainError, TrainedParameters, floor_power_of_two, rotate, train};
