//! The single-process stage coordination protocol (index build design §7,
//! §12).
//!
//! The protocol has three deliberately distinct milestones, and no stage
//! mixes them:
//!
//! 1. **Task execution success** — a worker finished its work and claims
//!    its outputs are durable. The worker's contract makes that claim
//!    verifiable: it first persists its artifacts (an atomic `create_new`
//!    under an attempt-unique key), *then* persists its completion record
//!    (a second atomic `create_new`), and only then reports success to the
//!    driver. A crash anywhere before the completion record leaves an
//!    orphaned artifact and no record, which recovery treats as "the stage
//!    never completed".
//! 2. **Artifact accepted** — the driver has independently verified the
//!    claim against durable truth: the completion record validates against
//!    the plan, and the artifact's identity, length and checksum match it.
//!    The §4.1 revision gate runs again immediately before acceptance, so a
//!    result that arrives after its build was invalidated is refused.
//! 3. **Stage complete** — the accepted result is the durable stage
//!    boundary. Only now does the driver advance; a later recovery sees the
//!    same completion record, revalidates it the same way, and resumes past
//!    the stage without re-running it.
//!
//! Completion records are the authority for "the stage completed";
//! `status.json` is informational progress only and is never a second
//! publication authority (design §3). Retries allocate a fresh attempt
//! number and, through it, fresh artifact identities; no attempt ever
//! rewrites another's objects.

use serde::{Deserialize, Serialize};
use tarn_core::tenant::TenantId;

use crate::plan::{BuildPlanRecord, staging_prefix};
use tarn_index::meta::indexes_prefix;

/// Completion-record schema version. Changing the layout changes the
/// version.
pub const TRAINING_RECORD_SCHEMA_VERSION: u32 = 1;
/// Status-object schema version.
pub const STATUS_SCHEMA_VERSION: u32 = 1;

/// Object key of one training attempt's completion record. The attempt
/// number is the identity: retries never overwrite another attempt's
/// record, so recovery can always tell which attempt a record belongs to.
#[must_use]
pub fn training_record_key(
    tenant: &TenantId,
    index_id: &str,
    plan_id: &str,
    attempt: u32,
) -> String {
    format!(
        "{}training-results/{attempt}.json",
        staging_prefix(tenant, index_id, plan_id)
    )
}

/// The prefix holding every training attempt's completion record of one
/// build; recovery lists it to discover the attempts that ran.
#[must_use]
pub fn training_results_prefix(tenant: &TenantId, index_id: &str, plan_id: &str) -> String {
    format!(
        "{}training-results/",
        staging_prefix(tenant, index_id, plan_id)
    )
}

/// Object key of one frozen training artifact under its generation
/// (design §3): the key the published index meta will reference.
#[must_use]
pub fn training_artifact_key(
    tenant: &TenantId,
    index_id: &str,
    index_generation: &str,
    training_id: &str,
) -> String {
    format!(
        "{}{index_id}/generations/{index_generation}/training/{training_id}",
        indexes_prefix(tenant)
    )
}

/// Object key of one build's informational status document.
/// Seconds since the Unix epoch: every record's completion timestamp comes
/// from the shared helper so call sites share the same clock convention.
pub(crate) use tarn_core::clock::unix_now;

/// Milliseconds since `started`, saturating instead of wrapping: a log
/// field, never a budget.
pub(crate) fn elapsed_ms(started: std::time::Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

#[must_use]
pub fn status_key(tenant: &TenantId, index_id: &str, plan_id: &str) -> String {
    format!("{}status.json", staging_prefix(tenant, index_id, plan_id))
}

/// Why a running stage stopped before completing. Cancelled and
/// Invalidated are terminal for the build; Failed is retryable with a fresh
/// attempt identity.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum StageStop {
    #[error("build cancelled")]
    Cancelled,
    #[error("build invalidated: {0}")]
    Invalidated(#[from] crate::plan::InvalidationReason),
    #[error("stage failed: {0}")]
    Failed(String),
}

/// The bounded-cadence gate a long stage polls so revision changes and
/// cancellations surface without one catalog read per item (design §4.1:
/// "long-running stages also need bounded periodic checks").
///
/// Implementations own the throttling: `checkpoint` may run an
/// authoritative revision read only every N calls, while `cancelled` stays
/// cheap enough to probe per item. The trait is object-safe-free on purpose
/// (static dispatch, no `dyn`): the driver instantiates the checkpoint it
/// needs and tests can substitute their own.
pub trait StageCheckpoint: Send + Sync + 'static {
    /// Cheap cooperative-cancellation probe, safe to call per item.
    fn cancelled(&self) -> bool {
        false
    }

    /// One checkpoint: `Ok(())` continues the stage; the error is the stop
    /// reason (cancellation, invalidation, or a gate read that failed —
    /// "cannot read" stops the stage rather than skipping the gate).
    fn checkpoint(&self) -> impl Future<Output = Result<(), StageStop>> + Send;
}

/// What one training attempt persisted, as the worker returns it to the
/// driver. This is the "task execution success" milestone: the durable
/// truth is re-verified from storage during acceptance, never taken from
/// this value alone.
#[derive(Clone, Debug)]
pub struct TrainingAttemptSuccess {
    pub record: TrainingRecord,
}

/// The sample the trainer consumed, as the completion record reports it.
/// Counts are physical-row semantics shared with the scan path: deleted and
/// NULL rows never reach the trainer.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct SampleSummary {
    /// Physical rows of the selected row groups, before any exclusion.
    pub rows_total: u64,
    /// Position-deleted rows among the selected rows.
    pub rows_deleted: u64,
    /// NULL/empty vector rows among the selected rows (non-searchable, as
    /// the scan path's validity semantics define them).
    pub rows_null: u64,
    /// Valid vectors carrying non-finite coordinates: unencodable, so the
    /// trainer must never see them (their files fall back to whole-file
    /// scan when Map lands).
    pub rows_unencodable: u64,
    /// Usable vectors kept as the training sample.
    pub rows_sampled: u64,
    /// Physical bytes of the selected row groups' vector-column chunks.
    pub read_bytes: u64,
    pub row_groups_selected: u32,
    pub row_groups_total: u32,
    pub files_sampled: u32,
}

/// What one training attempt produced.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum TrainingOutcome {
    /// A frozen training artifact was persisted under `artifact_key`.
    Trained {
        training_id: String,
        /// Redundant with the derived key by construction; the record
        /// validation rejects a record pointing anywhere else.
        artifact_key: String,
        artifact_len: u64,
        artifact_crc32c: u32,
        /// Actual frozen `K` after the §4.2 sample-based reduction, if any.
        actual_clusters: u32,
        /// Actual frozen `S`, `1 <= S <= actual_clusters`.
        actual_segments: u32,
    },
    /// The pinned snapshot provably carries no rows to index: the build
    /// continues toward a declared scan-only generation (design §5) with no
    /// training artifact. Only legal when the plan's `n_plan` is zero.
    ScanOnly {
        /// Why nothing was trained; always a statement about the pinned
        /// input, never about transient failures.
        reason: String,
    },
}

/// One training attempt's completion record (the durable "task succeeded"
/// marker). Persisted after the artifact it names, under
/// [`training_record_key`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrainingRecord {
    pub schema_version: u32,
    pub index_id: String,
    pub plan_id: String,
    pub index_generation: String,
    /// This attempt's number, `>= 1`; retries mint fresh numbers.
    pub attempt: u32,
    pub outcome: TrainingOutcome,
    pub sample: SampleSummary,
    /// The frozen trainer's diagnostics (JSON text): algorithms, seeds,
    /// conventions and counts (design §6 provenance contract).
    pub diagnostics: String,
    pub completed_at_unix: u64,
}

impl TrainingRecord {
    /// Structural validation against the plan it must belong to: identity
    /// match, outcome shape, and — for a `Trained` outcome — an artifact
    /// key equal to the key the plan's identities derive.
    ///
    /// # Errors
    /// A description of the first violated invariant.
    pub fn validate(&self, plan: &BuildPlanRecord) -> Result<(), String> {
        if self.schema_version != TRAINING_RECORD_SCHEMA_VERSION {
            return Err(format!(
                "record schema version {} is not supported",
                self.schema_version
            ));
        }
        for (field, stored, expected) in [
            ("index_id", &self.index_id, &plan.index_id),
            ("plan_id", &self.plan_id, &plan.plan_id),
            (
                "index_generation",
                &self.index_generation,
                &plan.index_generation,
            ),
        ] {
            if stored != expected {
                return Err(format!(
                    "record claims {field} `{stored}` but the plan pins `{expected}`"
                ));
            }
        }
        if self.attempt == 0 {
            return Err("attempt numbering starts at 1".to_owned());
        }
        match &self.outcome {
            TrainingOutcome::Trained {
                training_id,
                artifact_key,
                actual_clusters,
                actual_segments,
                ..
            } => {
                let Ok(uuid) = uuid::Uuid::parse_str(training_id) else {
                    return Err("training_id is not a UUID".to_owned());
                };
                let derived = training_artifact_key(
                    &plan.tenant,
                    &plan.index_id,
                    &plan.index_generation,
                    &uuid.to_string(),
                );
                if *artifact_key != derived {
                    return Err(format!(
                        "record names artifact key `{artifact_key}` but the plan derives `{derived}`"
                    ));
                }
                if *actual_clusters == 0 {
                    return Err("actual_clusters must be positive".to_owned());
                }
                if *actual_segments == 0 || *actual_segments > *actual_clusters {
                    return Err(format!(
                        "actual_segments {actual_segments} is outside 1..={actual_clusters}"
                    ));
                }
            }
            TrainingOutcome::ScanOnly { reason } => {
                if plan.n_plan != 0 {
                    return Err(format!(
                        "scan-only outcome requires an empty pinned input (n_plan {})",
                        plan.n_plan
                    ));
                }
                if reason.is_empty() {
                    return Err("scan-only outcome must carry a reason".to_owned());
                }
            }
        }
        Ok(())
    }
}

/// The informational progress document the driver refreshes at stage
/// transitions. Recovery derives the real stage from completion records and
/// artifacts, never from this object (design §3: status is not a second
/// publication authority).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct BuildStatus {
    pub schema_version: u32,
    pub index_id: String,
    pub plan_id: String,
    pub index_generation: String,
    /// The stage the status describes; the implemented chain has exactly
    /// one so far.
    pub stage: String,
    /// `in_progress`, `completed`, `failed`, `invalidated`, `cancelled`,
    /// `published`, `conflict` or `unknown` - the last three report the
    /// publishing stage's outcome instead of a stage's failure.
    pub outcome: String,
    /// Attempts consumed so far in the current stage.
    pub attempts: u32,
    pub updated_at_unix: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use tarn_core::mount::DistanceMetric;
    use tarn_core::schema::{DataType, Field, FieldId, Schema};
    use tarn_index::identity::TrainingId;
    use tarn_index::plan::BITS_PER_DIM;
    use tarn_index::routing::{RANGE_UNIFORM, ROUTING_VERSION};

    fn plan_fixture() -> BuildPlanRecord {
        let generation = uuid::Uuid::new_v4().to_string();
        let plan_id = uuid::Uuid::new_v4().to_string();
        let index_id = "01927441-8ea5-7f47-a2b5-6f42a2f79c1f".to_owned();
        let plan = BuildPlanRecord {
            schema_version: crate::plan::PLAN_SCHEMA_VERSION,
            tenant: TenantId::default_tenant(),
            plan_id: plan_id.clone(),
            index_generation: generation.clone(),
            index_id: index_id.clone(),
            binding: crate::plan::PlanBinding {
                mount_path: "/x".to_owned(),
                mount_revision: "m".to_owned(),
                source_name: "s".to_owned(),
                source_revision: "r".to_owned(),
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
            dimension: 3,
            metric: DistanceMetric::Cosine,
            bits_per_dim: BITS_PER_DIM,
            routing: crate::plan::PlanRouting {
                version: ROUTING_VERSION,
                strategy: RANGE_UNIFORM.to_owned(),
                num_clusters: 8,
                num_segments: 2,
            },
            config: crate::plan::IndexBuildConfig {
                num_clusters: 8,
                num_segments: 2,
                training_seed: 42,
                segment_target_bytes: 256 * 1024 * 1024,
                max_segments: 64,
                chunk_payload_target_bytes: 2 * 1024 * 1024,
            },
            n_plan: 3,
            input_files: vec![crate::plan::PlanInputFile {
                input_file_id: 0,
                uri: "s3://fixture-bucket/table/data/part-a.parquet".to_owned(),
                path: "table/data/part-a.parquet".to_owned(),
                file_size_in_bytes: 1024,
                record_count: 3,
                sequence_number: 0,
            }],
            position_deletes: Vec::new(),
            publish_condition: crate::plan::PublishCondition::CreateNew,
        };
        plan.validate().expect("fixture plan validates");
        plan
    }

    fn trained_record(plan: &BuildPlanRecord, attempt: u32) -> TrainingRecord {
        let training_id = TrainingId::generate().to_string();
        TrainingRecord {
            schema_version: TRAINING_RECORD_SCHEMA_VERSION,
            index_id: plan.index_id.clone(),
            plan_id: plan.plan_id.clone(),
            index_generation: plan.index_generation.clone(),
            attempt,
            outcome: TrainingOutcome::Trained {
                training_id: training_id.clone(),
                artifact_key: training_artifact_key(
                    &plan.tenant,
                    &plan.index_id,
                    &plan.index_generation,
                    &training_id,
                ),
                artifact_len: 128,
                artifact_crc32c: 7,
                actual_clusters: 8,
                actual_segments: 2,
            },
            sample: SampleSummary::default(),
            diagnostics: "{}".to_owned(),
            completed_at_unix: 1,
        }
    }

    #[test]
    fn record_identity_mismatches_are_rejected() {
        let plan = plan_fixture();
        let mut record = trained_record(&plan, 1);
        record.plan_id = "other".to_owned();
        assert_eq!(
            record.validate(&plan).unwrap_err(),
            format!(
                "record claims plan_id `other` but the plan pins `{}`",
                plan.plan_id
            )
        );
        // The remaining identity fields drift the same way.
        let mut record = trained_record(&plan, 1);
        record.index_id = "other".to_owned();
        assert!(
            record
                .validate(&plan)
                .unwrap_err()
                .contains("claims index_id"),
        );
        let mut record = trained_record(&plan, 1);
        record.index_generation = "other".to_owned();
        assert!(
            record
                .validate(&plan)
                .unwrap_err()
                .contains("claims index_generation"),
        );
        // A record from a different schema generation is refused before any
        // field is read.
        let mut record = trained_record(&plan, 1);
        record.schema_version = 99;
        assert_eq!(
            record.validate(&plan).unwrap_err(),
            "record schema version 99 is not supported"
        );
        // A trained outcome carries the artifact's identity: it must parse.
        let mut record = trained_record(&plan, 1);
        let TrainingOutcome::Trained { training_id, .. } = &mut record.outcome else {
            unreachable!()
        };
        *training_id = "not-a-uuid".to_owned();
        assert_eq!(
            record.validate(&plan).unwrap_err(),
            "training_id is not a UUID"
        );
        let mut record = trained_record(&plan, 1);
        record.attempt = 0;
        assert_eq!(
            record.validate(&plan).unwrap_err(),
            "attempt numbering starts at 1"
        );
    }

    #[test]
    fn artifact_key_must_match_the_derived_key() {
        let plan = plan_fixture();
        let mut record = trained_record(&plan, 1);
        let TrainingOutcome::Trained { artifact_key, .. } = &mut record.outcome else {
            unreachable!()
        };
        *artifact_key = format!("{artifact_key}x");
        assert!(record.validate(&plan).unwrap_err().contains("artifact key"),);
    }

    #[test]
    fn scan_only_requires_an_empty_pinned_input() {
        let plan = plan_fixture();
        let mut record = trained_record(&plan, 1);
        record.outcome = TrainingOutcome::ScanOnly {
            reason: "no rows".to_owned(),
        };
        assert!(
            record
                .validate(&plan)
                .unwrap_err()
                .contains("requires an empty pinned input")
        );
        let mut empty = plan.clone();
        empty.n_plan = 0;
        assert_eq!(record.validate(&empty), Ok(()));
        let mut record = record.clone();
        record.outcome = TrainingOutcome::ScanOnly {
            reason: String::new(),
        };
        assert!(
            record
                .validate(&empty)
                .unwrap_err()
                .contains("must carry a reason")
        );
    }

    #[test]
    fn actual_routing_shape_is_validated() {
        let plan = plan_fixture();
        let mut record = trained_record(&plan, 1);
        let TrainingOutcome::Trained {
            actual_segments, ..
        } = &mut record.outcome
        else {
            unreachable!()
        };
        *actual_segments = 9;
        assert!(
            record
                .validate(&plan)
                .unwrap_err()
                .contains("actual_segments")
        );
        let mut record = trained_record(&plan, 1);
        let TrainingOutcome::Trained {
            actual_clusters, ..
        } = &mut record.outcome
        else {
            unreachable!()
        };
        *actual_clusters = 0;
        assert!(
            record
                .validate(&plan)
                .unwrap_err()
                .contains("actual_clusters")
        );
    }

    /// Keys are closed and deterministic.
    #[test]
    fn keys_follow_the_documented_layout() {
        let tenant = TenantId::default_tenant();
        assert_eq!(
            training_record_key(&tenant, "idx", "p", 3),
            "_tarn/v1/tenants/default/staging/idx/p/training-results/3.json"
        );
        assert_eq!(
            training_artifact_key(&tenant, "idx", "g", "t"),
            "_tarn/v1/tenants/default/indexes/idx/generations/g/training/t"
        );
        assert_eq!(
            status_key(&tenant, "idx", "p"),
            "_tarn/v1/tenants/default/staging/idx/p/status.json"
        );
    }
}
