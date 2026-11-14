//! The frozen accepted manifest — the immutable boundary between Map and
//! Reduce (index build design §3, §7.2).
//!
//! After every Map task has exactly one accepted attempt, the Driver freezes
//! one manifest object: it names the winning task/attempt pairs, the exact
//! spill descriptors those attempts produced, and the per-file decision
//! (indexed vs. whole-file scan fallback). Its coverage must equal the
//! planned input. Reducers later consume it by descriptor — never by prefix
//! listing, never by guessing retry keys — and filter every spill record by
//! the accepted file set before merging, which is how a mixed spill's
//! fallback contributions stay excluded.
//!
//! The manifest has its own identity (`manifest_id`) independent of the
//! task records it was derived from. A frozen manifest is verified and
//! reused on recovery; it is never silently replaced. Replacing any accepted
//! input requires a new manifest identity and invalidates dependent Reduce
//! results.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::map::{MapRouting, MapTaskRecord};
use crate::plan::{BuildPlanRecord, staging_prefix};

/// Manifest-record schema version. Changing the layout changes the version.
pub const MANIFEST_SCHEMA_VERSION: u32 = 1;

/// Object key of one build's frozen accepted manifest.
#[must_use]
pub fn accepted_manifest_key(
    tenant: &str,
    index_id: &str,
    plan_id: &str,
    manifest_id: &str,
) -> String {
    format!(
        "{}accepted/{manifest_id}.json",
        staging_prefix(tenant, index_id, plan_id)
    )
}

/// Prefix holding the build's accepted manifests; a build freezes at most
/// one, and recovery lists the prefix to find it.
#[must_use]
pub fn accepted_prefix(tenant: &str, index_id: &str, plan_id: &str) -> String {
    format!("{}accepted/", staging_prefix(tenant, index_id, plan_id))
}

/// One winning task/attempt pair.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct AcceptedTask {
    pub task_id: u32,
    pub attempt: u32,
}

/// One indexed file as Reduce and the eventual publication meta see it.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct AcceptedIndexedFile {
    pub input_file_id: u32,
    pub uri: String,
    pub indexed_row_count: u64,
}

/// One file excluded from the index by whole-file fallback; its rows stay
/// reachable through the scan path.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct AcceptedScanFile {
    pub input_file_id: u32,
    pub reason: String,
}

/// One spill descriptor bound to the task/attempt that produced it.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct AcceptedSpill {
    pub key: String,
    pub task_id: u32,
    pub attempt: u32,
    pub target_ordinal: u32,
    pub part_id: u32,
    pub record_count: u32,
    pub crc32c: u32,
    pub length: u64,
}

/// The immutable accepted manifest (design §7.2). Every field is derived
/// from the accepted task records; the identity triple plus the manifest id
/// pin it to one build.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AcceptedManifest {
    pub schema_version: u32,
    pub manifest_id: String,
    pub index_id: String,
    pub plan_id: String,
    pub index_generation: String,
    /// `None` for a declared scan-only generation (empty pinned input).
    pub training_id: Option<String>,
    pub routing: Option<MapRouting>,
    /// The winning attempt of every planned task, ascending by task id.
    pub tasks: Vec<AcceptedTask>,
    pub indexed_files: Vec<AcceptedIndexedFile>,
    pub scan_files: Vec<AcceptedScanFile>,
    pub spills: Vec<AcceptedSpill>,
    /// Segment ordinals no accepted task contributed records to. Together
    /// with the spills' ordinals this exactly partitions `[0, S)`.
    pub empty_ordinals: Vec<u32>,
    pub created_at_unix: u64,
}

impl AcceptedManifest {
    /// Derive the manifest content from accepted task records (design §7.2:
    /// one selected attempt per task, coverage equal to the planned input).
    ///
    /// # Errors
    /// A description of the first violated invariant: a missing task, a
    /// file covered twice or not at all, or ordinals that do not partition
    /// `[0, S)`.
    pub fn derive(
        plan: &BuildPlanRecord,
        training_id: Option<&str>,
        routing: Option<MapRouting>,
        accepted: &[(u32, u32, &MapTaskRecord)],
    ) -> Result<Self, String> {
        let mut tasks = Vec::with_capacity(accepted.len());
        let mut indexed_files = Vec::new();
        let mut scan_files = Vec::new();
        let mut spills = Vec::new();
        let mut covered_files: BTreeSet<u32> = BTreeSet::new();
        let mut spill_ordinals: BTreeSet<u32> = BTreeSet::new();
        for (task_id, attempt, record) in accepted {
            if record.task_id != *task_id || record.attempt != *attempt {
                return Err(format!(
                    "accepted record is task {} attempt {} but is selected as task {task_id} \
                     attempt {attempt}",
                    record.task_id, record.attempt
                ));
            }
            tasks.push(AcceptedTask {
                task_id: *task_id,
                attempt: *attempt,
            });
            for decision in &record.files {
                if !covered_files.insert(decision.input_file_id) {
                    return Err(format!(
                        "input file {} appears in more than one file decision",
                        decision.input_file_id
                    ));
                }
                let file = &plan.input_files[decision.input_file_id as usize];
                if decision.indexed {
                    indexed_files.push(AcceptedIndexedFile {
                        input_file_id: decision.input_file_id,
                        uri: file.uri.clone(),
                        indexed_row_count: decision.indexed_rows,
                    });
                } else {
                    scan_files.push(AcceptedScanFile {
                        input_file_id: decision.input_file_id,
                        reason: decision
                            .fallback_reason
                            .clone()
                            .unwrap_or_else(|| "unspecified fallback".to_owned()),
                    });
                }
            }
            for spill in &record.spills {
                spills.push(AcceptedSpill {
                    key: spill.key.clone(),
                    task_id: record.task_id,
                    attempt: record.attempt,
                    target_ordinal: spill.target_ordinal,
                    part_id: spill.part_id,
                    record_count: spill.record_count,
                    crc32c: spill.crc32c,
                    length: spill.length,
                });
                // Multiple parts per ordinal and parts from several tasks
                // for one ordinal are both legal: the descriptors, not the
                // ordinals, are the read contract.
                spill_ordinals.insert(spill.target_ordinal);
            }
        }
        if covered_files.len() != plan.input_files.len() {
            return Err(format!(
                "accepted file decisions cover {} of {} planned input files",
                covered_files.len(),
                plan.input_files.len()
            ));
        }
        let empty_ordinals = if let Some(routing) = routing {
            (0..routing.num_segments)
                .filter(|ordinal| !spill_ordinals.contains(ordinal))
                .collect()
        } else {
            if !spills.is_empty() {
                return Err("a scan-only manifest cannot carry spill parts".to_owned());
            }
            Vec::new()
        };
        tasks.sort_unstable_by_key(|task| task.task_id);
        indexed_files.sort_unstable_by_key(|file| file.input_file_id);
        scan_files.sort_unstable_by_key(|file| file.input_file_id);
        spills.sort_unstable_by_key(|spill| (spill.target_ordinal, spill.task_id, spill.part_id));
        Ok(Self {
            schema_version: MANIFEST_SCHEMA_VERSION,
            manifest_id: uuid::Uuid::new_v4().to_string(),
            index_id: plan.index_id.clone(),
            plan_id: plan.plan_id.clone(),
            index_generation: plan.index_generation.clone(),
            training_id: training_id.map(str::to_owned),
            routing,
            tasks,
            indexed_files,
            scan_files,
            spills,
            empty_ordinals,
            created_at_unix: crate::stage::unix_now(),
        })
    }

    /// Structural validation of a loaded manifest against the plan and the
    /// training binding, plus equality with the manifest content the
    /// selected task records derive. The caller has already verified every
    /// referenced task record and every spill part against durable truth.
    ///
    /// # Errors
    /// A description of the first violated invariant.
    pub fn validate(
        &self,
        plan: &BuildPlanRecord,
        training_id: Option<&str>,
        routing: Option<MapRouting>,
        accepted: &[(u32, u32, &MapTaskRecord)],
    ) -> Result<(), String> {
        if self.schema_version != MANIFEST_SCHEMA_VERSION {
            return Err(format!(
                "manifest schema version {} is not supported",
                self.schema_version
            ));
        }
        uuid::Uuid::parse_str(&self.manifest_id)
            .map_err(|_| "manifest_id is not a UUID".to_owned())?;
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
                    "manifest claims {field} `{stored}` but the plan pins `{expected}`"
                ));
            }
        }
        if self.training_id.as_deref() != training_id {
            return Err(format!(
                "manifest binds training {:?} but the build froze {training_id:?}",
                self.training_id
            ));
        }
        if self.routing != routing {
            return Err("manifest routing disagrees with the frozen routing".to_owned());
        }
        // The manifest must be exactly the content its selected records
        // derive: any drift means the frozen object does not describe the
        // durable task results.
        let mut derived = Self::derive(plan, training_id, routing, accepted).map_err(|err| {
            format!("selected task records do not derive a valid manifest: {err}")
        })?;
        derived.manifest_id.clone_from(&self.manifest_id);
        derived.created_at_unix = self.created_at_unix;
        let expected = derived;
        if expected.index_id != self.index_id
            || expected.plan_id != self.plan_id
            || expected.index_generation != self.index_generation
            || expected.training_id != self.training_id
            || expected.routing != self.routing
            || expected.tasks != self.tasks
            || expected.indexed_files != self.indexed_files
            || expected.scan_files != self.scan_files
            || expected.spills != self.spills
            || expected.empty_ordinals != self.empty_ordinals
        {
            return Err(
                "the frozen manifest does not match the content its task records derive".to_owned(),
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::map::{MapFileDecision, MapRouting, MapTaskRecord, SpillDescriptor};
    use crate::plan::{
        PLAN_SCHEMA_VERSION, PlanBinding, PlanInputFile, PlanRouting, PublishCondition,
    };
    use tarn_core::mount::DistanceMetric;
    use tarn_core::schema::{DataType, Field, FieldId, Schema};
    use tarn_index::routing::{RANGE_UNIFORM, ROUTING_VERSION};

    fn plan(files: usize) -> BuildPlanRecord {
        let config = crate::plan::IndexBuildConfig {
            num_clusters: 8,
            num_segments: 2,
            training_seed: 42,
            segment_target_bytes: 256 * 1024 * 1024,
            max_segments: 64,
            chunk_payload_target_bytes: 2 * 1024 * 1024,
        };
        let plan = BuildPlanRecord {
            schema_version: PLAN_SCHEMA_VERSION,
            tenant: "default".to_owned(),
            plan_id: uuid::Uuid::new_v4().to_string(),
            index_generation: uuid::Uuid::new_v4().to_string(),
            index_id: "01927441-8ea5-7f47-a2b5-6f42a2f79c1f".to_owned(),
            binding: PlanBinding {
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
            dimension: 8,
            metric: DistanceMetric::L2,
            bits_per_dim: 1,
            routing: PlanRouting {
                version: ROUTING_VERSION,
                strategy: RANGE_UNIFORM.to_owned(),
                num_clusters: config.num_clusters,
                num_segments: config.num_segments,
            },
            config,
            n_plan: files as u64 * 10,
            input_files: (0..files)
                .map(|index| PlanInputFile {
                    input_file_id: u32::try_from(index).expect("file count fits u32"),
                    uri: format!("s3://bucket/table/data/part-{index}.parquet"),
                    path: format!("table/data/part-{index}.parquet"),
                    file_size_in_bytes: 1024,
                    record_count: 10,
                    sequence_number: 0,
                })
                .collect(),
            position_deletes: Vec::new(),
            publish_condition: PublishCondition::CreateNew,
        };
        plan.validate().expect("fixture plan validates");
        plan
    }

    fn routing() -> MapRouting {
        MapRouting {
            num_clusters: 8,
            num_segments: 2,
        }
    }

    fn indexed_decision(file: u32, rows: u64) -> MapFileDecision {
        MapFileDecision {
            input_file_id: file,
            indexed: true,
            indexed_rows: rows,
            fallback_reason: None,
        }
    }

    fn fallback_decision(file: u32) -> MapFileDecision {
        MapFileDecision {
            input_file_id: file,
            indexed: false,
            indexed_rows: 0,
            fallback_reason: Some("unencodable".to_owned()),
        }
    }

    fn descriptor(
        plan: &BuildPlanRecord,
        task: u32,
        ordinal: u32,
        part: u32,
        records: u32,
    ) -> SpillDescriptor {
        SpillDescriptor {
            key: crate::map::spill_part_key(
                &plan.tenant,
                &plan.index_id,
                &plan.plan_id,
                task,
                1,
                ordinal,
                part,
            ),
            target_ordinal: ordinal,
            part_id: part,
            record_count: records,
            crc32c: 7,
            length: 128,
        }
    }

    fn task_record(
        plan: &BuildPlanRecord,
        task: u32,
        training_id: &str,
        files: Vec<MapFileDecision>,
        spills: Vec<SpillDescriptor>,
        empty: Vec<u32>,
    ) -> MapTaskRecord {
        MapTaskRecord {
            schema_version: crate::map::MAP_RECORD_SCHEMA_VERSION,
            index_id: plan.index_id.clone(),
            plan_id: plan.plan_id.clone(),
            index_generation: plan.index_generation.clone(),
            task_id: task,
            attempt: 1,
            training_id: training_id.to_owned(),
            routing: routing(),
            files,
            spills,
            empty_ordinals: empty,
            rows_deleted: 0,
            rows_null: 0,
            rows_unencodable: 0,
            completed_at_unix: 1,
        }
    }

    #[test]
    fn the_manifest_derives_from_the_accepted_records() {
        let plan = plan(3);
        let training_id = uuid::Uuid::new_v4().to_string();
        // Task 0: file 0 falls back (its six records stay in the mixed
        // spill), file 1 indexes. Task 1: file 2 indexes into both
        // ordinals.
        let task0 = task_record(
            &plan,
            0,
            &training_id,
            vec![fallback_decision(0), indexed_decision(1, 5)],
            vec![descriptor(&plan, 0, 0, 0, 6)],
            vec![1],
        );
        let task1 = task_record(
            &plan,
            1,
            &training_id,
            vec![indexed_decision(2, 10)],
            vec![descriptor(&plan, 1, 0, 0, 4), descriptor(&plan, 1, 1, 0, 6)],
            vec![],
        );
        let manifest = AcceptedManifest::derive(
            &plan,
            Some(&training_id),
            Some(routing()),
            &[(0, 1, &task0), (1, 1, &task1)],
        )
        .unwrap();
        assert_eq!(manifest.tasks.len(), 2);
        assert_eq!(manifest.indexed_files.len(), 2);
        assert_eq!(manifest.indexed_files[0].input_file_id, 1);
        assert_eq!(manifest.indexed_files[0].indexed_row_count, 5);
        assert_eq!(manifest.scan_files.len(), 1);
        assert_eq!(manifest.scan_files[0].input_file_id, 0);
        assert_eq!(manifest.scan_files[0].reason, "unencodable");
        assert_eq!(manifest.spills.len(), 3);
        assert!(manifest.spills.iter().all(|spill| spill.attempt == 1));
        assert_eq!(manifest.empty_ordinals, Vec::<u32>::new());
        manifest
            .validate(
                &plan,
                Some(&training_id),
                Some(routing()),
                &[(0, 1, &task0), (1, 1, &task1)],
            )
            .unwrap();
    }

    #[test]
    fn manifest_coverage_must_be_complete() {
        let plan = plan(2);
        let training_id = uuid::Uuid::new_v4().to_string();
        let task0 = task_record(
            &plan,
            0,
            &training_id,
            vec![indexed_decision(0, 10)],
            vec![descriptor(&plan, 0, 0, 0, 10)],
            vec![1],
        );
        // File 1 is in no decision: the manifest cannot be derived.
        let err = AcceptedManifest::derive(
            &plan,
            Some(&training_id),
            Some(routing()),
            &[(0, 1, &task0)],
        )
        .unwrap_err();
        assert!(err.contains("cover 1 of 2"), "{err}");
    }

    #[test]
    fn a_scan_only_manifest_is_empty_and_binding_free() {
        let plan = plan(0);
        let manifest = AcceptedManifest::derive(&plan, None, None, &[]).unwrap();
        assert_eq!(manifest.tasks, Vec::<AcceptedTask>::new());
        assert_eq!(manifest.spills, Vec::<AcceptedSpill>::new());
        assert_eq!(manifest.indexed_files, Vec::<AcceptedIndexedFile>::new());
        assert_eq!(manifest.scan_files, Vec::<AcceptedScanFile>::new());
        assert_eq!(manifest.empty_ordinals, Vec::<u32>::new());
        assert!(manifest.training_id.is_none());
        assert!(manifest.routing.is_none());
        manifest.validate(&plan, None, None, &[]).unwrap();
    }

    #[test]
    fn manifest_validation_rejects_drift_from_its_records() {
        let plan = plan(1);
        let training_id = uuid::Uuid::new_v4().to_string();
        let task0 = task_record(
            &plan,
            0,
            &training_id,
            vec![indexed_decision(0, 6)],
            vec![descriptor(&plan, 0, 0, 0, 6)],
            vec![1],
        );
        let mut manifest = AcceptedManifest::derive(
            &plan,
            Some(&training_id),
            Some(routing()),
            &[(0, 1, &task0)],
        )
        .unwrap();
        manifest
            .validate(
                &plan,
                Some(&training_id),
                Some(routing()),
                &[(0, 1, &task0)],
            )
            .unwrap();

        // Any drift between the frozen content and the records it claims
        // to derive from is refused.
        manifest.indexed_files[0].indexed_row_count = 5;
        let err = manifest
            .validate(
                &plan,
                Some(&training_id),
                Some(routing()),
                &[(0, 1, &task0)],
            )
            .unwrap_err();
        assert!(err.contains("does not match the content"), "{err}");

        // A different training binding is refused.
        let fresh = AcceptedManifest::derive(
            &plan,
            Some(&training_id),
            Some(routing()),
            &[(0, 1, &task0)],
        )
        .unwrap();
        let err = fresh
            .validate(
                &plan,
                Some(&uuid::Uuid::new_v4().to_string()),
                Some(routing()),
                &[(0, 1, &task0)],
            )
            .unwrap_err();
        assert!(err.contains("training"), "{err}");

        // A different plan identity is refused.
        let mut other_plan = plan.clone();
        other_plan.index_id = "other".to_owned();
        let err = fresh
            .validate(
                &other_plan,
                Some(&training_id),
                Some(routing()),
                &[(0, 1, &task0)],
            )
            .unwrap_err();
        assert!(err.contains("index_id"), "{err}");
    }

    /// A scan-only generation pins no routing, so it cannot carry spill
    /// parts: records with spills are refused at derivation.
    #[test]
    fn a_scan_only_manifest_cannot_carry_spill_parts() {
        let plan = plan(1);
        let training_id = uuid::Uuid::new_v4().to_string();
        let task0 = task_record(
            &plan,
            0,
            &training_id,
            vec![indexed_decision(0, 6)],
            vec![descriptor(&plan, 0, 0, 0, 6)],
            vec![1],
        );
        let err = AcceptedManifest::derive(&plan, None, None, &[(0, 1, &task0)]).unwrap_err();
        assert_eq!(err, "a scan-only manifest cannot carry spill parts");
    }

    /// The version gate is validate's first check: a manifest written by a
    /// different schema generation is refused before any field is read.
    #[test]
    fn a_manifest_with_a_wrong_schema_version_is_refused() {
        let plan = plan(1);
        let training_id = uuid::Uuid::new_v4().to_string();
        let task0 = task_record(
            &plan,
            0,
            &training_id,
            vec![indexed_decision(0, 6)],
            vec![descriptor(&plan, 0, 0, 0, 6)],
            vec![1],
        );
        let mut manifest = AcceptedManifest::derive(
            &plan,
            Some(&training_id),
            Some(routing()),
            &[(0, 1, &task0)],
        )
        .unwrap();
        manifest.schema_version = 99;
        assert_eq!(
            manifest.validate(
                &plan,
                Some(&training_id),
                Some(routing()),
                &[(0, 1, &task0)],
            ),
            Err("manifest schema version 99 is not supported".to_owned())
        );
    }
}
