//! Index-meta construction and its plan-coupled validation (TIDX design
//! §1.4, index-build design §11).
//!
//! The record's types, the schema-identity digest and the validation that
//! needs only a binding view live in `tarn-index::meta`, which the query
//! side consumes too. This module re-exports them and adds what needs build
//! facts: construction from the validated plan, the planned routing
//! vocabulary, the actual K/S the sample supported, and the derived object
//! keys.

use serde::{Deserialize, Serialize};
use tarn_core::tenant::TenantId;

use tarn_index::meta::{BindingView, metric_name, normalization_name};

pub use tarn_index::meta::{
    DELETE_POLICY, IndexMeta, META_SCHEMA_VERSION, MetaBinding, MetaFileRef, MetaIndexedFile,
    MetaQueryConfig, MetaRouting, MetaSegment, MetaSnapshot, MetaTraining,
    TRAINING_DESCRIPTOR_VERSION, schema_identity,
};

use crate::map::MapRouting;
use crate::plan::{BuildPlanRecord, PublishCondition, staging_prefix};

/// Construct the publication candidate from validated build facts. The
/// caller has proved every input: the plan passed its gate, the training
/// record's artifact re-verified, the accepted manifest and output list
/// re-derived, and the per-row audit passed. Construction itself still
/// self-checks the partition invariants — a caller bug must not become a
/// published lie.
///
/// `zero_indexed_rows` is the generation's `N_indexed = 0` verdict; it
/// selects the null training/routing contract even when the build trained
/// and produced S explicit empty outputs — build artifacts may retain a
/// training result the published generation omits.
///
/// # Errors
/// A description of the first violated invariant: a file covered twice,
/// segment ordinals that do not partition the nonempty ordinals, or a
/// referenced file outside the indexed set.
#[allow(clippy::too_many_lines)] // one construction contract, spelled out
pub fn build(
    plan: &BuildPlanRecord,
    training: Option<(String, String, u64, u32)>,
    routing: Option<MapRouting>,
    empty_ordinals: &[u32],
    segments: &[MetaSegmentInput],
    indexed_rows: &[(u32, u64)],
    scan_files: &[u32],
) -> Result<IndexMeta, String> {
    // File coverage: indexed ∪ scan = the pinned data files, disjoint.
    // A file with zero encoded rows stays indexed when the build
    // accepted it into the index set (its rows are provably absent —
    // fully deleted); a fallback file is scan-only.
    let mut indexed = Vec::with_capacity(indexed_rows.len());
    let mut seen_indexed = std::collections::BTreeSet::new();
    for (input_file_id, rows) in indexed_rows {
        if !seen_indexed.insert(*input_file_id) {
            return Err(format!(
                "input file {input_file_id} is indexed more than once"
            ));
        }
        let file = plan
            .input_files
            .get(usize::try_from(*input_file_id).map_err(|_| "file id overflow")?)
            .ok_or_else(|| format!("input file {input_file_id} is not pinned by the plan"))?;
        indexed.push(MetaIndexedFile {
            uri: file.uri.clone(),
            object_identity: file.uri.clone(),
            indexed_row_count: rows.to_string(),
        });
    }
    let mut scan = Vec::with_capacity(scan_files.len());
    let mut seen_scan = std::collections::BTreeSet::new();
    for input_file_id in scan_files {
        if !seen_scan.insert(*input_file_id) {
            return Err(format!(
                "input file {input_file_id} is scanned more than once"
            ));
        }
        if seen_indexed.contains(input_file_id) {
            return Err(format!(
                "input file {input_file_id} is both indexed and scanned"
            ));
        }
        let file = plan
            .input_files
            .get(usize::try_from(*input_file_id).map_err(|_| "file id overflow")?)
            .ok_or_else(|| format!("input file {input_file_id} is not pinned by the plan"))?;
        scan.push(MetaFileRef {
            uri: file.uri.clone(),
            object_identity: file.uri.clone(),
        });
    }
    if seen_indexed.len() + seen_scan.len() != plan.input_files.len() {
        return Err(format!(
            "coverage covers {} files but the plan pins {}",
            seen_indexed.len() + seen_scan.len(),
            plan.input_files.len()
        ));
    }

    // Segments: one per nonempty ordinal, disjoint from the declared
    // empties; every referenced file belongs to the indexed set.
    let mut segment_records = Vec::with_capacity(segments.len());
    let mut seen_ordinals = std::collections::BTreeSet::new();
    for segment in segments {
        if !seen_ordinals.insert(segment.ordinal) {
            return Err(format!(
                "ordinal {} has more than one segment",
                segment.ordinal
            ));
        }
        if empty_ordinals.contains(&segment.ordinal) {
            return Err(format!(
                "ordinal {} is both a segment and a declared empty",
                segment.ordinal
            ));
        }
        if segment
            .referenced_files
            .windows(2)
            .any(|pair| pair[0] >= pair[1])
        {
            return Err(format!(
                "segment {} references files that are not strictly ascending",
                segment.ordinal
            ));
        }
        let mut referenced = Vec::with_capacity(segment.referenced_files.len());
        for input_file_id in &segment.referenced_files {
            let file = plan
                .input_files
                .get(usize::try_from(*input_file_id).map_err(|_| "file id overflow")?)
                .ok_or_else(|| {
                    format!(
                        "segment {} references unpinned file {input_file_id}",
                        segment.ordinal
                    )
                })?;
            if !seen_indexed.contains(input_file_id) {
                return Err(format!(
                    "segment {} references file {} which the generation does not index",
                    segment.ordinal, input_file_id
                ));
            }
            referenced.push(MetaFileRef {
                uri: file.uri.clone(),
                object_identity: file.uri.clone(),
            });
        }
        segment_records.push(MetaSegment {
            segment_ordinal: segment.ordinal,
            segment_id: segment.segment_id.clone(),
            object_key: segment.object_key.clone(),
            file_len: segment.length.to_string(),
            footer_offset: segment.footer_offset.to_string(),
            footer_len: segment.footer_len.to_string(),
            referenced_files: referenced,
        });
    }

    // The zero-row contract: any generation with no indexed vectors —
    // scan-only training, or a trained build whose every ordinal came
    // out empty — publishes without training, routing or segments (§5).
    let total_indexed: u64 = indexed_rows.iter().map(|(_, rows)| rows).sum();
    let (training_record, cluster_routing) = if total_indexed == 0 {
        (None, None)
    } else {
        let Some((training_id, object_key, file_len, crc32c)) = training else {
            return Err("an indexed generation must name its training artifact".to_owned());
        };
        let routing = routing.ok_or("an indexed generation must inline its routing")?;
        if empty_ordinals.len() + segment_records.len()
            != usize::try_from(routing.num_segments).map_err(|_| "segment count overflow")?
        {
            return Err(format!(
                "{} segments plus {} empties do not partition [0, {})",
                segment_records.len(),
                empty_ordinals.len(),
                routing.num_segments
            ));
        }
        (
            Some(MetaTraining {
                training_id,
                version: TRAINING_DESCRIPTOR_VERSION,
                object_key,
                file_len: file_len.to_string(),
                crc32c: format!("{crc32c:08x}"),
            }),
            Some(MetaRouting {
                version: routing_version(plan.routing.version)?,
                strategy: plan.routing.strategy.clone(),
                num_clusters: routing.num_clusters,
                num_segments: routing.num_segments,
                empty_segment_ordinals: empty_ordinals.to_vec(),
            }),
        )
    };

    let metric = plan.metric;
    Ok(IndexMeta {
        meta_version: META_SCHEMA_VERSION,
        index_id: plan.index_id.clone(),
        index_generation: plan.index_generation.clone(),
        binding: MetaBinding {
            source_name: plan.binding.source_name.clone(),
            source_revision: plan.binding.source_revision.clone(),
            mount_path: plan.binding.mount_path.clone(),
            mount_revision: plan.binding.mount_revision.clone(),
            source_identity: plan.binding.source_name.clone(),
            table_identity: plan.table_root.clone(),
            snapshot: plan.snapshot_id.map(|id| MetaSnapshot {
                format: "iceberg".to_owned(),
                id: id.to_string(),
            }),
            schema_identity: schema_identity(&plan.schema),
            delete_policy: DELETE_POLICY.to_owned(),
        },
        query_config: MetaQueryConfig {
            vector_field_id: plan.vector_field_id.0,
            dimension: plan.dimension,
            metric: metric_name(metric),
            normalization: normalization_name(metric),
            zero_vector_policy: "raw_scan_fallback".to_owned(),
            scalar_field_ids: Vec::new(),
        },
        training: training_record,
        cluster_routing,
        indexed_files: indexed,
        segments: segment_records,
        scan_files: scan,
    })
}

/// Validation of a loaded meta against the plan it claims. The structural
/// and binding checks live in `tarn-index::meta`; what stays here needs
/// build facts: the planned routing vocabulary, the actual K/S the sample
/// supported, and the object keys the build derives.
///
/// # Errors
/// A description of the first violated invariant.
pub fn validate(
    meta: &IndexMeta,
    plan: &BuildPlanRecord,
    actual_routing: Option<(u32, u32)>,
) -> Result<(), String> {
    meta.validate_structure()?;
    let snapshot = plan.snapshot_id.map(|id| ("iceberg", id.to_string()));
    let files: Vec<&str> = plan
        .input_files
        .iter()
        .map(|file| file.uri.as_str())
        .collect();
    let metric = metric_name(plan.metric);
    let normalization = normalization_name(plan.metric);
    let schema_identity = schema_identity(&plan.schema);
    meta.validate_binding(&BindingView {
        index_id: &plan.index_id,
        index_generation: &plan.index_generation,
        source_name: &plan.binding.source_name,
        source_revision: &plan.binding.source_revision,
        mount_path: &plan.binding.mount_path,
        mount_revision: &plan.binding.mount_revision,
        table_identity: &plan.table_root,
        snapshot: snapshot.as_ref().map(|(format, id)| (*format, id.as_str())),
        schema_identity: &schema_identity,
        vector_field_id: plan.vector_field_id.0,
        dimension: plan.dimension,
        metric: &metric,
        normalization: &normalization,
        files: &files,
    })?;

    // Build-only facts: the planned routing vocabulary, the actual K/S the
    // sample supported, and the derived object keys.
    if let Some(routing) = &meta.cluster_routing {
        if routing.version != plan.routing.version || routing.strategy != plan.routing.strategy {
            return Err("meta routing vocabulary disagrees with the plan".to_owned());
        }
        let Some((actual_k, actual_s)) = actual_routing else {
            return Err("the caller pins no actual routing but the meta inlines one".to_owned());
        };
        if routing.num_clusters != actual_k || routing.num_segments != actual_s {
            return Err(format!(
                "meta routing K={} S={} disagrees with the frozen routing \
                 K={actual_k} S={actual_s}",
                routing.num_clusters, routing.num_segments
            ));
        }
    }
    for segment in &meta.segments {
        let derived = crate::reduce::segment_object_key(
            &plan.tenant,
            &plan.index_id,
            &plan.index_generation,
            &segment.segment_id,
        );
        if derived != segment.object_key {
            return Err(format!(
                "segment {} key `{}` does not match the derived `{derived}`",
                segment.segment_ordinal, segment.object_key
            ));
        }
    }
    if let Some(training) = &meta.training {
        let derived = crate::stage::training_artifact_key(
            &plan.tenant,
            &plan.index_id,
            &plan.index_generation,
            &training.training_id,
        );
        if derived != training.object_key {
            return Err(format!(
                "training key `{}` does not match the derived `{derived}`",
                training.object_key
            ));
        }
    }
    Ok(())
}

/// One segment's construction input: everything the validation stage
/// proved, before the meta turns it into published strings.
#[derive(Clone, Debug)]
pub struct MetaSegmentInput {
    pub ordinal: u32,
    pub segment_id: String,
    pub object_key: String,
    pub length: u64,
    pub footer_offset: u64,
    pub footer_len: u64,
    /// The contributing plan files' `input_file_id`s, ascending.
    pub referenced_files: Vec<u32>,
}

/// The routing vocabulary version the plan froze, as the meta embeds it.
fn routing_version(version: u16) -> Result<u16, String> {
    if version == tarn_index::routing::ROUTING_VERSION {
        Ok(version)
    } else {
        Err(format!("routing version {version} is not supported"))
    }
}

/// The publish intent record (index-build design §11, §12): the durable
/// "publication was attempted with exactly this candidate and this
/// original condition" marker, persisted before the CAS so a crash,
/// timeout or lost response leaves enough evidence to reconcile.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct PublishIntent {
    pub schema_version: u32,
    pub index_id: String,
    pub plan_id: String,
    pub index_generation: String,
    /// The exact candidate bytes' length and CRC32C: reconciliation
    /// compares content, not just the generation id.
    pub candidate_len: u64,
    pub candidate_crc32c: u32,
    /// The original publication condition captured at plan time, verbatim.
    /// Never refreshed, never re-derived from current state (§11).
    pub condition: PublishCondition,
    pub created_at_unix: u64,
}

impl PublishIntent {
    /// Structural validation against the plan the intent claims.
    ///
    /// # Errors
    /// A description of the first violated invariant.
    pub fn validate(&self, plan: &BuildPlanRecord) -> Result<(), String> {
        if self.schema_version != PUBLISH_INTENT_SCHEMA_VERSION {
            return Err(format!(
                "publish intent schema version {} is not supported",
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
                    "publish intent claims {field} `{stored}` but the plan pins `{expected}`"
                ));
            }
        }
        if self.candidate_len == 0 {
            return Err("a publish intent must bind a candidate".to_owned());
        }
        // The condition needs no extra validation: `CreateNew` targets an
        // empty chain and `Replace` carries the head version it captured,
        // which the commit creates the next slot after.
        Ok(())
    }
}

/// Publish-intent record schema version.
pub const PUBLISH_INTENT_SCHEMA_VERSION: u32 = 2;

/// The persisted publication result (§11): written once the CAS
/// definitively succeeded or the current meta proved the publication
/// landed. Its absence is never evidence of failure — reconciliation
/// handles the crash window (§12's result-unknown row).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct PublishResult {
    pub schema_version: u32,
    pub index_id: String,
    pub plan_id: String,
    pub index_generation: String,
    /// The candidate this result confirms: same content the intent bound.
    pub candidate_len: u64,
    pub candidate_crc32c: u32,
    /// The condition the successful CAS used (the intent's, verbatim).
    pub condition: PublishCondition,
    pub published_at_unix: u64,
}

impl PublishResult {
    /// Structural validation against the plan and the intent it confirms.
    ///
    /// # Errors
    /// A description of the first violated invariant.
    pub fn validate(&self, plan: &BuildPlanRecord, intent: &PublishIntent) -> Result<(), String> {
        if self.schema_version != PUBLISH_RESULT_SCHEMA_VERSION {
            return Err(format!(
                "publish result schema version {} is not supported",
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
                    "publish result claims {field} `{stored}` but the plan pins `{expected}`"
                ));
            }
        }
        if self.candidate_len != intent.candidate_len
            || self.candidate_crc32c != intent.candidate_crc32c
        {
            return Err(
                "publish result confirms a different candidate than the intent bound".to_owned(),
            );
        }
        if self.condition != intent.condition {
            return Err("publish result condition differs from the intent".to_owned());
        }
        Ok(())
    }
}

/// Publish-result record schema version.
pub const PUBLISH_RESULT_SCHEMA_VERSION: u32 = 2;

/// Object key of one build's publish intent.
#[must_use]
pub fn publish_intent_key(tenant: &TenantId, index_id: &str, plan_id: &str) -> String {
    format!(
        "{}publish-intent.json",
        staging_prefix(tenant, index_id, plan_id)
    )
}

/// Object key of one build's publish result.
#[must_use]
pub fn publish_result_key(tenant: &TenantId, index_id: &str, plan_id: &str) -> String {
    format!(
        "{}publish-result.json",
        staging_prefix(tenant, index_id, plan_id)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::map::MapRouting;
    use crate::plan::{PlanBinding, PublishCondition};

    fn plan_fixture() -> BuildPlanRecord {
        let plan = BuildPlanRecord {
            schema_version: crate::plan::PLAN_SCHEMA_VERSION,
            tenant: TenantId::default_tenant(),
            plan_id: uuid::Uuid::new_v4().to_string(),
            index_generation: uuid::Uuid::new_v4().to_string(),
            index_id: "01927441-8ea5-7f47-a2b5-6f42a2f79c1f".to_owned(),
            binding: PlanBinding {
                mount_path: "/x".to_owned(),
                mount_revision: "m1".to_owned(),
                source_name: "lake".to_owned(),
                source_revision: "s1".to_owned(),
            },
            table_root: "table".to_owned(),
            metadata_location: "table/metadata/v1.metadata.json".to_owned(),
            snapshot_id: Some(42),
            schema: tarn_core::schema::Schema {
                fields: vec![tarn_core::schema::Field {
                    id: tarn_core::schema::FieldId(3),
                    name: "embedding".to_owned(),
                    data_type: tarn_core::schema::DataType::List {
                        element: Box::new(tarn_core::schema::DataType::Float32),
                    },
                    nullable: true,
                }],
            },
            vector_column: "embedding".to_owned(),
            vector_field_id: tarn_core::schema::FieldId(3),
            dimension: 3,
            metric: tarn_core::mount::DistanceMetric::Cosine,
            bits_per_dim: 1,
            routing: crate::plan::PlanRouting {
                version: tarn_index::routing::ROUTING_VERSION,
                strategy: tarn_index::routing::RANGE_UNIFORM.to_owned(),
                num_clusters: 4,
                num_segments: 2,
            },
            config: crate::plan::IndexBuildConfig {
                num_clusters: 4,
                num_segments: 2,
                training_seed: 0,
                segment_target_bytes: 1,
                max_segments: 64,
                chunk_payload_target_bytes: 1,
            },
            n_plan: 2,
            input_files: vec![
                crate::plan::PlanInputFile {
                    input_file_id: 0,
                    uri: "s3://bucket/table/data/a.parquet".to_owned(),
                    path: "table/data/a.parquet".to_owned(),
                    file_size_in_bytes: 10,
                    record_count: 2,
                    sequence_number: 0,
                },
                crate::plan::PlanInputFile {
                    input_file_id: 1,
                    uri: "s3://bucket/table/data/b.parquet".to_owned(),
                    path: "table/data/b.parquet".to_owned(),
                    file_size_in_bytes: 10,
                    record_count: 0,
                    sequence_number: 0,
                },
            ],
            position_deletes: Vec::new(),
            publish_condition: PublishCondition::CreateNew,
        };
        plan.validate().expect("fixture plan validates");
        plan
    }

    /// The trained facts the meta builder consumes: the descriptor and
    /// routing use the plan's real identities so the derived keys agree.
    /// The training descriptor triple the meta builder consumes.
    type TrainedDescriptor = (String, String, u64, u32);

    #[allow(clippy::type_complexity)]
    fn trained_facts(plan: &BuildPlanRecord) -> (Option<TrainedDescriptor>, Option<MapRouting>) {
        let training_id = uuid::Uuid::new_v4().to_string();
        let key = crate::stage::training_artifact_key(
            &plan.tenant,
            &plan.index_id,
            &plan.index_generation,
            &training_id,
        );
        (
            Some((training_id, key, 512, 0x1234_5678)),
            Some(MapRouting {
                num_clusters: 4,
                num_segments: 2,
            }),
        )
    }

    fn segment_input(plan: &BuildPlanRecord, ordinal: u32, id: &str) -> MetaSegmentInput {
        MetaSegmentInput {
            ordinal,
            segment_id: id.to_owned(),
            object_key: crate::reduce::segment_object_key(
                &plan.tenant,
                &plan.index_id,
                &plan.index_generation,
                id,
            ),
            length: 4096,
            footer_offset: 100,
            footer_len: 128,
            referenced_files: vec![0],
        }
    }

    #[test]
    fn the_built_meta_has_a_fixed_key_set() {
        let plan = plan_fixture();
        let (training, routing) = trained_facts(&plan);
        let segment = segment_input(&plan, 0, "01927441-8ea5-7f47-a2b5-6f42a2f79c1f");
        let meta = build(
            &plan,
            training,
            routing,
            &[1],
            &[segment],
            &[(0, 2), (1, 0)],
            &[],
        )
        .expect("the meta builds");
        validate(
            &meta,
            &plan,
            Some((
                routing.expect("routing").num_clusters,
                routing.expect("routing").num_segments,
            )),
        )
        .expect("the built meta validates");

        let value: serde_json::Value = serde_json::to_value(&meta).unwrap();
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
                "cluster_routing",
                "index_generation",
                "index_id",
                "indexed_files",
                "meta_version",
                "query_config",
                "scan_files",
                "segments",
                "training",
            ]
        );
        let binding: Vec<&str> = value["binding"]
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(
            binding,
            vec![
                "delete_policy",
                "mount_path",
                "mount_revision",
                "schema_identity",
                "snapshot",
                "source_identity",
                "source_name",
                "source_revision",
                "table_identity",
            ]
        );
        // u64/i64 values are decimal strings; the crc is eight hex digits.
        assert_eq!(value["indexed_files"][0]["indexed_row_count"], "2");
        assert_eq!(value["segments"][0]["file_len"], "4096");
        assert_eq!(value["segments"][0]["footer_offset"], "100");
        assert_eq!(value["binding"]["snapshot"]["id"], "42");
        assert_eq!(value["training"]["crc32c"], "12345678");
    }

    #[test]
    fn the_zero_row_contract_omits_training_routing_and_segments() {
        let mut plan = plan_fixture();
        plan.input_files.clear();
        plan.n_plan = 0;
        let meta = build(&plan, None, None, &[], &[], &[], &[]).expect("the scan-only meta builds");
        assert!(meta.training.is_none());
        assert!(meta.cluster_routing.is_none());
        assert_eq!(meta.segments.len(), 0);
        validate(&meta, &plan, None).expect("the null meta validates");

        // A trained build with zero indexed rows omits the trained facts
        // too — build artifacts may retain them, the generation does not.
        let full_plan = plan_fixture();
        let (training, routing) = trained_facts(&full_plan);
        let meta = build(&full_plan, training, routing, &[0, 1], &[], &[(0, 0)], &[1])
            .expect("the zero-row meta builds");
        assert!(meta.training.is_none());
        assert!(meta.cluster_routing.is_none());
        validate(&meta, &full_plan, None).expect("the zero-row meta validates");
    }

    #[test]
    fn coverage_violations_are_refused_at_construction() {
        let plan = plan_fixture();
        let (training, routing) = trained_facts(&plan);
        let segment = segment_input(&plan, 0, "01927441-8ea5-7f47-a2b5-6f42a2f79c1f");

        // A file both indexed and scanned.
        let err = build(
            &plan,
            training.clone(),
            routing,
            &[1],
            std::slice::from_ref(&segment),
            &[(0, 2), (1, 0)],
            &[0],
        )
        .unwrap_err();
        assert!(err.contains("both indexed and scanned"), "{err}");

        // Coverage missing a pinned file.
        let err = build(
            &plan,
            training.clone(),
            routing,
            &[],
            std::slice::from_ref(&segment),
            &[(0, 2)],
            &[],
        )
        .unwrap_err();
        assert!(
            err.contains("coverage covers") || err.contains("do not partition"),
            "{err}"
        );

        // The same ordinal twice.
        let err = build(
            &plan,
            training.clone(),
            routing,
            &[1],
            &[
                segment.clone(),
                segment_input(&plan, 0, "01927441-8ea5-7f47-a2b5-6f42a2f79c2e"),
            ],
            &[(0, 2), (1, 0)],
            &[],
        )
        .unwrap_err();
        assert!(err.contains("more than one segment"), "{err}");

        // A segment and an explicit empty claiming the same ordinal.
        let err = build(
            &plan,
            training.clone(),
            routing,
            &[0, 1],
            std::slice::from_ref(&segment),
            &[(0, 2), (1, 0)],
            &[],
        )
        .unwrap_err();
        assert!(err.contains("both a segment and a declared empty"), "{err}");

        // An indexed generation without a training descriptor.
        let err = build(&plan, None, routing, &[1], &[], &[(0, 2), (1, 0)], &[]).unwrap_err();
        assert!(err.contains("must name its training artifact"), "{err}");
    }

    /// A loaded meta must agree with the plan it claims: a tampered
    /// binding, coverage or routing field fails validation.
    #[test]
    fn a_tampered_meta_fails_validation() {
        let plan = plan_fixture();
        let (training, routing) = trained_facts(&plan);
        let segment = segment_input(&plan, 0, "01927441-8ea5-7f47-a2b5-6f42a2f79c1f");
        let meta = build(
            &plan,
            training,
            routing,
            &[1],
            &[segment],
            &[(0, 2), (1, 0)],
            &[],
        )
        .expect("the meta builds");

        let mut wrong_revision = meta.clone();
        wrong_revision.binding.source_revision = "other".to_owned();
        assert!(
            validate(&wrong_revision, &plan, Some((4, 2)))
                .unwrap_err()
                .contains("source_revision"),
        );

        let mut wrong_snapshot = meta.clone();
        wrong_snapshot
            .binding
            .snapshot
            .as_mut()
            .expect("snapshot")
            .id = "7".to_owned();
        assert!(
            validate(&wrong_snapshot, &plan, Some((4, 2)))
                .unwrap_err()
                .contains("snapshot"),
        );

        let mut wrong_routing = meta.clone();
        if let Some(route) = wrong_routing.cluster_routing.as_mut() {
            route.num_segments = 8;
        }
        assert!(
            validate(&wrong_routing, &plan, Some((4, 2)))
                .unwrap_err()
                .contains("routing"),
        );

        let mut overlapping = meta.clone();
        if let Some(route) = overlapping.cluster_routing.as_mut() {
            route.empty_segment_ordinals.push(0);
        }
        assert!(
            validate(&overlapping, &plan, Some((4, 2)))
                .unwrap_err()
                .contains("both a segment and empty"),
        );

        let mut foreign_key = meta.clone();
        if let Some(training) = foreign_key.training.as_mut() {
            training.object_key = "somewhere/else".to_owned();
        }
        assert!(
            validate(&foreign_key, &plan, Some((4, 2)))
                .unwrap_err()
                .contains("training key"),
        );

        // A segment object key the plan does not derive is refused: the
        // fixture built it with the very function validate re-derives, so
        // only a tamper makes the check observable.
        let mut foreign_segment = meta;
        foreign_segment.segments[0].object_key = "somewhere/else".to_owned();
        let err = validate(&foreign_segment, &plan, Some((4, 2))).unwrap_err();
        assert!(err.contains("segment 0 key"), "{err}");
    }

    /// The intent fixture the publish tests share: a real plan binding and
    /// a nonzero candidate.
    fn intent_fixture(plan: &BuildPlanRecord) -> PublishIntent {
        PublishIntent {
            schema_version: PUBLISH_INTENT_SCHEMA_VERSION,
            index_id: plan.index_id.clone(),
            plan_id: plan.plan_id.clone(),
            index_generation: plan.index_generation.clone(),
            candidate_len: 512,
            candidate_crc32c: 0x1234_5678,
            condition: PublishCondition::CreateNew,
            created_at_unix: 1,
        }
    }

    #[test]
    fn publish_intent_validation_rejects_each_violation() {
        let plan = plan_fixture();
        let intent = intent_fixture(&plan);
        intent
            .validate(&plan)
            .expect("the fixture intent validates");

        // A record from a different schema generation is refused before any
        // field is read.
        let mut wrong_version = intent.clone();
        wrong_version.schema_version = 99;
        assert_eq!(
            wrong_version.validate(&plan),
            Err("publish intent schema version 99 is not supported".to_owned())
        );

        // Identity drift against the plan it names.
        let mut other_plan_id = intent.clone();
        other_plan_id.plan_id = "other".to_owned();
        let err = other_plan_id.validate(&plan).unwrap_err();
        assert!(err.contains("claims plan_id `other`"), "{err}");

        // An intent without a candidate bytes binding reconciles against
        // nothing.
        let mut no_candidate = intent;
        no_candidate.candidate_len = 0;
        assert_eq!(
            no_candidate.validate(&plan),
            Err("a publish intent must bind a candidate".to_owned())
        );
    }

    #[test]
    fn publish_result_validation_rejects_each_violation() {
        let plan = plan_fixture();
        let intent = intent_fixture(&plan);
        let result = PublishResult {
            schema_version: PUBLISH_RESULT_SCHEMA_VERSION,
            index_id: intent.index_id.clone(),
            plan_id: intent.plan_id.clone(),
            index_generation: intent.index_generation.clone(),
            candidate_len: intent.candidate_len,
            candidate_crc32c: intent.candidate_crc32c,
            condition: intent.condition.clone(),
            published_at_unix: 2,
        };
        result
            .validate(&plan, &intent)
            .expect("the fixture result validates");

        let mut wrong_version = result.clone();
        wrong_version.schema_version = 99;
        assert_eq!(
            wrong_version.validate(&plan, &intent),
            Err("publish result schema version 99 is not supported".to_owned())
        );

        // The result must confirm exactly the candidate the intent bound.
        let mut other_candidate = result.clone();
        other_candidate.candidate_crc32c ^= 1;
        assert_eq!(
            other_candidate.validate(&plan, &intent),
            Err("publish result confirms a different candidate than the intent bound".to_owned())
        );

        // And under the condition the CAS actually used, verbatim.
        let mut other_condition = result;
        other_condition.condition = PublishCondition::Replace { base_version: 3 };
        assert_eq!(
            other_condition.validate(&plan, &intent),
            Err("publish result condition differs from the intent".to_owned())
        );
    }
}
