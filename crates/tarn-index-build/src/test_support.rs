//! Shared test fixtures for the stage modules: the one `BuildPlanRecord`
//! shape every stage test builds, parameterized by the knobs the tests
//! actually vary. Test-only; never compiled into production builds.

use tarn_core::mount::DistanceMetric;
use tarn_core::schema::{DataType, Field, FieldId, Schema};
use tarn_core::tenant::TenantId;

use crate::plan::{
    BuildPlanRecord, PLAN_SCHEMA_VERSION, PlanBinding, PlanInputFile, PlanRouting, PublishCondition,
};

/// A validated plan over `files` synthetic input files of `rows_per_file`
/// rows each, three-field schema, the given metric and routing. The frozen
/// identities (tenant, index id, seed, budgets) match every stage test's
/// expectations; callers pin per-test drift themselves.
#[must_use]
pub(crate) fn plan_fixture(
    files: usize,
    rows_per_file: u64,
    dimension: u32,
    metric: DistanceMetric,
    num_clusters: u32,
    num_segments: u32,
) -> BuildPlanRecord {
    let plan = BuildPlanRecord {
        schema_version: PLAN_SCHEMA_VERSION,
        tenant: TenantId::default_tenant(),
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
        dimension,
        metric,
        bits_per_dim: 1,
        routing: PlanRouting {
            version: tarn_index::routing::ROUTING_VERSION,
            strategy: tarn_index::routing::RANGE_UNIFORM.to_owned(),
            num_clusters,
            num_segments,
        },
        config: crate::plan::IndexBuildConfig {
            num_clusters,
            num_segments,
            training_seed: 42,
            segment_target_bytes: 256 * 1024 * 1024,
            max_segments: 64,
            chunk_payload_target_bytes: 2 * 1024 * 1024,
        },
        n_plan: files as u64 * rows_per_file,
        input_files: (0..files)
            .map(|index| PlanInputFile {
                input_file_id: u32::try_from(index).expect("file count fits u32"),
                uri: format!("s3://bucket/table/data/part-{index}.parquet"),
                path: format!("table/data/part-{index}.parquet"),
                file_size_in_bytes: 1024,
                record_count: rows_per_file,
                sequence_number: 0,
            })
            .collect(),
        position_deletes: Vec::new(),
        publish_condition: PublishCondition::CreateNew,
    };
    plan.validate().expect("fixture plan validates");
    plan
}
