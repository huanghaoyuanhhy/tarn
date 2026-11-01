//! HTTP request/response bodies. They never echo provider credentials: the
//! Source API response carries only identity, provider kind, status and
//! creation time, and the Mount API response carries the published mapping
//! plus, for mounts a reader can resolve, the observed table state (the
//! status analogue: computed on read, never persisted).

use serde::Serialize;
use tarn_catalog::repository::{MountEntity, SourceEntity};
use tarn_core::mount::{CachePolicy, TableFormat, VectorSchema};
use tarn_core::schema::DataType;

use crate::service::MountView;

#[derive(Debug, Serialize)]
pub struct SourceResponse {
    pub source_name: String,
    pub provider: &'static str,
    pub status: &'static str,
    pub revision: String,
    pub created_at: u64,
    pub updated_at: u64,
}

impl SourceResponse {
    #[must_use]
    pub fn of(entity: &SourceEntity) -> Self {
        Self {
            source_name: entity.name.as_str().to_owned(),
            provider: entity.spec.provider_name(),
            status: "ready",
            revision: entity.revision.clone(),
            created_at: entity.created_at,
            updated_at: entity.updated_at,
        }
    }
}

/// Mount metadata as published in the catalog. `snapshot_id`, `schema` and
/// `stats` are the observed table state: `None` (omitted) for formats without
/// a reader.
#[derive(Debug, Serialize)]
pub struct MountResponse {
    pub path: String,
    pub source: String,
    pub subpath: String,
    pub format: TableFormat,
    pub status: &'static str,
    pub vector_schema: VectorSchema,
    pub cache_policy: CachePolicy,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snapshot_id: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub schema: Option<Vec<FieldResponse>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stats: Option<TableStatsResponse>,
    pub revision: String,
    pub created_at: u64,
    pub updated_at: u64,
}

impl MountResponse {
    #[must_use]
    pub fn of(entity: &MountEntity) -> Self {
        Self {
            path: entity.path.as_str().to_owned(),
            source: entity.spec.source.as_str().to_owned(),
            subpath: entity.spec.subpath.clone(),
            format: entity.spec.format,
            status: "ready",
            vector_schema: entity.spec.vector_schema.clone(),
            cache_policy: entity.spec.cache_policy,
            snapshot_id: None,
            schema: None,
            stats: None,
            revision: entity.revision.clone(),
            created_at: entity.created_at,
            updated_at: entity.updated_at,
        }
    }

    #[must_use]
    pub fn of_view(view: &MountView) -> Self {
        let response = Self::of(&view.entity);
        let Some(snapshot) = &view.snapshot else {
            return response;
        };
        Self {
            snapshot_id: snapshot.snapshot_id,
            schema: Some(
                snapshot
                    .schema
                    .fields
                    .iter()
                    .map(FieldResponse::of)
                    .collect(),
            ),
            stats: Some(TableStatsResponse {
                total_data_files: snapshot.total_data_files(),
                total_records: snapshot.total_records(),
            }),
            ..response
        }
    }
}

/// One schema field in the design's rendered form (`fixed_size_list[1536,
/// float32]`), not the serde shape of the internal vocabulary.
#[derive(Debug, Serialize)]
pub struct FieldResponse {
    pub name: String,
    #[serde(rename = "type")]
    pub field_type: String,
    pub nullable: bool,
}

impl FieldResponse {
    fn of(field: &tarn_core::schema::Field) -> Self {
        Self {
            name: field.name.clone(),
            field_type: render_data_type(&field.data_type),
            nullable: field.nullable,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct TableStatsResponse {
    pub total_data_files: usize,
    pub total_records: u64,
}

fn render_data_type(data_type: &DataType) -> String {
    match data_type {
        DataType::Boolean => "boolean".into(),
        DataType::Int32 => "int32".into(),
        DataType::Int64 => "int64".into(),
        DataType::Float32 => "float32".into(),
        DataType::Float64 => "float64".into(),
        DataType::String => "string".into(),
        DataType::List { element } => format!("list[{}]", render_data_type(element)),
        DataType::FixedSizeList { size, element } => {
            format!("fixed_size_list[{size}, {}]", render_data_type(element))
        }
    }
}
