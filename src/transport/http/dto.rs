//! HTTP request/response bodies. They never echo provider credentials: the
//! Source API response carries only identity, provider kind, status and
//! creation time, and the Mount API response carries only the published
//! mapping.

use serde::Serialize;
use tarn_catalog::repository::{MountEntity, SourceEntity};
use tarn_core::mount::{CachePolicy, TableFormat, VectorSchema};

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

/// Mount metadata as published in the catalog. Snapshot, schema and stats
/// fields are added when the table-format readers land.
#[derive(Debug, Serialize)]
pub struct MountResponse {
    pub path: String,
    pub source: String,
    pub subpath: String,
    pub format: TableFormat,
    pub status: &'static str,
    pub vector_schema: VectorSchema,
    pub cache_policy: CachePolicy,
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
            revision: entity.revision.clone(),
            created_at: entity.created_at,
            updated_at: entity.updated_at,
        }
    }
}
