//! HTTP request/response bodies. They never echo provider credentials: the
//! Source API response carries only identity, provider kind, status and
//! creation time.

use serde::Serialize;
use tarn_catalog::repository::SourceEntity;

#[derive(Debug, Serialize)]
pub struct SourceResponse {
    pub source_name: String,
    pub provider: &'static str,
    pub status: &'static str,
    pub created_at: u64,
}

impl SourceResponse {
    #[must_use]
    pub fn of(entity: &SourceEntity) -> Self {
        Self {
            source_name: entity.name.as_str().to_owned(),
            provider: entity.spec.provider_name(),
            status: "ready",
            created_at: entity.created_at,
        }
    }
}
