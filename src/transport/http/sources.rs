//! `Source` API handlers (`design/ch.md` §3.1): register or update, check
//! connectivity, delete, list.

use std::sync::Arc;

use axum::Json;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use tarn_core::source::{SourceName, SourceSpec};
use tarn_storage::opendal::build_operator;
use tracing::{info, warn};

use super::{ApiError, AppState};
use crate::transport::http::dto::SourceResponse;

/// `PUT /v1/sources/{source_name}` — register or update a Source.
///
/// # Errors
/// Returns `ApiError` for invalid names/specs, lost update races or catalog
/// storage failures.
pub async fn put_source(
    State(state): State<Arc<AppState>>,
    Path(raw_name): Path<String>,
    body: Result<Json<SourceSpec>, axum::extract::rejection::JsonRejection>,
) -> Result<Response, ApiError> {
    let Json(spec) = body.map_err(|rejection| ApiError::InvalidInput(rejection.body_text()))?;
    let name = valid_name(&raw_name)?;
    spec.validate()
        .map_err(|err| ApiError::InvalidInput(err.to_string()))?;
    // Fail fast on structurally invalid provider config before committing.
    build_operator(&spec).map_err(|err| {
        ApiError::InvalidInput(format!("provider_config rejected: {}", err.message()))
    })?;

    let outcome = state.catalog.sources().put(&name, spec, unix_now()).await?;
    info!(
        source = %name,
        provider = outcome.entity.spec.provider_name(),
        created = outcome.created,
        revision = %outcome.entity.revision,
        "source committed"
    );
    let status = if outcome.created {
        StatusCode::CREATED
    } else {
        StatusCode::OK
    };
    Ok((status, Json(SourceResponse::published(&outcome.entity))).into_response())
}

/// `GET /v1/sources` — list all registered Sources, ordered by name. Metadata
/// only: unlike the single-Source GET, no backend connectivity probe runs.
///
/// # Errors
/// Returns `ApiError` for catalog storage failures.
pub async fn list_sources(
    State(state): State<Arc<AppState>>,
) -> Result<Json<Vec<SourceResponse>>, ApiError> {
    let entities = state.catalog.sources().list().await?;
    Ok(Json(
        entities.iter().map(SourceResponse::published).collect(),
    ))
}

/// `GET /v1/sources/{source_name}` — return metadata after probing the
/// configured backend for reachability. The probe outcome is observed state:
/// an unreachable backend is published under `status` with 200, never as a
/// transport error.
///
/// # Errors
/// Returns `ApiError::NotFound` for missing/deleted Sources.
pub async fn get_source(
    State(state): State<Arc<AppState>>,
    Path(raw_name): Path<String>,
) -> Result<Json<SourceResponse>, ApiError> {
    let name = valid_name(&raw_name)?;
    let entity = state.catalog.sources().get(&name).await?;

    // Fail on an inconsistent record instead: PUT validates the provider
    // config, so a stored spec that no longer builds is catalog corruption,
    // not the source's observed state.
    let operator = build_operator(&entity.spec).map_err(|err| {
        ApiError::Internal(format!(
            "provider_config no longer builds: {}",
            err.message()
        ))
    })?;
    let probe = match operator.list("/").await {
        Ok(_) => Ok(()),
        Err(err) => {
            warn!(source = %name, error = %err, "source connectivity probe failed");
            Err(err.to_string())
        }
    };

    Ok(Json(SourceResponse::probed(&entity, probe)))
}

/// `DELETE /v1/sources/{source_name}` — publish a tombstone; the physical
/// storage is left untouched.
///
/// # Errors
/// Returns `ApiError` for invalid names, races and catalog storage failures.
pub async fn delete_source(
    State(state): State<Arc<AppState>>,
    Path(raw_name): Path<String>,
) -> Result<StatusCode, ApiError> {
    let name = valid_name(&raw_name)?;
    state.catalog.sources().delete(&name, unix_now()).await?;
    info!(source = %name, "source deleted");
    Ok(StatusCode::NO_CONTENT)
}

fn valid_name(raw: &str) -> Result<SourceName, ApiError> {
    SourceName::new(raw).map_err(|_| {
        ApiError::InvalidInput(
            "source names require 1-128 ASCII letters, digits, '.', '_' or '-'".into(),
        )
    })
}

fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or_default()
}
