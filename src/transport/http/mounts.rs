//! `Mount` API handlers (`design/ch.md` §3.2): mount or update, inspect,
//! unmount, list.

use std::sync::Arc;

use axum::Json;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use tarn_catalog::repository::RepoError;
use tarn_core::mount::{MountPath, MountSpec};
use tracing::{info, warn};

use super::{ApiError, AppState};
use crate::transport::http::dto::MountResponse;

/// `PUT /v1/mounts/{*path}` — mount a Source subpath at a logical path.
///
/// # Errors
/// Returns `ApiError` for invalid paths/specs, an unregistered Source, lost
/// update races or catalog storage failures.
pub async fn put_mount(
    State(state): State<Arc<AppState>>,
    Path(raw_path): Path<String>,
    body: Result<Json<MountSpec>, axum::extract::rejection::JsonRejection>,
) -> Result<Response, ApiError> {
    let Json(spec) = body.map_err(|rejection| ApiError::InvalidInput(rejection.body_text()))?;
    let path = valid_path(&raw_path)?;
    spec.validate()
        .map_err(|err| ApiError::InvalidInput(err.to_string()))?;
    // Fail fast when the referenced Source is not registered. The catalog
    // provides no cross-entity transaction: the Source may still be deleted
    // or recreated afterwards, so the Mount only ever holds its logical name
    // and must be resolved again when used (design/catalog.md §10).
    if let Err(err) = state.catalog.sources().get(&spec.source).await {
        return Err(match err {
            RepoError::NotFound => ApiError::NotFound(format!(
                "source {} is not registered; register it before mounting",
                spec.source
            )),
            other => other.into(),
        });
    }

    let outcome = state.catalog.mounts().put(&path, spec, unix_now()).await?;
    info!(
        mount = %path,
        source = %outcome.entity.spec.source,
        created = outcome.created,
        revision = %outcome.entity.revision,
        "mount committed"
    );
    let status = if outcome.created {
        StatusCode::CREATED
    } else {
        StatusCode::OK
    };
    Ok((status, Json(MountResponse::of(&outcome.entity))).into_response())
}

/// `GET /v1/mounts` — list all active mounts, ordered by logical path.
///
/// # Errors
/// Returns `ApiError` for catalog storage failures.
pub async fn list_mounts(
    State(state): State<Arc<AppState>>,
) -> Result<Json<Vec<MountResponse>>, ApiError> {
    let entities = state.catalog.mounts().list().await.map_err(mount_error)?;
    Ok(Json(entities.iter().map(MountResponse::of).collect()))
}

/// `GET /v1/mounts/{*path}` — the published mount metadata plus the observed
/// table state (snapshot, schema, stats) for formats with a reader.
///
/// # Errors
/// Returns `ApiError::NotFound` for missing or tombstoned mounts, and the
/// mount-resolution categories for table-read failures.
pub async fn get_mount(
    State(state): State<Arc<AppState>>,
    Path(raw_path): Path<String>,
) -> Result<Json<MountResponse>, ApiError> {
    let path = valid_path(&raw_path)?;
    let view = state.service.view(&path).await?;
    Ok(Json(MountResponse::of_view(&view)))
}

/// `DELETE /v1/mounts/{*path}` — unmount the path by publishing a tombstone.
/// Route caches do not exist yet, so there is nothing to evict.
///
/// # Errors
/// Returns `ApiError` for invalid paths, races and catalog storage failures.
pub async fn delete_mount(
    State(state): State<Arc<AppState>>,
    Path(raw_path): Path<String>,
) -> Result<StatusCode, ApiError> {
    let path = valid_path(&raw_path)?;
    state
        .catalog
        .mounts()
        .delete(&path, unix_now())
        .await
        .map_err(mount_error)?;
    info!(mount = %path, "mount deleted");
    Ok(StatusCode::NO_CONTENT)
}

/// Map repository failures onto the Mount resource naming; source handlers
/// keep the `From<RepoError>` mapping that names the Source.
fn mount_error(err: RepoError) -> ApiError {
    match err {
        RepoError::NotFound => ApiError::NotFound("mount not found".into()),
        other => other.into(),
    }
}

/// Map mount-resolution failures onto the stable categories: a missing mount
/// or table is the caller's 404, a broken mount declaration is 400, unreadable
/// metadata is our 500, and storage faults are 503.
impl From<crate::service::MountError> for ApiError {
    fn from(err: crate::service::MountError) -> Self {
        use crate::service::MountError;
        match err {
            MountError::NotFound => Self::NotFound("mount not found".into()),
            MountError::SourceMissing(name) => Self::NotFound(format!(
                "source {name} is not registered; the mount cannot be resolved"
            )),
            MountError::TableNotFound(root) => {
                Self::NotFound(format!("no table metadata found under `{root}`"))
            }
            MountError::InvalidMount(detail) => Self::InvalidInput(detail),
            MountError::Corrupt(detail) => {
                tracing::error!(%detail, "mount table metadata is corrupt");
                Self::Internal("table metadata is corrupt".into())
            }
            MountError::Unsupported(detail) => Self::Internal(format!(
                "table metadata uses an unsupported feature: {detail}"
            )),
            MountError::Store(store_err) => {
                tracing::error!(%store_err, "table store failure");
                Self::Unavailable("table storage is temporarily unavailable".into())
            }
            MountError::Repo(repo_err) => Self::from(repo_err),
        }
    }
}

/// The `{*path}` wildcard captures the logical path without its leading slash.
fn valid_path(raw: &str) -> Result<MountPath, ApiError> {
    MountPath::new(format!("/{raw}")).map_err(|_| {
        warn!(raw_path = %raw, "rejected non-canonical mount path");
        ApiError::InvalidInput(
            "mount paths must be canonical: no empty, '.' or '..' segments and no trailing slash"
                .into(),
        )
    })
}

fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or_default()
}
