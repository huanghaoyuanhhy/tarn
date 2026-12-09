//! `Search` API handler (MVP design §3.3, search design §10): resolve the
//! mount, execute, map. Unlike Mount GET — which publishes observed failures
//! under `status` with a 200 — search fails the request: an empty 200 would
//! be indistinguishable from "no matches" and would corrupt recall metrics.

use std::sync::Arc;

use axum::Json;
use axum::extract::{Path, State};
use tarn_catalog::repository::RepoError;
use tarn_core::query::SearchQuery;
use tracing::info;

use super::{ApiError, AppState};
use crate::service::SearchServiceError;
use crate::transport::http::dto::SearchResponse;
use crate::transport::http::mounts::valid_path;

/// `POST /v1/search/{*path}` — vector search with optional scalar filtering
/// over the mount's current snapshot.
///
/// # Errors
/// `NotFound` for missing mounts and tables, `InvalidInput` for bad queries
/// (unknown fields, non-coercible literals, non-finite vector coordinates,
/// dimension mismatch), `Unavailable` for a deleted Source or failing object
/// store, `Internal` for invalid mounts and corrupt metadata.
pub async fn post_search(
    State(state): State<Arc<AppState>>,
    Path(raw_path): Path<String>,
    body: Result<Json<SearchQuery>, axum::extract::rejection::JsonRejection>,
) -> Result<Json<SearchResponse>, ApiError> {
    let Json(query) = body.map_err(|rejection| ApiError::InvalidInput(rejection.body_text()))?;
    let path = valid_path(&raw_path)?;
    let outcome = state
        .search
        .search(&path, &query)
        .await
        .map_err(search_error)?;
    info!(
        mount = %path,
        took_ms = outcome.response.took_ms,
        hits = outcome.response.returned_hits,
        object_gets = outcome.io.object_gets,
        range_gets = outcome.io.range_gets,
        bytes_read = outcome.io.bytes_read,
        "search request served"
    );
    Ok(Json(SearchResponse::of(outcome)))
}

/// Map search failures onto the stable categories of search design §10.
fn search_error(err: SearchServiceError) -> ApiError {
    match err {
        // The query, not the mount, is at fault: a non-finite vector is
        // rejected before even the catalog record is read.
        SearchServiceError::NonFiniteVector { .. } => ApiError::InvalidInput(err.to_string()),
        SearchServiceError::Resolve(mount_err) => match mount_err {
            crate::service::MountError::NotFound | crate::service::MountError::TableNotFound(_) => {
                ApiError::NotFound(mount_err.to_string())
            }
            // The query, not the mount, is at fault: a wrong-length vector is
            // rejected before the Source or table metadata is read.
            crate::service::MountError::DimensionMismatch { .. } => {
                ApiError::InvalidInput(mount_err.to_string())
            }
            crate::service::MountError::SourceMissing(_) | crate::service::MountError::Store(_) => {
                ApiError::Unavailable(mount_err.to_string())
            }
            crate::service::MountError::Repo(repo_err) => match repo_err {
                RepoError::Store(_) => {
                    ApiError::Unavailable("catalog storage is temporarily unavailable".into())
                }
                other => other.into(),
            },
            other => {
                tracing::error!(error = %other, "search resolution failed");
                ApiError::Internal(other.to_string())
            }
        },
        SearchServiceError::Query(query_err) => match query_err {
            tarn_query::SearchError::InvalidInput(detail) => ApiError::InvalidInput(detail),
            tarn_query::SearchError::Unavailable(detail) => ApiError::Unavailable(detail),
            tarn_query::SearchError::Internal(detail) => ApiError::Internal(detail),
        },
    }
}
