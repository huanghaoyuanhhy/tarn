//! Stable error categories mapped to HTTP statuses (architecture doc §6):
//! conditional-write conflicts, storage faults and domain validation never
//! leak provider internals into one shared error enum.

use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::json;
use tarn_catalog::repository::RepoError;

#[derive(Debug, thiserror::Error)]
pub enum ApiError {
    #[error("invalid request: {0}")]
    InvalidInput(String),
    #[error("{0}")]
    NotFound(String),
    #[error("{0}")]
    Conflict(String),
    #[error("{0}")]
    Unavailable(String),
    #[error("internal error: {0}")]
    Internal(String),
}

impl ApiError {
    fn status(&self) -> StatusCode {
        match self {
            Self::InvalidInput(_) => StatusCode::BAD_REQUEST,
            Self::NotFound(_) => StatusCode::NOT_FOUND,
            Self::Conflict(_) => StatusCode::CONFLICT,
            Self::Unavailable(_) => StatusCode::SERVICE_UNAVAILABLE,
            Self::Internal(_) => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }

    fn code(&self) -> &'static str {
        match self {
            Self::InvalidInput(_) => "invalid_input",
            Self::NotFound(_) => "not_found",
            Self::Conflict(_) => "conflict",
            Self::Unavailable(_) => "unavailable",
            Self::Internal(_) => "internal",
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status = self.status();
        let body = json!({
            "error": self.code(),
            "message": self.to_string(),
        });
        (status, Json(body)).into_response()
    }
}

impl From<RepoError> for ApiError {
    fn from(err: RepoError) -> Self {
        match err {
            RepoError::NotFound => Self::NotFound("source not found".into()),
            // Startup initialization creates the genesis commit, so a
            // request-time uninitialized catalog is a deployment bug.
            RepoError::NotInitialized => Self::Internal(
                "catalog has not been initialized; restart to run catalog init".into(),
            ),
            RepoError::Conflict { attempts } => Self::Conflict(format!(
                "catalog state kept changing; gave up after {attempts} attempts, retry with a new request"
            )),
            RepoError::Corrupt { key, detail } => {
                tracing::error!(%key, %detail, "catalog record is corrupt");
                Self::Internal(format!("catalog record {key} is corrupt: {detail}"))
            }
            RepoError::Encode(detail) => {
                tracing::error!(%detail, "catalog record could not be encoded");
                Self::Internal(format!("catalog record could not be encoded: {detail}"))
            }
            RepoError::Vault(err) => {
                tracing::error!(%err, "credentials vault failure");
                Self::Internal(format!("credentials vault: {err}"))
            }
            RepoError::InvalidSpec(detail) => Self::InvalidInput(detail),
            RepoError::LegacyLayout => Self::Internal(
                "catalog uses the retired per-entity record layout; refusing to serve".into(),
            ),
            RepoError::UnsupportedSchema(version) => Self::Internal(format!(
                "catalog schema version {version} is not supported; refusing to serve"
            )),
            RepoError::Store(err) => {
                tracing::error!(%err, "catalog store failure");
                Self::Unavailable("catalog storage is temporarily unavailable".into())
            }
        }
    }
}
