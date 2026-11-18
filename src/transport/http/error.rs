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

#[cfg(test)]
mod tests {
    use super::*;
    use http_body_util::BodyExt;

    /// Render one error and decode its JSON body.
    async fn rendered(error: ApiError) -> (StatusCode, serde_json::Value) {
        let response = error.into_response();
        let status = response.status();
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        let value: serde_json::Value = serde_json::from_slice(&bytes).expect("json body");
        (status, value)
    }

    #[tokio::test]
    async fn the_body_carries_exactly_error_and_message() {
        let (status, body) = rendered(ApiError::NotFound("thing".to_owned())).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let keys: Vec<&str> = body
            .as_object()
            .expect("object body")
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(keys, vec!["error", "message"]);
        assert_eq!(body["error"], "not_found");
        assert_eq!(body["message"], "thing");
    }

    #[tokio::test]
    async fn request_level_categories_map_to_request_statuses() {
        let (status, body) = rendered(ApiError::InvalidInput("bad spec".to_owned())).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"], "invalid_input");
        assert_eq!(body["message"], "invalid request: bad spec");

        let (status, body) = rendered(ApiError::Conflict("stale revision".to_owned())).await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(body["error"], "conflict");
        assert_eq!(body["message"], "stale revision");

        let (status, body) = rendered(ApiError::Internal("broken".to_owned())).await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(body["error"], "internal");
    }

    #[tokio::test]
    async fn repo_errors_keep_their_documented_mapping() {
        // Corrupt and Encode are deployment bugs: 500, detail preserved.
        let (status, body) = rendered(
            RepoError::Corrupt {
                key: "rec.json".to_owned(),
                detail: "bad crc".to_owned(),
            }
            .into(),
        )
        .await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(body["error"], "internal");
        assert_eq!(
            body["message"],
            "internal error: catalog record rec.json is corrupt: bad crc"
        );

        let (status, body) = rendered(RepoError::Encode("no utf8".to_owned()).into()).await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(body["error"], "internal");
        assert_eq!(
            body["message"],
            "internal error: catalog record could not be encoded: no utf8"
        );

        // A vault failure is internal, with the vault's own reason.
        let (status, body) = rendered(
            RepoError::Vault(tarn_core::vault::VaultError::ProviderMismatch(
                "none".into(),
            ))
            .into(),
        )
        .await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(body["error"], "internal");
        assert_eq!(
            body["message"],
            "internal error: credentials vault: sealed object was produced by the `none` provider, which is not the configured vault"
        );

        // An unsupported schema is refused rather than served.
        let (status, body) = rendered(RepoError::UnsupportedSchema(7).into()).await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(body["error"], "internal");
        assert_eq!(
            body["message"],
            "internal error: catalog schema version 7 is not supported; refusing to serve"
        );

        // A store fault is a 503 whose message never leaks the backend.
        let (status, body) = rendered(
            RepoError::Store(tarn_storage::opendal::StoreError::Task(
                "s3 exploded".to_owned(),
            ))
            .into(),
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body["error"], "unavailable");
        assert_eq!(
            body["message"],
            "catalog storage is temporarily unavailable"
        );

        // InvalidSpec surfaces verbatim as a request-level 400.
        let (status, body) = rendered(RepoError::InvalidSpec("no uri".to_owned()).into()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"], "invalid_input");
        assert_eq!(body["message"], "invalid request: no uri");
    }
}
