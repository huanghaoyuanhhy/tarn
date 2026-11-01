//! Error categories for the search pipeline. Scan failures happen mid-flight
//! while [`SearchError`] is the single category set the transport maps onto
//! HTTP statuses (search design §10): request-level `InvalidInput` is 400 and
//! observed scan failures fail the whole request — an empty 200 would be
//! indistinguishable from "no matches".

/// Failures of a file scanner: storage faults, corrupt or unsupported bytes.
#[derive(Debug, thiserror::Error)]
pub enum ScanError {
    #[error("object store failure while scanning `{key}`: {detail}")]
    Store { key: String, detail: String },
    #[error("parquet file `{key}` is corrupt: {detail}")]
    Corrupt { key: String, detail: String },
    #[error("parquet file `{key}` uses an unsupported feature: {detail}")]
    Unsupported { key: String, detail: String },
}

/// Failure categories of a search request.
#[derive(Debug, thiserror::Error)]
pub enum SearchError {
    #[error("{0}")]
    InvalidInput(String),
    #[error("{0}")]
    Unavailable(String),
    #[error("internal error: {0}")]
    Internal(String),
}

impl From<ScanError> for SearchError {
    fn from(err: ScanError) -> Self {
        match err {
            ScanError::Store { key, detail } => {
                tracing::warn!(%key, %detail, "scan store failure");
                SearchError::Unavailable("object storage failed during the scan".into())
            }
            ScanError::Corrupt { key, detail } => {
                tracing::error!(%key, %detail, "corrupt data file during scan");
                SearchError::Internal(format!("data file {key} is corrupt: {detail}"))
            }
            ScanError::Unsupported { key, detail } => {
                tracing::error!(%key, %detail, "unsupported data file during scan");
                SearchError::Internal(format!("data file {key} is unsupported: {detail}"))
            }
        }
    }
}
