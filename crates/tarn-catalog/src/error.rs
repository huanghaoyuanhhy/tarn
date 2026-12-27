//! Errors returned by catalog persistence and snapshot decoding.

use tarn_core::vault::VaultError;
use tarn_storage::opendal::StoreError;

#[derive(Debug, thiserror::Error)]
pub enum RepoError {
    #[error("entity not found")]
    NotFound,
    #[error("catalog has not been initialized")]
    NotInitialized,
    #[error("catalog state kept changing; gave up after {attempts} attempts")]
    Conflict { attempts: usize },
    #[error("catalog record at {key} is corrupt: {detail}")]
    Corrupt { key: String, detail: String },
    #[error("catalog record could not be encoded: {0}")]
    Encode(String),
    #[error("credentials vault: {0}")]
    Vault(#[from] VaultError),
    #[error("entity spec is invalid: {0}")]
    InvalidSpec(String),
    #[error(transparent)]
    Store(#[from] StoreError),
}
