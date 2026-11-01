//! Reader errors and their mapping from `iceberg` crate failures.

use tarn_storage::opendal::StoreError;

/// A failure while reading Iceberg table metadata.
///
/// The variants separate the categories the service layer maps to stable
/// HTTP-ish outcomes later: missing table (`TableNotFound`), broken metadata
/// (`Corrupt`), spec features Tarn does not implement (`Unsupported`), and
/// backend failures (`Store`).
#[derive(Debug, thiserror::Error)]
pub enum ReaderError {
    #[error("no Iceberg table metadata found under `{0}`")]
    TableNotFound(String),
    #[error("table references missing object `{0}`")]
    ObjectNotFound(String),
    #[error("corrupt Iceberg metadata: {0}")]
    Corrupt(String),
    #[error("unsupported Iceberg feature: {0}")]
    Unsupported(String),
    #[error(transparent)]
    Store(#[from] StoreError),
}

impl ReaderError {
    /// Map an `iceberg` crate failure onto the reader's categories.
    pub(crate) fn from_iceberg(err: &iceberg::Error) -> Self {
        use iceberg::ErrorKind;
        match err.kind() {
            ErrorKind::FeatureUnsupported => Self::Unsupported(err.to_string()),
            // Everything else — DataInvalid, Unexpected, and friends — means
            // the metadata we fetched does not describe a readable table.
            _ => Self::Corrupt(err.to_string()),
        }
    }
}

pub(crate) type Result<T> = std::result::Result<T, ReaderError>;
