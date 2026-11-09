//! Once-only build resolution, supplied by the server's composition layer.

use std::future::Future;

use tarn_catalog::repository::{MountEntity, RepoError, SourceEntity};
use tarn_core::mount::MountPath;
use tarn_core::source::SourceName;
use tarn_format_iceberg::TableSnapshot;
use tarn_storage::opendal::StoreError;

/// The one-shot resolution a build plan is captured from (index build design
/// §4): both catalog records with their revisions, plus the table's current
/// snapshot and the metadata document it was read from. Recovery later
/// compares revisions against fresh reads of the same records.
#[derive(Clone, Debug)]
pub struct ResolvedBuild {
    pub mount: MountEntity,
    pub source: SourceEntity,
    pub snapshot: TableSnapshot,
}

/// Resolution failures keep their request-level and observed-state
/// categories; plan capture maps them without discarding those distinctions.
#[derive(Debug, thiserror::Error)]
pub enum BuildResolveError {
    #[error("mount not found")]
    MountMissing,
    #[error("source {0} is not registered; the mount cannot be resolved")]
    SourceMissing(SourceName),
    #[error("no table metadata found under `{0}`")]
    TableNotFound(String),
    #[error("invalid mount: {0}")]
    InvalidMount(String),
    #[error("corrupt table metadata: {0}")]
    CorruptTable(String),
    #[error("{0}")]
    Unsupported(String),
    #[error(transparent)]
    Store(#[from] StoreError),
    #[error(transparent)]
    Repo(#[from] RepoError),
}

/// Resolves a mount once for plan capture. Implementations own provider and
/// credential configuration; the build crate receives only the resolved
/// records and normalized table snapshot.
pub trait BuildResolver {
    /// Resolve the mount, Source and current table snapshot exactly once.
    ///
    /// # Errors
    /// A missing mount or Source, a table without a supported reader, an
    /// invalid vector column, corrupt metadata, or a catalog/store fault.
    fn resolve_build(
        &self,
        path: &MountPath,
    ) -> impl Future<Output = Result<ResolvedBuild, BuildResolveError>> + Send;
}
