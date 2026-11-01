//! Mount repository: Mount metadata reads and commits over the shared entity
//! repository core. A mount path is percent-encoded into one object-key
//! component (`/finance/reports` becomes `%2Ffinance%2Freports`), so no
//! logical path can escape the `_tarn/v1/mounts/` prefix.

use tarn_core::mount::{MountPath, MountSpec};
use tarn_storage::opendal::ObjectStore;

use super::{
    EntityKind, EntityRecordEnvelope, EntityRepository, PutOutcome, RepoError,
};
use crate::layout::{MOUNTS_PREFIX, EntityLayout};

pub const MOUNT_RECORD_SCHEMA_VERSION: u32 = 1;
pub const MOUNT_ENTITY: &str = "mount";

/// Marks [`MountSpec`] records as the Mount entity.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MountKind;

impl EntityKind for MountKind {
    const SCHEMA_VERSION: u32 = MOUNT_RECORD_SCHEMA_VERSION;
    const ENTITY: &'static str = MOUNT_ENTITY;
    type Spec = MountSpec;
}

/// The on-disk record of one Mount incarnation.
pub type MountRecord = EntityRecordEnvelope<MountSpec>;

/// The published state of a Mount, as returned by reads and writes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MountEntity {
    pub path: MountPath,
    pub spec: MountSpec,
    pub generation: u64,
    pub version: u64,
    pub created_at: u64,
}

/// Read/commit access to Mount metadata over an [`ObjectStore`].
pub struct MountRepository(EntityRepository<MountKind>);

impl MountRepository {
    #[must_use]
    pub fn new(store: ObjectStore) -> Self {
        Self(EntityRepository::new(store))
    }

    /// Direct store access for tests (key surgery, record inspection).
    #[cfg(test)]
    pub(crate) fn store(&self) -> &ObjectStore {
        self.0.store()
    }

    /// Ensure the catalog descriptor exists and is a supported schema version.
    ///
    /// # Errors
    /// Returns `RepoError` on store failures or an unsupported existing
    /// descriptor; the caller must not write metadata afterwards.
    pub async fn init_catalog(&self, epoch: &str) -> Result<(), RepoError> {
        self.0.init_catalog(epoch).await
    }

    /// Read the published state of a Mount.
    ///
    /// # Errors
    /// Returns `RepoError::NotFound` for a missing or tombstoned Mount.
    pub async fn get(&self, path: &MountPath) -> Result<MountEntity, RepoError> {
        let record = self.0.get_record(&EntityLayout::mount(path)).await?;
        Ok(entity_from(path.clone(), record))
    }

    /// List all active Mounts, ordered by logical path.
    ///
    /// # Errors
    /// Returns `RepoError` on store failures or when a listed record fails
    /// validation.
    pub async fn list(&self) -> Result<Vec<MountEntity>, RepoError> {
        let listed = self.0.list_records(MOUNTS_PREFIX).await?;
        let mut entities = listed
            .into_iter()
            .map(|listed| {
                let path =
                    MountPath::from_key_component(&listed.key_component).map_err(|_| {
                        RepoError::Corrupt {
                            key: format!("{MOUNTS_PREFIX}{}", listed.key_component),
                            detail: "listed mount key component is not a canonical mount path"
                                .into(),
                        }
                    })?;
                Ok(entity_from(path, listed.record))
            })
            .collect::<Result<Vec<_>, RepoError>>()?;
        entities.sort_by(|a, b| a.path.cmp(&b.path));
        Ok(entities)
    }

    /// Mount or update a path (`PUT` semantics): create when absent, publish
    /// the next version when active, recreate when tombstoned. Re-publishing
    /// the identical spec is a no-op.
    ///
    /// # Errors
    /// Returns `RepoError::Conflict` when concurrent writers keep winning the
    /// race; the caller may retry with the same operation ID.
    pub async fn put(
        &self,
        path: &MountPath,
        spec: MountSpec,
        operation_id: &str,
        committed_at: u64,
    ) -> Result<PutOutcome<MountEntity>, RepoError> {
        let outcome = self
            .0
            .put_record(&EntityLayout::mount(path), spec, operation_id, committed_at)
            .await?;
        Ok(PutOutcome {
            entity: entity_from(path.clone(), outcome.record),
            created: outcome.created,
        })
    }

    /// Unmount a path by publishing a tombstone over its active pointer.
    ///
    /// # Errors
    /// Returns `RepoError::NotFound` when the Mount is missing or already
    /// deleted, `RepoError::Conflict` when the race cannot be won.
    pub async fn delete(
        &self,
        path: &MountPath,
        operation_id: &str,
        committed_at: u64,
    ) -> Result<(), RepoError> {
        self.0
            .delete_record(&EntityLayout::mount(path), operation_id, committed_at)
            .await
    }
}

#[must_use]
fn entity_from(path: MountPath, record: MountRecord) -> MountEntity {
    MountEntity {
        path,
        spec: record.spec,
        generation: record.generation.get(),
        version: record.version.get(),
        created_at: record.created_at,
    }
}
