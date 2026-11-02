//! Mount repository: Mount metadata as one object per entity under
//! `_tarn/v1/catalog/mounts/<encoded-path>.json`.

use tarn_core::mount::{MountPath, MountSpec};
use tarn_core::vault::Vault;
use tarn_storage::opendal::ObjectStore;

use super::{EntityKind, EntityRecord, EntityRepository, PutOutcome, RepoError};
use crate::layout::{MOUNTS_PREFIX, mount_key};
use crate::model::ENTITY_RECORD_SCHEMA_VERSION;

pub const MOUNT_ENTITY: &str = "mount";

/// Marks [`MountSpec`] records as the Mount entity.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MountKind;

impl EntityKind for MountKind {
    const SCHEMA_VERSION: u32 = ENTITY_RECORD_SCHEMA_VERSION;
    const ENTITY: &'static str = MOUNT_ENTITY;
    type Spec = MountSpec;

    fn validate_spec(spec: &MountSpec) -> Result<(), String> {
        spec.validate().map_err(|err| err.to_string())
    }
}

/// The on-disk record of one active Mount (or of its tombstone).
pub type MountRecord = EntityRecord<MountSpec>;

/// The published state of a Mount, as returned by reads and writes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MountEntity {
    pub path: MountPath,
    pub spec: MountSpec,
    pub revision: String,
    pub created_at: u64,
    pub updated_at: u64,
}

/// Read/commit access to Mount metadata over an [`ObjectStore`].
pub struct MountRepository(EntityRepository<MountKind>);

impl MountRepository {
    #[must_use]
    pub fn new(store: ObjectStore) -> Self {
        // Mounts carry no secrets; their specs pass the vault unchanged.
        Self(EntityRepository::new(store, Vault::Noop))
    }

    /// Direct store access for tests (raw record inspection, CAS races).
    #[cfg(test)]
    pub(crate) fn store(&self) -> &ObjectStore {
        self.0.store()
    }

    /// Read the published state of a Mount.
    ///
    /// # Errors
    /// Returns `RepoError::NotFound` for a missing or tombstoned Mount.
    pub async fn get(&self, path: &MountPath) -> Result<MountEntity, RepoError> {
        let record = self.0.get_record(&mount_key(path)).await?;
        entity_from(path.clone(), record)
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
                let path = MountPath::from_key_component(&listed.key_component).map_err(|_| {
                    RepoError::Corrupt {
                        key: format!("{MOUNTS_PREFIX}{}.json", listed.key_component),
                        detail: "listed mount key component is not a canonical mount path".into(),
                    }
                })?;
                entity_from(path, listed.record)
            })
            .collect::<Result<Vec<_>, RepoError>>()?;
        entities.sort_by(|a, b| a.path.cmp(&b.path));
        Ok(entities)
    }

    /// Mount or update a path (`PUT` semantics): create when absent, replace
    /// the record when active, recreate when tombstoned. Re-publishing the
    /// identical spec is a no-op.
    ///
    /// # Errors
    /// Returns `RepoError::InvalidSpec` before any write when the spec is
    /// invalid, and `RepoError::Conflict` when concurrent writers keep winning
    /// the race.
    pub async fn put(
        &self,
        path: &MountPath,
        spec: MountSpec,
        now: u64,
    ) -> Result<PutOutcome<MountEntity>, RepoError> {
        let outcome = self.0.put_record(&mount_key(path), spec, now).await?;
        Ok(PutOutcome {
            entity: entity_from(path.clone(), outcome.record)?,
            created: outcome.created,
        })
    }

    /// Unmount a path by replacing its record with a tombstone.
    ///
    /// # Errors
    /// Returns `RepoError::NotFound` when the Mount is missing or already
    /// deleted, `RepoError::Conflict` when the race cannot be won.
    pub async fn delete(&self, path: &MountPath, now: u64) -> Result<(), RepoError> {
        self.0.delete_record(&mount_key(path), now).await
    }
}

fn entity_from(path: MountPath, record: MountRecord) -> Result<MountEntity, RepoError> {
    let spec = record.spec.ok_or_else(|| RepoError::Corrupt {
        key: mount_key(&path),
        detail: "active record is missing its spec".into(),
    })?;
    Ok(MountEntity {
        path,
        spec,
        revision: record.revision,
        created_at: record.created_at,
        updated_at: record.updated_at,
    })
}
