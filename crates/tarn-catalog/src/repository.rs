//! Source repository: reads and commits Source metadata following the
//! catalog commit protocol ([Catalog 设计](../../design/catalog.md)).
//!
//! Every mutation writes a complete immutable version object first, then
//! publishes it by conditionally replacing `current.json`. The storage token
//! (`ETag` or content hash) captured when reading `current` is replayed as the
//! compare-and-swap condition, so two writers based on the same state cannot
//! both commit. After a lost race the loop re-reads `current`; when it already
//! carries this operation's ID, an earlier attempt of the same logical
//! operation committed and the result is returned instead of retried (§9).

use serde::{Deserialize, Serialize};
use tarn_core::source::{SourceName, SourceSpec};

use crate::layout::{CATALOG_DESCRIPTOR_KEY, EntityLayout};
use crate::model::{
    CATALOG_DESCRIPTOR_SCHEMA_VERSION, CatalogDescriptor, CatalogError, CommitPointer, CommitState,
    EntityVersion, Generation,
};
use tarn_storage::opendal::{ObjectStore, StoreError, StoreToken};

pub const SOURCE_RECORD_SCHEMA_VERSION: u32 = 1;
pub const SOURCE_ENTITY: &str = "source";

/// Re-read/compare-and-swap attempts before giving up with [`RepoError::Conflict`].
const MAX_CAS_ATTEMPTS: usize = 8;

/// The persisted business record of one Source incarnation. The envelope is
/// the repository contract from design/catalog.md §5; HTTP responses are
/// derived from it and must never echo credentials.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SourceRecord {
    pub schema_version: u32,
    pub entity: String,
    pub generation: Generation,
    pub version: EntityVersion,
    /// Unix seconds when this incarnation was first published; carried
    /// forward across updates within the same incarnation.
    pub created_at: u64,
    pub spec: SourceSpec,
}

impl SourceRecord {
    fn initial(spec: SourceSpec, created_at: u64) -> Self {
        Self {
            schema_version: SOURCE_RECORD_SCHEMA_VERSION,
            entity: SOURCE_ENTITY.into(),
            generation: Generation::INITIAL,
            version: EntityVersion::INITIAL,
            created_at,
            spec,
        }
    }

    /// Validate record identity against the pointer that publishes it.
    fn validate(&self, layout: &EntityLayout, pointer: &CommitPointer) -> Result<(), RepoError> {
        let key = pointer
            .active_record_key()
            .map_or_else(|| layout.current_key(), str::to_owned);
        if self.schema_version != SOURCE_RECORD_SCHEMA_VERSION {
            return Err(RepoError::UnsupportedSchema(self.schema_version));
        }
        if self.entity != SOURCE_ENTITY {
            return Err(RepoError::Corrupt {
                key,
                detail: format!(
                    "record entity is {:?}, expected {SOURCE_ENTITY:?}",
                    self.entity
                ),
            });
        }
        match (pointer.active_generation(), pointer.active_version()) {
            (Some(generation), Some(version))
                if self.generation == generation && self.version == version => {}
            _ => {
                return Err(RepoError::Corrupt {
                    key,
                    detail: "record generation/version do not match the commit pointer".into(),
                });
            }
        }
        Ok(())
    }
}

/// The published state of a Source, as returned by reads and writes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SourceEntity {
    pub name: SourceName,
    pub spec: SourceSpec,
    pub generation: u64,
    pub version: u64,
    pub created_at: u64,
}

/// Result of an upsert: the published entity plus whether this call created
/// (or recreated) the incarnation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PutOutcome {
    pub entity: SourceEntity,
    pub created: bool,
}

#[derive(Debug, thiserror::Error)]
pub enum RepoError {
    #[error("source not found")]
    NotFound,
    #[error("catalog state kept changing; gave up after {attempts} attempts")]
    Conflict { attempts: usize },
    #[error("catalog record at {key} is corrupt: {detail}")]
    Corrupt { key: String, detail: String },
    #[error("catalog schema version {0} is not supported")]
    UnsupportedSchema(u32),
    #[error(transparent)]
    StateMachine(#[from] CatalogError),
    #[error(transparent)]
    Store(#[from] StoreError),
}

/// How a new pointer must be published over `current.json`: created atomically
/// when the entity has no current, or swapped in when a previous state exists.
enum Publication<'a> {
    Create,
    Replace(&'a StoreToken),
}

/// Read/commit access to Source metadata over an [`ObjectStore`].
pub struct SourceRepository {
    store: ObjectStore,
}

impl SourceRepository {
    #[must_use]
    pub fn new(store: ObjectStore) -> Self {
        Self { store }
    }

    /// Direct store access for tests (descriptor surgery, CAS races).
    #[cfg(test)]
    pub(crate) fn store(&self) -> &ObjectStore {
        &self.store
    }

    /// Ensure the catalog descriptor exists and is a supported schema version.
    /// Concurrent initialization races on an atomic create; the winner's
    /// descriptor is validated by the loser.
    ///
    /// # Errors
    /// Returns `RepoError` on store failures or an unsupported existing
    /// descriptor; the caller must not write metadata afterwards.
    pub async fn init_catalog(&self, epoch: &str) -> Result<(), RepoError> {
        let bytes = serde_json::to_vec(&CatalogDescriptor::new(epoch)).map_err(|err| {
            RepoError::Corrupt {
                key: CATALOG_DESCRIPTOR_KEY.into(),
                detail: err.to_string(),
            }
        })?;
        match self.store.create_new(CATALOG_DESCRIPTOR_KEY, &bytes).await {
            Ok(()) => Ok(()),
            Err(StoreError::ConditionNotMatch) => {
                let stored = self
                    .store
                    .read(CATALOG_DESCRIPTOR_KEY)
                    .await?
                    .ok_or_else(|| RepoError::Corrupt {
                        key: CATALOG_DESCRIPTOR_KEY.into(),
                        detail: "descriptor vanished after a create race".into(),
                    })?;
                validate_descriptor(&stored.bytes)?;
                Ok(())
            }
            Err(err) => Err(err.into()),
        }
    }

    /// Read the published state of a Source.
    ///
    /// # Errors
    /// Returns `RepoError::NotFound` for a missing or tombstoned Source.
    pub async fn get(&self, name: &SourceName) -> Result<SourceEntity, RepoError> {
        let layout = EntityLayout::source(name);
        let Some(stored) = self.store.read(&layout.current_key()).await? else {
            return Err(RepoError::NotFound);
        };
        let pointer = decode_pointer(&stored.bytes, &layout)?;
        if !matches!(pointer.state, CommitState::Active { .. }) {
            return Err(RepoError::NotFound);
        }
        let record = self.load_record(&layout, &pointer).await?;
        Ok(entity_from(name.clone(), record))
    }

    /// Register or update a Source (`PUT` semantics): create when absent,
    /// publish the next version when active, recreate when tombstoned.
    /// Re-publishing the identical spec is a no-op.
    ///
    /// # Errors
    /// Returns `RepoError::Conflict` when concurrent writers keep winning the
    /// race; the caller may retry with the same operation ID.
    pub async fn put(
        &self,
        name: &SourceName,
        spec: SourceSpec,
        operation_id: &str,
        committed_at: u64,
    ) -> Result<PutOutcome, RepoError> {
        let layout = EntityLayout::source(name);
        for _ in 0..MAX_CAS_ATTEMPTS {
            let outcome = match self.store.read(&layout.current_key()).await? {
                None => {
                    self.create_incarnation(&layout, name, &spec, operation_id, committed_at)
                        .await?
                }
                Some(stored) => {
                    let pointer = decode_pointer(&stored.bytes, &layout)?;
                    match pointer.state {
                        CommitState::Active {
                            generation,
                            version,
                            ..
                        } => {
                            self.update_active_incarnation(
                                &layout,
                                name,
                                &pointer,
                                generation,
                                version,
                                &stored.token,
                                &spec,
                                operation_id,
                                committed_at,
                            )
                            .await?
                        }
                        CommitState::Tombstone { generation } => {
                            self.recreate_incarnation(
                                &layout,
                                name,
                                &pointer,
                                generation,
                                &stored.token,
                                &spec,
                                operation_id,
                                committed_at,
                            )
                            .await?
                        }
                    }
                }
            };
            // `None` means this attempt lost the compare-and-swap race and
            // the loop must re-read the published state.
            if let Some(outcome) = outcome {
                return Ok(outcome);
            }
        }
        Err(RepoError::Conflict {
            attempts: MAX_CAS_ATTEMPTS,
        })
    }

    /// Publish the first incarnation of a name. `Ok(None)` = lost race.
    async fn create_incarnation(
        &self,
        layout: &EntityLayout,
        name: &SourceName,
        spec: &SourceSpec,
        operation_id: &str,
        committed_at: u64,
    ) -> Result<Option<PutOutcome>, RepoError> {
        let pointer = CommitPointer::initial_commit(layout, operation_id, committed_at)?;
        let record = SourceRecord::initial(spec.clone(), committed_at);
        match self
            .publish(layout, &pointer, &record, Publication::Create)
            .await
        {
            Ok(()) => Ok(Some(PutOutcome {
                entity: entity_from(name.clone(), record),
                created: true,
            })),
            Err(StoreError::ConditionNotMatch) => Ok(None),
            Err(err) => Err(err.into()),
        }
    }

    /// Publish the next version of an active incarnation. `Ok(None)` = lost race.
    #[allow(clippy::too_many_arguments)]
    async fn update_active_incarnation(
        &self,
        layout: &EntityLayout,
        name: &SourceName,
        pointer: &CommitPointer,
        generation: Generation,
        version: EntityVersion,
        token: &StoreToken,
        spec: &SourceSpec,
        operation_id: &str,
        committed_at: u64,
    ) -> Result<Option<PutOutcome>, RepoError> {
        if pointer.is_operation(operation_id) {
            // An earlier attempt of this logical operation already published;
            // report its outcome instead of writing again (§9). `created`
            // replays whether that attempt established the incarnation
            // (version 1) or updated it.
            let record = self.load_record(layout, pointer).await?;
            return Ok(Some(PutOutcome {
                entity: entity_from(name.clone(), record),
                created: pointer.active_version() == Some(EntityVersion::INITIAL),
            }));
        }
        let record = self.load_record(layout, pointer).await?;
        if record.spec == *spec {
            return Ok(Some(PutOutcome {
                entity: entity_from(name.clone(), record),
                created: false,
            }));
        }
        let next = pointer.next_commit(generation, version, operation_id, committed_at)?;
        let next_record = match next.state {
            CommitState::Active {
                generation,
                version,
                ..
            } => SourceRecord {
                schema_version: SOURCE_RECORD_SCHEMA_VERSION,
                entity: SOURCE_ENTITY.into(),
                generation,
                version,
                created_at: record.created_at,
                spec: spec.clone(),
            },
            CommitState::Tombstone { .. } => {
                return Err(RepoError::Corrupt {
                    key: layout.current_key(),
                    detail: "next commit pointer is not active".into(),
                });
            }
        };
        match self
            .publish(layout, &next, &next_record, Publication::Replace(token))
            .await
        {
            Ok(()) => Ok(Some(PutOutcome {
                entity: entity_from(name.clone(), next_record),
                created: false,
            })),
            Err(StoreError::ConditionNotMatch) => Ok(None),
            Err(err) => Err(err.into()),
        }
    }

    /// Recreate a tombstoned name as a fresh incarnation (new generation,
    /// version 1). Old incarnation writers cannot follow because their
    /// generation is stale. `Ok(None)` = lost race.
    #[allow(clippy::too_many_arguments)]
    async fn recreate_incarnation(
        &self,
        layout: &EntityLayout,
        name: &SourceName,
        pointer: &CommitPointer,
        tombstone_generation: Generation,
        token: &StoreToken,
        spec: &SourceSpec,
        operation_id: &str,
        committed_at: u64,
    ) -> Result<Option<PutOutcome>, RepoError> {
        let next = pointer.recreate(tombstone_generation, operation_id, committed_at)?;
        let record = match next.state {
            CommitState::Active { generation, .. } => SourceRecord {
                schema_version: SOURCE_RECORD_SCHEMA_VERSION,
                entity: SOURCE_ENTITY.into(),
                generation,
                version: EntityVersion::INITIAL,
                created_at: committed_at,
                spec: spec.clone(),
            },
            CommitState::Tombstone { .. } => {
                return Err(RepoError::Corrupt {
                    key: layout.current_key(),
                    detail: "recreate produced a tombstone".into(),
                });
            }
        };
        match self
            .publish(layout, &next, &record, Publication::Replace(token))
            .await
        {
            Ok(()) => Ok(Some(PutOutcome {
                entity: entity_from(name.clone(), record),
                created: true,
            })),
            Err(StoreError::ConditionNotMatch) => Ok(None),
            Err(err) => Err(err.into()),
        }
    }

    /// Delete a Source by publishing a tombstone over its active pointer.
    ///
    /// # Errors
    /// Returns `RepoError::NotFound` when the Source is missing or already
    /// deleted, `RepoError::Conflict` when the race cannot be won.
    pub async fn delete(
        &self,
        name: &SourceName,
        operation_id: &str,
        committed_at: u64,
    ) -> Result<(), RepoError> {
        let layout = EntityLayout::source(name);
        for _ in 0..MAX_CAS_ATTEMPTS {
            let Some(stored) = self.store.read(&layout.current_key()).await? else {
                return Err(RepoError::NotFound);
            };
            let pointer = decode_pointer(&stored.bytes, &layout)?;
            let outcome = match pointer.state {
                CommitState::Active {
                    generation,
                    version,
                    ..
                } => {
                    let tombstone =
                        pointer.delete(generation, version, operation_id, committed_at)?;
                    let tombstone_bytes = serialize_json(&layout.current_key(), &tombstone)
                        .map_err(|detail| RepoError::Corrupt {
                            key: layout.current_key(),
                            detail,
                        })?;
                    match self
                        .store
                        .compare_and_swap(&layout.current_key(), &stored.token, &tombstone_bytes)
                        .await
                    {
                        Ok(()) => Some(()),
                        Err(StoreError::ConditionNotMatch) => None,
                        Err(err) => return Err(err.into()),
                    }
                }
                CommitState::Tombstone { .. } => {
                    // A tombstone carrying our operation ID means an earlier
                    // attempt of this delete already committed (§9).
                    if pointer.is_operation(operation_id) {
                        Some(())
                    } else {
                        return Err(RepoError::NotFound);
                    }
                }
            };
            if outcome.is_some() {
                return Ok(());
            }
        }
        Err(RepoError::Conflict {
            attempts: MAX_CAS_ATTEMPTS,
        })
    }

    /// Write the immutable version object, then publish it by conditionally
    /// replacing `current.json`. The version object of a lost race is an
    /// unreachable orphan and becomes garbage-collection fodder (§12).
    async fn publish(
        &self,
        layout: &EntityLayout,
        pointer: &CommitPointer,
        record: &SourceRecord,
        publication: Publication<'_>,
    ) -> Result<(), StoreError> {
        let record_key = pointer
            .active_record_key()
            .ok_or(StoreError::ConditionNotMatch)?;
        self.store
            .write(
                record_key,
                &serialize_json(record_key, record).map_err(StoreError::Task)?,
            )
            .await?;
        let pointer_bytes =
            serialize_json(&layout.current_key(), pointer).map_err(StoreError::Task)?;
        match publication {
            Publication::Create => {
                self.store
                    .create_new(&layout.current_key(), &pointer_bytes)
                    .await
            }
            Publication::Replace(token) => {
                self.store
                    .compare_and_swap(&layout.current_key(), token, &pointer_bytes)
                    .await
            }
        }
    }

    async fn load_record(
        &self,
        layout: &EntityLayout,
        pointer: &CommitPointer,
    ) -> Result<SourceRecord, RepoError> {
        let record_key = pointer
            .active_record_key()
            .ok_or_else(|| RepoError::Corrupt {
                key: layout.current_key(),
                detail: "active pointer has no record key".into(),
            })?;
        let stored = self
            .store
            .read(record_key)
            .await?
            .ok_or_else(|| RepoError::Corrupt {
                key: record_key.to_owned(),
                detail: "commit pointer references a missing version object".into(),
            })?;
        let record: SourceRecord =
            serde_json::from_slice(&stored.bytes).map_err(|err| RepoError::Corrupt {
                key: record_key.to_owned(),
                detail: err.to_string(),
            })?;
        record.validate(layout, pointer)?;
        Ok(record)
    }
}

fn entity_from(name: SourceName, record: SourceRecord) -> SourceEntity {
    SourceEntity {
        name,
        spec: record.spec,
        generation: record.generation.get(),
        version: record.version.get(),
        created_at: record.created_at,
    }
}

fn serialize_json<T: Serialize>(key: &str, value: &T) -> Result<Vec<u8>, String> {
    serde_json::to_vec(value).map_err(|err| format!("serialize {key}: {err}"))
}

fn decode_pointer(bytes: &[u8], layout: &EntityLayout) -> Result<CommitPointer, RepoError> {
    let key = layout.current_key();
    let pointer: CommitPointer =
        serde_json::from_slice(bytes).map_err(|err| RepoError::Corrupt {
            key: key.clone(),
            detail: err.to_string(),
        })?;
    match pointer.validate(layout) {
        Ok(()) => Ok(pointer),
        Err(CatalogError::UnsupportedSchema(version)) => Err(RepoError::UnsupportedSchema(version)),
        Err(err) => Err(RepoError::Corrupt {
            key,
            detail: err.to_string(),
        }),
    }
}

fn validate_descriptor(bytes: &[u8]) -> Result<(), RepoError> {
    let descriptor: CatalogDescriptor =
        serde_json::from_slice(bytes).map_err(|err| RepoError::Corrupt {
            key: CATALOG_DESCRIPTOR_KEY.into(),
            detail: err.to_string(),
        })?;
    if descriptor.schema_version != CATALOG_DESCRIPTOR_SCHEMA_VERSION {
        return Err(RepoError::UnsupportedSchema(descriptor.schema_version));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
