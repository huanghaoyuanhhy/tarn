//! Entity repository: reads and commits Source and Mount metadata following
//! the catalog commit protocol ([Catalog 设计](../../design/catalog.md)).
//!
//! Every mutation writes a complete immutable version object first, then
//! publishes it by conditionally replacing `current.json`. The storage token
//! (`ETag` or content hash) captured when reading `current` is replayed as the
//! compare-and-swap condition, so two writers based on the same state cannot
//! both commit. After a lost race the loop re-reads `current`; when it already
//! carries this operation's ID, an earlier attempt of the same logical
//! operation committed and the result is returned instead of retried (§9).
//!
//! The commit machinery is generic over an [`EntityKind`]; `SourceRepository`
//! and `MountRepository` are thin wrappers that contribute their layout and
//! entity mapping.

use std::marker::PhantomData;

use serde::{Deserialize, Serialize, de::DeserializeOwned};
use tarn_core::source::{SourceName, SourceSpec};

use crate::layout::{CATALOG_DESCRIPTOR_KEY, EntityLayout, SOURCES_PREFIX};
use crate::model::{
    CATALOG_DESCRIPTOR_SCHEMA_VERSION, CatalogDescriptor, CatalogError, CommitPointer, CommitState,
    EntityVersion, Generation,
};
use tarn_storage::opendal::{ObjectStore, StoreError, StoreToken};

mod mount;

pub use mount::{MountEntity, MountRepository};

pub const SOURCE_RECORD_SCHEMA_VERSION: u32 = 1;
pub const SOURCE_ENTITY: &str = "source";

/// Re-read/compare-and-swap attempts before giving up with [`RepoError::Conflict`].
const MAX_CAS_ATTEMPTS: usize = 8;

/// Binds a spec type to the entity kind that persists it: the envelope
/// constants stamped into every record of that kind.
pub(crate) trait EntityKind: 'static {
    /// Record envelope schema version.
    const SCHEMA_VERSION: u32;
    /// Entity tag written into every record (e.g. `"source"`).
    const ENTITY: &'static str;
    /// The business state carried by each version object.
    type Spec: Clone + PartialEq;
}

/// The persisted business record of one entity incarnation. The envelope is
/// the repository contract from design/catalog.md §5; HTTP responses are
/// derived from it and must never echo credentials.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EntityRecordEnvelope<S> {
    pub schema_version: u32,
    pub entity: String,
    pub generation: Generation,
    pub version: EntityVersion,
    /// Unix seconds when this incarnation was first published; carried
    /// forward across updates within the same incarnation.
    pub created_at: u64,
    pub spec: S,
}

/// The on-disk record of one Source incarnation.
pub type SourceRecord = EntityRecordEnvelope<SourceSpec>;

/// Result of an upsert: the published entity plus whether this call created
/// (or recreated) the incarnation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PutOutcome<E> {
    pub entity: E,
    pub created: bool,
}

/// Result of a generic upsert over the raw record; the entity wrappers map it
/// onto their published entity types.
pub(crate) struct RecordOutcome<R> {
    pub(crate) record: R,
    pub(crate) created: bool,
}

/// One active entity found by a catalog listing: the entity's encoded key
/// component (between the entity prefix and `/current.json`) plus its
/// published record.
pub(crate) struct ListedRecord<S> {
    pub(crate) key_component: String,
    pub(crate) record: EntityRecordEnvelope<S>,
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

#[derive(Debug, thiserror::Error)]
pub enum RepoError {
    #[error("entity not found")]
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

/// Marks [`SourceSpec`] records as the Source entity.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SourceKind;

impl EntityKind for SourceKind {
    const SCHEMA_VERSION: u32 = SOURCE_RECORD_SCHEMA_VERSION;
    const ENTITY: &'static str = SOURCE_ENTITY;
    type Spec = SourceSpec;
}

/// Read/commit access to one entity kind's metadata over an [`ObjectStore`].
pub(crate) struct EntityRepository<K: EntityKind> {
    store: ObjectStore,
    _kind: PhantomData<K>,
}

impl<K> EntityRepository<K>
where
    K: EntityKind,
    K::Spec: Serialize + DeserializeOwned,
{
    fn new(store: ObjectStore) -> Self {
        Self {
            store,
            _kind: PhantomData,
        }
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
    pub(crate) async fn init_catalog(&self, epoch: &str) -> Result<(), RepoError> {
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

    /// Read the published record of one entity.
    ///
    /// # Errors
    /// Returns `RepoError::NotFound` for a missing or tombstoned entity.
    pub(crate) async fn get_record(
        &self,
        layout: &EntityLayout,
    ) -> Result<EntityRecordEnvelope<K::Spec>, RepoError> {
        let Some(stored) = self.store.read(&layout.current_key()).await? else {
            return Err(RepoError::NotFound);
        };
        let pointer = decode_pointer(&stored.bytes, layout)?;
        if !matches!(pointer.state, CommitState::Active { .. }) {
            return Err(RepoError::NotFound);
        }
        self.load_record(layout, &pointer).await
    }

    /// Enumerate the active entities under `entity_prefix`: list for
    /// `current.json` pointers, then follow each one. Tombstoned (deleted)
    /// entities are not listed, and the only directory listing performed is
    /// this enumeration — normal reads still go through the exact
    /// `current.json` key (design/catalog.md §1, §6).
    ///
    /// The result is an eventually consistent snapshot per entity: each listed
    /// entity reflects one committed state at some point during the call, and
    /// entities committed or deleted concurrently may appear or disappear
    /// relative to each other.
    ///
    /// # Errors
    /// Returns `RepoError` on store failures or when a listed pointer or
    /// record fails validation.
    pub(crate) async fn list_records(
        &self,
        entity_prefix: &str,
    ) -> Result<Vec<ListedRecord<K::Spec>>, RepoError> {
        let mut listed = Vec::new();
        for key in self.store.list(entity_prefix).await? {
            let Some(layout) = EntityLayout::from_current_key(entity_prefix, &key) else {
                continue;
            };
            // Re-read the pointer: the entity may have changed since the listing.
            let Some(stored) = self.store.read(&key).await? else {
                continue;
            };
            let pointer = decode_pointer(&stored.bytes, &layout)?;
            if pointer.active_record_key().is_none() {
                continue;
            }
            let record = self.load_record(&layout, &pointer).await?;
            let key_component = layout.key().as_str()[entity_prefix.len()..].to_owned();
            listed.push(ListedRecord {
                key_component,
                record,
            });
        }
        Ok(listed)
    }

    /// Register or update an entity (`PUT` semantics): create when absent,
    /// publish the next version when active, recreate when tombstoned.
    /// Re-publishing the identical spec is a no-op.
    ///
    /// # Errors
    /// Returns `RepoError::Conflict` when concurrent writers keep winning the
    /// race; the caller may retry with the same operation ID.
    pub(crate) async fn put_record(
        &self,
        layout: &EntityLayout,
        spec: K::Spec,
        operation_id: &str,
        committed_at: u64,
    ) -> Result<RecordOutcome<EntityRecordEnvelope<K::Spec>>, RepoError> {
        for _ in 0..MAX_CAS_ATTEMPTS {
            let outcome = match self.store.read(&layout.current_key()).await? {
                None => {
                    self.create_incarnation(layout, &spec, operation_id, committed_at)
                        .await?
                }
                Some(stored) => {
                    let pointer = decode_pointer(&stored.bytes, layout)?;
                    match pointer.state {
                        CommitState::Active {
                            generation,
                            version,
                            ..
                        } => {
                            self.update_active_incarnation(
                                layout,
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
                                layout,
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
        spec: &K::Spec,
        operation_id: &str,
        committed_at: u64,
    ) -> Result<Option<RecordOutcome<EntityRecordEnvelope<K::Spec>>>, RepoError> {
        let pointer = CommitPointer::initial_commit(layout, operation_id, committed_at)?;
        let record = initial_record::<K>(spec.clone(), committed_at);
        match self
            .publish(layout, &pointer, &record, Publication::Create)
            .await
        {
            Ok(()) => Ok(Some(RecordOutcome {
                record,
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
        pointer: &CommitPointer,
        generation: Generation,
        version: EntityVersion,
        token: &StoreToken,
        spec: &K::Spec,
        operation_id: &str,
        committed_at: u64,
    ) -> Result<Option<RecordOutcome<EntityRecordEnvelope<K::Spec>>>, RepoError> {
        if pointer.is_operation(operation_id) {
            // An earlier attempt of this logical operation already published;
            // report its outcome instead of writing again (§9). `created`
            // replays whether that attempt established the incarnation
            // (version 1) or updated it.
            let record = self.load_record(layout, pointer).await?;
            return Ok(Some(RecordOutcome {
                created: pointer.active_version() == Some(EntityVersion::INITIAL),
                record,
            }));
        }
        let record = self.load_record(layout, pointer).await?;
        if record.spec == *spec {
            return Ok(Some(RecordOutcome {
                created: false,
                record,
            }));
        }
        let next = pointer.next_commit(generation, version, operation_id, committed_at)?;
        let CommitState::Active {
            generation,
            version,
            ..
        } = next.state
        else {
            return Err(RepoError::Corrupt {
                key: layout.current_key(),
                detail: "next commit pointer is not active".into(),
            });
        };
        let next_record = carried_forward_record::<K>(&record, spec.clone(), generation, version);
        match self
            .publish(layout, &next, &next_record, Publication::Replace(token))
            .await
        {
            Ok(()) => Ok(Some(RecordOutcome {
                record: next_record,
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
        pointer: &CommitPointer,
        tombstone_generation: Generation,
        token: &StoreToken,
        spec: &K::Spec,
        operation_id: &str,
        committed_at: u64,
    ) -> Result<Option<RecordOutcome<EntityRecordEnvelope<K::Spec>>>, RepoError> {
        let next = pointer.recreate(tombstone_generation, operation_id, committed_at)?;
        let CommitState::Active { generation, .. } = next.state else {
            return Err(RepoError::Corrupt {
                key: layout.current_key(),
                detail: "recreate produced a tombstone".into(),
            });
        };
        let record = recreated_record::<K>(spec.clone(), generation, committed_at);
        match self
            .publish(layout, &next, &record, Publication::Replace(token))
            .await
        {
            Ok(()) => Ok(Some(RecordOutcome {
                record,
                created: true,
            })),
            Err(StoreError::ConditionNotMatch) => Ok(None),
            Err(err) => Err(err.into()),
        }
    }

    /// Delete an entity by publishing a tombstone over its active pointer.
    ///
    /// # Errors
    /// Returns `RepoError::NotFound` when the entity is missing or already
    /// deleted, `RepoError::Conflict` when the race cannot be won.
    pub(crate) async fn delete_record(
        &self,
        layout: &EntityLayout,
        operation_id: &str,
        committed_at: u64,
    ) -> Result<(), RepoError> {
        for _ in 0..MAX_CAS_ATTEMPTS {
            let Some(stored) = self.store.read(&layout.current_key()).await? else {
                return Err(RepoError::NotFound);
            };
            let pointer = decode_pointer(&stored.bytes, layout)?;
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
        record: &EntityRecordEnvelope<K::Spec>,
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
    ) -> Result<EntityRecordEnvelope<K::Spec>, RepoError> {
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
        let record: EntityRecordEnvelope<K::Spec> =
            serde_json::from_slice(&stored.bytes).map_err(|err| RepoError::Corrupt {
                key: record_key.to_owned(),
                detail: err.to_string(),
            })?;
        validate_record::<K>(&record, layout, pointer)?;
        Ok(record)
    }
}

fn initial_record<K: EntityKind>(
    spec: K::Spec,
    committed_at: u64,
) -> EntityRecordEnvelope<K::Spec> {
    EntityRecordEnvelope {
        schema_version: K::SCHEMA_VERSION,
        entity: K::ENTITY.into(),
        generation: Generation::INITIAL,
        version: EntityVersion::INITIAL,
        created_at: committed_at,
        spec,
    }
}

/// The next version of an active incarnation, carrying its `created_at`.
fn carried_forward_record<K: EntityKind>(
    previous: &EntityRecordEnvelope<K::Spec>,
    spec: K::Spec,
    generation: Generation,
    version: EntityVersion,
) -> EntityRecordEnvelope<K::Spec> {
    EntityRecordEnvelope {
        schema_version: K::SCHEMA_VERSION,
        entity: K::ENTITY.into(),
        generation,
        version,
        created_at: previous.created_at,
        spec,
    }
}

fn recreated_record<K: EntityKind>(
    spec: K::Spec,
    generation: Generation,
    committed_at: u64,
) -> EntityRecordEnvelope<K::Spec> {
    EntityRecordEnvelope {
        schema_version: K::SCHEMA_VERSION,
        entity: K::ENTITY.into(),
        generation,
        version: EntityVersion::INITIAL,
        created_at: committed_at,
        spec,
    }
}

/// Validate record identity against the pointer that publishes it.
fn validate_record<K: EntityKind>(
    record: &EntityRecordEnvelope<K::Spec>,
    layout: &EntityLayout,
    pointer: &CommitPointer,
) -> Result<(), RepoError> {
    let key = pointer
        .active_record_key()
        .map_or_else(|| layout.current_key(), str::to_owned);
    if record.schema_version != K::SCHEMA_VERSION {
        return Err(RepoError::UnsupportedSchema(record.schema_version));
    }
    if record.entity != K::ENTITY {
        return Err(RepoError::Corrupt {
            key,
            detail: format!(
                "record entity is {:?}, expected {:?}",
                record.entity,
                K::ENTITY
            ),
        });
    }
    match (pointer.active_generation(), pointer.active_version()) {
        (Some(generation), Some(version))
            if record.generation == generation && record.version == version => {}
        _ => {
            return Err(RepoError::Corrupt {
                key,
                detail: "record generation/version do not match the commit pointer".into(),
            });
        }
    }
    Ok(())
}

/// Read/commit access to Source metadata over an [`ObjectStore`].
pub struct SourceRepository(EntityRepository<SourceKind>);

impl SourceRepository {
    #[must_use]
    pub fn new(store: ObjectStore) -> Self {
        Self(EntityRepository::new(store))
    }

    /// Direct store access for tests (descriptor surgery, CAS races).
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

    /// Read the published state of a Source.
    ///
    /// # Errors
    /// Returns `RepoError::NotFound` for a missing or tombstoned Source.
    pub async fn get(&self, name: &SourceName) -> Result<SourceEntity, RepoError> {
        let record = self.0.get_record(&EntityLayout::source(name)).await?;
        Ok(entity_from(name.clone(), record))
    }

    /// List all active Sources, ordered by name. Read-only: unlike [`Self::get`],
    /// no backend connectivity probe runs.
    ///
    /// # Errors
    /// Returns `RepoError` on store failures or when a listed record fails
    /// validation.
    pub async fn list(&self) -> Result<Vec<SourceEntity>, RepoError> {
        let listed = self.0.list_records(SOURCES_PREFIX).await?;
        let mut entities = listed
            .into_iter()
            .map(|listed| {
                let name = SourceName::from_key_component(&listed.key_component).map_err(|_| {
                    RepoError::Corrupt {
                        key: format!("{SOURCES_PREFIX}{}", listed.key_component),
                        detail: "listed source key component is not a valid source name".into(),
                    }
                })?;
                Ok(entity_from(name, listed.record))
            })
            .collect::<Result<Vec<_>, RepoError>>()?;
        entities.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(entities)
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
    ) -> Result<PutOutcome<SourceEntity>, RepoError> {
        let outcome = self
            .0
            .put_record(
                &EntityLayout::source(name),
                spec,
                operation_id,
                committed_at,
            )
            .await?;
        Ok(PutOutcome {
            entity: entity_from(name.clone(), outcome.record),
            created: outcome.created,
        })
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
        self.0
            .delete_record(&EntityLayout::source(name), operation_id, committed_at)
            .await
    }
}

#[must_use]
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
