//! Entity repository: Source and Mount metadata as one object per entity.
//!
//! Publication is a single conditional PUT: `create_new` for a new name and
//! `compare_and_swap` for updates, deletes and recreations. Every write embeds
//! a fresh random revision, so the bytes — and therefore the storage token —
//! change even when the spec does not; a token captured before a
//! delete/recreate can never match the new incarnation.
//!
//! There is no version history, generation or commit pointer in the entity
//! object. History and audit, if required, belong to separate append-only
//! systems and never sit on the read path.

use std::marker::PhantomData;

use serde::{Serialize, de::DeserializeOwned};
use tarn_core::source::{SourceName, SourceSpec};

use crate::layout::{CATALOG_DESCRIPTOR_KEY, SOURCES_PREFIX, parse_key, source_key};
use crate::model::{
    CATALOG_DESCRIPTOR_SCHEMA_VERSION, CatalogDescriptor, ENTITY_RECORD_SCHEMA_VERSION,
    EntityRecord,
};
use tarn_storage::opendal::{ObjectStore, StoreError};

mod mount;

pub use mount::{MountEntity, MountRepository};

pub const SOURCE_ENTITY: &str = "source";

/// Re-read/compare-and-swap attempts before giving up with [`RepoError::Conflict`].
const MAX_CAS_ATTEMPTS: usize = 32;

/// Binds a spec type to the entity kind that persists it.
pub(crate) trait EntityKind: 'static {
    /// Record envelope schema version.
    const SCHEMA_VERSION: u32;
    /// Entity tag written into every record (e.g. `"source"`).
    const ENTITY: &'static str;
    /// The business state carried by an active record.
    type Spec: Clone + PartialEq + Serialize + DeserializeOwned;

    /// Validate business rules before a record is written or accepted.
    ///
    /// # Errors
    /// Returns a description of the invalid spec.
    fn validate_spec(spec: &Self::Spec) -> Result<(), String>;
}

/// The on-disk record of one Source incarnation.
pub type SourceRecord = EntityRecord<SourceSpec>;

/// Result of an upsert: the published entity plus whether this call created
/// (or recreated) the incarnation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PutOutcome<E> {
    pub entity: E,
    pub created: bool,
}

/// Result of a generic upsert over the raw record.
pub(crate) struct RecordOutcome<R> {
    pub(crate) record: R,
    pub(crate) created: bool,
}

/// One active entity found by a catalog listing.
pub(crate) struct ListedRecord<S> {
    pub(crate) key_component: String,
    pub(crate) record: EntityRecord<S>,
}

/// The published state of a Source, as returned by reads and writes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SourceEntity {
    pub name: SourceName,
    pub spec: SourceSpec,
    pub revision: String,
    pub created_at: u64,
    pub updated_at: u64,
}

#[derive(Debug, thiserror::Error)]
pub enum RepoError {
    #[error("entity not found")]
    NotFound,
    #[error("catalog state kept changing; gave up after {attempts} attempts")]
    Conflict { attempts: usize },
    #[error("catalog record at {key} is corrupt: {detail}")]
    Corrupt { key: String, detail: String },
    #[error("catalog record could not be encoded: {0}")]
    Encode(String),
    #[error("entity spec is invalid: {0}")]
    InvalidSpec(String),
    #[error("catalog schema version {0} is not supported")]
    UnsupportedSchema(u32),
    #[error(transparent)]
    Store(#[from] StoreError),
}

/// Marks [`SourceSpec`] records as the Source entity.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SourceKind;

impl EntityKind for SourceKind {
    const SCHEMA_VERSION: u32 = ENTITY_RECORD_SCHEMA_VERSION;
    const ENTITY: &'static str = SOURCE_ENTITY;
    type Spec = SourceSpec;

    fn validate_spec(spec: &SourceSpec) -> Result<(), String> {
        spec.validate().map_err(|err| err.to_string())
    }
}

/// Read/commit access to one entity kind's metadata over an [`ObjectStore`].
pub(crate) struct EntityRepository<K: EntityKind> {
    store: ObjectStore,
    _kind: PhantomData<K>,
}

impl<K> EntityRepository<K>
where
    K: EntityKind,
{
    fn new(store: ObjectStore) -> Self {
        Self {
            store,
            _kind: PhantomData,
        }
    }

    /// Direct store access for tests (raw record inspection, CAS races).
    #[cfg(test)]
    pub(crate) fn store(&self) -> &ObjectStore {
        &self.store
    }

    /// Ensure the catalog descriptor exists and is a supported schema version.
    /// Concurrent initialization races on an atomic create; the winner's
    /// descriptor is validated by the loser and returned to both.
    ///
    /// # Errors
    /// Returns `RepoError` on store failures or an unsupported existing
    /// descriptor; the caller must not write metadata afterwards.
    pub(crate) async fn init_catalog(&self, epoch: &str) -> Result<CatalogDescriptor, RepoError> {
        let descriptor = CatalogDescriptor::new(epoch);
        let bytes = encode_json(CATALOG_DESCRIPTOR_KEY, &descriptor)?;
        match self.store.create_new(CATALOG_DESCRIPTOR_KEY, &bytes).await {
            Ok(()) => Ok(descriptor),
            Err(StoreError::ConditionNotMatch) => {
                let stored = self
                    .store
                    .read(CATALOG_DESCRIPTOR_KEY)
                    .await?
                    .ok_or_else(|| RepoError::Corrupt {
                        key: CATALOG_DESCRIPTOR_KEY.into(),
                        detail: "descriptor vanished after a create race".into(),
                    })?;
                let existing: CatalogDescriptor =
                    decode_json(CATALOG_DESCRIPTOR_KEY, &stored.bytes)?;
                if existing.schema_version != CATALOG_DESCRIPTOR_SCHEMA_VERSION {
                    return Err(RepoError::UnsupportedSchema(existing.schema_version));
                }
                Ok(existing)
            }
            Err(err) => Err(err.into()),
        }
    }

    /// Read the published record of one entity.
    ///
    /// # Errors
    /// Returns `RepoError::NotFound` for a missing or tombstoned entity.
    pub(crate) async fn get_record(&self, key: &str) -> Result<EntityRecord<K::Spec>, RepoError> {
        let Some(stored) = self.store.read(key).await? else {
            return Err(RepoError::NotFound);
        };
        let record = decode_record::<K>(key, &stored.bytes)?;
        if record.is_deleted() {
            return Err(RepoError::NotFound);
        }
        Ok(record)
    }

    /// Enumerate the active entities under `entity_prefix`.
    ///
    /// The result is an eventually consistent snapshot per entity: each listed
    /// entity reflects one committed state at some point during the call, and
    /// entities committed or deleted concurrently may appear or disappear
    /// relative to each other.
    ///
    /// # Errors
    /// Returns `RepoError` on store failures or when a listed record fails
    /// validation.
    pub(crate) async fn list_records(
        &self,
        entity_prefix: &str,
    ) -> Result<Vec<ListedRecord<K::Spec>>, RepoError> {
        let mut listed = Vec::new();
        for key in self.store.list(entity_prefix).await? {
            let Some(key_component) = parse_key(entity_prefix, &key) else {
                continue;
            };
            // Re-read the object: it may have changed since the listing.
            let Some(stored) = self.store.read(&key).await? else {
                continue;
            };
            let record = decode_record::<K>(&key, &stored.bytes)?;
            if record.is_deleted() {
                continue;
            }
            listed.push(ListedRecord {
                key_component,
                record,
            });
        }
        Ok(listed)
    }

    /// Register or update an entity (`PUT` semantics): create when absent,
    /// replace the record when active, recreate when tombstoned.
    /// Re-publishing the identical spec is a no-op.
    ///
    /// # Errors
    /// Returns `RepoError::InvalidSpec` before any write when the spec is
    /// invalid, and `RepoError::Conflict` when concurrent writers keep winning
    /// the race.
    pub(crate) async fn put_record(
        &self,
        key: &str,
        spec: K::Spec,
        now: u64,
    ) -> Result<RecordOutcome<EntityRecord<K::Spec>>, RepoError> {
        K::validate_spec(&spec).map_err(RepoError::InvalidSpec)?;

        for _ in 0..MAX_CAS_ATTEMPTS {
            match self.store.read(key).await? {
                None => {
                    let record = EntityRecord::active(
                        K::SCHEMA_VERSION,
                        K::ENTITY,
                        new_revision(),
                        now,
                        now,
                        spec.clone(),
                    );
                    match self
                        .store
                        .create_new(key, &encode_json(key, &record)?)
                        .await
                    {
                        Ok(()) => {
                            return Ok(RecordOutcome {
                                record,
                                created: true,
                            });
                        }
                        Err(StoreError::ConditionNotMatch) => {}
                        Err(err) => return Err(err.into()),
                    }
                }
                Some(stored) => {
                    let current = decode_record::<K>(key, &stored.bytes)?;
                    if !current.is_deleted() && current.spec.as_ref() == Some(&spec) {
                        return Ok(RecordOutcome {
                            record: current,
                            created: false,
                        });
                    }
                    let created = current.is_deleted();
                    let created_at = if created { now } else { current.created_at };
                    let record = EntityRecord::active(
                        K::SCHEMA_VERSION,
                        K::ENTITY,
                        new_revision(),
                        created_at,
                        now,
                        spec.clone(),
                    );
                    match self
                        .store
                        .compare_and_swap(key, &stored.token, &encode_json(key, &record)?)
                        .await
                    {
                        Ok(()) => return Ok(RecordOutcome { record, created }),
                        Err(StoreError::ConditionNotMatch) => {}
                        Err(err) => return Err(err.into()),
                    }
                }
            }
            // Give a competing writer a chance instead of starving it in a
            // tight read/CAS loop.
            tokio::task::yield_now().await;
        }
        Err(RepoError::Conflict {
            attempts: MAX_CAS_ATTEMPTS,
        })
    }

    /// Delete an entity by replacing its record with a tombstone. The
    /// tombstone keeps the key, clears the spec (and any credentials) and is
    /// retained; there is no automatic tombstone garbage collection.
    ///
    /// # Errors
    /// Returns `RepoError::NotFound` when the entity is missing or already
    /// deleted, `RepoError::Conflict` when the race cannot be won.
    pub(crate) async fn delete_record(&self, key: &str, now: u64) -> Result<(), RepoError> {
        for _ in 0..MAX_CAS_ATTEMPTS {
            let Some(stored) = self.store.read(key).await? else {
                return Err(RepoError::NotFound);
            };
            let current = decode_record::<K>(key, &stored.bytes)?;
            if current.is_deleted() {
                return Err(RepoError::NotFound);
            }
            let tombstone: EntityRecord<K::Spec> = EntityRecord::tombstone(
                K::SCHEMA_VERSION,
                K::ENTITY,
                new_revision(),
                current.created_at,
                now,
                now,
            );
            match self
                .store
                .compare_and_swap(key, &stored.token, &encode_json(key, &tombstone)?)
                .await
            {
                Ok(()) => return Ok(()),
                Err(StoreError::ConditionNotMatch) => {}
                Err(err) => return Err(err.into()),
            }
            tokio::task::yield_now().await;
        }
        Err(RepoError::Conflict {
            attempts: MAX_CAS_ATTEMPTS,
        })
    }
}

fn new_revision() -> String {
    uuid::Uuid::new_v4().simple().to_string()
}

fn encode_json<T: Serialize>(key: &str, value: &T) -> Result<Vec<u8>, RepoError> {
    serde_json::to_vec(value).map_err(|err| RepoError::Encode(format!("{key}: {err}")))
}

fn decode_json<T: DeserializeOwned>(key: &str, bytes: &[u8]) -> Result<T, RepoError> {
    serde_json::from_slice(bytes).map_err(|err| RepoError::Corrupt {
        key: key.to_owned(),
        detail: err.to_string(),
    })
}

fn decode_record<K: EntityKind>(
    key: &str,
    bytes: &[u8],
) -> Result<EntityRecord<K::Spec>, RepoError> {
    let record: EntityRecord<K::Spec> = decode_json(key, bytes)?;
    record
        .validate(K::SCHEMA_VERSION, K::ENTITY)
        .map_err(|detail| RepoError::Corrupt {
            key: key.to_owned(),
            detail,
        })?;
    if let Some(spec) = record.spec.as_ref() {
        K::validate_spec(spec).map_err(|detail| RepoError::Corrupt {
            key: key.to_owned(),
            detail: format!("stored spec is invalid: {detail}"),
        })?;
    }
    Ok(record)
}

/// Read/commit access to Source metadata over an [`ObjectStore`].
pub struct SourceRepository(EntityRepository<SourceKind>);

impl SourceRepository {
    #[must_use]
    pub fn new(store: ObjectStore) -> Self {
        Self(EntityRepository::new(store))
    }

    /// Direct store access for tests (raw record inspection, CAS races).
    #[cfg(test)]
    pub(crate) fn store(&self) -> &ObjectStore {
        self.0.store()
    }

    /// Read the published state of a Source.
    ///
    /// # Errors
    /// Returns `RepoError::NotFound` for a missing or tombstoned Source.
    pub async fn get(&self, name: &SourceName) -> Result<SourceEntity, RepoError> {
        let record = self.0.get_record(&source_key(name)).await?;
        entity_from(name.clone(), record)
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
                        key: format!("{SOURCES_PREFIX}{}.json", listed.key_component),
                        detail: "listed source key component is not a valid source name".into(),
                    }
                })?;
                entity_from(name, listed.record)
            })
            .collect::<Result<Vec<_>, RepoError>>()?;
        entities.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(entities)
    }

    /// Register or update a Source (`PUT` semantics): create when absent,
    /// replace the record when active, recreate when tombstoned.
    /// Re-publishing the identical spec is a no-op.
    ///
    /// # Errors
    /// Returns `RepoError::InvalidSpec` before any write when the spec is
    /// invalid, and `RepoError::Conflict` when concurrent writers keep winning
    /// the race.
    pub async fn put(
        &self,
        name: &SourceName,
        spec: SourceSpec,
        now: u64,
    ) -> Result<PutOutcome<SourceEntity>, RepoError> {
        let outcome = self.0.put_record(&source_key(name), spec, now).await?;
        Ok(PutOutcome {
            entity: entity_from(name.clone(), outcome.record)?,
            created: outcome.created,
        })
    }

    /// Delete a Source by replacing its record with a tombstone.
    ///
    /// # Errors
    /// Returns `RepoError::NotFound` when the Source is missing or already
    /// deleted, `RepoError::Conflict` when the race cannot be won.
    pub async fn delete(&self, name: &SourceName, now: u64) -> Result<(), RepoError> {
        self.0.delete_record(&source_key(name), now).await
    }
}

fn entity_from(name: SourceName, record: SourceRecord) -> Result<SourceEntity, RepoError> {
    let spec = record.spec.ok_or_else(|| RepoError::Corrupt {
        key: source_key(&name),
        detail: "active record is missing its spec".into(),
    })?;
    Ok(SourceEntity {
        name,
        spec,
        revision: record.revision,
        created_at: record.created_at,
        updated_at: record.updated_at,
    })
}

/// A catalog over one object store. Both entity repositories share the store,
/// so guarded backends (`fs`, `ram`) serialize their writers with each other.
///
/// Cheaply cloneable: the repositories are immutable facades over one shared
/// store, so clones publish through the same records.
#[derive(Clone)]
pub struct Catalog {
    inner: std::sync::Arc<CatalogRepositories>,
}

struct CatalogRepositories {
    sources: SourceRepository,
    mounts: MountRepository,
}

impl Catalog {
    #[must_use]
    pub fn new(store: ObjectStore) -> Self {
        Self {
            inner: std::sync::Arc::new(CatalogRepositories {
                sources: SourceRepository::new(store.clone()),
                mounts: MountRepository::new(store),
            }),
        }
    }

    #[must_use]
    pub fn sources(&self) -> &SourceRepository {
        &self.inner.sources
    }

    #[must_use]
    pub fn mounts(&self) -> &MountRepository {
        &self.inner.mounts
    }

    /// Ensure the catalog descriptor exists and is a supported schema version.
    /// Returns the stored descriptor, so callers can log the actual epoch.
    ///
    /// # Errors
    /// Returns `RepoError` on store failures or an unsupported existing
    /// descriptor; the caller must not write metadata afterwards.
    pub async fn init(&self, epoch: &str) -> Result<CatalogDescriptor, RepoError> {
        self.inner.sources.0.init_catalog(epoch).await
    }
}

#[cfg(test)]
mod tests;
