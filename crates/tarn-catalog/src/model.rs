use std::fmt;

use serde::{Deserialize, Serialize};

use crate::layout::{EntityLayout, validate_record_key};

pub const COMMIT_POINTER_SCHEMA_VERSION: u32 = 1;
pub const CATALOG_DESCRIPTOR_SCHEMA_VERSION: u32 = 1;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CatalogDescriptor {
    pub schema_version: u32,
    /// Changes only when the entire catalog is deliberately reinitialized.
    pub epoch: String,
}

impl CatalogDescriptor {
    #[must_use]
    pub fn new(epoch: impl Into<String>) -> Self {
        Self {
            schema_version: CATALOG_DESCRIPTOR_SCHEMA_VERSION,
            epoch: epoch.into(),
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(transparent)]
pub struct EntityVersion(u64);

impl EntityVersion {
    pub const INITIAL: Self = Self(1);

    /// # Errors
    /// Returns `InvalidVersion` when the version is zero.
    pub fn new(value: u64) -> Result<Self, CatalogError> {
        if value == 0 {
            return Err(CatalogError::InvalidVersion);
        }
        Ok(Self(value))
    }

    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    /// # Errors
    /// Returns `VersionOverflow` if no larger representable version exists.
    pub fn next(self) -> Result<Self, CatalogError> {
        self.0
            .checked_add(1)
            .map(Self)
            .ok_or(CatalogError::VersionOverflow)
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(transparent)]
pub struct Generation(u64);

impl Generation {
    pub const INITIAL: Self = Self(1);

    /// # Errors
    /// Returns `InvalidGeneration` when generation is zero.
    pub fn new(value: u64) -> Result<Self, CatalogError> {
        if value == 0 {
            return Err(CatalogError::InvalidGeneration);
        }
        Ok(Self(value))
    }

    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }

    fn next(self) -> Result<Self, CatalogError> {
        self.0
            .checked_add(1)
            .map(Self)
            .ok_or(CatalogError::GenerationOverflow)
    }
}

#[derive(Clone, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(transparent)]
pub struct EntityKey(String);

impl EntityKey {
    #[must_use]
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for EntityKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum CommitState {
    Active {
        generation: Generation,
        version: EntityVersion,
        record_key: String,
    },
    Tombstone {
        generation: Generation,
    },
}

/// The only published state of a Source or Mount. The storage adapter must
/// replace this object conditionally using its previous `ETag` or object version.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct CommitPointer {
    pub schema_version: u32,
    pub entity: EntityKey,
    #[serde(flatten)]
    pub state: CommitState,
    pub operation_id: String,
    /// Unix timestamp in seconds, supplied by the caller for deterministic
    /// replay and tests; it is not a concurrency token.
    pub committed_at: u64,
}

impl CommitPointer {
    /// Create the first published version of an entity.
    ///
    /// # Errors
    /// Returns an error if the operation ID is empty.
    pub fn initial_commit(
        layout: &EntityLayout,
        operation_id: impl Into<String>,
        committed_at: u64,
    ) -> Result<Self, CatalogError> {
        let operation_id = checked_operation_id(operation_id.into())?;
        Ok(Self {
            schema_version: COMMIT_POINTER_SCHEMA_VERSION,
            entity: layout.key(),
            state: CommitState::Active {
                generation: Generation::INITIAL,
                version: EntityVersion::INITIAL,
                record_key: layout.version_key(Generation::INITIAL, EntityVersion::INITIAL),
            },
            operation_id,
            committed_at,
        })
    }

    /// Build a pointer for the next version. Publishing still requires an
    /// `If-Match` against the storage token of `self`, not just these checks.
    ///
    /// # Errors
    /// Returns `Conflict` for a stale generation/version or tombstoned entity,
    /// and an error for an empty operation ID or exhausted version counter.
    pub fn next_commit(
        &self,
        expected_generation: Generation,
        expected_version: EntityVersion,
        operation_id: impl Into<String>,
        committed_at: u64,
    ) -> Result<Self, CatalogError> {
        let operation_id = checked_operation_id(operation_id.into())?;
        let CommitState::Active {
            generation,
            version,
            ..
        } = self.state
        else {
            return Err(CatalogError::Conflict);
        };
        if generation != expected_generation || version != expected_version {
            return Err(CatalogError::Conflict);
        }
        let next = version.next()?;
        Ok(Self {
            schema_version: COMMIT_POINTER_SCHEMA_VERSION,
            entity: self.entity.clone(),
            state: CommitState::Active {
                generation,
                version: next,
                record_key: self.entity.version_key(generation, next),
            },
            operation_id,
            committed_at,
        })
    }

    /// Delete this incarnation without removing its generation history.
    ///
    /// # Errors
    /// Returns `Conflict` if the expected generation/version is stale or the
    /// entity is already deleted; returns an error for an empty operation ID.
    pub fn delete(
        &self,
        expected_generation: Generation,
        expected_version: EntityVersion,
        operation_id: impl Into<String>,
        committed_at: u64,
    ) -> Result<Self, CatalogError> {
        let operation_id = checked_operation_id(operation_id.into())?;
        let CommitState::Active {
            generation,
            version,
            ..
        } = self.state
        else {
            return Err(CatalogError::Conflict);
        };
        if generation != expected_generation || version != expected_version {
            return Err(CatalogError::Conflict);
        }
        Ok(Self {
            schema_version: COMMIT_POINTER_SCHEMA_VERSION,
            entity: self.entity.clone(),
            state: CommitState::Tombstone { generation },
            operation_id,
            committed_at,
        })
    }

    /// Recreate a name as a new incarnation. Old writers holding the previous
    /// generation cannot pass the state check even if versions restart at one.
    ///
    /// # Errors
    /// Returns `Conflict` if the current pointer is not a tombstone of the
    /// expected generation, or an error if the generation/operation is invalid.
    pub fn recreate(
        &self,
        expected_generation: Generation,
        operation_id: impl Into<String>,
        committed_at: u64,
    ) -> Result<Self, CatalogError> {
        let operation_id = checked_operation_id(operation_id.into())?;
        let CommitState::Tombstone { generation } = self.state else {
            return Err(CatalogError::Conflict);
        };
        if generation != expected_generation {
            return Err(CatalogError::Conflict);
        }
        Ok(Self {
            schema_version: COMMIT_POINTER_SCHEMA_VERSION,
            entity: self.entity.clone(),
            state: CommitState::Active {
                generation: generation.next()?,
                version: EntityVersion::INITIAL,
                record_key: self
                    .entity
                    .version_key(generation.next()?, EntityVersion::INITIAL),
            },
            operation_id,
            committed_at,
        })
    }

    /// Validate structural invariants after deserialization. This does not
    /// authenticate the record or substitute for conditional publication.
    ///
    /// # Errors
    /// Returns an error for an unsupported schema, wrong entity, malformed
    /// version key, zero generation/version, or empty operation ID.
    pub fn validate(&self, layout: &EntityLayout) -> Result<(), CatalogError> {
        if self.schema_version != COMMIT_POINTER_SCHEMA_VERSION {
            return Err(CatalogError::UnsupportedSchema(self.schema_version));
        }
        if self.entity != layout.key() {
            return Err(CatalogError::WrongEntity);
        }
        checked_operation_id(self.operation_id.clone())?;
        match &self.state {
            CommitState::Active {
                generation,
                version,
                record_key,
            } => {
                if generation.get() == 0 {
                    return Err(CatalogError::InvalidGeneration);
                }
                if version.get() == 0 {
                    return Err(CatalogError::InvalidVersion);
                }
                validate_record_key(layout, *generation, *version, record_key)
            }
            CommitState::Tombstone { generation } if generation.get() == 0 => {
                Err(CatalogError::InvalidGeneration)
            }
            CommitState::Tombstone { .. } => Ok(()),
        }
    }

    /// Whether this published pointer is the result of the supplied operation.
    #[must_use]
    pub fn is_operation(&self, operation_id: &str) -> bool {
        self.operation_id == operation_id
    }

    #[must_use]
    pub const fn active_version(&self) -> Option<EntityVersion> {
        match self.state {
            CommitState::Active { version, .. } => Some(version),
            CommitState::Tombstone { .. } => None,
        }
    }

    #[must_use]
    pub const fn active_generation(&self) -> Option<Generation> {
        match self.state {
            CommitState::Active { generation, .. } => Some(generation),
            CommitState::Tombstone { .. } => None,
        }
    }

    /// The immutable version object this pointer publishes, if active.
    #[must_use]
    pub fn active_record_key(&self) -> Option<&str> {
        match &self.state {
            CommitState::Active { record_key, .. } => Some(record_key),
            CommitState::Tombstone { .. } => None,
        }
    }
}

impl EntityKey {
    fn version_key(&self, generation: Generation, version: EntityVersion) -> String {
        format!(
            "{}/generations/{:020}/versions/{:020}.json",
            self.as_str(),
            generation.get(),
            version.get()
        )
    }
}

fn checked_operation_id(operation_id: String) -> Result<String, CatalogError> {
    if operation_id.is_empty()
        || operation_id.len() > 128
        || !operation_id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
    {
        return Err(CatalogError::InvalidOperationId);
    }
    Ok(operation_id)
}

#[derive(Clone, Debug, Eq, thiserror::Error, PartialEq)]
pub enum CatalogError {
    #[error("catalog pointer schema version {0} is not supported")]
    UnsupportedSchema(u32),
    #[error("entity version must be positive")]
    InvalidVersion,
    #[error("entity generation must be positive")]
    InvalidGeneration,
    #[error("entity version overflow")]
    VersionOverflow,
    #[error("entity generation overflow")]
    GenerationOverflow,
    #[error("operation ID must contain 1-128 ASCII letters, digits, '-' or '_'")]
    InvalidOperationId,
    #[error("commit pointer belongs to another entity")]
    WrongEntity,
    #[error("commit pointer has record key {actual:?}; expected {expected:?}")]
    InvalidRecordKey { expected: String, actual: String },
    #[error("catalog state changed; reload current and revalidate preconditions")]
    Conflict,
}

#[cfg(test)]
mod tests {
    use super::*;
    use tarn_core::source::SourceName;

    fn layout() -> EntityLayout {
        EntityLayout::source(&SourceName::new("s3-prod").unwrap())
    }

    fn initial() -> CommitPointer {
        CommitPointer::initial_commit(&layout(), "create-001", 100).unwrap()
    }

    #[test]
    fn creates_updates_and_deletes_one_incarnation() {
        let created = initial();
        assert_eq!(created.active_version(), Some(EntityVersion::INITIAL));
        created.validate(&layout()).unwrap();

        let updated = created
            .next_commit(
                Generation::INITIAL,
                EntityVersion::INITIAL,
                "update-002",
                200,
            )
            .unwrap();
        assert_eq!(updated.active_version(), EntityVersion::new(2).ok());
        updated.validate(&layout()).unwrap();

        let deleted = updated
            .delete(
                Generation::INITIAL,
                EntityVersion::new(2).unwrap(),
                "delete-003",
                300,
            )
            .unwrap();
        assert_eq!(deleted.active_version(), None);
        deleted.validate(&layout()).unwrap();
        assert!(deleted.is_operation("delete-003"));
    }

    #[test]
    fn local_state_checks_reject_mismatched_preconditions() {
        let current = initial();
        assert_eq!(
            current.next_commit(
                Generation::new(2).unwrap(),
                EntityVersion::INITIAL,
                "wrong-generation",
                200
            ),
            Err(CatalogError::Conflict)
        );
        assert_eq!(
            current.next_commit(
                Generation::INITIAL,
                EntityVersion::new(2).unwrap(),
                "wrong-version",
                200
            ),
            Err(CatalogError::Conflict)
        );
        assert_eq!(
            current.delete(
                Generation::new(2).unwrap(),
                EntityVersion::INITIAL,
                "wrong-delete",
                200
            ),
            Err(CatalogError::Conflict)
        );
    }

    #[test]
    fn stale_local_copy_requires_storage_cas_not_another_local_check() {
        let stale = initial();
        let published = stale
            .next_commit(
                Generation::INITIAL,
                EntityVersion::INITIAL,
                "update-002",
                200,
            )
            .unwrap();

        // This only builds a candidate. The repository must publish `stale`
        // and `published` using their original, distinct storage tokens.
        let stale_candidate = stale
            .next_commit(
                Generation::INITIAL,
                EntityVersion::INITIAL,
                "stale-write",
                300,
            )
            .unwrap();
        assert_eq!(published.state, stale_candidate.state);
        assert_ne!(published.operation_id, stale_candidate.operation_id);
    }

    #[test]
    fn recreation_increments_generation_and_restarts_version() {
        let deleted = initial()
            .delete(
                Generation::INITIAL,
                EntityVersion::INITIAL,
                "delete-002",
                200,
            )
            .unwrap();
        let recreated = deleted
            .recreate(Generation::INITIAL, "recreate-003", 300)
            .unwrap();
        assert_eq!(
            recreated.state,
            CommitState::Active {
                generation: Generation::new(2).unwrap(),
                version: EntityVersion::INITIAL,
                record_key: layout()
                    .version_key(Generation::new(2).unwrap(), EntityVersion::INITIAL),
            }
        );
        recreated.validate(&layout()).unwrap();

        assert_eq!(
            deleted.recreate(Generation::new(2).unwrap(), "old-writer", 400),
            Err(CatalogError::Conflict)
        );
        assert_eq!(
            recreated.delete(
                Generation::INITIAL,
                EntityVersion::INITIAL,
                "old-incarnation",
                400
            ),
            Err(CatalogError::Conflict)
        );
    }

    #[test]
    fn pointer_serialization_has_an_explicit_stable_envelope() {
        let pointer = initial();
        let json = serde_json::to_value(&pointer).unwrap();
        assert_eq!(json["schema_version"], 1);
        assert_eq!(json["state"], "active");
        assert_eq!(json["generation"], 1);
        assert_eq!(json["version"], 1);
        assert_eq!(json["operation_id"], "create-001");
        assert!(json.get("record_key").is_some());

        let decoded: CommitPointer = serde_json::from_value(json).unwrap();
        decoded.validate(&layout()).unwrap();
    }

    #[test]
    fn validation_rejects_foreign_version_objects() {
        let mut pointer = initial();
        pointer.state = CommitState::Active {
            generation: Generation::INITIAL,
            version: EntityVersion::INITIAL,
            record_key: "_tarn/v1/sources/other/generations/00000000000000000001/versions/00000000000000000001.json".into(),
        };
        assert!(matches!(
            pointer.validate(&layout()),
            Err(CatalogError::InvalidRecordKey { .. })
        ));
    }

    #[test]
    fn result_unknown_recovery_can_recognize_completed_operation() {
        let current = initial();
        assert!(current.is_operation("create-001"));
        assert!(!current.is_operation("create-002"));
    }
}
