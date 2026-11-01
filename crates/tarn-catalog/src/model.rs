use serde::{Deserialize, Serialize};

pub const CATALOG_DESCRIPTOR_SCHEMA_VERSION: u32 = 1;
pub const ENTITY_RECORD_SCHEMA_VERSION: u32 = 1;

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

/// The complete current state of one Source or Mount.
///
/// An active record carries `spec` and no `deleted_at`; a tombstone carries
/// `deleted_at` and no `spec`, so deleting a Source also removes its
/// credentials. `revision` changes on every write: the bytes, and therefore the
/// storage token, are unique per write, which defeats ABA after a
/// delete/recreate on backends whose token is a content hash.
///
/// History and audit are deliberately not part of this object. An append-only
/// event stream, if required, is a separate system that never sits on the read
/// path.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EntityRecord<S> {
    pub schema_version: u32,
    pub entity: String,
    pub revision: String,
    pub created_at: u64,
    pub updated_at: u64,
    pub deleted_at: Option<u64>,
    pub spec: Option<S>,
}

impl<S> EntityRecord<S> {
    #[must_use]
    pub fn active(
        schema_version: u32,
        entity: impl Into<String>,
        revision: impl Into<String>,
        created_at: u64,
        updated_at: u64,
        spec: S,
    ) -> Self {
        Self {
            schema_version,
            entity: entity.into(),
            revision: revision.into(),
            created_at,
            updated_at,
            deleted_at: None,
            spec: Some(spec),
        }
    }

    #[must_use]
    pub fn tombstone(
        schema_version: u32,
        entity: impl Into<String>,
        revision: impl Into<String>,
        created_at: u64,
        updated_at: u64,
        deleted_at: u64,
    ) -> Self {
        Self {
            schema_version,
            entity: entity.into(),
            revision: revision.into(),
            created_at,
            updated_at,
            deleted_at: Some(deleted_at),
            spec: None,
        }
    }

    #[must_use]
    pub const fn is_deleted(&self) -> bool {
        self.deleted_at.is_some()
    }

    /// Validate the structural invariants of a stored record.
    ///
    /// # Errors
    /// Returns a description when the schema or entity does not match, the
    /// revision is empty, or the active/tombstone invariant is broken.
    pub fn validate(&self, schema_version: u32, entity: &str) -> Result<(), String> {
        if self.schema_version != schema_version {
            return Err(format!(
                "record schema version {} is not {schema_version}",
                self.schema_version
            ));
        }
        if self.entity != entity {
            return Err(format!(
                "record entity is {:?}, expected {entity:?}",
                self.entity
            ));
        }
        if self.revision.is_empty() {
            return Err("record revision is empty".into());
        }
        match (&self.deleted_at, &self.spec) {
            (None, Some(_)) | (Some(_), None) => Ok(()),
            (None, None) => Err("active record is missing its spec".into()),
            (Some(_), Some(_)) => Err("tombstone must not carry a spec".into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn active() -> EntityRecord<String> {
        EntityRecord::active(1, "source", "rev-1", 100, 200, "spec".to_owned())
    }

    #[test]
    fn active_and_tombstone_have_distinct_json_shapes() {
        let json = serde_json::to_value(active()).unwrap();
        assert_eq!(json["revision"], "rev-1");
        assert!(
            json.get("deleted_at")
                .is_some_and(serde_json::Value::is_null)
        );
        assert_eq!(json["spec"], "spec");

        let tombstone = EntityRecord::<String>::tombstone(1, "source", "rev-2", 100, 300, 300);
        let json = serde_json::to_value(&tombstone).unwrap();
        assert_eq!(json["deleted_at"], 300);
        assert!(json.get("spec").is_some_and(serde_json::Value::is_null));
    }

    #[test]
    fn validation_rejects_broken_invariants() {
        let record = active();
        record.validate(1, "source").unwrap();
        assert!(record.validate(2, "source").is_err());
        assert!(record.validate(1, "mount").is_err());

        let mut empty_revision = active();
        empty_revision.revision = String::new();
        assert!(empty_revision.validate(1, "source").is_err());

        let mut no_spec = active();
        no_spec.spec = None;
        assert!(no_spec.validate(1, "source").is_err());

        let mut tombstone_with_spec =
            EntityRecord::<String>::tombstone(1, "source", "rev-3", 100, 300, 300);
        tombstone_with_spec.spec = Some("spec".to_owned());
        assert!(tombstone_with_spec.validate(1, "source").is_err());
    }

    #[test]
    fn a_new_revision_changes_the_encoded_bytes() {
        let first = EntityRecord::active(1, "source", "rev-a", 100, 100, "spec".to_owned());
        let second = EntityRecord::active(1, "source", "rev-b", 100, 100, "spec".to_owned());
        assert_ne!(
            serde_json::to_vec(&first).unwrap(),
            serde_json::to_vec(&second).unwrap()
        );
    }

    #[test]
    fn descriptor_serialization_is_stable() {
        let json = serde_json::to_value(CatalogDescriptor::new("epoch-1")).unwrap();
        assert_eq!(json["schema_version"], 1);
        assert_eq!(json["epoch"], "epoch-1");
    }
}
