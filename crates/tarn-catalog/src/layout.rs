use tarn_core::mount::MountPath;
use tarn_core::source::SourceName;

use crate::model::{CatalogError, EntityKey, EntityVersion, Generation};

pub const CATALOG_PREFIX: &str = "_tarn/v1";
pub const CATALOG_DESCRIPTOR_KEY: &str = "_tarn/v1/catalog.json";
pub const SOURCES_PREFIX: &str = "_tarn/v1/sources/";
pub const MOUNTS_PREFIX: &str = "_tarn/v1/mounts/";
pub const VERSION_KEY_WIDTH: usize = 20;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EntityLayout {
    prefix: String,
}

impl EntityLayout {
    #[must_use]
    pub fn source(name: &SourceName) -> Self {
        Self {
            prefix: format!("{SOURCES_PREFIX}{}", name.key_component()),
        }
    }

    #[must_use]
    pub fn mount(path: &MountPath) -> Self {
        Self {
            prefix: format!("{MOUNTS_PREFIX}{}", path.key_component()),
        }
    }

    /// Rebuild the layout of an entity enumerated under `entity_prefix` from
    /// its `current.json` object key. Version objects and foreign keys do not
    /// publish an entity and return `None`.
    #[must_use]
    pub fn from_current_key(entity_prefix: &str, key: &str) -> Option<Self> {
        let component = key
            .strip_prefix(entity_prefix)?
            .strip_suffix("/current.json")?;
        if component.is_empty() || component.contains('/') {
            return None;
        }
        Some(Self {
            prefix: format!("{entity_prefix}{component}"),
        })
    }

    #[must_use]
    pub fn current_key(&self) -> String {
        format!("{}/current.json", self.prefix)
    }

    #[must_use]
    pub fn version_key(&self, generation: Generation, version: EntityVersion) -> String {
        format!(
            "{}/generations/{:0VERSION_KEY_WIDTH$}/versions/{:0VERSION_KEY_WIDTH$}.json",
            self.prefix,
            generation.get(),
            version.get()
        )
    }

    #[must_use]
    pub fn key(&self) -> EntityKey {
        EntityKey::new(self.prefix.clone())
    }
}

/// Check that a pointer references the expected immutable version of the entity.
///
/// # Errors
/// Returns `CatalogError::InvalidRecordKey` when the key points to another
/// entity, generation or version.
pub fn validate_record_key(
    layout: &EntityLayout,
    generation: Generation,
    version: EntityVersion,
    record_key: &str,
) -> Result<(), CatalogError> {
    let expected = layout.version_key(generation, version);
    if record_key == expected {
        Ok(())
    } else {
        Err(CatalogError::InvalidRecordKey {
            expected,
            actual: record_key.into(),
        })
    }
}

/// Recognize version keys for future cleanup tooling. Tombstones live in
/// `current.json`, not in separate objects.
#[must_use]
pub fn is_version_key(key: &str) -> bool {
    let Some((prefix, name)) = key.rsplit_once("/versions/") else {
        return false;
    };
    prefix
        .rsplit_once("/generations/")
        .is_some_and(|(_, generation)| {
            fixed_width_number(generation)
                && name.strip_suffix(".json").is_some_and(fixed_width_number)
        })
}

fn fixed_width_number(value: &str) -> bool {
    value.len() == VERSION_KEY_WIDTH && value.bytes().all(|byte| byte.is_ascii_digit())
}

#[cfg(test)]
mod tests {
    use super::*;

    const GENERATION: Generation = Generation::INITIAL;

    #[test]
    fn layouts_keep_current_and_immutable_versions_separate() {
        let source = EntityLayout::source(&SourceName::new("s3-prod").unwrap());
        let mount = EntityLayout::mount(&MountPath::new("/finance/reports").unwrap());
        let version = EntityVersion::new(42).unwrap();

        assert_eq!(
            source.current_key(),
            "_tarn/v1/sources/s3-prod/current.json"
        );
        assert_eq!(
            source.version_key(GENERATION, version),
            "_tarn/v1/sources/s3-prod/generations/00000000000000000001/versions/00000000000000000042.json"
        );
        assert_eq!(
            mount.current_key(),
            "_tarn/v1/mounts/%2Ffinance%2Freports/current.json"
        );
        assert_ne!(source.current_key(), mount.current_key());
        assert_eq!(CATALOG_DESCRIPTOR_KEY, "_tarn/v1/catalog.json");
    }

    #[test]
    fn recreated_generations_never_overwrite_old_immutable_records() {
        let layout = EntityLayout::source(&SourceName::new("s3-prod").unwrap());
        let generation2 = Generation::new(2).unwrap();
        assert_ne!(
            layout.version_key(GENERATION, EntityVersion::INITIAL),
            layout.version_key(generation2, EntityVersion::INITIAL)
        );
    }

    #[test]
    fn current_keys_rebuild_layouts_and_reject_foreign_objects() {
        let source = EntityLayout::source(&SourceName::new("s3-prod").unwrap());
        let mount = EntityLayout::mount(&MountPath::new("/finance/reports").unwrap());

        assert_eq!(
            EntityLayout::from_current_key(SOURCES_PREFIX, &source.current_key()),
            Some(source.clone())
        );
        assert_eq!(
            EntityLayout::from_current_key(MOUNTS_PREFIX, &mount.current_key()),
            Some(mount)
        );
        // Version objects, the catalog descriptor and foreign prefixes are
        // not published entity state.
        assert_eq!(
            EntityLayout::from_current_key(
                SOURCES_PREFIX,
                "_tarn/v1/sources/s3-prod/generations/00000000000000000001/versions/00000000000000000001.json"
            ),
            None
        );
        assert_eq!(
            EntityLayout::from_current_key(SOURCES_PREFIX, CATALOG_DESCRIPTOR_KEY),
            None
        );
        assert_eq!(
            EntityLayout::from_current_key(MOUNTS_PREFIX, &source.current_key()),
            None
        );
    }

    #[test]
    fn rejects_cross_entity_and_mismatched_version_pointers() {
        let source = EntityLayout::source(&SourceName::new("source-a").unwrap());
        let other = EntityLayout::source(&SourceName::new("source-b").unwrap());
        let version = EntityVersion::new(7).unwrap();

        assert!(
            validate_record_key(
                &source,
                GENERATION,
                version,
                &other.version_key(GENERATION, version)
            )
            .is_err()
        );
        assert!(
            validate_record_key(
                &source,
                GENERATION,
                version,
                &source.version_key(GENERATION, EntityVersion::new(8).unwrap())
            )
            .is_err()
        );
        assert!(
            validate_record_key(
                &source,
                GENERATION,
                version,
                &source.version_key(GENERATION, version)
            )
            .is_ok()
        );
    }

    #[test]
    fn version_keys_have_fixed_width_and_are_not_directory_traversal() {
        assert!(is_version_key(
            "entity/generations/00000000000000000001/versions/00000000000000000001.json"
        ));
        assert!(!is_version_key(
            "entity/generations/1/versions/00000000000000000001.json"
        ));
        assert!(!is_version_key("entity/current.json"));
        assert!(!is_version_key(
            "entity/generations/00000000000000000001/versions/0000000000000000000a.json"
        ));
    }
}
