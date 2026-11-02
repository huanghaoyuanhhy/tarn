//! Control-plane object keys.
//!
//! `_tarn/v1` is tarn's namespace in the shared storage: the catalog plane
//! keeps its objects in the `_tarn/v1/catalog/` subtree, and the index plane
//! sits beside it under its own prefix. One object per Source or Mount holds
//! both the current state and the tombstone; there are no version objects,
//! generation directories or a separate commit pointer.

use tarn_core::mount::MountPath;
use tarn_core::source::SourceName;

pub const CATALOG_PREFIX: &str = "_tarn/v1";
pub const CATALOG_DESCRIPTOR_KEY: &str = "_tarn/v1/catalog/catalog.json";
pub const SOURCES_PREFIX: &str = "_tarn/v1/catalog/sources/";
pub const MOUNTS_PREFIX: &str = "_tarn/v1/catalog/mounts/";

/// Object key of a Source record.
#[must_use]
pub fn source_key(name: &SourceName) -> String {
    format!("{SOURCES_PREFIX}{}.json", name.key_component())
}

/// Object key of a Mount record.
#[must_use]
pub fn mount_key(path: &MountPath) -> String {
    format!("{MOUNTS_PREFIX}{}.json", path.key_component())
}

/// Rebuild the encoded key component of an entity enumerated under
/// `entity_prefix`. Only direct `<encoded>.json` objects are entities; nested
/// keys from the previous layout, the catalog descriptor and the writer lock
/// are ignored.
#[must_use]
pub fn parse_key(entity_prefix: &str, key: &str) -> Option<String> {
    let component = key.strip_prefix(entity_prefix)?.strip_suffix(".json")?;
    if component.is_empty() || component.contains('/') {
        return None;
    }
    Some(component.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entity_keys_are_single_objects() {
        let source = SourceName::new("s3-prod").unwrap();
        let mount = MountPath::new("/finance/reports").unwrap();
        assert_eq!(source_key(&source), "_tarn/v1/catalog/sources/s3-prod.json");
        assert_eq!(
            mount_key(&mount),
            "_tarn/v1/catalog/mounts/%2Ffinance%2Freports.json"
        );
        assert_eq!(CATALOG_DESCRIPTOR_KEY, "_tarn/v1/catalog/catalog.json");
    }

    #[test]
    fn entity_keys_round_trip_through_listing() {
        let source = SourceName::new("s3-prod").unwrap();
        assert_eq!(
            parse_key(SOURCES_PREFIX, &source_key(&source)),
            Some("s3-prod".to_owned())
        );

        let mount = MountPath::new("/finance/财务").unwrap();
        assert_eq!(
            parse_key(MOUNTS_PREFIX, &mount_key(&mount)),
            Some("%2Ffinance%2F%E8%B4%A2%E5%8A%A1".to_owned())
        );
    }

    #[test]
    fn nested_and_foreign_keys_are_not_entities() {
        // The previous layout nested a pointer and version objects under the
        // entity directory; those keys are not single-object entities.
        assert_eq!(
            parse_key(
                SOURCES_PREFIX,
                "_tarn/v1/catalog/sources/s3-prod/current.json"
            ),
            None
        );
        assert_eq!(parse_key(SOURCES_PREFIX, CATALOG_DESCRIPTOR_KEY), None);
        assert_eq!(
            parse_key(SOURCES_PREFIX, "_tarn/v1/catalog/sources/.writer.lock"),
            None
        );
        assert_eq!(
            parse_key(MOUNTS_PREFIX, "_tarn/v1/catalog/sources/s3-prod.json"),
            None
        );
        assert_eq!(
            parse_key(SOURCES_PREFIX, "_tarn/v1/catalog/sources/.json"),
            None
        );
    }
}
