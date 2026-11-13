//! Control-plane object keys.
//!
//! `_tarn/v1` is tarn's namespace in the shared storage: the catalog plane
//! keeps its objects in the `_tarn/v1/catalog/` subtree, and the index plane
//! sits beside it under its own prefix. One object per Source or Mount holds
//! both the current state and the tombstone; there are no version objects,
//! generation directories or a separate commit pointer.
//!
//! The version-chain layout lives beside this per-entity layout: one JSON
//! snapshot per tenant under `tenants/<tenant>/versions/`, named
//! `{u64::MAX - version:020}.json` after Lance V2 so the lexicographically
//! first key of an ascending listing is the newest version.

use tarn_core::mount::MountPath;
use tarn_core::source::SourceName;

pub const CATALOG_PREFIX: &str = "_tarn/v1";
pub const CATALOG_DESCRIPTOR_KEY: &str = "_tarn/v1/catalog/catalog.json";
pub const SOURCES_PREFIX: &str = "_tarn/v1/catalog/sources/";
pub const MOUNTS_PREFIX: &str = "_tarn/v1/catalog/mounts/";

/// Root of the per-tenant version chains.
pub const TENANTS_PREFIX: &str = "_tarn/v1/catalog/tenants/";

/// The tenant every request resolves to until multi-tenancy lands.
pub const DEFAULT_TENANT: &str = "default";

/// One catalog namespace: a tenant owns one version chain, and every entity
/// name and mount path is unique within it.
///
/// The id is a plain path segment — never percent-encoded — so the charset is
/// strict: lowercase alphanumerics and dashes, at least one character long and
/// at most 63, not starting with a dash. Anything else could spell a path
/// traversal (`%2E%2E` decodes to `..`) or break prefix-level IAM scoping.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct TenantId(String);

/// The tenant id violates the path-segment charset.
#[derive(Debug, thiserror::Error)]
#[error("invalid tenant id {0:?}: expected [a-z0-9][a-z0-9-]{{0,62}}")]
pub struct InvalidTenant(String);

impl TenantId {
    /// The default tenant.
    #[must_use]
    pub fn default_tenant() -> Self {
        Self(DEFAULT_TENANT.to_owned())
    }

    /// Validate and build a tenant id.
    ///
    /// # Errors
    /// Returns [`InvalidTenant`] for an empty, too long or wrongly spelled id.
    pub fn new(id: &str) -> Result<Self, InvalidTenant> {
        let valid = !id.is_empty()
            && id.len() <= 63
            && id.starts_with(|c: char| c.is_ascii_lowercase() || c.is_ascii_digit())
            && id
                .chars()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-');
        if valid {
            Ok(Self(id.to_owned()))
        } else {
            Err(InvalidTenant(id.to_owned()))
        }
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for TenantId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// Prefix of one tenant's version chain.
#[must_use]
pub fn versions_prefix(tenant: &TenantId) -> String {
    format!("{TENANTS_PREFIX}{}/versions/", tenant.as_str())
}

/// Object key of one catalog version. Versions start at 1 (the genesis
/// snapshot); the name is the version subtracted from `u64::MAX` so that a
/// lexicographically ascending listing yields the newest version first.
///
/// Returns `None` for version 0, which no chain ever contains.
#[must_use]
pub fn version_key(tenant: &TenantId, version: u64) -> Option<String> {
    if version == 0 {
        return None;
    }
    Some(format!(
        "{}{:020}.json",
        versions_prefix(tenant),
        u64::MAX - version
    ))
}

/// Rebuild the version number of a chain key produced by [`version_key`].
/// Only flat 20-digit names decode; anything else the listing picked up is
/// not a chain version.
#[must_use]
pub fn parse_version(key: &str) -> Option<u64> {
    let name = key.rsplit('/').next()?;
    let encoded = name.strip_suffix(".json")?;
    if encoded.len() != 20 || !encoded.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let encoded: u64 = encoded.parse().ok()?;
    // Version 0 does not exist: `u64::MAX - 0` is reserved, not a key.
    (encoded != u64::MAX).then_some(u64::MAX - encoded)
}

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
    fn tenant_ids_follow_the_path_segment_charset() {
        assert!(TenantId::new("default").is_ok());
        assert!(TenantId::new("team-1").is_ok());
        assert_eq!(TenantId::new("team-1").unwrap().as_str(), "team-1");
        // Dash first would collide with flag-style names; uppercase, dots,
        // slashes and percent escapes are not path-segment material.
        for rejected in ["", "-team", "Team", "team_1", "a/b", "..", "%2E%2E", "默认"] {
            assert!(TenantId::new(rejected).is_err(), "{rejected:?}");
        }
        let long = "a".repeat(63);
        assert!(TenantId::new(&long).is_ok());
        assert!(TenantId::new(&format!("{long}a")).is_err());
        assert_eq!(
            TenantId::default_tenant().as_str(),
            DEFAULT_TENANT,
            "the default tenant is itself a valid id"
        );
    }

    #[test]
    fn version_keys_count_down_from_u64_max() {
        let tenant = TenantId::new("default").unwrap();
        // Hand-derived: version 1 encodes to u64::MAX - 1, 20 digits wide.
        assert_eq!(
            version_key(&tenant, 1).unwrap(),
            "_tarn/v1/catalog/tenants/default/versions/18446744073709551614.json"
        );
        assert_eq!(
            version_key(&tenant, 2).unwrap(),
            "_tarn/v1/catalog/tenants/default/versions/18446744073709551613.json"
        );
        // Version 0 is not part of any chain.
        assert_eq!(version_key(&tenant, 0), None);
    }

    #[test]
    fn ascending_keys_are_descending_versions() {
        // The whole point of the Lance-style naming: the first key of an
        // ascending listing is the newest version.
        let tenant = TenantId::new("default").unwrap();
        let mut keys = [
            version_key(&tenant, 1).unwrap(),
            version_key(&tenant, 9).unwrap(),
            version_key(&tenant, 10).unwrap(),
        ];
        keys.sort();
        let versions: Vec<u64> = keys.iter().filter_map(|key| parse_version(key)).collect();
        assert_eq!(versions, vec![10, 9, 1]);
    }

    #[test]
    fn version_parsing_rejects_non_chain_keys() {
        let tenant = TenantId::new("default").unwrap();
        let key = version_key(&tenant, 42).unwrap();
        assert_eq!(parse_version(&key), Some(42));

        // Full keys, bare names, foreign objects, tampered digits.
        assert_eq!(
            parse_version("_tarn/v1/catalog/tenants/default/versions/18446744073709551615.json"),
            None,
            "encoded u64::MAX is version 0, which no chain contains"
        );
        assert_eq!(parse_version("18446744073709551614.json"), Some(1));
        for rejected in [
            "_tarn/v1/catalog/tenants/default/versions/1844674407370955161.json",
            "_tarn/v1/catalog/tenants/default/versions/184467440737095516140.json",
            "_tarn/v1/catalog/tenants/default/versions/1844674407370955161x.json",
            "_tarn/v1/catalog/tenants/default/versions/current.json",
            "_tarn/v1/catalog/sources/s3-prod.json",
        ] {
            assert_eq!(parse_version(rejected), None, "{rejected}");
        }
    }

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
