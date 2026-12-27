//! Control-plane object keys.
//!
//! `_tarn/v1` is tarn's namespace in the shared storage, and every tenant
//! owns one subtree under `_tarn/v1/tenants/<tenant>/`: the catalog chain,
//! the index plane and the build workspace are siblings inside it. The
//! catalog's own state is one JSON snapshot per tenant version under
//! `catalog/versions/`, named `{u64::MAX - version:020}.json` after Lance V2
//! so the lexicographically first key of an ascending listing is the newest
//! version.

pub const CATALOG_PREFIX: &str = "_tarn/v1";

/// Root of the per-tenant subtrees: the catalog version chain, the index
/// plane and the build workspace are siblings under one tenant.
pub const TENANTS_PREFIX: &str = "_tarn/v1/tenants/";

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
    format!("{TENANTS_PREFIX}{}/catalog/versions/", tenant.as_str())
}

/// Object key of one catalog version. Versions start at 1 (the genesis
/// snapshot); the name is the version subtracted from `u64::MAX` so that a
/// lexicographically ascending listing yields the newest version first.
///
/// Returns `None` for version 0, which no chain ever contains.
#[must_use]
pub fn version_key(tenant: &TenantId, version: u64) -> Option<String> {
    tarn_core::chain::version_object_key(&versions_prefix(tenant), version)
}

/// Rebuild the version number of a chain key under `tenant`'s version
/// prefix. Only direct 20-digit names under [`versions_prefix`] decode;
/// nested paths and foreign objects are ignored.
#[must_use]
pub fn parse_version(tenant: &TenantId, key: &str) -> Option<u64> {
    tarn_core::chain::parse_version_object(&versions_prefix(tenant), key)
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
            "_tarn/v1/tenants/default/catalog/versions/18446744073709551614.json"
        );
        assert_eq!(
            version_key(&tenant, 2).unwrap(),
            "_tarn/v1/tenants/default/catalog/versions/18446744073709551613.json"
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
        let versions: Vec<u64> = keys
            .iter()
            .filter_map(|key| parse_version(&tenant, key))
            .collect();
        assert_eq!(versions, vec![10, 9, 1]);
    }

    #[test]
    fn version_parsing_rejects_non_chain_keys() {
        let tenant = TenantId::new("default").unwrap();
        let key = version_key(&tenant, 42).unwrap();
        assert_eq!(parse_version(&tenant, &key), Some(42));

        // Foreign prefixes, nested paths, bare names, version 0, and tampered digits.
        assert_eq!(
            parse_version(
                &tenant,
                "_tarn/v1/tenants/default/catalog/versions/18446744073709551615.json"
            ),
            None,
            "encoded u64::MAX is version 0, which no chain contains"
        );
        for rejected in [
            "18446744073709551614.json",
            "_tarn/v1/tenants/other/catalog/versions/18446744073709551614.json",
            "_tarn/v1/tenants/default/catalog/versions/nested/18446744073709551614.json",
            "_tarn/v1/tenants/default/catalog/versions/1844674407370955161.json",
            "_tarn/v1/tenants/default/catalog/versions/184467440737095516140.json",
            "_tarn/v1/tenants/default/catalog/versions/1844674407370955161x.json",
            "_tarn/v1/tenants/default/catalog/versions/current.json",
        ] {
            assert_eq!(parse_version(&tenant, rejected), None, "{rejected}");
        }
    }
}
