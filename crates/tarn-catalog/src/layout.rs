//! Control-plane catalog object keys.
//!
//! Every tenant owns one subtree under [`tarn_core::tenant::tenant_root`]:
//! the catalog chain, the index plane and the build workspace are siblings
//! inside it. The catalog's own state is one JSON snapshot per tenant
//! version under `catalog/versions/`, named `{u64::MAX - version:020}.json`
//! after Lance V2 so the lexicographically first key of an ascending
//! listing is the newest version.

use tarn_core::tenant::{TenantId, tenant_root};

/// Prefix of one tenant's version chain.
#[must_use]
pub fn versions_prefix(tenant: &TenantId) -> String {
    format!("{}catalog/versions/", tenant_root(tenant))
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
    fn version_keys_scope_to_the_tenant_prefix() {
        let tenant = TenantId::new("default").unwrap();
        let key = version_key(&tenant, 1).unwrap();
        assert_eq!(
            key,
            "_tarn/v1/tenants/default/catalog/versions/18446744073709551614.json"
        );
        assert_eq!(parse_version(&tenant, &key), Some(1));
        assert_eq!(version_key(&tenant, 0), None);

        // Strict prefix matching rejects bare names, other tenants, and nested
        // objects returned by recursive listings.
        for rejected in [
            "18446744073709551614.json",
            "_tarn/v1/tenants/other/catalog/versions/18446744073709551614.json",
            "_tarn/v1/tenants/default/catalog/versions/nested/18446744073709551614.json",
        ] {
            assert_eq!(parse_version(&tenant, rejected), None, "{rejected}");
        }
    }
}
