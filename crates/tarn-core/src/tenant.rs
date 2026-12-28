//! Tenant identifiers and the shared per-tenant storage prefix.
//!
//! `_tarn/v1` is tarn's namespace in the shared storage, and every tenant
//! owns one subtree under `_tarn/v1/tenants/<tenant>/`: the catalog chain,
//! the index plane and the build workspace are siblings inside it.
//!
//! The identifier and root prefix live here for the same reason
//! [`crate::chain`] does: both the catalog and index planes scope keys under
//! a tenant subtree and neither plane may depend on the other.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

/// Root of the per-tenant subtrees in shared Tarn-owned storage: the catalog
/// version chain, the index plane and the build workspace are siblings under
/// one tenant.
pub const TENANTS_PREFIX: &str = "_tarn/v1/tenants/";

/// The tenant every request resolves to until multi-tenancy lands.
pub const DEFAULT_TENANT: &str = "default";

/// One tenant namespace: a tenant owns one catalog version chain, one index
/// plane and one build workspace, and every entity name and mount path is
/// unique within it.
///
/// The id is a plain path segment — never percent-encoded — so the charset is
/// strict: lowercase alphanumerics and dashes, at least one character long and
/// at most 63, not starting with a dash. Anything else could spell a path
/// traversal (`%2E%2E` decodes to `..`) or break prefix-level IAM scoping.
#[derive(Clone, Debug, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(try_from = "String", into = "String")]
pub struct TenantId(String);

/// The tenant id violates the path-segment charset.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
#[error("invalid tenant id {0:?}: expected [a-z0-9][a-z0-9-]{{0,62}}")]
pub struct InvalidTenant(String);

fn is_valid_tenant_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 63
        && id.starts_with(|c: char| c.is_ascii_lowercase() || c.is_ascii_digit())
        && id
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
}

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
        if is_valid_tenant_id(id) {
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

impl AsRef<str> for TenantId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for TenantId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl FromStr for TenantId {
    type Err = InvalidTenant;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::new(s)
    }
}

impl TryFrom<String> for TenantId {
    type Error = InvalidTenant;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        if is_valid_tenant_id(&value) {
            Ok(Self(value))
        } else {
            Err(InvalidTenant(value))
        }
    }
}

impl From<TenantId> for String {
    fn from(value: TenantId) -> Self {
        value.0
    }
}

/// The per-tenant root prefix in shared Tarn-owned storage:
/// `_tarn/v1/tenants/<tenant>/`. The catalog chain, the index plane and the
/// build workspace are siblings inside this subtree.
#[must_use]
pub fn tenant_root(tenant: &TenantId) -> String {
    format!("{TENANTS_PREFIX}{}/", tenant.as_str())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tenant_ids_follow_the_path_segment_charset() {
        assert!(TenantId::new("default").is_ok());
        assert!(TenantId::new("team-1").is_ok());
        assert_eq!(TenantId::new("team-1").unwrap().as_str(), "team-1");
        assert_eq!(
            TenantId::new(DEFAULT_TENANT).unwrap(),
            TenantId::default_tenant(),
            "DEFAULT_TENANT must itself pass TenantId::new validation"
        );
        assert_eq!(
            tenant_root(&TenantId::default_tenant()),
            "_tarn/v1/tenants/default/"
        );
        // Dash first would collide with flag-style names; uppercase, dots,
        // slashes and percent escapes are not path-segment material.
        for rejected in ["", "-team", "Team", "team_1", "a/b", "..", "%2E%2E", "默认"] {
            assert!(TenantId::new(rejected).is_err(), "{rejected:?}");
        }
        let long = "a".repeat(63);
        assert!(TenantId::new(&long).is_ok());
        assert!(TenantId::new(&format!("{long}a")).is_err());
    }

    #[test]
    fn tenant_id_serde_validates_on_deserialize() {
        let team: TenantId = "team-1".parse().unwrap();
        let json = serde_json::to_string(&team).unwrap();
        assert_eq!(json, "\"team-1\"");
        let decoded: TenantId = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, team);
        assert!(serde_json::from_str::<TenantId>("\"../escape\"").is_err());
    }
}
