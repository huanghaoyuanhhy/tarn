use std::fmt;
use std::str::FromStr;

use percent_encoding::{AsciiSet, NON_ALPHANUMERIC, utf8_percent_encode};
use serde::{Deserialize, Serialize};

use crate::source::{InvalidName, SourceName};

const KEY_COMPONENT: &AsciiSet = &NON_ALPHANUMERIC
    .remove(b'-')
    .remove(b'_')
    .remove(b'.')
    .remove(b'~');

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MountSpec {
    pub source: SourceName,
    #[serde(default)]
    pub subpath: String,
    #[serde(default)]
    pub format: TableFormat,
    pub vector_schema: VectorSchema,
    pub cache_policy: CachePolicy,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TableFormat {
    Iceberg,
    Parquet,
    MilvusBackup,
    #[default]
    Auto,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct VectorSchema {
    pub column: String,
    #[serde(default)]
    pub metric: DistanceMetric,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DistanceMetric {
    #[default]
    Cosine,
    L2,
    Ip,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CachePolicy {
    pub metadata_ttl_seconds: i64,
}

impl CachePolicy {
    /// Validate the TTL value.
    ///
    /// # Errors
    /// Returns `InvalidCachePolicy` when the TTL is less than `-1`.
    pub fn validate(self) -> Result<Self, InvalidCachePolicy> {
        if self.metadata_ttl_seconds < -1 {
            return Err(InvalidCachePolicy);
        }
        Ok(self)
    }
}

#[derive(Clone, Copy, Debug, Eq, thiserror::Error, PartialEq)]
#[error("metadata TTL must be -1 (pinned) or a non-negative number of seconds")]
pub struct InvalidCachePolicy;

/// Canonical logical path: one leading slash, no trailing slash or empty,
/// `.` or `..` segment.
#[derive(Clone, Debug, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(try_from = "String", into = "String")]
pub struct MountPath(String);

impl MountPath {
    /// Construct a canonical logical mount path.
    ///
    /// # Errors
    /// Returns `InvalidName::Mount` when the path is not canonical.
    pub fn new(path: impl Into<String>) -> Result<Self, InvalidName> {
        let path = path.into();
        if path.len() < 2
            || path.len() > 1024
            || !path.starts_with('/')
            || path.ends_with('/')
            || path.contains('\0')
        {
            return Err(InvalidName::Mount);
        }
        if path
            .split('/')
            .skip(1)
            .any(|segment| segment.is_empty() || segment == "." || segment == "..")
        {
            return Err(InvalidName::Mount);
        }
        Ok(Self(path))
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Percent-encode the entire logical path into one object-key segment.
    #[must_use]
    pub fn key_component(&self) -> String {
        utf8_percent_encode(self.as_str(), KEY_COMPONENT).to_string()
    }

    #[must_use]
    pub fn is_prefix_of(&self, other: &Self) -> bool {
        other
            .as_str()
            .strip_prefix(self.as_str())
            .is_some_and(|suffix| suffix.starts_with('/'))
    }
}

impl fmt::Display for MountPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for MountPath {
    type Err = InvalidName;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::new(s)
    }
}

impl TryFrom<String> for MountPath {
    type Error = InvalidName;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl From<MountPath> for String {
    fn from(value: MountPath) -> Self {
        value.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mount_paths_have_one_canonical_form() {
        assert_eq!(
            MountPath::new("/finance/reports").unwrap().as_str(),
            "/finance/reports"
        );
        assert!(MountPath::new("finance/reports").is_err());
        assert!(MountPath::new("/finance//reports").is_err());
        assert!(MountPath::new("/finance/../secrets").is_err());
        assert!(MountPath::new("/").is_err());
    }

    #[test]
    fn mount_prefix_matching_respects_segment_boundaries() {
        let parent = MountPath::new("/finance").unwrap();
        assert!(parent.is_prefix_of(&MountPath::new("/finance/reports").unwrap()));
        assert!(!parent.is_prefix_of(&MountPath::new("/finances").unwrap()));
    }

    #[test]
    fn catalog_key_component_cannot_create_segments() {
        let path = MountPath::new("/finance/财务").unwrap();
        assert_eq!(path.key_component(), "%2Ffinance%2F%E8%B4%A2%E5%8A%A1");
    }

    #[test]
    fn cache_policy_rejects_negative_ttl_except_pinned() {
        assert!(
            CachePolicy {
                metadata_ttl_seconds: -1
            }
            .validate()
            .is_ok()
        );
        assert!(
            CachePolicy {
                metadata_ttl_seconds: -2
            }
            .validate()
            .is_err()
        );
    }
}
