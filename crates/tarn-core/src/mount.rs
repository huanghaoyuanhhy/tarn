use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::source::{InvalidName, SourceName};

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MountSpec {
    pub source: SourceName,
    #[serde(default)]
    pub subpath: String,
    #[serde(default)]
    pub format: TableFormat,
    pub vector_schema: VectorSchema,
    /// Optional field serving as the search hit id; when absent the query
    /// layer falls back to the first non-nullable string field, then to the
    /// row locator itself (search design §9).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id_column: Option<String>,
    pub cache_policy: CachePolicy,
}

impl MountSpec {
    /// Validate semantic requirements that serde cannot express, so invalid
    /// mounts fail before any catalog write. The subpath follows the strict
    /// object-key rules of design/arch.md: relative, canonical segments, no
    /// backslashes or NUL bytes.
    ///
    /// # Errors
    /// Returns `InvalidMountSpec` for a malformed subpath, an empty vector
    /// column or id column, a non-positive dimension, or an out-of-range
    /// cache TTL.
    pub fn validate(&self) -> Result<(), InvalidMountSpec> {
        validate_subpath(&self.subpath)?;
        if self.vector_schema.column.trim().is_empty() {
            return Err(InvalidMountSpec::VectorColumn);
        }
        if self.vector_schema.dimension == 0 {
            return Err(InvalidMountSpec::Dimension);
        }
        if self
            .id_column
            .as_ref()
            .is_some_and(|column| column.trim().is_empty())
        {
            return Err(InvalidMountSpec::IdColumn);
        }
        self.cache_policy
            .validate()
            .map_err(|_| InvalidMountSpec::CachePolicy)?;
        Ok(())
    }
}

/// Mount subpaths are strict (design/arch.md): absolute paths, empty or
/// ambiguous segments, backslashes, NUL bytes and `..` traversal are rejected.
/// The empty subpath addresses the Source root itself.
fn validate_subpath(subpath: &str) -> Result<(), InvalidMountSpec> {
    if subpath.is_empty() {
        return Ok(());
    }
    if subpath.len() > 1024
        || subpath.starts_with('/')
        || subpath.contains('\\')
        || subpath.contains('\0')
        || subpath
            .split('/')
            .any(|segment| segment.is_empty() || segment == "." || segment == "..")
    {
        return Err(InvalidMountSpec::Subpath);
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Eq, thiserror::Error, PartialEq)]
pub enum InvalidMountSpec {
    #[error(
        "subpath must be a relative path without empty, '.', '..' segments, backslashes or NUL bytes"
    )]
    Subpath,
    #[error("vector_schema.column must be a non-empty field name")]
    VectorColumn,
    #[error("vector_schema.dimension must be a positive dimension count")]
    Dimension,
    #[error("id_column must be a non-empty field name")]
    IdColumn,
    #[error(
        "cache_policy.metadata_ttl_seconds must be -1 (pinned) or a non-negative number of seconds"
    )]
    CachePolicy,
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
    /// The dimension every stored vector and every query vector must carry.
    /// Search rejects a wrong-length query at resolution time, before the
    /// Source or table metadata is read.
    pub dimension: u32,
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

    fn spec(subpath: &str) -> MountSpec {
        MountSpec {
            source: SourceName::new("s3-prod").unwrap(),
            subpath: subpath.into(),
            format: TableFormat::Auto,
            vector_schema: VectorSchema {
                column: "embedding".into(),
                metric: DistanceMetric::Cosine,
                dimension: 3,
            },
            id_column: None,
            cache_policy: CachePolicy {
                metadata_ttl_seconds: 300,
            },
        }
    }

    #[test]
    fn spec_validation_accepts_canonical_subpaths() {
        assert_eq!(spec("").validate(), Ok(()));
        assert_eq!(spec("finance/quarterly_reports").validate(), Ok(()));
    }

    #[test]
    fn spec_validation_rejects_non_canonical_subpaths() {
        for bad in [
            "/absolute",
            "trailing/",
            "a//b",
            "a/./b",
            "a/../b",
            "..",
            "a\\b",
            "a\u{0}b",
        ] {
            assert_eq!(
                spec(bad).validate(),
                Err(InvalidMountSpec::Subpath),
                "{bad:?}"
            );
        }
    }

    #[test]
    fn spec_validation_rejects_blank_vector_columns_and_bad_ttls() {
        let no_column = MountSpec {
            vector_schema: VectorSchema {
                column: "  ".into(),
                metric: DistanceMetric::Cosine,
                dimension: 3,
            },
            ..spec("a")
        };
        assert_eq!(no_column.validate(), Err(InvalidMountSpec::VectorColumn));

        let zero_dimension = MountSpec {
            vector_schema: VectorSchema {
                column: "embedding".into(),
                metric: DistanceMetric::Cosine,
                dimension: 0,
            },
            ..spec("a")
        };
        assert_eq!(zero_dimension.validate(), Err(InvalidMountSpec::Dimension));

        let bad_ttl = MountSpec {
            cache_policy: CachePolicy {
                metadata_ttl_seconds: -2,
            },
            ..spec("a")
        };
        assert_eq!(bad_ttl.validate(), Err(InvalidMountSpec::CachePolicy));

        let blank_id = MountSpec {
            id_column: Some("  ".into()),
            ..spec("a")
        };
        assert_eq!(blank_id.validate(), Err(InvalidMountSpec::IdColumn));
        let named_id = MountSpec {
            id_column: Some("doc_id".into()),
            ..spec("a")
        };
        assert_eq!(named_id.validate(), Ok(()));
    }
}
