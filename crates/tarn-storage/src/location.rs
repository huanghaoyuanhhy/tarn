use std::borrow::Cow;
use std::fmt;

use tarn_core::source::ProviderConfig;

/// A bucket-relative object location, always serialized with `/` separators.
///
/// This is not a filesystem path and must never be passed to `std::path`.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct ObjectLocation {
    key: String,
}

impl ObjectLocation {
    /// Construct a bucket-relative object key or strip the bucket from an
    /// `s3://bucket/key` URI.
    ///
    /// # Errors
    /// Returns an error for an empty, absolute or non-canonical key.
    pub fn new(key: impl Into<String>) -> Result<Self, InvalidObjectPath> {
        Ok(Self {
            key: normalize(&key.into(), PathKind::ObjectKey)?,
        })
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.key
    }

    /// Join a relative key beneath this location.
    ///
    /// # Errors
    /// Returns an error when `relative` is absolute or non-canonical.
    pub fn join(&self, relative: &str) -> Result<Self, InvalidObjectPath> {
        let relative = normalize(relative, PathKind::Relative)?;
        if relative.is_empty() {
            return Ok(self.clone());
        }
        if self.key.is_empty() {
            return Self::new(relative);
        }
        Self::new(format!("{}/{relative}", self.key))
    }
}

impl fmt::Display for ObjectLocation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Physical root derived from a Source, excluding credentials and endpoints.
#[derive(Clone, Debug)]
pub struct StorageLocation {
    bucket: String,
    base: ObjectLocation,
}

impl StorageLocation {
    /// Derive a storage root from startup or Source configuration.
    ///
    /// # Errors
    /// Returns an error when the bucket or base path is invalid.
    pub fn from_provider_config(config: &ProviderConfig) -> Result<Self, InvalidObjectPath> {
        if config.bucket.trim().is_empty() || config.bucket.contains('/') {
            return Err(InvalidObjectPath::InvalidBucket);
        }
        Ok(Self {
            bucket: config.bucket.clone(),
            base: ObjectLocation {
                key: normalize_base_path(&config.base_path)?,
            },
        })
    }

    #[must_use]
    pub fn bucket(&self) -> &str {
        &self.bucket
    }

    #[must_use]
    pub fn base_path(&self) -> &str {
        self.base.as_str()
    }

    /// Resolve a Mount subpath and then a relative object key beneath the base.
    ///
    /// # Errors
    /// Returns an error when either path is absolute or non-canonical.
    pub fn resolve(
        &self,
        subpath: &str,
        object_key: &str,
    ) -> Result<ObjectLocation, InvalidObjectPath> {
        self.base.join(subpath)?.join(object_key)
    }
}

#[derive(Clone, Copy, Debug, Eq, thiserror::Error, PartialEq)]
pub enum InvalidObjectPath {
    #[error("bucket must be non-empty and must not contain '/'")]
    InvalidBucket,
    #[error("object key must not be absolute")]
    Absolute,
    #[error("object key segments must not be empty, '.' or '..'")]
    InvalidSegment,
    #[error("object key must not contain a NUL byte")]
    NulByte,
}

#[derive(Clone, Copy)]
enum PathKind {
    Relative,
    ObjectKey,
}

/// The startup base path is authoritative configuration, so tolerate its
/// leading/trailing separators. Untrusted subpaths and object keys stay strict.
fn normalize_base_path(path: &str) -> Result<String, InvalidObjectPath> {
    let mut segments = Vec::new();
    for segment in path.split('/') {
        match segment {
            "" | "." => {}
            ".." => return Err(InvalidObjectPath::InvalidSegment),
            _ if segment.contains(['\\', '\0']) => {
                return Err(InvalidObjectPath::InvalidSegment);
            }
            _ => segments.push(segment),
        }
    }
    Ok(segments.join("/"))
}

fn normalize(path: &str, kind: PathKind) -> Result<String, InvalidObjectPath> {
    let path = match kind {
        PathKind::Relative => Cow::Borrowed(path),
        PathKind::ObjectKey => match path.split_once("://") {
            Some(("s3", location)) => match location.split_once('/') {
                Some((_, key)) => Cow::Borrowed(key),
                None => return Err(InvalidObjectPath::InvalidSegment),
            },
            Some(_) => return Err(InvalidObjectPath::Absolute),
            None => Cow::Borrowed(path),
        },
    };
    if path.starts_with(['/', '\\']) || path.contains('\0') {
        return Err(if path.contains('\0') {
            InvalidObjectPath::NulByte
        } else {
            InvalidObjectPath::Absolute
        });
    }
    if path.is_empty() && matches!(kind, PathKind::Relative) {
        return Ok(String::new());
    }
    let mut segments = Vec::new();
    for segment in path.split('/') {
        if segment.is_empty() || segment == "." || segment == ".." || segment.contains('\\') {
            return Err(InvalidObjectPath::InvalidSegment);
        }
        segments.push(segment);
    }
    if segments.is_empty() {
        return Err(InvalidObjectPath::InvalidSegment);
    }
    Ok(segments.join("/"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tarn_core::source::Credentials;

    fn location(base_path: &str) -> StorageLocation {
        StorageLocation::from_provider_config(&ProviderConfig {
            bucket: "lakehouse".into(),
            base_path: base_path.into(),
            region: None,
            endpoint: None,
            force_path_style: false,
            cred: Credentials::Anonymous,
        })
        .unwrap()
    }

    #[test]
    fn resolves_mount_subpath_and_object_key() {
        let root = location("warehouse");
        assert_eq!(root.bucket(), "lakehouse");
        assert_eq!(
            root.resolve("finance/quarterly", "data/part-00001.parquet")
                .unwrap()
                .as_str(),
            "warehouse/finance/quarterly/data/part-00001.parquet"
        );
    }

    #[test]
    fn empty_prefixes_preserve_relative_keys() {
        assert_eq!(
            location("")
                .resolve("", "part-00001.parquet")
                .unwrap()
                .as_str(),
            "part-00001.parquet"
        );
    }

    #[test]
    fn rejects_absolute_parent_and_ambiguous_paths() {
        let root = location("warehouse");
        for path in ["../secrets", "finance//q3", "finance/./q3", "/etc/passwd"] {
            assert!(root.resolve(path, "data.parquet").is_err(), "{path}");
        }
        assert!(root.resolve("finance", "warehouse\\data").is_err());
        assert_eq!(
            location("/warehouse/")
                .resolve("", "data")
                .unwrap()
                .as_str(),
            "warehouse/data"
        );
    }

    #[test]
    fn object_keys_cannot_change_the_base_path() {
        let root = location("warehouse/finance");
        assert!(root.resolve("reports", "../../secrets").is_err());
        assert!(ObjectLocation::new("").is_err());
    }
}
