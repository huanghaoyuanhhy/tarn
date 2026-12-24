use std::borrow::Cow;
use std::fmt;

use tarn_core::source::SourceSpec;

/// A bucket-relative object location, always serialized with `/` separators.
///
/// This is not a filesystem path and must never be passed to `std::path`.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct ObjectLocation {
    key: String,
}

impl ObjectLocation {
    /// Construct a bucket-relative object key or strip the bucket from an
    /// `s3://bucket/key` or `gs://bucket/key` URI.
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
    /// Derive a storage root from a Source configuration.
    ///
    /// # Errors
    /// Returns an error when the bucket or root is invalid, or when the
    /// provider has no physical location at all (`ram`).
    pub fn from_source_spec(spec: &SourceSpec) -> Result<Self, InvalidObjectPath> {
        match spec {
            SourceSpec::S3(config) => bucket_location(&config.bucket, &config.base_path),
            SourceSpec::Gcs(config) => bucket_location(&config.bucket, &config.base_path),
            SourceSpec::Fs(config) => {
                validate_fs_root(&config.root)?;
                Ok(Self {
                    // The filesystem root plays the role of the bucket: it is
                    // the container every object key is resolved against.
                    bucket: config.root.clone(),
                    base: ObjectLocation { key: String::new() },
                })
            }
            SourceSpec::Ram => Err(InvalidObjectPath::NoPhysicalLocation),
        }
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
    #[error("fs root must be a non-empty path without '..' segments, backslashes or NUL bytes")]
    InvalidRoot,
    #[error("provider 'ram' has no physical storage location")]
    NoPhysicalLocation,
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
///
/// Exposed because format adapters resolve absolute URIs from table metadata
/// against the same base-path semantics.
///
/// # Errors
/// Returns `InvalidObjectPath::InvalidSegment` for `..`, backslash or NUL
/// segments.
pub fn normalize_base_path(path: &str) -> Result<String, InvalidObjectPath> {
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

/// Filesystem roots keep their absolute/relative shape (unlike bucket-relative
/// base paths), so they get their own validation instead of `normalize_base_path`.
fn validate_fs_root(root: &str) -> Result<(), InvalidObjectPath> {
    if root.trim().is_empty() {
        return Err(InvalidObjectPath::InvalidRoot);
    }
    if root.contains(['\\', '\0']) || root.split('/').any(|segment| segment == "..") {
        return Err(InvalidObjectPath::InvalidRoot);
    }
    Ok(())
}

fn bucket_location(bucket: &str, base_path: &str) -> Result<StorageLocation, InvalidObjectPath> {
    if bucket.trim().is_empty() || bucket.contains('/') {
        return Err(InvalidObjectPath::InvalidBucket);
    }
    Ok(StorageLocation {
        bucket: bucket.to_owned(),
        base: ObjectLocation {
            key: normalize_base_path(base_path)?,
        },
    })
}

fn normalize(path: &str, kind: PathKind) -> Result<String, InvalidObjectPath> {
    let path = match kind {
        PathKind::Relative => Cow::Borrowed(path),
        PathKind::ObjectKey => match path.split_once("://") {
            Some(("s3" | "gs", location)) => match location.split_once('/') {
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
    use tarn_core::source::{Credentials, S3ProviderConfig, SourceSpec};

    fn location(base_path: &str) -> StorageLocation {
        StorageLocation::from_source_spec(&SourceSpec::S3(S3ProviderConfig {
            bucket: "lakehouse".into(),
            base_path: base_path.into(),
            region: None,
            endpoint: None,
            force_path_style: false,
            cred: Credentials::Anonymous,
        }))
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

    /// The object-key entry point strips a full `s3://` or `gs://` URI down to
    /// its key, so callers may hand back URIs the catalog printed; a bucket
    /// with no key has nothing to strip and an unsupported scheme is an
    /// absolute path the key namespace cannot take.
    #[test]
    fn object_keys_strip_their_object_uri_prefix() {
        assert_eq!(
            ObjectLocation::new("s3://lakehouse/warehouse/data/part.parquet")
                .unwrap()
                .as_str(),
            "warehouse/data/part.parquet"
        );
        assert_eq!(
            ObjectLocation::new("gs://lakehouse/warehouse/data/part.parquet")
                .unwrap()
                .as_str(),
            "warehouse/data/part.parquet"
        );
        assert_eq!(
            ObjectLocation::new("s3://lakehouse"),
            Err(InvalidObjectPath::InvalidSegment)
        );
        assert_eq!(
            ObjectLocation::new("gs://lakehouse"),
            Err(InvalidObjectPath::InvalidSegment)
        );
        assert_eq!(
            ObjectLocation::new("ftp://host/data/part.parquet"),
            Err(InvalidObjectPath::Absolute)
        );
    }

    #[test]
    fn gcs_sources_resolve_bucket_and_base_path() {
        let gcs = StorageLocation::from_source_spec(&SourceSpec::Gcs(
            tarn_core::source::GcsProviderConfig {
                bucket: "gcs-lakehouse".into(),
                base_path: "warehouse".into(),
                endpoint: None,
                scope: None,
                cred: tarn_core::source::GcsCredentials::Anonymous,
            },
        ))
        .unwrap();
        assert_eq!(gcs.bucket(), "gcs-lakehouse");
        assert_eq!(
            gcs.resolve("finance/quarterly", "data/part-00001.parquet")
                .unwrap()
                .as_str(),
            "warehouse/finance/quarterly/data/part-00001.parquet"
        );
    }

    #[test]
    fn object_keys_cannot_change_the_base_path() {
        let root = location("warehouse/finance");
        assert!(root.resolve("reports", "../../secrets").is_err());
        assert!(ObjectLocation::new("").is_err());
    }

    #[test]
    fn fs_roots_act_as_the_container_and_ram_has_no_location() {
        let fs = StorageLocation::from_source_spec(&SourceSpec::Fs(
            tarn_core::source::FsProviderConfig {
                root: "/tmp/tarn-data".into(),
            },
        ))
        .unwrap();
        assert_eq!(fs.bucket(), "/tmp/tarn-data");
        assert_eq!(
            fs.resolve("finance", "part-00001.parquet")
                .unwrap()
                .as_str(),
            "finance/part-00001.parquet"
        );

        let bad_root = StorageLocation::from_source_spec(&SourceSpec::Fs(
            tarn_core::source::FsProviderConfig {
                root: "/tmp/../secrets".into(),
            },
        ));
        assert_eq!(bad_root.unwrap_err(), InvalidObjectPath::InvalidRoot);

        assert_eq!(
            StorageLocation::from_source_spec(&SourceSpec::Ram).unwrap_err(),
            InvalidObjectPath::NoPhysicalLocation
        );
    }
}
