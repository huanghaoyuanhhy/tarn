//! Locating table metadata: absolute file URIs to object keys, and the
//! current metadata document for a table root.

use tarn_core::source::SourceSpec;
use tarn_storage::location::{InvalidObjectPath, ObjectLocation, normalize_base_path};

use crate::error::{ReaderError, Result};

/// Directory holding table metadata documents, relative to the table root.
pub const METADATA_DIR: &str = "metadata";
/// Hadoop-style hint file naming the current metadata version.
pub const VERSION_HINT_FILE: &str = "version-hint.text";

/// Resolves absolute file URIs from Iceberg metadata (`s3://bucket/...`,
/// `file:///root/...`) into bucket-relative object keys for the store, which
/// is rooted at the Source's `base_path`.
///
/// The bucket and base path are checked against the Source: a URI pointing at
/// another bucket, or outside the base path, means the metadata does not
/// describe a table inside this Source and is rejected as corrupt. A `ram`
/// Source has no physical identity, so `s3://` bucket authorities are
/// accepted without verification (tests, and data that never came from a
/// real bucket). For an `fs` Source the root directory plays the bucket's
/// role: `file://` URIs must live under it.
#[derive(Clone, Debug)]
pub struct PathResolver {
    bucket: Option<String>,
    base_path: String,
}

impl PathResolver {
    /// Derive the resolver from a Source configuration.
    ///
    /// # Errors
    /// Returns `ReaderError::Corrupt` for an invalid configured base path.
    pub fn from_source_spec(spec: &SourceSpec) -> Result<Self> {
        match spec {
            SourceSpec::S3(config) => {
                let base_path = normalize_base_path(&config.base_path)
                    .map_err(|err| ReaderError::Corrupt(format!("{err} in Source base path")))?;
                Ok(Self {
                    bucket: Some(config.bucket.clone()),
                    base_path,
                })
            }
            SourceSpec::Fs(config) => {
                // The filesystem root acts as the container, like a bucket.
                let root = config.root.trim_end_matches('/');
                Ok(Self {
                    bucket: Some(root.to_owned()),
                    base_path: String::new(),
                })
            }
            SourceSpec::Ram => Ok(Self {
                bucket: None,
                base_path: String::new(),
            }),
        }
    }

    /// Resolve a metadata URI into a bucket-relative object key.
    ///
    /// # Errors
    /// `Corrupt` for URIs naming another bucket or outside the base path,
    /// `Unsupported` for schemes other than `s3://` and `file://`, and
    /// invalid keys via `ObjectLocation`.
    pub fn resolve_uri(&self, uri: &str) -> Result<ObjectLocation> {
        let location = match uri.split_once("://") {
            Some(("s3", rest)) => {
                let (authority, key) = rest
                    .split_once('/')
                    .ok_or_else(|| ReaderError::Corrupt(format!("URI has no object key: {uri}")))?;
                self.check_bucket(authority, uri)?;
                key
            }
            Some(("file", path)) => {
                // The container directory appears as the path prefix; strip
                // it the way an `s3://` authority is stripped.
                let expected = self.bucket.as_deref().ok_or_else(|| {
                    ReaderError::Corrupt(format!("`file://` URI without an fs Source: {uri}"))
                })?;
                let key = path
                    .strip_prefix(expected)
                    .filter(|rest| rest.is_empty() || rest.starts_with('/'))
                    .ok_or_else(|| {
                        ReaderError::Corrupt(format!(
                            "table file URI points outside the fs root `{expected}`: {uri}"
                        ))
                    })?;
                key.trim_start_matches('/')
            }
            Some((scheme, _)) => {
                return Err(ReaderError::Unsupported(format!(
                    "table file URI scheme `{scheme}` is not supported: {uri}"
                )));
            }
            // Scheme-less references are already bucket-relative keys.
            None => uri,
        };
        let location = ObjectLocation::new(location).map_err(|err| corrupt_path(err, uri))?;
        self.strip_base_path(location, uri)
    }

    fn check_bucket(&self, authority: &str, uri: &str) -> Result<()> {
        if let Some(expected) = &self.bucket
            && authority != expected
        {
            return Err(ReaderError::Corrupt(format!(
                "table file URI points at bucket `{authority}`, expected `{expected}`: {uri}"
            )));
        }
        Ok(())
    }

    /// The bucket-relative key of an object directly under the table root,
    /// e.g. the metadata directory of `table_root`. The empty table root is
    /// the Source root itself.
    ///
    /// # Errors
    /// Returns `ReaderError::Corrupt` when the table root or the joined key
    /// is not a valid bucket-relative object location.
    pub fn table_key(table_root: &str, relative: &str) -> Result<ObjectLocation> {
        let location = if table_root.is_empty() {
            ObjectLocation::new(relative)
        } else {
            ObjectLocation::new(table_root).and_then(|root| root.join(relative))
        };
        location.map_err(|err| corrupt_path(err, table_root))
    }

    fn strip_base_path(&self, location: ObjectLocation, uri: &str) -> Result<ObjectLocation> {
        if self.base_path.is_empty() {
            return Ok(location);
        }
        let key = location.as_str();
        let stripped = key
            .strip_prefix(&self.base_path)
            .filter(|rest| rest.is_empty() || rest.starts_with('/'))
            .ok_or_else(|| {
                ReaderError::Corrupt(format!(
                    "table file URI escapes the Source base path `{}`: {uri}",
                    self.base_path
                ))
            })?;
        let stripped = stripped.trim_start_matches('/');
        // Revalidate the remainder so the base path cannot hide traversal.
        ObjectLocation::new(stripped).map_err(|err| corrupt_path(err, uri))
    }
}

fn corrupt_path(err: InvalidObjectPath, context: &str) -> ReaderError {
    ReaderError::Corrupt(format!("{err} in `{context}`"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tarn_core::source::{Credentials, FsProviderConfig, S3ProviderConfig};

    fn s3_spec(base_path: &str) -> SourceSpec {
        SourceSpec::S3(S3ProviderConfig {
            bucket: "lakehouse".into(),
            base_path: base_path.into(),
            region: None,
            endpoint: None,
            force_path_style: false,
            cred: Credentials::Anonymous,
        })
    }

    #[test]
    fn resolves_uris_into_base_relative_keys() {
        let resolver = PathResolver::from_source_spec(&s3_spec("warehouse")).unwrap();
        let key = resolver
            .resolve_uri("s3://lakehouse/warehouse/db/table/metadata/v2.metadata.json")
            .unwrap();
        assert_eq!(key.as_str(), "db/table/metadata/v2.metadata.json");

        let rooted = PathResolver::from_source_spec(&s3_spec("")).unwrap();
        let key = rooted
            .resolve_uri("s3://lakehouse/data/part-0000.parquet")
            .unwrap();
        assert_eq!(key.as_str(), "data/part-0000.parquet");
    }

    #[test]
    fn rejects_foreign_buckets_and_base_path_escapes() {
        let resolver = PathResolver::from_source_spec(&s3_spec("warehouse")).unwrap();
        let foreign = resolver
            .resolve_uri("s3://other-bucket/warehouse/db/table/metadata/v2.metadata.json")
            .unwrap_err();
        assert!(foreign.to_string().contains("other-bucket"), "{foreign}");

        let escape = resolver
            .resolve_uri("s3://lakehouse/elsewhere/table/metadata/v2.metadata.json")
            .unwrap_err();
        assert!(matches!(escape, ReaderError::Corrupt(_)), "{escape}");
    }

    #[test]
    fn ram_accepts_any_bucket_and_schemes_are_limited() {
        let resolver = PathResolver::from_source_spec(&SourceSpec::Ram).unwrap();
        let key = resolver
            .resolve_uri("s3://fixture-bucket/table/metadata/snap-1.avro")
            .unwrap();
        assert_eq!(key.as_str(), "table/metadata/snap-1.avro");

        // `ram` has no container directory, so `file://` URIs have nothing
        // to resolve against.
        assert!(matches!(
            resolver.resolve_uri("file:///tmp/table/metadata/v2.metadata.json"),
            Err(ReaderError::Corrupt(_))
        ));
        assert!(matches!(
            resolver.resolve_uri("abfs://container/table/metadata/x.avro"),
            Err(ReaderError::Unsupported(_))
        ));
        assert!(matches!(
            PathResolver::from_source_spec(&s3_spec("../escape")),
            Err(ReaderError::Corrupt(_))
        ));
    }

    #[test]
    fn fs_sources_resolve_file_uris_under_their_root() {
        let resolver = PathResolver::from_source_spec(&SourceSpec::Fs(FsProviderConfig {
            root: "/tmp/tarn-data".into(),
        }))
        .unwrap();
        let key = resolver
            .resolve_uri("file:///tmp/tarn-data/table/metadata/snap-1.avro")
            .unwrap();
        assert_eq!(key.as_str(), "table/metadata/snap-1.avro");

        let outside = resolver
            .resolve_uri("file:///elsewhere/table/metadata/x.avro")
            .unwrap_err();
        assert!(matches!(outside, ReaderError::Corrupt(_)), "{outside}");

        // Scheme-less references stay bucket-relative keys.
        let plain = resolver.resolve_uri("table/data/part-0.parquet").unwrap();
        assert_eq!(plain.as_str(), "table/data/part-0.parquet");
    }

    #[test]
    fn table_keys_are_validated_object_locations() {
        assert_eq!(
            PathResolver::table_key("db/table", "metadata")
                .unwrap()
                .as_str(),
            "db/table/metadata"
        );
        assert_eq!(
            PathResolver::table_key("", "metadata").unwrap().as_str(),
            "metadata"
        );
        assert!(matches!(
            PathResolver::table_key("/absolute", "metadata"),
            Err(ReaderError::Corrupt(_))
        ));
    }
}
