//! The Iceberg snapshot reader: metadata document → manifest list → manifests
//! → alive data files with statistics.

use iceberg::spec::{DataContentType, Manifest, ManifestContentType, ManifestList, TableMetadata};
use tarn_storage::location::ObjectLocation;
use tarn_storage::opendal::ObjectStore;

use crate::error::{ReaderError, Result};
use crate::locator::{METADATA_DIR, PathResolver, VERSION_HINT_FILE};
use crate::stats::{FileStatistics, normalize_schema, normalize_statistics};

/// One data file of the current snapshot, ready for the query layer: the
/// bucket-relative object key plus the manifest statistics pruning needs.
#[derive(Clone, Debug, PartialEq)]
pub struct DataFileEntry {
    pub path: String,
    pub file_size_in_bytes: u64,
    pub record_count: u64,
    pub statistics: FileStatistics,
}

/// The normalized current state of an Iceberg table.
#[derive(Clone, Debug, PartialEq)]
pub struct TableSnapshot {
    /// `None` for a valid but never-written table.
    pub snapshot_id: Option<i64>,
    pub schema: tarn_core::schema::Schema,
    pub data_files: Vec<DataFileEntry>,
}

impl TableSnapshot {
    /// Sum of `record_count` over the snapshot's data files.
    #[must_use]
    pub fn total_records(&self) -> u64 {
        self.data_files.iter().map(|file| file.record_count).sum()
    }

    /// Number of data files in the snapshot.
    #[must_use]
    pub fn total_data_files(&self) -> usize {
        self.data_files.len()
    }
}

/// Reads the current snapshot of an Iceberg table through a `tarn-storage`
/// object store.
///
/// The reader is metadata-only: it never opens data files, and it does not
/// apply delete files (equality or position deletes) yet, so tables with
/// delete files may report rows that a full Iceberg reader would remove.
#[derive(Clone)]
pub struct IcebergReader {
    store: ObjectStore,
    resolver: PathResolver,
}

impl IcebergReader {
    /// Build a reader over one Source's object store.
    #[must_use]
    pub fn new(store: ObjectStore, resolver: PathResolver) -> Self {
        Self { store, resolver }
    }

    /// Read the table's current snapshot: normalized schema, data files and
    /// their statistics.
    ///
    /// # Errors
    /// `TableNotFound` when no metadata document exists under the table root,
    /// `Corrupt`/`Unsupported` for unparseable or unmapped metadata, and
    /// `Store` for backend failures.
    pub async fn current_snapshot(&self, table_root: &str) -> Result<TableSnapshot> {
        let metadata_key = self.discover_metadata_key(table_root).await?;
        let metadata = self.load_metadata(&metadata_key).await?;
        let schema = normalize_schema(metadata.current_schema())?;

        let Some(snapshot) = metadata.current_snapshot() else {
            return Ok(TableSnapshot {
                snapshot_id: None,
                schema,
                data_files: Vec::new(),
            });
        };

        let files = self
            .collect_data_files(&metadata, snapshot.sequence_number())
            .await?;
        Ok(TableSnapshot {
            snapshot_id: Some(snapshot.snapshot_id()),
            schema,
            data_files: files,
        })
    }

    /// Find the current metadata document under `<table_root>/metadata/`.
    ///
    /// The highest `v{N}…metadata.json` version wins; the Hadoop-style
    /// `version-hint.text` is only consulted when listing finds nothing,
    /// because listing handles both `v{N}.metadata.json` and the
    /// `v{N}-{uuid}.metadata.json` naming written by catalog-backed commits.
    async fn discover_metadata_key(&self, table_root: &str) -> Result<ObjectLocation> {
        let metadata_dir = PathResolver::table_key(table_root, METADATA_DIR)?;
        let prefix = metadata_dir.as_str();
        let keys = self.store.list(&format!("{prefix}/")).await?;

        let mut best: Option<(u64, String)> = None;
        for key in keys {
            let name = key.rsplit('/').next().unwrap_or(&key);
            if let Some(version) = parse_metadata_version(name) {
                match &best {
                    Some((best_version, _)) if *best_version > version => {}
                    Some((best_version, best_key)) if *best_version == version => {
                        return Err(ReaderError::Corrupt(format!(
                            "ambiguous metadata version {version}: `{best_key}` and `{key}`"
                        )));
                    }
                    _ => best = Some((version, key)),
                }
            }
        }

        if let Some((_, key)) = best {
            return ObjectLocation::new(key).map_err(|err| {
                ReaderError::Corrupt(format!("invalid metadata key from listing: {err}"))
            });
        }

        // Fall back to the hint file for stores where listing is unavailable.
        let hint = metadata_dir.join(VERSION_HINT_FILE).map_err(|err| {
            ReaderError::Corrupt(format!("invalid `{VERSION_HINT_FILE}` key: {err}"))
        })?;
        let Some(bytes) = self.store.read(hint.as_str()).await? else {
            return Err(ReaderError::TableNotFound(table_root.to_owned()));
        };
        let version = std::str::from_utf8(&bytes.bytes)
            .ok()
            .and_then(|text| text.trim().parse::<u64>().ok())
            .ok_or_else(|| ReaderError::Corrupt(format!("unparseable `{VERSION_HINT_FILE}`")))?;
        ObjectLocation::new(format!("{prefix}/v{version}.metadata.json"))
            .map_err(|err| ReaderError::Corrupt(format!("invalid metadata key from hint: {err}")))
    }

    /// Read and parse the metadata document.
    async fn load_metadata(&self, key: &ObjectLocation) -> Result<TableMetadata> {
        let Some(stored) = self.store.read(key.as_str()).await? else {
            return Err(ReaderError::TableNotFound(key.as_str().to_owned()));
        };
        if stored.bytes.len() > 2 && stored.bytes[0] == 0x1F && stored.bytes[1] == 0x8B {
            return Err(ReaderError::Unsupported(
                "gzip-compressed metadata documents are not supported yet".into(),
            ));
        }
        serde_json::from_slice::<TableMetadata>(&stored.bytes).map_err(|err| {
            ReaderError::Corrupt(format!("metadata `{}` is not valid: {err}", key.as_str()))
        })
    }

    /// Walk the snapshot's manifest list and collect alive data-file entries.
    async fn collect_data_files(
        &self,
        metadata: &TableMetadata,
        snapshot_sequence: i64,
    ) -> Result<Vec<DataFileEntry>> {
        let Some(snapshot) = metadata.current_snapshot() else {
            return Ok(Vec::new());
        };
        let list_key = self
            .resolver
            .resolve_uri(snapshot.manifest_list())
            .map_err(|err| corrupt_reference("manifest list", err))?;
        let stored = self
            .store
            .read(list_key.as_str())
            .await?
            .ok_or_else(|| ReaderError::ObjectNotFound(list_key.as_str().to_owned()))?;
        let list = ManifestList::parse_with_version(&stored.bytes, metadata.format_version())
            .map_err(|err| ReaderError::from_iceberg(&err))?;

        let mut files = Vec::new();
        for manifest_file in list.entries() {
            if manifest_file.content != ManifestContentType::Data {
                // Delete manifests are not applied yet (see reader docs).
                continue;
            }
            let manifest_key = self
                .resolver
                .resolve_uri(&manifest_file.manifest_path)
                .map_err(|err| corrupt_reference("manifest", err))?;
            let stored = self
                .store
                .read(manifest_key.as_str())
                .await?
                .ok_or_else(|| ReaderError::ObjectNotFound(manifest_key.as_str().to_owned()))?;
            let manifest = Manifest::parse_avro(&stored.bytes)
                .map_err(|err| ReaderError::from_iceberg(&err))?;
            for entry in manifest.entries() {
                if !entry.is_alive() || entry.data_file().content_type() != DataContentType::Data {
                    continue;
                }
                // Entries with a sequence number beyond this snapshot's are
                // not visible to it (only possible in rewritten manifests).
                if entry
                    .sequence_number()
                    .is_some_and(|seq| seq > snapshot_sequence)
                {
                    continue;
                }
                let data_file = entry.data_file();
                let path = self
                    .resolver
                    .resolve_uri(data_file.file_path())
                    .map_err(|err| corrupt_reference("data file", err))?;
                files.push(DataFileEntry {
                    path: path.as_str().to_owned(),
                    file_size_in_bytes: data_file.file_size_in_bytes(),
                    record_count: data_file.record_count(),
                    statistics: normalize_statistics(data_file, metadata.current_schema()),
                });
            }
        }
        Ok(files)
    }
}

fn corrupt_reference(kind: &str, err: ReaderError) -> ReaderError {
    match err {
        ReaderError::Unsupported(inner) => ReaderError::Unsupported(format!("{kind}: {inner}")),
        other => ReaderError::Corrupt(format!("{kind} reference: {other}")),
    }
}

/// Parse the leading version out of a metadata document file name:
/// `v3.metadata.json` or `v3-0e41fd35-….metadata.json`.
fn parse_metadata_version(file_name: &str) -> Option<u64> {
    let stem = file_name
        .strip_prefix('v')?
        .strip_suffix(".metadata.json")?;
    let digits = stem.split('-').next()?;
    if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::parse_metadata_version;

    #[test]
    fn metadata_versions_parse_from_both_naming_schemes() {
        assert_eq!(parse_metadata_version("v1.metadata.json"), Some(1));
        assert_eq!(
            parse_metadata_version("v42-0e41fd35-14ca-45be-9d3f-4ff237c3191e.metadata.json"),
            Some(42)
        );
        assert_eq!(parse_metadata_version("vX.metadata.json"), None);
        assert_eq!(parse_metadata_version("v2.avro"), None);
        assert_eq!(parse_metadata_version("metadata.json"), None);
    }
}
