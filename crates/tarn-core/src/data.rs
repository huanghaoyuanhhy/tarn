//! Format-neutral data-file vocabulary consumed by the query layer's planning
//! and scanning. Producers are table-format adapters (the Iceberg manifest
//! reader today); consumers are `tarn-query`'s pruning and scan orchestration,
//! which never learn which format produced a file list.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::schema::FieldId;

/// Per-field statistics normalized for pruning: lower/upper bounds keyed by
/// the field's stable id with JSON-encoded scalar values, and null counts.
/// Iceberg manifests publish bounds by field id and files written before a
/// schema evolution carry different column names, so the id is the only key
/// that survives renames. Fields without bounds are absent from the maps;
/// absent bounds prune nothing.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
pub struct FileStatistics {
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub lower_bounds: BTreeMap<FieldId, serde_json::Value>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub upper_bounds: BTreeMap<FieldId, serde_json::Value>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub null_counts: BTreeMap<FieldId, u64>,
}

/// One data file of a snapshot, ready for the query layer: the
/// bucket-relative object key plus the statistics pruning needs.
#[derive(Clone, Debug, PartialEq)]
pub struct DataFileInfo {
    pub path: String,
    /// The file's URI as written in table metadata. Delete files reference
    /// data files by this exact string, so matching never re-resolves URIs.
    pub uri: String,
    pub file_size_in_bytes: u64,
    pub record_count: u64,
    /// The snapshot sequence number the file belongs to; delete files with a
    /// higher sequence number apply to it (Iceberg v2). `0` when the format
    /// carries no sequence numbers.
    pub sequence_number: i64,
    pub statistics: FileStatistics,
}

/// One position-delete file of a snapshot: Parquet rows of (`file_path`,
/// `pos`) naming the data-file URIs and row positions the snapshot no longer
/// serves.
#[derive(Clone, Debug, PartialEq)]
pub struct DeleteFileInfo {
    pub path: String,
    pub file_size_in_bytes: u64,
    pub record_count: u64,
    /// The snapshot sequence number the delete file belongs to; it applies
    /// only to data files with a lower sequence number (Iceberg v2).
    pub sequence_number: i64,
}

/// One row removed by a position-delete file: the target data file's
/// metadata URI and the deleted row's file-local position.
#[derive(Clone, Debug, PartialEq)]
pub struct PositionDelete {
    pub target_uri: String,
    pub pos: usize,
}
