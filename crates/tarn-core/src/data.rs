//! Format-neutral data-file vocabulary consumed by the query layer's planning
//! and scanning. Producers are table-format adapters (the Iceberg manifest
//! reader today); consumers are `tarn-query`'s pruning and scan orchestration,
//! which never learn which format produced a file list.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Per-field statistics normalized for pruning: lower/upper bounds keyed by
/// field name with JSON-encoded scalar values, and null counts. Fields
/// without bounds are absent from the maps; absent bounds prune nothing.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
pub struct FileStatistics {
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub lower_bounds: BTreeMap<String, serde_json::Value>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub upper_bounds: BTreeMap<String, serde_json::Value>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub null_counts: BTreeMap<String, u64>,
}

/// One data file of a snapshot, ready for the query layer: the
/// bucket-relative object key plus the statistics pruning needs.
#[derive(Clone, Debug, PartialEq)]
pub struct DataFileInfo {
    pub path: String,
    pub file_size_in_bytes: u64,
    pub record_count: u64,
    pub statistics: FileStatistics,
}
