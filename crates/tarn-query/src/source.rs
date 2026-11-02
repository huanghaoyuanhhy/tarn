//! The request-scoped view minus its object store (search design §4.1). The
//! store lives with the scanner factory at the composition site (root crate),
//! because this crate depends on `tarn-core` only — execution never re-resolves
//! and never sees credentials either way.

use tarn_core::data::{DataFileInfo, DeleteFileInfo};
use tarn_core::mount::MountSpec;
use tarn_core::schema::Schema;

/// Everything execution needs about the mounted table, resolved once per
/// request and immutable afterwards.
#[derive(Debug)]
pub struct ScanSource {
    /// Cloned at resolve time: vector column, metric, id column.
    pub spec: MountSpec,
    /// `None` for a valid but never-written table.
    pub snapshot_id: Option<i64>,
    pub schema: Schema,
    /// This snapshot's alive data files with their statistics.
    pub files: Vec<DataFileInfo>,
    /// This snapshot's position-delete files: execution reads each one once
    /// and subtracts its rows from the affected data files' scans.
    pub position_deletes: Vec<DeleteFileInfo>,
}
