//! The request-scoped view minus its object stores (search design §4.1).
//! The source store lives with the scanner factory and the index store
//! with the [`crate::ann::IndexSource`] at the composition site (root
//! crate), because execution never sees storage handles or credentials.
//! Both planes are resolved once per request; execution never re-resolves.

use tarn_core::data::{DataFileInfo, DeleteFileInfo};
use tarn_core::mount::MountSpec;
use tarn_core::schema::Schema;
use tarn_core::tenant::TenantId;

/// Everything execution needs about the mounted table, resolved once per
/// request and immutable afterwards. The binding identities are the record
/// values this request resolved — the published index generation is checked
/// against exactly these, so a re-registered mount cannot make the binding
/// check compare against a newer record than the one the scan executes.
#[derive(Debug)]
pub struct ScanSource {
    /// Cloned at resolve time: vector column, metric, id column.
    pub spec: MountSpec,
    /// The catalog tenant scope the request resolved under; the published
    /// index meta chain lives under it.
    pub tenant: TenantId,
    /// The mount's engine-minted, write-once index identity: the key the
    /// published meta chain is named by.
    pub index_id: String,
    /// The binding identities a published index generation is checked
    /// against (search design §14.1): the mount and source records this
    /// request resolved, the table location inside the source, and the
    /// digest of the pinned schema.
    pub mount_path: String,
    pub mount_revision: String,
    pub source_name: String,
    pub source_revision: String,
    pub table_identity: String,
    pub schema_identity: String,
    /// The vector column's stable field id, resolved against the pinned
    /// schema at resolve time.
    pub vector_field_id: i32,
    /// `None` for a valid but never-written table.
    pub snapshot_id: Option<i64>,
    pub schema: Schema,
    /// This snapshot's alive data files with their statistics, in the
    /// snapshot's own order — the fixed file indices everything (Top-K
    /// tie-break, position deletes, index coverage) refers to.
    pub files: Vec<DataFileInfo>,
    /// This snapshot's position-delete files: execution reads each one once
    /// and subtracts its rows from the affected data files' scans.
    pub position_deletes: Vec<DeleteFileInfo>,
}
