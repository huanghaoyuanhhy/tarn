//! Query planning, pruning and brute-force vector scan execution.
//!
//! This crate is the engine of the search data plane (search design):
//! planning validates a [`SearchQuery`](tarn_core::query::SearchQuery) against
//! the table schema, statistics prune files and row groups that cannot match,
//! the morsel pump scans surviving Parquet row groups through a static
//! [`FileScanner`] seam, per-metric distance kernels score selected rows, and a
//! bounded Top-K keeps the best hits for a late projection pass.
//!
//! The crate depends on `tarn-core` only: object storage and format adapters
//! stay behind the [`FileScanner`] seam, so the executor is testable without a
//! store and credentials never reach execution.

pub mod batch;
pub mod distance;
pub mod error;
pub mod filter;
pub mod plan;
pub mod prune;
pub mod scan;
pub mod search;
pub mod source;
pub mod topk;

pub use batch::{
    ProjectionBatch, RowBatch, RowMask, ScalarColumn, ScanColumns, Selection, StrColumn,
    TypedColumn, Validity, VectorColumn,
};
pub use error::{ScanError, SearchError};
pub use filter::{CompiledFilter, LiteralValue};
pub use plan::{IdColumn, SearchPlan};
pub use scan::{ByteLimiter, Counters, FileScanner, FileScannerFactory, SearchLimits};
pub use search::{SearchExecutor, SearchResponse};
pub use source::ScanSource;
pub use topk::{Candidate, TopK};
