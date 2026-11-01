//! Scan orchestration: the [`FileScanner`] seam, the byte limiter, and the
//! per-file task of the morsel pump (search design §6). The pump is async —
//! object-storage latency is the scarce resource — one task per file,
//! sequential row groups within a file (footer locality, no seeks), files in
//! parallel, bounded by a task limit and a process-wide in-flight-bytes
//! semaphore so N concurrent queries cannot exhaust memory.
//!
//! Without a page index a row group's vector chunk is fetched whole, so the
//! pump fetches it once per row group after the filter pass and runs the
//! kernel over the surviving rows in morsel-sized slices; page-index
//! sub-ranges are the measured follow-up (search design §13.7).

// Row ids and file indices cross the u64/usize/u32 locator boundaries; the
// locator vocabulary is u32 file idx + u64 row, and files per query are few.
#![allow(clippy::cast_possible_truncation)]

use std::future::Future;
use std::ops::Range;
use std::sync::Arc;

use tarn_core::data::{DataFileInfo, FileStatistics};
use tarn_core::mount::DistanceMetric;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::batch::{ProjectionBatch, RowBatch, RowMask, ScanColumns};
use crate::error::{ScanError, SearchError};
use crate::filter::CompiledFilter;
use crate::prune::{self, TriBool};
use crate::topk::{Candidate, TopK};

/// MVP execution limits (search design §15.4: internal constants, knobs are a
/// measured follow-up).
#[derive(Clone, Copy, Debug)]
pub struct SearchLimits {
    /// Concurrent per-file tasks across one query.
    pub max_file_tasks: usize,
    /// Process-wide bound on bytes of column chunks in flight.
    pub inflight_bytes: usize,
    /// Row-range slice size for the distance kernel phase.
    pub morsel_rows: usize,
}

impl Default for SearchLimits {
    fn default() -> Self {
        Self {
            max_file_tasks: 8,
            inflight_bytes: 64 * 1024 * 1024,
            morsel_rows: 8192,
        }
    }
}

/// Bounds the bytes of column chunks in flight across all scanning tasks.
/// Scanner factories own a limiter; scanners acquire permits for the exact
/// byte size of each chunk they fetch.
#[derive(Clone)]
pub struct ByteLimiter {
    inner: Arc<Semaphore>,
    capacity: usize,
}

impl ByteLimiter {
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self {
            inner: Arc::new(Semaphore::new(capacity)),
            capacity,
        }
    }

    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Acquire permits for `bytes`, capped at the capacity so a single chunk
    /// larger than the limit cannot deadlock.
    ///
    /// # Errors
    /// Only when the limiter is closed, which never happens.
    pub async fn acquire(&self, bytes: u64) -> Result<OwnedSemaphorePermit, ScanError> {
        let permits = bytes.clamp(1, self.capacity as u64) as u32;
        self.inner
            .clone()
            .acquire_many_owned(permits)
            .await
            .map_err(|_| ScanError::Store {
                key: String::new(),
                detail: "byte limiter closed".into(),
            })
    }
}

/// The footer-derived layout of one data file: row groups in file order with
/// the statistics row-group pruning consumes.
#[derive(Debug, Default)]
pub struct FileLayout {
    pub row_groups: Vec<RowGroupLayout>,
}

#[derive(Debug, Default)]
pub struct RowGroupLayout {
    pub num_rows: u64,
    pub statistics: FileStatistics,
}

/// The data-reader seam (search design §4.3): one file, opened through the
/// resolved view's object store. `metadata` runs once; `scan_batch` and
/// `fetch_rows` decode column chunks as byte ranges into the batch vocabulary.
pub trait FileScanner {
    fn metadata(&mut self) -> impl Future<Output = Result<FileLayout, ScanError>> + Send;

    fn scan_batch(
        &mut self,
        row_group: usize,
        rows: Range<u64>,
        columns: &ScanColumns,
    ) -> impl Future<Output = Result<RowBatch, ScanError>> + Send;

    fn fetch_rows(
        &mut self,
        row_group: usize,
        rows: &[u64],
        columns: &[String],
    ) -> impl Future<Output = Result<ProjectionBatch, ScanError>> + Send;
}

/// Builds one scanner per data file. The factory owns the view's object store
/// and the byte limiter; scanners are `Send` so the pump can move them into
/// per-file tasks. Static dispatch — no `dyn`, no `async_trait`.
pub trait FileScannerFactory {
    type Scanner: FileScanner + Send + 'static;

    /// # Errors
    /// Scanner construction failures are scan failures.
    fn open(&self, file: &DataFileInfo) -> Result<Self::Scanner, ScanError>;
}

/// The query data kernels need, precomputed once per request.
pub struct QueryCore {
    pub vector: Vec<f32>,
    pub query_sqnorm: f32,
    pub metric: DistanceMetric,
    pub top_k: usize,
}

/// Counters for observability (search design §11).
#[derive(Debug, Default, Clone)]
pub struct Counters {
    pub files_total: usize,
    pub files_scanned: usize,
    pub row_groups_total: usize,
    pub row_groups_scanned: usize,
    pub rows_scanned: u64,
    pub rows_selected: u64,
}

impl Counters {
    pub fn merge(&mut self, other: &Counters) {
        self.files_total += other.files_total;
        self.files_scanned += other.files_scanned;
        self.row_groups_total += other.row_groups_total;
        self.row_groups_scanned += other.row_groups_scanned;
        self.rows_scanned += other.rows_scanned;
        self.rows_selected += other.rows_selected;
    }
}

/// The per-file task input, owned by one spawned future.
pub struct FileTask<S: FileScanner> {
    pub file: DataFileInfo,
    pub file_idx: u32,
    pub scanner: S,
    pub filter: Option<Arc<CompiledFilter>>,
    pub filter_columns: Vec<String>,
    pub query: Arc<QueryCore>,
    pub limits: SearchLimits,
}

/// Run one file's scan: footer → row-group pruning → per row group: filter
/// pass, then (when rows survive) the vector pass and the fused kernel into a
/// local bounded Top-K. Any failure fails the whole query.
///
/// # Errors
/// Scan failures (storage faults, corrupt metadata) and the first
/// decoded batch's dimension mismatch surface here.
pub async fn scan_file<S: FileScanner>(
    task: &mut FileTask<S>,
    counters: &mut Counters,
) -> Result<TopK, SearchError> {
    let key = task.file.path.clone();

    let layout = task.scanner.metadata().await.map_err(SearchError::from)?;
    counters.row_groups_total += layout.row_groups.len();

    let mut top = TopK::new(task.query.top_k);
    // Row groups tile the file in order; row ids are file-local, so each
    // group's range starts at the sum of its predecessors' row counts.
    let mut rows_start = 0u64;
    for (rg_idx, row_group) in layout.row_groups.iter().enumerate() {
        let rows = rows_start..rows_start + row_group.num_rows;
        rows_start = rows.end;
        if let Some(filter) = &task.filter
            && prune::evaluate_bounds(filter, &row_group.statistics, row_group.num_rows)
                == TriBool::False
        {
            continue;
        }
        counters.row_groups_scanned += 1;

        // Filter pass: scalar columns first; the vector column is fetched
        // only when some row survives (search design §6, "filter-then-fetch").
        let mask = if let Some(filter) = &task.filter {
            let batch = task
                .scanner
                .scan_batch(rg_idx, rows.clone(), &ScanColumns {
                    vector: false,
                    scalars: task.filter_columns.clone(),
                })
                .await
                .map_err(SearchError::from)?;
            crate::filter::evaluate(filter, &batch)
        } else {
            let mut mask = RowMask::unset(row_group.num_rows as usize);
            for row in 0..row_group.num_rows as usize {
                mask.set(row);
            }
            mask
        };
        if !mask.any() {
            continue;
        }
        let selection = mask.selection();
        counters.rows_selected += selection.0.len() as u64;

        // Vector pass, then the fused kernel over surviving rows in
        // morsel-sized slices.
        let batch = task
            .scanner
            .scan_batch(rg_idx, rows.clone(), &ScanColumns {
                vector: true,
                scalars: Vec::new(),
            })
            .await
            .map_err(SearchError::from)?;
        check_dimension(&batch.vector, &task.query, &key)?;
        counters.rows_scanned += batch.vector.row_count() as u64;

        for morsel in selection.0.chunks(task.limits.morsel_rows) {
            for &row in morsel {
                let row = row as usize;
                if !batch.vector.validity.get(row).copied().unwrap_or(false) {
                    continue;
                }
                let vector = batch.vector.slice(row);
                let Some(score) = crate::distance::score(
                    task.query.metric,
                    task.query.query_sqnorm,
                    &task.query.vector,
                    vector,
                ) else {
                    continue;
                };
                top.offer(Candidate {
                    score,
                    file_idx: task.file_idx,
                    row_group: u32::try_from(rg_idx).unwrap_or(u32::MAX),
                    row: rows.start + row as u64,
                });
            }
        }
    }
    Ok(top)
}

fn check_dimension(
    vector: &crate::batch::VectorColumn,
    query: &QueryCore,
    key: &str,
) -> Result<(), SearchError> {
    if let Some(dimension) = vector.first_valid_dimension()
        && dimension != query.vector.len()
    {
        return Err(SearchError::InvalidInput(format!(
            "query vector has {len} dimensions but the data file `{key}` carries {dimension}-dimensional vectors",
            len = query.vector.len()
        )));
    }
    Ok(())
}

/// The distinct filter columns of a compiled filter, in appearance order.
#[must_use]
pub fn filter_columns_of(filter: Option<&CompiledFilter>) -> Vec<String> {
    fn collect(filter: &CompiledFilter, columns: &mut Vec<String>) {
        match filter {
            CompiledFilter::And(children) | CompiledFilter::Or(children) => {
                for child in children {
                    collect(child, columns);
                }
            }
            CompiledFilter::Not(child) => collect(child, columns),
            CompiledFilter::Comparison { field, .. } | CompiledFilter::InList { field, .. } => {
                if !columns.contains(field) {
                    columns.push(field.clone());
                }
            }
        }
    }
    let mut columns = Vec::new();
    if let Some(filter) = filter {
        collect(filter, &mut columns);
    }
    columns
}
