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
//!
//! Row ids, row-group indices and morsel indices are memory indices (`usize`)
//! across this module and the batch vocabulary; only object-store offsets and
//! byte sizes are `u64`.

use std::future::Future;
use std::ops::Range;
use std::sync::Arc;

use tarn_core::data::{DataFileInfo, DeleteFileInfo, FileStatistics, PositionDelete};
use tarn_core::mount::DistanceMetric;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::batch::{ProjectionBatch, RowBatch, RowMask, ScanColumns, Selection, VectorColumn};
use crate::distance;
use crate::error::{ScanError, SearchError};
use crate::filter::CompiledFilter;
use crate::prune::{self, PruneDecision};
use crate::topk::{Candidate, TopK};

/// MVP execution limits (search design §15.4: internal constants, knobs are a
/// measured follow-up). The ANN bounds are the documented first-version
/// defaults and service caps of search design §10.
#[derive(Clone, Copy, Debug)]
pub struct SearchLimits {
    /// Concurrent per-file tasks across one query.
    pub max_file_tasks: usize,
    /// Process-wide bound on bytes of column chunks in flight.
    pub inflight_bytes: usize,
    /// Row-range slice size for the distance kernel phase.
    pub morsel_rows: usize,
    /// The global probe budget an omitted `ann.nprobe` takes.
    pub ann_default_nprobe: usize,
    /// The largest `ann.nprobe` a request may carry (400 above it).
    pub ann_max_nprobe: usize,
    /// The per-segment candidate budget an omitted `ann.candidate_limit`
    /// takes, raised to the request's `top_k` when that is larger.
    pub ann_default_candidate_limit: usize,
    /// The largest `ann.candidate_limit` a request may carry (400 above it).
    pub ann_max_candidate_limit: usize,
}

impl Default for SearchLimits {
    fn default() -> Self {
        Self {
            max_file_tasks: 8,
            inflight_bytes: 64 * 1024 * 1024,
            morsel_rows: 8192,
            // First-version defaults, documented in search design §10 and
            // to be re-measured against recall/latency before tuning.
            ann_default_nprobe: 16,
            ann_max_nprobe: 4096,
            ann_default_candidate_limit: 256,
            ann_max_candidate_limit: 65_536,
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
        // The semaphore refuses more than `MAX_PERMITS`; a larger byte budget
        // would be unusable anyway (a single acquisition takes at most
        // `u32::MAX` permits).
        let capacity = capacity.min(Semaphore::MAX_PERMITS);
        Self {
            inner: Arc::new(Semaphore::new(capacity)),
            capacity,
        }
    }

    /// Acquire permits for `bytes`, capped at the capacity so a single chunk
    /// larger than the limit cannot deadlock.
    ///
    /// # Errors
    /// Only when the limiter is closed, which never happens.
    pub async fn acquire(&self, bytes: u64) -> Result<OwnedSemaphorePermit, ScanError> {
        let capacity = u32::try_from(self.capacity).unwrap_or(u32::MAX);
        let permits = u32::try_from(bytes).unwrap_or(u32::MAX).clamp(1, capacity);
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
    pub num_rows: usize,
    pub statistics: FileStatistics,
}

/// The data-reader seam (search design §4.3): one file, opened through the
/// resolved view's object store. `metadata` runs once; `scan_batch` and
/// `fetch_rows` decode column chunks as byte ranges into the batch
/// vocabulary, resolving each requested field against the file by its stable
/// id (the read contract: files written under older schemas — renamed
/// columns, same-named re-adds — answer by identity, and a field a file
/// predates is served as nulls when it is nullable).
pub trait FileScanner {
    fn metadata(&mut self) -> impl Future<Output = Result<FileLayout, ScanError>> + Send;

    fn scan_batch(
        &mut self,
        row_group: usize,
        rows: Range<usize>,
        columns: &ScanColumns,
    ) -> impl Future<Output = Result<RowBatch, ScanError>> + Send;

    /// Return a consumed vector batch so its buffers can serve the next row
    /// group. The caller gives up ownership; scanners without reusable
    /// buffers can simply let the batch drop.
    fn recycle_batch(&mut self, _batch: RowBatch) {}

    /// Release scan scratch before retaining this scanner for late
    /// projection. Metadata may remain cached, but large decode buffers
    /// must not accumulate across every completed file.
    fn finish_scan(&mut self) {}

    fn fetch_rows(
        &mut self,
        row_group: usize,
        rows: &[usize],
        fields: &[tarn_core::schema::Field],
    ) -> impl Future<Output = Result<ProjectionBatch, ScanError>> + Send;

    /// Typed candidate-vector fetch (search design §14.5): the requested
    /// rows' original vectors, aligned with the sorted, deduped row list.
    /// This is a distinct contract from `fetch_rows` — scalar projection
    /// cannot serve vector rescoring — and from `scan_batch`, which is the
    /// contiguous morsel shape the pump consumes. The ANN path currently
    /// rescors its pool from the index refine plane and leaves this
    /// capability to exact rescoring over source vectors; the first
    /// implementation decodes the row group's whole vector chunk once and
    /// gathers the requested rows; page-index narrowing is the measured
    /// follow-up.
    fn fetch_vectors(
        &mut self,
        row_group: usize,
        rows: &[usize],
    ) -> impl Future<Output = Result<crate::batch::VectorRows, ScanError>> + Send;
}

/// Builds one scanner per data file. The factory owns the view's object store
/// and the byte limiter; scanners are `Send` so the pump can move them into
/// per-file tasks. Static dispatch — no `dyn`, no `async_trait`.
pub trait FileScannerFactory {
    type Scanner: FileScanner + Send + 'static;

    /// # Errors
    /// Scanner construction failures are scan failures.
    fn open(&self, file: &DataFileInfo) -> Result<Self::Scanner, ScanError>;

    /// Reads one position-delete file's entries: (`file_path`, `pos`) rows
    /// naming, by data-file URI and file-local position, the rows the
    /// snapshot no longer serves. The adapter decodes the delete file like
    /// any other Parquet object, byte limiter included.
    ///
    /// # Errors
    /// Scan failures: storage faults, corrupt or malformed delete files.
    fn read_position_deletes(
        &self,
        file: &DeleteFileInfo,
    ) -> impl Future<Output = Result<Vec<PositionDelete>, ScanError>> + Send;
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
    pub rows_scanned: usize,
    pub rows_selected: usize,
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
    pub file_idx: usize,
    pub scanner: S,
    pub filter: Option<Arc<CompiledFilter>>,
    /// The filter's scalar fields, keyed by stable id when fetched.
    pub filter_fields: Vec<tarn_core::schema::Field>,
    pub query: Arc<QueryCore>,
    pub limits: SearchLimits,
    /// This file's position-deleted rows, ascending and deduped, as absolute
    /// file-local row ids. Empty when no delete file targets the file.
    pub deleted_rows: Vec<usize>,
}

fn row_group_is_pruned(
    filter: &CompiledFilter,
    fields: &[tarn_core::schema::Field],
    row_group: &RowGroupLayout,
) -> bool {
    prune::evaluate_bounds(
        filter,
        fields,
        &row_group.statistics,
        u64::try_from(row_group.num_rows).unwrap_or(u64::MAX),
    ) == PruneDecision::Prune
}

/// Run one file's scan: footer → row-group pruning → per row group: filter
/// pass, then (when rows survive) the vector pass and the metric's kernel into
/// a local bounded Top-K. Any failure fails the whole query.
///
/// # Errors
/// Scan failures (storage faults, corrupt metadata) and the first
/// decoded batch's dimension mismatch surface here.
pub async fn scan_file<S: FileScanner>(
    task: &mut FileTask<S>,
    counters: &mut Counters,
) -> Result<TopK, SearchError> {
    let layout = task.scanner.metadata().await.map_err(SearchError::from)?;
    counters.row_groups_total += layout.row_groups.len();

    let mut top = TopK::new(task.query.top_k);
    // Position-deleted rows are ascending and deduped; the cursor slides with
    // the row groups so each group only clears its own slice of the list.
    let mut deleted_cursor = 0usize;
    // Row groups tile the file in order; row ids are file-local, so each
    // group's range starts at the sum of its predecessors' row counts.
    let mut rows_start = 0usize;
    for (rg_idx, row_group) in layout.row_groups.iter().enumerate() {
        let rows_end =
            rows_start
                .checked_add(row_group.num_rows)
                .ok_or_else(|| ScanError::Corrupt {
                    key: task.file.path.clone(),
                    detail: format!("row group {rg_idx} overflows the file's row count"),
                })?;
        let rows = rows_start..rows_end;
        rows_start = rows_end;
        if let Some(filter) = &task.filter
            && row_group_is_pruned(filter, &task.filter_fields, row_group)
        {
            continue;
        }
        counters.row_groups_scanned += 1;

        // Filter pass: scalar columns first; the vector column is fetched
        // only when some row survives (search design §6, "filter-then-fetch")
        // or when the filter itself reads the vector's validity — a list
        // null check — in which case the same batch also feeds the scoring
        // pass instead of decoding the chunk twice.
        let filter_needs_vector = task
            .filter
            .as_ref()
            .is_some_and(|filter| filter.needs_vector());
        let mut filter_batch = None;
        let mut mask = if let Some(filter) = &task.filter {
            let batch = task
                .scanner
                .scan_batch(
                    rg_idx,
                    rows.clone(),
                    &ScanColumns {
                        vector: filter_needs_vector,
                        scalars: task.filter_fields.clone(),
                    },
                )
                .await
                .map_err(SearchError::from)?;
            let mask = crate::filter::evaluate(filter, &batch);
            filter_batch = Some(batch);
            mask
        } else {
            let mut mask = RowMask::unset(row_group.num_rows);
            for row in 0..row_group.num_rows {
                mask.set(row);
            }
            mask
        };
        // Position-deleted rows drop out of the mask before the selection
        // compacts, so they never reach the kernels or the Top-K.
        clear_deleted_rows(&mut mask, &task.deleted_rows, &mut deleted_cursor, &rows);
        if !mask.any() {
            // The filter batch drops here, as before: recycling is the
            // scoring batch's contract, and a group nothing survived in has
            // no buffers worth keeping.
            continue;
        }
        let selection = mask.selection();
        counters.rows_selected += selection.0.len();

        // Vector pass, then one metric kernel over the surviving rows in
        // morsel-sized slices. The metric is dispatched once per row group;
        // the row loop itself is monomorphized per metric, so no metric
        // branch reaches the hot path.
        let batch = match filter_batch.take() {
            // The filter pass already fetched the vector column; score from
            // that batch instead of decoding the chunk twice.
            Some(batch) if filter_needs_vector => batch,
            // Otherwise the filter batch drops (recycling is the scoring
            // batch's contract) and the vector column decodes here.
            _ => vector_batch(task, rg_idx, &rows).await?,
        };
        check_dimension(&batch.vector, &task.query, &task.file.path)?;
        counters.rows_scanned += batch.vector.row_count();

        let scan = RowScan {
            selection: &selection,
            vector: &batch.vector,
            expected_dimension: task.query.vector.len(),
            rows_start: rows.start,
            file_idx: task.file_idx,
            row_group: rg_idx,
            morsel_rows: task.limits.morsel_rows,
            key: &task.file.path,
        };
        let query = task.query.vector.as_slice();
        let query_sqnorm = task.query.query_sqnorm;
        match task.query.metric {
            DistanceMetric::Ip => {
                scan_rows(&scan, &mut top, |vector| {
                    distance::dot_product(query, vector)
                })?;
            }
            DistanceMetric::Cosine => {
                scan_rows(&scan, &mut top, |vector| {
                    distance::cosine(query_sqnorm, query, vector)
                })?;
            }
            DistanceMetric::L2 => {
                scan_rows(&scan, &mut top, |vector| {
                    -distance::l2_squared(query, vector)
                })?;
            }
        }
        task.scanner.recycle_batch(batch);
    }
    Ok(top)
}

/// The scoring pass's batch: the vector column over the same row range the
/// filter pass ran on.
///
/// # Errors
/// Scan failures surface from the scanner.
async fn vector_batch<S: FileScanner>(
    task: &mut FileTask<S>,
    rg_idx: usize,
    rows: &Range<usize>,
) -> Result<RowBatch, SearchError> {
    task.scanner
        .scan_batch(
            rg_idx,
            rows.clone(),
            &ScanColumns {
                vector: true,
                scalars: Vec::new(),
            },
        )
        .await
        .map_err(SearchError::from)
}

/// Clear one row group's position-deleted rows from the mask. `cursor` walks
/// the ascending delete list across row groups, so each group only visits its
/// own slice.
fn clear_deleted_rows(
    mask: &mut RowMask,
    deleted: &[usize],
    cursor: &mut usize,
    rows: &Range<usize>,
) {
    while *cursor < deleted.len() && deleted[*cursor] < rows.start {
        *cursor += 1;
    }
    for &row in &deleted[*cursor..] {
        if row >= rows.end {
            break;
        }
        mask.clear_row(row - rows.start);
    }
}

/// The per-row inputs of the scoring phase, shared by every metric kernel.
struct RowScan<'a> {
    selection: &'a Selection,
    vector: &'a VectorColumn,
    expected_dimension: usize,
    rows_start: usize,
    file_idx: usize,
    row_group: usize,
    morsel_rows: usize,
    key: &'a str,
}

/// Score the selected rows with one metric kernel and offer each usable row
/// to the local Top-K. `score` is a plain closure so the caller's `match`
/// monomorphizes this loop per metric. The NaN guard lives here, once for
/// every metric; the kernels return raw `f32`.
///
/// # Errors
/// A row whose vector is not `expected_dimension` long means the file itself
/// is inconsistent; the first valid row was already compared with the query,
/// so anything else here is a corrupt-data failure rather than a bad query.
fn scan_rows<F>(scan: &RowScan<'_>, top: &mut TopK, score: F) -> Result<(), SearchError>
where
    F: Fn(&[f32]) -> f32,
{
    for morsel in scan.selection.0.chunks(scan.morsel_rows) {
        for &row in morsel {
            if !scan.vector.is_usable(row) {
                continue;
            }
            let vector = scan.vector.slice(row);
            if vector.len() != scan.expected_dimension {
                return Err(SearchError::Internal(format!(
                    "data file `{}` carries a {}-dimensional vector at row {} of row group {}; the query has {} dimensions",
                    scan.key,
                    vector.len(),
                    scan.rows_start + row,
                    scan.row_group,
                    scan.expected_dimension
                )));
            }
            let Some(score) = distance::guard(score(vector)) else {
                continue;
            };
            top.offer(Candidate {
                score,
                file_idx: scan.file_idx,
                row_group: scan.row_group,
                row: scan.rows_start + row,
            });
        }
    }
    Ok(())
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

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    /// `acquire(0)` still holds one permit, so concurrent scanners cannot
    /// double-book the byte budget through zero-sized fetches.
    #[tokio::test]
    async fn zero_byte_acquires_hold_one_permit() {
        let limiter = ByteLimiter::new(2);
        let zero = limiter.acquire(0).await.unwrap();
        // One permit is taken; one more fits, the third blocks.
        let one = tokio::time::timeout(Duration::from_millis(20), limiter.acquire(1))
            .await
            .expect("one permit remains");
        tokio::time::timeout(Duration::from_millis(20), limiter.acquire(1))
            .await
            .expect_err("the budget is exhausted");
        drop((zero, one));
        let _ = tokio::time::timeout(Duration::from_millis(20), limiter.acquire(1))
            .await
            .expect("dropped permits free the budget");
    }

    /// A chunk larger than the capacity is capped instead of deadlocking:
    /// the acquisition resolves with at most `capacity` permits.
    #[tokio::test]
    async fn oversized_acquires_cap_at_the_capacity() {
        let limiter = ByteLimiter::new(100);
        let permit = tokio::time::timeout(Duration::from_millis(20), limiter.acquire(1_000))
            .await
            .expect("an oversized fetch caps at the capacity")
            .unwrap();
        // The capped grant holds the whole budget: nothing else fits.
        tokio::time::timeout(Duration::from_millis(20), limiter.acquire(1))
            .await
            .expect_err("the budget is exhausted");
        drop(permit);
    }

    /// `new` clamps the budget to the semaphore's permit ceiling, so a huge
    /// byte budget constructs without the semaphore's own panic and an
    /// oversized acquisition resolves instead of deadlocking. (`acquire`
    /// additionally caps a single grant at `u32::MAX`, so headroom remains.)
    #[tokio::test]
    async fn the_capacity_clamps_at_the_semaphore_maximum() {
        // `Semaphore::new` itself panics above `MAX_PERMITS`; construction
        // succeeding proves the clamp.
        let limiter = ByteLimiter::new(usize::MAX);
        let permit = tokio::time::timeout(Duration::from_millis(100), limiter.acquire(u64::MAX))
            .await
            .expect("a clamped budget grants its capacity")
            .unwrap();
        // The one-acquisition u32 cap leaves the rest of the budget live.
        let _ = tokio::time::timeout(Duration::from_millis(20), limiter.acquire(1))
            .await
            .expect("the clamped grant does not exhaust the budget");
        drop(permit);
    }
}
