//! The search facade: the only type the transport sees (search design §6).
//! Ties planning, file pruning, the morsel pump, the global Top-K merge and
//! the late projection together, and carries the per-query observability
//! counters.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use serde_json::Value;
use tarn_core::data::DataFileInfo;
use tarn_core::io::ObjectReads;
use tarn_core::mount::DistanceMetric;
use tarn_core::query::{SearchHit, SearchQuery};
use tarn_core::schema::Field;
use tokio::task::JoinSet;
use tracing::info_span;

use crate::error::SearchError;
use crate::plan::{self, IdColumn};
use crate::prune::{self, PruneDecision};
use crate::scan::{
    self, Counters, FileScanner, FileScannerFactory, FileTask, QueryCore, SearchLimits,
};
use crate::source::ScanSource;
use crate::topk::TopK;

/// A search response: native-metric scores (L2 distances are reported as
/// positive, lower-is-better values), hits ordered best first. `returned_hits`
/// is the number of hits in this response (at most `top_k`), not the number of
/// rows that matched the filter. `counters` and `io` are the request's loss
/// vector (search design §11): pruning and scan work, and the object-store
/// reads the scan cost — what a future cost-based optimizer reads back.
#[derive(Debug)]
pub struct SearchResponse {
    pub took_ms: u64,
    pub returned_hits: usize,
    pub hits: Vec<SearchHit>,
    pub counters: Counters,
    /// Object-store read traffic. Execution never sees storage: the
    /// composition site that owns the metered store fills this in.
    pub io: ObjectReads,
}

/// The brute-force vector scan executor, generic over the scanner factory so
/// the Parquet adapter plugs in without `dyn` dispatch.
pub struct SearchExecutor<F: FileScannerFactory> {
    factory: F,
    limits: SearchLimits,
}

impl<F: FileScannerFactory> SearchExecutor<F>
where
    F: Sync + 'static,
{
    #[must_use]
    pub fn new(factory: F) -> Self {
        Self {
            factory,
            limits: SearchLimits::default(),
        }
    }

    #[must_use]
    pub fn with_limits(factory: F, limits: SearchLimits) -> Self {
        Self { factory, limits }
    }

    /// Execute one search against a resolved view. The view is resolved once
    /// by the caller; execution never re-resolves (search design §4.1).
    ///
    /// # Errors
    /// [`SearchError::InvalidInput`] for plan and dimension failures, the
    /// scan categories for storage and corrupt-metadata failures.
    pub async fn search(
        &self,
        source: &ScanSource,
        query: &SearchQuery,
    ) -> Result<SearchResponse, SearchError> {
        let started = Instant::now();
        let span = info_span!(
            "search",
            snapshot_id = source.snapshot_id,
            took_ms = tracing::field::Empty,
            files_total = tracing::field::Empty,
            files_scanned = tracing::field::Empty,
            row_groups_scanned = tracing::field::Empty,
            rows_scanned = tracing::field::Empty,
            rows_selected = tracing::field::Empty,
            hits = tracing::field::Empty,
        );

        let started_plan = Instant::now();
        let plan = plan::plan(source, query)?;
        let core = Arc::new(QueryCore {
            vector: plan.query.clone(),
            query_sqnorm: crate::distance::sqnorm(&plan.query),
            metric: source.spec.vector_schema.metric,
            top_k: plan.top_k,
        });
        tracing::debug!(parent: &span, plan_ms = elapsed_ms(started_plan), "planned");

        // File pruning: drop files whose statistics certainly exclude them.
        let mut counters = Counters {
            files_total: source.files.len(),
            ..Counters::default()
        };
        let survivors: Vec<(usize, &tarn_core::data::DataFileInfo)> = source
            .files
            .iter()
            .enumerate()
            .filter(|(_, file)| match &plan.filter {
                Some(filter) => {
                    prune::evaluate_bounds(
                        filter,
                        &plan.filter_fields,
                        &file.statistics,
                        file.record_count,
                    ) == PruneDecision::Scan
                }
                None => true,
            })
            .collect();
        counters.files_scanned = survivors.len();

        // Position deletes are read sequentially before the pump; delete
        // files are small and few, and folding them into the pump's task
        // budget is a measured follow-up.
        let mut deleted_by_uri = self.read_deletes(source).await?;

        // The morsel pump: one task per file, bounded by the task limit.
        let filter = plan.filter.clone().map(Arc::new);
        let filter_fields = plan.filter_fields.clone();
        let mut tasks = JoinSet::new();
        let task_permits = Arc::new(tokio::sync::Semaphore::new(self.limits.max_file_tasks));
        for (file_idx, file) in survivors {
            let Ok(permit) = task_permits.clone().acquire_owned().await else {
                break;
            };
            let scanner = self.factory.open(file).map_err(SearchError::from)?;
            let deleted_rows = deleted_rows_for(&mut deleted_by_uri, file);
            let mut task = FileTask {
                file: file.clone(),
                file_idx,
                scanner,
                filter: filter.clone(),
                filter_fields: filter_fields.clone(),
                query: Arc::clone(&core),
                limits: self.limits,
                deleted_rows,
            };
            tasks.spawn(async move {
                let mut counters = Counters::default();
                let top = scan::scan_file(&mut task, &mut counters).await;
                task.scanner.finish_scan();
                drop(permit);
                (top, counters, file_idx, task.scanner)
            });
        }

        let mut top = TopK::new(plan.top_k);
        // The pump hands each finished file's scanner back instead of dropping
        // it: the footer and the field-id index stay cached, so the projection
        // fetches payload chunks without a second open or footer read (search
        // design §9). Only files named by the running Top-K can still reach
        // the final hits — a rejected candidate never re-enters — so retaining
        // exactly those keeps at most `top_k` scanners alive, not one per file.
        let mut scanners: BTreeMap<usize, F::Scanner> = BTreeMap::new();
        while let Some(joined) = tasks.join_next().await {
            let (result, task_counters, file_idx, scanner) =
                joined.map_err(|err| SearchError::Internal(format!("scan task failed: {err}")))?;
            counters.merge(&task_counters);
            // Any per-file failure fails the whole query (no partial results
            // for the MVP, search design §6).
            let result = result?;
            top.merge(&result);
            scanners.insert(file_idx, scanner);
            let live = top.file_indices();
            scanners.retain(|file_idx, _| live.contains(file_idx));
        }

        let hits = self.project(source, &plan, top, scanners).await?;
        let took_ms = elapsed_ms(started);
        summarize(&span, &counters, took_ms, hits.len());
        Ok(SearchResponse {
            took_ms,
            returned_hits: hits.len(),
            hits,
            counters,
            io: ObjectReads::default(),
        })
    }

    /// Read every position-delete file once and group its rows by the target
    /// data file's metadata URI (delete files reference data files by that
    /// exact string, so no URI re-resolution happens). The sequence numbers
    /// ride along: a delete file applies only to data files written at a
    /// lower one (Iceberg v2 spec).
    ///
    /// # Errors
    /// Scan failures of the delete files fail the whole query.
    async fn read_deletes(
        &self,
        source: &ScanSource,
    ) -> Result<BTreeMap<String, Vec<(i64, usize)>>, SearchError> {
        let mut deleted_by_uri: BTreeMap<String, Vec<(i64, usize)>> = BTreeMap::new();
        for delete_file in &source.position_deletes {
            for entry in self
                .factory
                .read_position_deletes(delete_file)
                .await
                .map_err(SearchError::from)?
            {
                deleted_by_uri
                    .entry(entry.target_uri)
                    .or_default()
                    .push((delete_file.sequence_number, entry.pos));
            }
        }
        Ok(deleted_by_uri)
    }

    /// Late projection (search design §9): fetch id and payload columns for
    /// exactly the surviving k rows, re-reading column chunks per hit group
    /// through the scanners the pump handed back (footer cached, no re-open).
    /// Hits stay in the merged Top-K's order: best first, ties by locator.
    async fn project(
        &self,
        source: &ScanSource,
        plan: &crate::plan::SearchPlan,
        top: TopK,
        mut scanners: BTreeMap<usize, F::Scanner>,
    ) -> Result<Vec<SearchHit>, SearchError> {
        let candidates = top.into_sorted();
        let native_score = |metric: DistanceMetric, score: f32| match metric {
            // The heap sees higher-is-better internally: L2 arrives as
            // negative squared distance and is reported natively as distance.
            DistanceMetric::L2 => -score,
            _ => score,
        };

        // id + requested payload fields, fetched per (file, row group): the
        // read contract's fields, resolved against each file by stable id.
        let mut wanted: Vec<Field> = plan.projection.clone();
        if let IdColumn::Field(field) = &plan.id_column
            && !wanted.iter().any(|wanted| wanted.id == field.id)
        {
            wanted.push(field.clone());
        }

        let mut by_file: BTreeMap<usize, BTreeMap<usize, Vec<usize>>> = BTreeMap::new();
        for candidate in &candidates {
            by_file
                .entry(candidate.file_idx)
                .or_default()
                .entry(candidate.row_group)
                .or_default()
                .push(candidate.row);
        }

        let mut fetched: BTreeMap<(usize, usize), crate::batch::ProjectionBatch> = BTreeMap::new();
        // Locator ids with no requested columns need no reads at all; only a
        // field id adds a column to `wanted`.
        if !wanted.is_empty() {
            for (file_idx, row_groups) in &by_file {
                // A hit file was necessarily scanned, so its scanner is here
                // with the footer already parsed; the fallback keeps the
                // projection independent of pump bookkeeping.
                let mut scanner = if let Some(scanner) = scanners.remove(file_idx) {
                    scanner
                } else {
                    let file = source.files.get(*file_idx).ok_or_else(|| {
                        SearchError::Internal(format!("hit locator names unknown file {file_idx}"))
                    })?;
                    self.factory.open(file).map_err(SearchError::from)?
                };
                for (row_group, rows) in row_groups {
                    let mut rows = rows.clone();
                    rows.sort_unstable();
                    rows.dedup();
                    let batch = scanner
                        .fetch_rows(*row_group, &rows, &wanted)
                        .await
                        .map_err(SearchError::from)?;
                    fetched.insert((*file_idx, *row_group), batch);
                }
            }
        }

        let mut hits = Vec::with_capacity(candidates.len());
        for candidate in candidates {
            let batch = fetched.get(&(candidate.file_idx, candidate.row_group));
            let row_value = |field: &Field| -> Value {
                batch
                    .and_then(|batch| batch.lookup(candidate.row, &field.id))
                    .unwrap_or(Value::Null)
            };
            let id = match &plan.id_column {
                IdColumn::Field(field) => match row_value(field) {
                    Value::String(id) => id,
                    // Null or non-string id values fall back to the locator
                    // so a hit always has a stable identity.
                    other => {
                        tracing::debug!(
                            row = candidate.row,
                            value = %other,
                            "id column value unusable; using locator"
                        );
                        locator_id(&source.files[candidate.file_idx].path, candidate.row)
                    }
                },
                IdColumn::Locator => {
                    locator_id(&source.files[candidate.file_idx].path, candidate.row)
                }
            };
            let mut fields = BTreeMap::new();
            for field in &plan.projection {
                fields.insert(field.name.clone(), row_value(field));
            }
            hits.push(SearchHit {
                id,
                score: native_score(source.spec.vector_schema.metric, candidate.score),
                fields,
            });
        }

        Ok(hits)
    }
}

fn locator_id(path: &str, row: usize) -> String {
    format!("{path}#{row}")
}

/// Record the finished query's counters onto its span and log the summary.
fn summarize(span: &tracing::Span, counters: &Counters, took_ms: u64, hits: usize) {
    span.record("took_ms", took_ms);
    span.record("files_total", counters.files_total);
    span.record("files_scanned", counters.files_scanned);
    span.record("row_groups_scanned", counters.row_groups_scanned);
    span.record("rows_scanned", counters.rows_scanned);
    span.record("rows_selected", counters.rows_selected);
    span.record("hits", hits);
    tracing::info!(
        parent: span,
        took_ms,
        files_total = counters.files_total,
        files_scanned = counters.files_scanned,
        row_groups_scanned = counters.row_groups_scanned,
        rows_scanned = counters.rows_scanned,
        rows_selected = counters.rows_selected,
        hits,
        "search completed"
    );
}

/// One data file's position-deleted rows, ascending and deduped: the entries
/// recorded for its metadata URI, gated to delete files written at a higher
/// sequence number than the file's own (Iceberg v2 spec).
fn deleted_rows_for(
    deleted_by_uri: &mut BTreeMap<String, Vec<(i64, usize)>>,
    file: &DataFileInfo,
) -> Vec<usize> {
    deleted_by_uri
        .remove(file.uri.as_str())
        .map(|deletes| {
            let mut rows: Vec<usize> = deletes
                .into_iter()
                .filter(|(sequence, _)| *sequence > file.sequence_number)
                .map(|(_, pos)| pos)
                .collect();
            rows.sort_unstable();
            rows.dedup();
            rows
        })
        .unwrap_or_default()
}

/// Milliseconds since `started`, saturating at `u64::MAX` (centuries of wall
/// clock) instead of truncating the `u128` millisecond count.
fn elapsed_ms(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}
