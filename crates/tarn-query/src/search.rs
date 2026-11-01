//! The search facade: the only type the transport sees (search design §6).
//! Ties planning, file pruning, the morsel pump, the global Top-K merge and
//! the late projection together, and carries the per-query observability
//! counters.

// Durations truncate to u64 ms (far beyond any request timeout) and file
// indices to u32 locators; both bounds exceed what a query can produce.
#![allow(clippy::cast_possible_truncation)]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use serde_json::Value;
use tarn_core::mount::DistanceMetric;
use tarn_core::query::{SearchHit, SearchQuery};
use tokio::task::JoinSet;
use tracing::info_span;

use crate::error::SearchError;
use crate::plan::{self, IdColumn};
use crate::prune::{self, TriBool};
use crate::scan::{
    self, Counters, FileScanner, FileScannerFactory, FileTask, QueryCore, SearchLimits,
};
use crate::source::ScanSource;
use crate::topk::TopK;

/// A search response: native-metric scores (L2 distances are reported as
/// positive, lower-is-better values), hits ordered best first. `returned_hits`
/// is the number of hits in this response (at most `top_k`), not the number of
/// rows that matched the filter.
#[derive(Debug)]
pub struct SearchResponse {
    pub took_ms: u64,
    pub returned_hits: usize,
    pub hits: Vec<SearchHit>,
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
        tracing::debug!(parent: &span, plan_ms = started_plan.elapsed().as_millis() as u64, "planned");

        // File pruning: drop files whose statistics certainly exclude them.
        let mut counters = Counters {
            files_total: source.files.len(),
            ..Counters::default()
        };
        let survivors: Vec<(u32, &tarn_core::data::DataFileInfo)> = source
            .files
            .iter()
            .enumerate()
            .filter(|(_, file)| match &plan.filter {
                Some(filter) => {
                    prune::evaluate_bounds(filter, &file.statistics, file.record_count)
                        != TriBool::False
                }
                None => true,
            })
            .map(|(idx, file)| (idx as u32, file))
            .collect();
        counters.files_scanned = survivors.len();

        // The morsel pump: one task per file, bounded by the task limit.
        let filter = plan.filter.clone().map(Arc::new);
        let filter_columns = plan.filter_columns.clone();
        let mut tasks = JoinSet::new();
        let task_permits = Arc::new(tokio::sync::Semaphore::new(self.limits.max_file_tasks));
        for (file_idx, file) in survivors {
            let Ok(permit) = task_permits.clone().acquire_owned().await else {
                break;
            };
            let scanner = self.factory.open(file).map_err(SearchError::from)?;
            let mut task = FileTask {
                file: file.clone(),
                file_idx,
                scanner,
                filter: filter.clone(),
                filter_columns: filter_columns.clone(),
                query: Arc::clone(&core),
                limits: self.limits,
            };
            tasks.spawn(async move {
                let mut counters = Counters::default();
                let top = scan::scan_file(&mut task, &mut counters).await;
                drop(permit);
                (top, counters)
            });
        }

        let mut top = TopK::new(plan.top_k);
        while let Some(joined) = tasks.join_next().await {
            let (result, task_counters) =
                joined.map_err(|err| SearchError::Internal(format!("scan task failed: {err}")))?;
            counters.merge(&task_counters);
            // Any per-file failure fails the whole query (no partial results
            // for the MVP, search design §6).
            top.merge(&result?);
        }

        let hits = self.project(source, &plan, top).await?;
        let took_ms = started.elapsed().as_millis() as u64;
        span.record("took_ms", took_ms);
        span.record("files_total", counters.files_total);
        span.record("files_scanned", counters.files_scanned);
        span.record("row_groups_scanned", counters.row_groups_scanned);
        span.record("rows_scanned", counters.rows_scanned);
        span.record("rows_selected", counters.rows_selected);
        span.record("hits", hits.len());
        tracing::info!(
            parent: &span,
            took_ms,
            files_total = counters.files_total,
            files_scanned = counters.files_scanned,
            row_groups_scanned = counters.row_groups_scanned,
            rows_scanned = counters.rows_scanned,
            rows_selected = counters.rows_selected,
            hits = hits.len(),
            "search completed"
        );
        Ok(SearchResponse {
            took_ms,
            returned_hits: hits.len(),
            hits,
        })
    }

    /// Late projection (search design §9): fetch id and payload columns for
    /// exactly the surviving k rows, re-reading column chunks per hit group.
    /// Hits stay in the merged Top-K's order: best first, ties by locator.
    async fn project(
        &self,
        source: &ScanSource,
        plan: &crate::plan::SearchPlan,
        top: TopK,
    ) -> Result<Vec<SearchHit>, SearchError> {
        let candidates = top.into_sorted();
        let native_score = |metric: DistanceMetric, score: f32| match metric {
            // The heap sees higher-is-better internally: L2 arrives as
            // negative squared distance and is reported natively as distance.
            DistanceMetric::L2 => -score,
            _ => score,
        };

        // id + requested payload columns, fetched per (file, row group).
        let mut wanted: Vec<String> = plan.projection_columns.clone();
        if let IdColumn::Field(name) = &plan.id_column
            && !wanted.contains(name)
        {
            wanted.push(name.clone());
        }

        let mut by_file: BTreeMap<u32, BTreeMap<u32, Vec<u64>>> = BTreeMap::new();
        for candidate in &candidates {
            by_file
                .entry(candidate.file_idx)
                .or_default()
                .entry(candidate.row_group)
                .or_default()
                .push(candidate.row);
        }

        let mut fetched: BTreeMap<(u32, u32), crate::batch::ProjectionBatch> = BTreeMap::new();
        for (file_idx, row_groups) in &by_file {
            let file = source.files.get(*file_idx as usize).ok_or_else(|| {
                SearchError::Internal(format!("hit locator names unknown file {file_idx}"))
            })?;
            let mut scanner = self.factory.open(file).map_err(SearchError::from)?;
            for (row_group, rows) in row_groups {
                let mut rows = rows.clone();
                rows.sort_unstable();
                rows.dedup();
                if wanted.is_empty() {
                    continue;
                }
                let batch = scanner
                    .fetch_rows(*row_group as usize, &rows, &wanted)
                    .await
                    .map_err(SearchError::from)?;
                fetched.insert((*file_idx, *row_group), batch);
            }
        }

        let mut hits = Vec::with_capacity(candidates.len());
        for candidate in candidates {
            let batch = fetched.get(&(candidate.file_idx, candidate.row_group));
            let row_value = |column: &str| -> Value {
                batch
                    .and_then(|batch| batch.lookup(candidate.row, column))
                    .unwrap_or(Value::Null)
            };
            let id = match &plan.id_column {
                IdColumn::Field(name) => match row_value(name) {
                    Value::String(id) => id,
                    // Null or non-string id values fall back to the locator
                    // so a hit always has a stable identity.
                    other => {
                        tracing::debug!(
                            row = candidate.row,
                            value = %other,
                            "id column value unusable; using locator"
                        );
                        locator_id(
                            &source.files[candidate.file_idx as usize].path,
                            candidate.row,
                        )
                    }
                },
                IdColumn::Locator => locator_id(
                    &source.files[candidate.file_idx as usize].path,
                    candidate.row,
                ),
            };
            let mut fields = BTreeMap::new();
            for column in &plan.projection_columns {
                fields.insert(column.clone(), row_value(column));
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

fn locator_id(path: &str, row: u64) -> String {
    format!("{path}#{row}")
}
