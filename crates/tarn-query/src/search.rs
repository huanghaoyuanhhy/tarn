//! The search facade: the only type the transport sees (search design §6).
//! Ties planning, the access-path choice, file pruning, the morsel pump,
//! the ANN candidate pipeline (§14), the global Top-K merge and the late
//! projection together, and carries the per-query observability counters.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use serde_json::Value;
use tarn_core::data::DataFileInfo;
use tarn_core::mount::DistanceMetric;
use tarn_core::query::{SearchHit, SearchQuery};
use tarn_core::schema::Field;
use tarn_index::config::Metric as IndexMetric;
use tokio::sync::Semaphore;
use tokio::task::JoinSet;
use tracing::info_span;

use crate::ann::{
    self, AnnAbort, AnnCandidate, AnnCounters, IndexSource, PublishedIndex, SegmentJob,
    ValidatedIndex,
};
use crate::ann_cache::AnnMetaCache;
use crate::error::SearchError;
use crate::plan::{self, AccessPlan, BoundQuery, FileRef, PlanReason, SearchPlan};
use crate::prune::{self, PruneDecision};
use crate::scan::{
    self, Counters, FileLayout, FileScanner, FileScannerFactory, FileTask, QueryCore, SearchLimits,
};
use crate::source::ScanSource;
use crate::topk::{Candidate, TopK};
use uuid::Uuid;

/// The path the request actually executed (search design §11): a plan can
/// choose ANN and still complete as a scan — the fallback — and the
/// response must never report an aborted attempt as an ANN success.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Execution {
    Scan,
    Ann,
}

/// A search response: native-metric scores (L2 distances are reported as
/// positive, lower-is-better values), hits ordered best first. `returned_hits`
/// is the number of hits in this response (at most `top_k`), not the number of
/// rows that matched the filter. `counters` and `ann` carry the execution
/// engine's pruning, scan and ANN work; object-store I/O meters live at the
/// service composition layer, which owns the storage handles (search design
/// §11).
#[derive(Debug)]
pub struct SearchResponse {
    pub took_ms: u64,
    pub returned_hits: usize,
    pub hits: Vec<SearchHit>,
    pub counters: Counters,
    pub ann: Option<AnnCounters>,
    /// The access path that produced the response.
    pub execution: Execution,
    /// Why the plan chose that path — or why an executing ANN attempt fell
    /// back (search design §14.6).
    pub plan_reason: PlanReason,
    /// The published generation a completed ANN ran on, or a valid
    /// zero-row generation proved coverage with. `None` for scans with no
    /// usable index involvement.
    pub index_generation: Option<String>,
}

/// The brute-force scan plus ANN executor, generic over the scanner
/// factory and the index-plane read seam so the Parquet adapter and the
/// index-plane adapter plug in without `dyn` dispatch.
pub struct SearchExecutor<F, I> {
    factory: F,
    index_source: I,
    limits: SearchLimits,
    ann_meta_cache: Option<AnnMetaCache>,
}

impl<F, I> SearchExecutor<F, I>
where
    F: FileScannerFactory,
    I: IndexSource + Sync,
{
    #[must_use]
    pub fn new(factory: F, index_source: I) -> Self {
        Self {
            factory,
            index_source,
            limits: SearchLimits::default(),
            ann_meta_cache: None,
        }
    }

    #[must_use]
    pub fn with_limits(factory: F, index_source: I, limits: SearchLimits) -> Self {
        Self {
            factory,
            index_source,
            limits,
            ann_meta_cache: None,
        }
    }

    /// Share a process-wide parsed metadata cache for immutable training
    /// artifacts and TIDX segment catalogs.
    #[must_use]
    pub fn with_ann_meta_cache(mut self, cache: AnnMetaCache) -> Self {
        self.ann_meta_cache = Some(cache);
        self
    }

    /// Execute one search against a resolved view. The view is resolved once
    /// by the caller; execution never re-resolves (search design §4.1), and
    /// `published` is the meta the composition layer read for this request —
    /// an `exact` request arrives as [`PublishedIndex::NotConsulted`].
    ///
    /// # Errors
    /// [`SearchError::InvalidInput`] for plan and dimension failures, the
    /// scan categories for storage and corrupt-metadata failures.
    pub async fn search(
        &self,
        source: &ScanSource,
        query: &SearchQuery,
        published: &PublishedIndex<'_>,
    ) -> Result<SearchResponse, SearchError> {
        let started = Instant::now();
        let span = search_span(source.snapshot_id);

        let started_plan = Instant::now();
        let plan = plan::plan(source, query, published, &self.limits)?;
        let core = Arc::new(QueryCore {
            vector: plan.bound.query.clone(),
            query_sqnorm: crate::distance::sqnorm(&plan.bound.query),
            metric: source.spec.vector_schema.metric,
            top_k: plan.bound.top_k,
        });
        tracing::debug!(parent: &span, plan_ms = elapsed_ms(started_plan), "planned");
        profile_phase("planning", started_plan);

        // Position deletes are read once per request: the supplement scan,
        // the rerank pass and a possible fallback scan all subtract the
        // same rows without re-reading the delete files.
        let deleted = self.load_deleted_rows(source).await?;
        let ctx = RequestContext {
            source,
            bound: &plan.bound,
            core,
            deleted: &deleted,
        };

        let mut counters = Counters {
            files_total: source.files.len(),
            ..Counters::default()
        };
        let outcome = self.execute_plan(&ctx, &plan, &mut counters).await?;

        let started_projection = Instant::now();
        let hits = self
            .project(source, &plan.bound, outcome.top, outcome.scanners)
            .await?;
        profile_phase("projection", started_projection);

        let took_ms = elapsed_ms(started);
        summarize(&span, &counters, took_ms, hits.len(), outcome.execution);
        Ok(SearchResponse {
            took_ms,
            returned_hits: hits.len(),
            hits,
            counters,
            ann: outcome.ann,
            execution: outcome.execution,
            plan_reason: outcome.reason,
            index_generation: outcome.generation,
        })
    }

    /// Execute the chosen access path, handling the one request-level ANN
    /// fallback on index faults (search design §14.6).
    async fn execute_plan(
        &self,
        ctx: &RequestContext<'_>,
        plan: &SearchPlan,
        counters: &mut Counters,
    ) -> Result<ExecutionOutcome<F::Scanner>, SearchError> {
        match &plan.access {
            AccessPlan::Scan { files } => {
                let (top, scanners) = self.run_scan(ctx, files, counters).await?;
                Ok(ExecutionOutcome {
                    top,
                    scanners,
                    execution: Execution::Scan,
                    reason: plan.reason.clone(),
                    generation: None,
                    ann: None,
                })
            }
            AccessPlan::Ann {
                index,
                nprobe,
                candidate_limit,
                scan_files,
            } => {
                let mut ann = AnnCounters {
                    attempted_generation: Some(index.generation.clone()),
                    ..AnnCounters::default()
                };
                let request = AnnRequest {
                    index,
                    nprobe: *nprobe,
                    candidate_limit: *candidate_limit,
                    scan_files,
                };
                match self.run_ann(ctx, &request, counters, &mut ann).await {
                    Ok(outcome) => Ok(ExecutionOutcome {
                        top: outcome.top,
                        scanners: outcome.scanners,
                        execution: Execution::Ann,
                        reason: plan.reason.clone(),
                        generation: Some(index.generation.clone()),
                        ann: Some(ann),
                    }),
                    // The fallback reuses the bound query, the fixed view and
                    // every already-accumulated counter; only the ANN attempt's
                    // own work is discarded (search design §14.6).
                    Err(AnnAbort::Fatal(err)) => Err(err),
                    Err(AnnAbort::Fallback(detail)) => {
                        let (top, scanners) = self
                            .run_scan(ctx, &plan::all_file_refs(ctx.source), counters)
                            .await?;
                        Ok(ExecutionOutcome {
                            top,
                            scanners,
                            execution: Execution::Scan,
                            reason: PlanReason::AnnFallback(detail),
                            generation: None,
                            ann: Some(ann),
                        })
                    }
                }
            }
        }
    }

    /// Read every position-delete file once and index its rows by data-file
    /// index, keeping only delete files written at a higher sequence number
    /// than the target data file (Iceberg v2 spec).
    ///
    /// # Errors
    /// Scan failures of the delete files fail the whole query.
    async fn load_deleted_rows(
        &self,
        source: &ScanSource,
    ) -> Result<BTreeMap<usize, Vec<usize>>, SearchError> {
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
        Ok(deleted_rows_by_file(source, &deleted_by_uri))
    }

    /// The scan path: statistical file pruning over the plan's files, then
    /// the morsel pump — one task per file, bounded by the task limit.
    async fn run_scan(
        &self,
        ctx: &RequestContext<'_>,
        files: &[FileRef],
        counters: &mut Counters,
    ) -> Result<(TopK, BTreeMap<usize, F::Scanner>), SearchError> {
        let source = ctx.source;
        let bound = ctx.bound;
        // File pruning: drop files whose statistics certainly exclude them.
        let survivors: Vec<(usize, &DataFileInfo)> = files
            .iter()
            .filter(|reference| {
                let file = &source.files[reference.file_idx];
                match &bound.filter {
                    Some(filter) => {
                        prune::evaluate_bounds(
                            filter,
                            &bound.filter_fields,
                            &file.statistics,
                            file.record_count,
                        ) == PruneDecision::Scan
                    }
                    None => true,
                }
            })
            .map(|reference| (reference.file_idx, &source.files[reference.file_idx]))
            .collect();
        counters.files_scanned += survivors.len();

        let mut tasks = JoinSet::new();
        let task_permits = Arc::new(Semaphore::new(self.limits.max_file_tasks));
        for (file_idx, file) in survivors {
            let Ok(permit) = task_permits.clone().acquire_owned().await else {
                break;
            };
            let scanner = self.factory.open(file).map_err(SearchError::from)?;
            let mut task = FileTask {
                file: file.clone(),
                file_idx,
                scanner,
                filter: bound.filter.clone(),
                filter_fields: Arc::clone(&bound.filter_fields),
                query: Arc::clone(&ctx.core),
                limits: self.limits,
                deleted_rows: ctx.deleted.get(&file_idx).cloned().unwrap_or_default(),
            };
            tasks.spawn(async move {
                let mut counters = Counters::default();
                let top = scan::scan_file(&mut task, &mut counters).await;
                task.scanner.finish_scan();
                drop(permit);
                (top, counters, file_idx, task.scanner)
            });
        }

        let mut top = TopK::new(bound.top_k);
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
        Ok((top, scanners))
    }

    /// The ANN path (search design §14): load the shared training, select
    /// the global probe clusters, score the routed segments' chunks into
    /// per-segment bounded candidate sets, then re-score the candidates
    /// with their captured refine blocks while the declared supplement files
    /// scan exactly — all into one global Top-K.
    ///
    /// Index faults abort the attempt once (`AnnAbort::Fallback`): the
    /// caller discards every result of this function — candidates, rerank
    /// scores and completed supplement scans alike — and rescans. Source
    /// faults are fatal.
    #[allow(clippy::too_many_lines)] // one execution contract, walked in phases
    async fn run_ann(
        &self,
        ctx: &RequestContext<'_>,
        request: &AnnRequest<'_>,
        counters: &mut Counters,
        ann: &mut AnnCounters,
    ) -> Result<AnnOutcome<F::Scanner>, AnnAbort> {
        let source = ctx.source;
        let bound = ctx.bound;
        let core = &ctx.core;
        let deleted = ctx.deleted;
        let index = request.index;
        let nprobe = request.nprobe;
        let candidate_limit = request.candidate_limit;
        let scan_files = request.scan_files;
        if bound.filter.is_some() {
            // The planner never routes a filtered request to ANN (rule 5);
            // reaching this means a rule regressed.
            return Err(AnnAbort::Fatal(SearchError::Internal(
                "an ann plan cannot carry a scalar filter".to_owned(),
            )));
        }

        // Shared training artifact: identity, length, checksum, field,
        // dimension, metric and normalization all bind (search design §14.2).
        let started_training = Instant::now();
        let training = ann::load_training(
            &self.index_source,
            index,
            source,
            self.ann_meta_cache.as_ref(),
        )
        .await
        .map_err(AnnAbort::Fallback)?;
        profile_phase("training", started_training);
        let started_routing = Instant::now();
        // The frozen numeric path: preprocess under the metric contract,
        // rotate with the artifact's own matrix (search design §14.2).
        let preprocessed = ann::preprocess_query(source.spec.vector_schema.metric, &bound.query)
            .map_err(|err| {
                // The planner routes cosine zero-norm queries to Scan;
                // only a planner bug reaches here.
                AnnAbort::Fatal(SearchError::Internal(format!(
                    "query preprocessing failed after planning: {}",
                    err.message()
                )))
            })?;
        let rotated = Arc::new(tarn_index::preprocess::rotate(
            training.rotation(),
            &preprocessed,
            usize::try_from(training.dimension()).map_err(|_| {
                AnnAbort::Fatal(SearchError::Internal("dimension overflow".to_owned()))
            })?,
        ));
        let selected =
            ann::select_clusters(&training, &rotated, nprobe).map_err(AnnAbort::Fallback)?;
        let generation = Uuid::parse_str(&index.generation)
            .map_err(|_| AnnAbort::Fallback("index generation is not a UUID".to_owned()))?;

        // Route the selected clusters to their owning partitions; declared
        // empty partitions open no segment (TIDX design §8.4).
        let mut by_ordinal: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for cluster in &selected {
            let ordinal = index.routing.ordinal(*cluster);
            if index.empty_ordinals.contains(&ordinal) {
                continue;
            }
            by_ordinal.entry(ordinal).or_default().push(*cluster);
        }

        let uri_to_idx: Arc<BTreeMap<String, usize>> = Arc::new(
            source
                .files
                .iter()
                .enumerate()
                .map(|(file_idx, file)| (file.uri.clone(), file_idx))
                .collect(),
        );
        let metric = ann::index_metric(source.spec.vector_schema.metric);
        let normalization = match source.spec.vector_schema.metric {
            DistanceMetric::Cosine => tarn_index::config::Normalization::UnitL2,
            DistanceMetric::L2 | DistanceMetric::Ip => tarn_index::config::Normalization::None,
        };
        let read_limits = tarn_index::tidx::reader::ReadLimits::default();
        profile_phase("routing", started_routing);
        let started_segments = Instant::now();

        // Phase A: one task per participating segment, bounded by the task
        // limit. A first fault stops spawning, drops the JoinSet (aborting
        // any running task) and aborts the attempt once.
        let mut tasks: JoinSet<SegmentTaskResult> = JoinSet::new();
        let task_permits = Arc::new(Semaphore::new(self.limits.max_file_tasks));
        let mut fault: Option<AnnAbort> = None;
        for (ordinal, clusters) in &by_ordinal {
            let Some(segment) = index
                .segments
                .iter()
                .find(|segment| segment.ordinal == *ordinal)
            else {
                // A selected cluster's partition with no published segment
                // is a missing mapping — an index fault.
                fault = Some(AnnAbort::Fallback(format!(
                    "ordinal {ordinal} has no published segment"
                )));
                break;
            };
            let Ok(permit) = task_permits.clone().acquire_owned().await else {
                fault = Some(AnnAbort::Fallback("task limiter closed".to_owned()));
                break;
            };
            let job = SegmentJob {
                ordinal: *ordinal,
                segment_id: segment.segment_id,
                object_key: segment.object_key.clone(),
                file_len: segment.file_len,
                clusters: clusters.clone(),
            };
            let expected = tarn_index::tidx::reader::SegmentIdentity {
                file_len: job.file_len,
                index_generation: tarn_index::identity::IndexGeneration::from_uuid(generation),
                segment_id: tarn_index::identity::SegmentId::from_uuid(job.segment_id),
            };
            let referenced: Arc<BTreeMap<String, String>> = Arc::new(
                segment
                    .referenced_files
                    .iter()
                    .map(|&file_idx| {
                        let uri = source.files[file_idx].uri.clone();
                        (uri.clone(), uri)
                    })
                    .collect(),
            );
            let index_source = self.index_source.clone();
            let ann_meta_cache = self.ann_meta_cache.clone();
            let training = Arc::clone(&training);
            let rotated = Arc::clone(&rotated);
            let uri_to_idx = Arc::clone(&uri_to_idx);
            let routing = index.routing;
            let ordinal = *ordinal;
            tasks.spawn(async move {
                let result = ann::score_segment(
                    &index_source,
                    &job,
                    &expected,
                    &rotated,
                    metric,
                    normalization,
                    &training,
                    routing,
                    &referenced,
                    &uri_to_idx,
                    candidate_limit,
                    &read_limits,
                    ann_meta_cache.as_ref(),
                )
                .await;
                drop(permit);
                (ordinal, result)
            });
        }

        // Join the generation phase; candidates accumulate in memory only,
        // so dropping them on a fault is enough to discard the phase
        // (search design §14.6). The JoinSet drop below aborts any task
        // still running before the fallback or the error surfaces.
        let mut candidates: Vec<AnnCandidate> = Vec::new();
        while let Some(joined) = tasks.join_next().await {
            match joined {
                Ok((_ordinal, Ok((segment_candidates, progress)))) => {
                    ann.merge(&progress);
                    candidates.extend(segment_candidates);
                }
                Ok((ordinal, Err(detail))) => {
                    fault = Some(AnnAbort::Fallback(format!("segment {ordinal}: {detail}")));
                    break;
                }
                Err(join_err) => {
                    fault = Some(AnnAbort::Fatal(SearchError::Internal(format!(
                        "index segment task failed: {join_err}"
                    ))));
                    break;
                }
            }
        }
        drop(tasks);
        drop(task_permits);
        if let Some(fault) = fault {
            return Err(fault);
        }
        profile_phase("segments", started_segments);
        let started_rerank = Instant::now();

        // Phase B: the declared supplement files scan exactly while the
        // index candidates are re-scored with their refine codes — one
        // metadata read per candidate file places the row groups, then the
        // rescoring itself is CPU-only over the captured refine blocks (search
        // design §14.5). No candidate touches the source files.
        let mut phase_b = JoinSet::new();
        let task_permits = Arc::new(Semaphore::new(self.limits.max_file_tasks));
        // Supplement scan over the same snapshot's unindexed files, with
        // the scan path's own statistical pruning.
        let supplement: Vec<(usize, &DataFileInfo)> = scan_files
            .iter()
            .filter(|reference| {
                let file = &source.files[reference.file_idx];
                match &bound.filter {
                    Some(filter) => {
                        prune::evaluate_bounds(
                            filter,
                            &bound.filter_fields,
                            &file.statistics,
                            file.record_count,
                        ) == PruneDecision::Scan
                    }
                    None => true,
                }
            })
            .map(|reference| (reference.file_idx, &source.files[reference.file_idx]))
            .collect();
        counters.files_scanned += supplement.len();
        ann.supplement_files = supplement.len();

        for (file_idx, file) in supplement {
            let Ok(permit) = task_permits.clone().acquire_owned().await else {
                break;
            };
            let scanner = self.factory.open(file).map_err(AnnAbort::from)?;
            let mut task = FileTask {
                file: file.clone(),
                file_idx,
                scanner,
                filter: bound.filter.clone(),
                filter_fields: Arc::clone(&bound.filter_fields),
                query: Arc::clone(core),
                limits: self.limits,
                deleted_rows: deleted.get(&file_idx).cloned().unwrap_or_default(),
            };
            phase_b.spawn(async move {
                let mut counters = Counters::default();
                let top = scan::scan_file(&mut task, &mut counters).await;
                task.scanner.finish_scan();
                drop(permit);
                (top, counters, file_idx, task.scanner)
            });
        }

        // Refine rerank: group the candidates by file, resolve their row
        // groups from the file's layout for the late projection, then
        // re-score with the refine estimator under each candidate's own
        // cluster context. Index faults abort the attempt; source faults
        // are fatal.
        let mut by_file: BTreeMap<usize, Vec<AnnCandidate>> = BTreeMap::new();
        for candidate in candidates {
            by_file
                .entry(candidate.file_idx)
                .or_default()
                .push(candidate);
        }
        let mut top = TopK::new(bound.top_k);
        let mut reranked_rows = 0usize;
        let mut reranked_groups = 0usize;
        let mut prepared_queries: BTreeMap<u32, tarn_index::rabitq::PreparedQuery> =
            BTreeMap::new();
        for (file_idx, mut candidates) in by_file {
            candidates.sort_by_key(|candidate| candidate.row);
            candidates.dedup_by_key(|candidate| candidate.row);
            let rows: Vec<usize> = candidates.iter().map(|candidate| candidate.row).collect();
            let file = &source.files[file_idx];
            let mut grouper = self.factory.open(file).map_err(AnnAbort::from)?;
            let layout = grouper.metadata().await.map_err(AnnAbort::from)?;
            let groups =
                group_rows_by_row_group(&layout, &file.path, &rows).map_err(AnnAbort::Fatal)?;
            reranked_groups += groups.len();
            drop(grouper);
            let mut group_of: BTreeMap<usize, usize> = BTreeMap::new();
            for (row_group, group_rows) in &groups {
                for &row in group_rows {
                    group_of.insert(row, *row_group);
                }
            }
            for candidate in &candidates {
                // Position-deleted rows never reach the Top-K, whether the
                // index encoded them before the delete applied or not.
                if deleted
                    .get(&file_idx)
                    .is_some_and(|rows| rows.binary_search(&candidate.row).is_ok())
                {
                    continue;
                }
                let Some(&row_group) = group_of.get(&candidate.row) else {
                    return Err(AnnAbort::Fatal(SearchError::Internal(format!(
                        "candidate row {} is missing from data file `{}`'s row-group layout",
                        candidate.row, file.path
                    ))));
                };
                let prepared = match prepared_queries.entry(candidate.global_cluster) {
                    std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                    std::collections::btree_map::Entry::Vacant(entry) => {
                        let quantizer = training
                            .quantizer(candidate.global_cluster)
                            .map_err(|err| AnnAbort::Fallback(err.to_string()))?;
                        let query = quantizer
                            .prepare_query(&rotated)
                            .map_err(|err| AnnAbort::Fallback(err.to_string()))?;
                        entry.insert(query)
                    }
                };
                let estimate = match prepared
                    .estimate_sq8_code(&candidate.refine.code, candidate.refine.scale)
                {
                    Ok(estimate) => estimate,
                    // An overflowing estimate is one row's approximation
                    // failing, not index corruption: the row leaves the
                    // candidate set.
                    Err(tarn_index::rabitq::RabitqError::NumericOverflow) => continue,
                    Err(err) => {
                        return Err(AnnAbort::Fallback(format!("refine rerank: {err}")));
                    }
                };
                if !estimate.is_finite() {
                    continue;
                }
                // The heap's internal score is higher-is-better: the L2
                // estimate is a squared distance, so it enters negated.
                let score = match metric {
                    IndexMetric::SquaredL2 => -estimate,
                    IndexMetric::InnerProduct => estimate,
                };
                top.offer(Candidate {
                    score,
                    file_idx,
                    row_group,
                    row: candidate.row,
                });
            }
            reranked_rows += candidates.len();
        }
        ann.rerank_rows += reranked_rows;
        ann.rerank_row_groups += reranked_groups;

        // Join phase B: supplement results merge into the global Top-K; a
        // source fault terminates the request (search design §14.6), with
        // the JoinSet drop aborting the other tasks.
        let mut scanners: BTreeMap<usize, F::Scanner> = BTreeMap::new();
        while let Some(joined) = phase_b.join_next().await {
            let (result, task_counters, file_idx, scanner) = joined.map_err(|err| {
                AnnAbort::Fatal(SearchError::Internal(format!(
                    "ann phase task failed: {err}"
                )))
            })?;
            counters.merge(&task_counters);
            top.merge(&result.map_err(AnnAbort::Fatal)?);
            scanners.insert(file_idx, scanner);
            let live = top.file_indices();
            scanners.retain(|file_idx, _| live.contains(file_idx));
        }
        profile_phase("rerank", started_rerank);
        Ok(AnnOutcome { top, scanners })
    }

    /// Late projection (search design §9): fetch id and payload columns for
    /// exactly the surviving k rows, re-reading column chunks per hit group
    /// through the scanners the pump handed back (footer cached, no re-open).
    /// Hits stay in the merged Top-K's order: best first, ties by locator.
    async fn project(
        &self,
        source: &ScanSource,
        bound: &BoundQuery,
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
        let mut wanted: Vec<Field> = bound.projection.clone();
        if let plan::IdColumn::Field(field) = &bound.id_column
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
                // A hit file that was scanned (or supplemented) hands its
                // scanner back with the footer already parsed; a refine-rerank
                // hit file never opened a scanner, so the fallback opens one
                // here and keeps the projection independent of pump
                // bookkeeping.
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
            let id = match &bound.id_column {
                plan::IdColumn::Field(field) => match row_value(field) {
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
                plan::IdColumn::Locator => {
                    locator_id(&source.files[candidate.file_idx].path, candidate.row)
                }
            };
            let mut fields = BTreeMap::new();
            for field in &bound.projection {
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

/// Read-only request state shared across scan, ANN and fallback execution.
struct RequestContext<'a> {
    source: &'a ScanSource,
    bound: &'a BoundQuery,
    core: Arc<QueryCore>,
    deleted: &'a BTreeMap<usize, Vec<usize>>,
}

/// The ANN-specific plan parameters handed to [`SearchExecutor::run_ann`].
struct AnnRequest<'a> {
    index: &'a ValidatedIndex,
    nprobe: usize,
    candidate_limit: usize,
    scan_files: &'a [FileRef],
}

/// The unified outcome of executing a [`SearchPlan`] (scan, ANN, or ANN
/// fallback), ready for late projection and response assembly.
struct ExecutionOutcome<S> {
    top: TopK,
    scanners: BTreeMap<usize, S>,
    execution: Execution,
    reason: PlanReason,
    generation: Option<String>,
    ann: Option<AnnCounters>,
}

/// The ANN phase's output: the merged global Top-K and the scanners the
/// hit files' tasks handed back.
struct AnnOutcome<S> {
    top: TopK,
    scanners: BTreeMap<usize, S>,
}

/// One phase-A segment task's result: the ordinal plus either the
/// segment's candidates and progress, or the index-fault detail.
type SegmentTaskResult = (
    u32,
    Result<(Vec<AnnCandidate>, ann::SegmentProgress), String>,
);

/// Place candidate rows into their row groups from the file's layout:
/// groups tile the file in order, so a cumulative walk assigns every row.
///
/// # Errors
/// A candidate row beyond the file's declared layout — the locator's file
/// changed under the fixed snapshot, which cannot happen for immutable
/// files and means corruption.
fn group_rows_by_row_group(
    layout: &FileLayout,
    key: &str,
    rows: &[usize],
) -> Result<BTreeMap<usize, Vec<usize>>, SearchError> {
    let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut start = 0usize;
    let mut cursor = 0usize;
    for (row_group, group) in layout.row_groups.iter().enumerate() {
        let end = start.saturating_add(group.num_rows);
        while cursor < rows.len() && rows[cursor] < end {
            groups.entry(row_group).or_default().push(rows[cursor]);
            cursor += 1;
        }
        start = end;
        if cursor >= rows.len() {
            break;
        }
    }
    if cursor < rows.len() {
        return Err(SearchError::Internal(format!(
            "candidate row {} lies outside data file `{}`'s row-group layout",
            rows[cursor], key
        )));
    }
    Ok(groups)
}

/// Every file's position-deleted rows, ascending and deduped, gated to
/// delete files written at a higher sequence number than the file's own
/// (Iceberg v2 spec). Computed once per request so the supplement scan,
/// the rerank pass and a fallback scan share one read of the delete files.
fn deleted_rows_by_file(
    source: &ScanSource,
    deleted_by_uri: &BTreeMap<String, Vec<(i64, usize)>>,
) -> BTreeMap<usize, Vec<usize>> {
    source
        .files
        .iter()
        .enumerate()
        .map(|(file_idx, file)| {
            let mut rows: Vec<usize> = deleted_by_uri
                .get(file.uri.as_str())
                .into_iter()
                .flatten()
                .filter(|(sequence, _)| *sequence > file.sequence_number)
                .map(|(_, pos)| *pos)
                .collect();
            rows.sort_unstable();
            rows.dedup();
            (file_idx, rows)
        })
        .collect()
}

fn locator_id(path: &str, row: usize) -> String {
    format!("{path}#{row}")
}

/// Opt-in wall-clock phases for offline profiling. Segment/rerank values
/// include their parallel work and waits; they are not sums of task times.
fn profile_phase(phase: &'static str, started: Instant) {
    tracing::debug!(
        target: "tarn::ann_profile",
        phase,
        elapsed_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
        "search phase completed"
    );
}

/// Create the request-level tracing span with empty summary slots filled in
/// by [`summarize`] once execution finishes.
fn search_span(snapshot_id: Option<i64>) -> tracing::Span {
    info_span!(
        "search",
        snapshot_id,
        took_ms = tracing::field::Empty,
        execution = tracing::field::Empty,
        files_total = tracing::field::Empty,
        files_scanned = tracing::field::Empty,
        row_groups_scanned = tracing::field::Empty,
        rows_scanned = tracing::field::Empty,
        rows_selected = tracing::field::Empty,
        hits = tracing::field::Empty,
    )
}

/// Record the finished query's counters onto its span and log the summary.
fn summarize(
    span: &tracing::Span,
    counters: &Counters,
    took_ms: u64,
    hits: usize,
    execution: Execution,
) {
    span.record("took_ms", took_ms);
    span.record(
        "execution",
        if execution == Execution::Ann {
            "ann"
        } else {
            "scan"
        },
    );
    span.record("files_total", counters.files_total);
    span.record("files_scanned", counters.files_scanned);
    span.record("row_groups_scanned", counters.row_groups_scanned);
    span.record("rows_scanned", counters.rows_scanned);
    span.record("rows_selected", counters.rows_selected);
    span.record("hits", hits);
    tracing::info!(
        parent: span,
        took_ms,
        execution = if execution == Execution::Ann { "ann" } else { "scan" },
        files_total = counters.files_total,
        files_scanned = counters.files_scanned,
        row_groups_scanned = counters.row_groups_scanned,
        rows_scanned = counters.rows_scanned,
        rows_selected = counters.rows_selected,
        hits,
        "search completed"
    );
}

/// Milliseconds since `started`, saturating at `u64::MAX` (centuries of wall
/// clock) instead of truncating the `u128` millisecond count.
fn elapsed_ms(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}
