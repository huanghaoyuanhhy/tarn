//! Stage 2 — Map: fixed task assignment, the one full scan over the pinned
//! inputs, bounded spill persistence, and per-task completion records (index
//! build design §3 Stage 2, §7).
//!
//! The assignment divides the plan's pinned files into disjoint whole-file
//! tasks and is frozen as its own durable record before any dispatch; a
//! resumed build reuses the persisted assignment and never re-partitions.
//! Each attempt owns immutable spill keys derived from
//! (plan, task, attempt, ordinal, part). A worker uploads every finished
//! part (atomic `create_new`) before its completion record and only then
//! reports success — the §3 worker persistence order.
//!
//! Memory stays bounded by construction: encoded records buffer under a
//! global cap and drain into per-ordinal spill parts that rotate at a byte
//! budget, so neither a whole task nor a whole partition is ever held in
//! memory, and the upload semaphore applies backpressure to the scan. There
//! is no local temporary disk in this release: a part exists either as a
//! bounded in-memory writer or as a durable uploaded object.
//!
//! Visibility semantics are the scan path's, not a fork: position deletes
//! match by metadata URI and sequence number, NULL vectors are
//! non-searchable, wrong dimensions fail the attempt explicitly. Value-level
//! unencodables the scan path tolerates (non-finite coordinates, zero-norm
//! vectors under cosine) trigger whole-file fallback: the file's already
//! encoded records stay in the mixed spill, and the accepted manifest — not
//! the spill bytes — decides which files' records may enter Reduce. Read
//! errors, corrupt files and unsupported source semantics fail the attempt;
//! they never masquerade as a scan fallback or a successful empty file.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tarn_core::data::{DataFileInfo, DeleteFileInfo, FileStatistics, PositionDelete};
use tarn_format_parquet::ParquetScannerFactory;
use tarn_index::identity::{
    GlobalClusterId, IndexGeneration, InputFileId, PhysicalRowOffset, PlanId, SegmentOrdinal,
    TrainingId,
};
use tarn_index::rabitq::RaBitQ;
use tarn_index::routing::ClusterRouting;
use tarn_index::spill::{
    InputFile as SpillInputFile, MIN_HEADER_LEN, SpillBinding, SpillIdentity, SpillLimits,
    SpillReader, SpillRecord, SpillWriter, TRAILER_LEN, record_len,
};
use tarn_query::batch::ScanColumns;
use tarn_query::scan::{ByteLimiter, FileScanner, FileScannerFactory};
use tarn_storage::opendal::ObjectStore;
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

use crate::plan::{BuildPlanRecord, PlanInputFile, staging_prefix};
use crate::sampling::deleted_rows_for;
use crate::stage::{StageCheckpoint, StageStop, unix_now};
use tarn_index::preprocess::rotate;

/// Assignment-record schema version. Changing the layout changes the version.
pub const MAP_ASSIGNMENT_SCHEMA_VERSION: u32 = 1;
/// Map completion-record schema version. Changing the layout changes the
/// version.
pub const MAP_RECORD_SCHEMA_VERSION: u32 = 1;
/// The frozen assignment rule of this release: contiguous ranges of
/// `input_file_id`-ordered whole files, at most `files_per_task` per task.
pub const MAP_ASSIGNMENT_RULE: &str = "WHOLE_FILE_CONTIGUOUS_V1";

/// Object key of one build's frozen Map task assignment.
#[must_use]
pub fn map_assignment_key(tenant: &str, index_id: &str, plan_id: &str) -> String {
    format!(
        "{}map-assignment.json",
        staging_prefix(tenant, index_id, plan_id)
    )
}

/// Prefix holding one Map task's per-attempt completion records.
#[must_use]
pub fn map_results_prefix(tenant: &str, index_id: &str, plan_id: &str, task_id: u32) -> String {
    format!(
        "{}map-results/{task_id}/",
        staging_prefix(tenant, index_id, plan_id)
    )
}

/// Object key of one Map attempt's completion record. The (task, attempt)
/// pair is the identity: retries never overwrite another attempt's record.
#[must_use]
pub fn map_record_key(
    tenant: &str,
    index_id: &str,
    plan_id: &str,
    task_id: u32,
    attempt: u32,
) -> String {
    format!(
        "{}map-results/{task_id}/{attempt}.json",
        staging_prefix(tenant, index_id, plan_id)
    )
}

/// Object key of one spill part. Every identity field is part of the key, so
/// two attempts never share an object and a finished part is immutable by
/// construction (`create_new`). Deterministic names keep a retried attempt
/// idempotent: the same (task, attempt, part) rewrites the same key.
#[must_use]
pub fn spill_part_key(
    tenant: &str,
    index_id: &str,
    plan_id: &str,
    task_id: u32,
    attempt_id: u32,
    target_ordinal: u32,
    part_id: u32,
) -> String {
    format!(
        "{}seg_{target_ordinal}/from_task_{task_id}_{attempt_id}_{part_id}.spill",
        staging_prefix(tenant, index_id, plan_id)
    )
}

/// The fixed byte size of a `usize`-typed format constant as `u64`.
fn bytes_of(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

/// The Map-stage resource knobs. Like the sampling budgets, these are
/// driver-level runtime knobs, not plan fields: the plan pins inputs, the
/// budgets bound the resources one run spends processing them.
#[derive(Clone, Debug)]
pub struct MapBudget {
    /// Global cap on records buffered across all segment ordinals before a
    /// drain; bounds encoder memory independently of `S`.
    pub max_buffered_records: usize,
    /// Spill-part byte budget: a part rotates once its bytes (header,
    /// records, trailer) would exceed it.
    pub max_part_bytes: u64,
    /// Concurrent spill-part uploads; the scan blocks on a free permit, so
    /// this bounds in-flight encoded bytes and applies backpressure.
    pub max_inflight_uploads: usize,
    /// In-flight decoded chunk bytes per worker (the scanner's byte
    /// limiter capacity); bounds one scan batch's decode buffers.
    pub max_inflight_decode_bytes: usize,
    /// One authoritative revision check per this many scanned row groups,
    /// plus a cheap cancellation probe per group.
    pub check_every_row_groups: u32,
}

impl Default for MapBudget {
    fn default() -> Self {
        Self {
            max_buffered_records: 65_536,
            max_part_bytes: 128 * 1024 * 1024,
            max_inflight_uploads: 4,
            max_inflight_decode_bytes: 64 * 1024 * 1024,
            check_every_row_groups: 4,
        }
    }
}

impl MapBudget {
    /// Validate the budgets against the plan's dimension before any I/O.
    ///
    /// # Errors
    /// A description of the invalid parameter.
    pub fn validate(&self, dimension: u32) -> Result<(), String> {
        if self.max_buffered_records == 0 {
            return Err("max_buffered_records must be positive".to_owned());
        }
        if self.max_inflight_uploads == 0 {
            return Err("max_inflight_uploads must be positive".to_owned());
        }
        if self.max_inflight_decode_bytes == 0 {
            return Err("max_inflight_decode_bytes must be positive".to_owned());
        }
        if self.check_every_row_groups == 0 {
            return Err("check_every_row_groups must be positive".to_owned());
        }
        let smallest_part =
            bytes_of(MIN_HEADER_LEN) + u64::from(record_len(dimension)) + bytes_of(TRAILER_LEN);
        if self.max_part_bytes < smallest_part {
            return Err(format!(
                "max_part_bytes ({}) cannot hold one spill header, one {dimension}-dimensional \
                 record and the trailer ({smallest_part} bytes)",
                self.max_part_bytes
            ));
        }
        Ok(())
    }
}

/// One task's frozen slice of the assignment: a nonempty set of whole input
/// files, named by their plan-stable ids, ascending.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct MapTaskAssignment {
    pub task_id: u32,
    pub input_file_ids: Vec<u32>,
}

/// The frozen Map task assignment (design §3 Stage 0, §7): a durable record
/// of its own, persisted once before any dispatch. Recovery reuses it and
/// never re-partitions the input.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct MapAssignment {
    pub schema_version: u32,
    pub index_id: String,
    pub plan_id: String,
    pub index_generation: String,
    pub rule: String,
    /// The packing width the initial freeze used, recorded so the rule is
    /// auditable from the object alone.
    pub files_per_task: u32,
    pub tasks: Vec<MapTaskAssignment>,
}

impl MapAssignment {
    /// Compute the assignment under [`MAP_ASSIGNMENT_RULE`]: files in
    /// `input_file_id` order split into contiguous chunks of at most
    /// `files_per_task`. A pure function of the plan and the packing width,
    /// so the same inputs always freeze the same assignment.
    ///
    /// # Panics
    /// Only if the plan pins more files than `u32::MAX` can number, which
    /// no valid plan can: plan validation caps the pinned file count.
    #[must_use]
    pub fn compute(plan: &BuildPlanRecord, files_per_task: u32) -> Self {
        let files_per_task = files_per_task.max(1);
        let mut tasks = Vec::new();
        for (task_id, chunk) in plan.input_files.chunks(files_per_task as usize).enumerate() {
            tasks.push(MapTaskAssignment {
                task_id: u32::try_from(task_id).expect("task count below u32::MAX"),
                input_file_ids: chunk.iter().map(|file| file.input_file_id).collect(),
            });
        }
        Self {
            schema_version: MAP_ASSIGNMENT_SCHEMA_VERSION,
            index_id: plan.index_id.clone(),
            plan_id: plan.plan_id.clone(),
            index_generation: plan.index_generation.clone(),
            rule: MAP_ASSIGNMENT_RULE.to_owned(),
            files_per_task,
            tasks,
        }
    }

    /// Structural validation against the plan: identity, rule, and a
    /// disjoint exhaustive covering of the pinned files by whole-file tasks.
    ///
    /// # Errors
    /// A description of the first violated invariant.
    #[allow(clippy::too_many_lines)] // one invariant table, walked once
    pub fn validate(&self, plan: &BuildPlanRecord) -> Result<(), String> {
        if self.schema_version != MAP_ASSIGNMENT_SCHEMA_VERSION {
            return Err(format!(
                "assignment schema version {} is not supported",
                self.schema_version
            ));
        }
        for (field, stored, expected) in [
            ("index_id", &self.index_id, &plan.index_id),
            ("plan_id", &self.plan_id, &plan.plan_id),
            (
                "index_generation",
                &self.index_generation,
                &plan.index_generation,
            ),
        ] {
            if stored != expected {
                return Err(format!(
                    "assignment claims {field} `{stored}` but the plan pins `{expected}`"
                ));
            }
        }
        if self.rule != MAP_ASSIGNMENT_RULE {
            return Err(format!(
                "assignment rule `{}` is not {MAP_ASSIGNMENT_RULE}",
                self.rule
            ));
        }
        if self.files_per_task == 0 {
            return Err("files_per_task must be positive".to_owned());
        }
        let assigned: BTreeSet<u32> = self
            .tasks
            .iter()
            .flat_map(|task| task.input_file_ids.iter().copied())
            .collect();
        let planned: BTreeSet<u32> = plan
            .input_files
            .iter()
            .map(|file| file.input_file_id)
            .collect();
        if assigned != planned {
            return Err("assignment does not cover exactly the plan's input files".to_owned());
        }
        for (index, task) in self.tasks.iter().enumerate() {
            let expected =
                u32::try_from(index).map_err(|_| "task count overflows u32".to_owned())?;
            if task.task_id != expected {
                return Err("task ids are not exactly 0..m".to_owned());
            }
            if task.input_file_ids.is_empty() {
                return Err("every task must own at least one file".to_owned());
            }
            if task.input_file_ids.len() > self.files_per_task as usize {
                return Err("a task owns more files than files_per_task".to_owned());
            }
            let mut ids = task.input_file_ids.clone();
            ids.sort_unstable();
            ids.dedup();
            if ids.len() != task.input_file_ids.len() {
                return Err("a task owns a file more than once".to_owned());
            }
            if ids != task.input_file_ids {
                return Err("a task's file ids are not ascending".to_owned());
            }
        }
        Ok(())
    }
}

/// One assigned file's decision: fully indexed into the spills, or excluded
/// from Reduce by whole-file fallback. A fallback file's already encoded
/// records stay in the mixed spill; `indexed_rows` counts only the rows a
/// Reduce pass will actually accept from this file.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct MapFileDecision {
    pub input_file_id: u32,
    pub indexed: bool,
    /// Rows encoded for an indexed file; always 0 for a fallback file.
    pub indexed_rows: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback_reason: Option<String>,
}

/// One finished, uploaded spill part as the task result records it.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SpillDescriptor {
    pub key: String,
    pub target_ordinal: u32,
    pub part_id: u32,
    pub record_count: u32,
    pub crc32c: u32,
    pub length: u64,
}

/// The actual frozen routing one attempt encoded against.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct MapRouting {
    pub num_clusters: u32,
    pub num_segments: u32,
}

/// One Map attempt's completion record — the durable "this task succeeded"
/// marker. Persisted after every spill part it names, under
/// [`map_record_key`]. Until this object exists the attempt never happened,
/// whatever parts it uploaded; after it exists, the driver verifies every
/// named part against durable truth before accepting it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MapTaskRecord {
    pub schema_version: u32,
    pub index_id: String,
    pub plan_id: String,
    pub index_generation: String,
    pub task_id: u32,
    pub attempt: u32,
    /// The frozen training artifact this attempt encoded with.
    pub training_id: String,
    pub routing: MapRouting,
    /// Every assigned file's decision, ascending by `input_file_id`.
    pub files: Vec<MapFileDecision>,
    pub spills: Vec<SpillDescriptor>,
    /// Segment ordinals in `[0, S)` this task contributed no records to,
    /// declared explicitly: a task without a descriptor *or* an explicit
    /// empty declaration is incomplete, not implicitly empty (design §3).
    pub empty_ordinals: Vec<u32>,
    /// Visibility counters observed before any fallback stopped a scan;
    /// exact only for indexed files.
    pub rows_deleted: u64,
    pub rows_null: u64,
    pub rows_unencodable: u64,
    pub completed_at_unix: u64,
}

impl MapTaskRecord {
    /// Structural validation against the plan, the task's assigned file ids
    /// and the frozen training binding. Durable-truth checks (part bytes,
    /// checksums) are the driver's acceptance step, not this method.
    ///
    /// # Errors
    /// A description of the first violated invariant.
    #[allow(clippy::too_many_lines)] // one invariant table, walked once
    pub fn validate(
        &self,
        plan: &BuildPlanRecord,
        assigned_files: &[u32],
        training_id: &str,
        routing: MapRouting,
    ) -> Result<(), String> {
        if self.schema_version != MAP_RECORD_SCHEMA_VERSION {
            return Err(format!(
                "map record schema version {} is not supported",
                self.schema_version
            ));
        }
        for (field, stored, expected) in [
            ("index_id", &self.index_id, &plan.index_id),
            ("plan_id", &self.plan_id, &plan.plan_id),
            (
                "index_generation",
                &self.index_generation,
                &plan.index_generation,
            ),
        ] {
            if stored != expected {
                return Err(format!(
                    "map record claims {field} `{stored}` but the plan pins `{expected}`"
                ));
            }
        }
        if self.attempt == 0 {
            return Err("attempt numbering starts at 1".to_owned());
        }
        if self.training_id != training_id {
            return Err(format!(
                "map record encoded with training `{}` but the build froze `{training_id}`",
                self.training_id
            ));
        }
        if self.routing != routing {
            return Err(format!(
                "map record routing K={} S={} disagrees with the frozen routing K={} S={}",
                self.routing.num_clusters,
                self.routing.num_segments,
                routing.num_clusters,
                routing.num_segments
            ));
        }
        if self.task_id as usize >= plan.input_files.len() {
            return Err(format!(
                "map record names task {} but the plan pins {} files",
                self.task_id,
                plan.input_files.len()
            ));
        }
        let mut files: Vec<u32> = self.files.iter().map(|file| file.input_file_id).collect();
        let mut assigned: Vec<u32> = assigned_files.to_vec();
        files.sort_unstable();
        assigned.sort_unstable();
        if files != assigned {
            return Err("map record's file decisions do not match the assigned set".to_owned());
        }
        if files.windows(2).any(|pair| pair[0] >= pair[1]) {
            return Err("map record's file decisions are not ascending".to_owned());
        }
        for decision in &self.files {
            let plan_rows = plan.input_files[decision.input_file_id as usize].record_count;
            if decision.indexed {
                if decision.indexed_rows > plan_rows {
                    return Err(format!(
                        "file {} reports {} indexed rows but pins {} physical rows",
                        decision.input_file_id, decision.indexed_rows, plan_rows
                    ));
                }
                if decision.fallback_reason.is_some() {
                    return Err("an indexed decision must not carry a fallback reason".to_owned());
                }
            } else {
                if decision.indexed_rows != 0 {
                    return Err("a fallback decision contributes no indexed rows".to_owned());
                }
                if decision
                    .fallback_reason
                    .as_ref()
                    .is_none_or(String::is_empty)
                {
                    return Err("a fallback decision must carry a reason".to_owned());
                }
            }
        }
        // Indexed rows must live in the parts: with mixed parts the total
        // record count can exceed the accepted rows (fallback files also
        // wrote records), but it can never fall below them.
        let indexed_rows: u64 = self
            .files
            .iter()
            .filter(|decision| decision.indexed)
            .map(|decision| decision.indexed_rows)
            .sum();
        let spill_records: u64 = self
            .spills
            .iter()
            .map(|spill| u64::from(spill.record_count))
            .sum();
        if spill_records < indexed_rows {
            return Err(format!(
                "spill parts carry {spill_records} records but the indexed files claim                  {indexed_rows} rows"
            ));
        }
        let mut seen_keys = BTreeSet::new();
        for spill in &self.spills {
            if spill.record_count == 0 {
                return Err("a spill descriptor must carry records".to_owned());
            }
            if spill.target_ordinal >= self.routing.num_segments {
                return Err(format!(
                    "spill ordinal {} is outside [0, {})",
                    spill.target_ordinal, self.routing.num_segments
                ));
            }
            let derived = spill_part_key(
                &plan.tenant,
                &plan.index_id,
                &plan.plan_id,
                self.task_id,
                self.attempt,
                spill.target_ordinal,
                spill.part_id,
            );
            if spill.key != derived {
                return Err(format!(
                    "spill key `{}` does not match the derived key `{derived}`",
                    spill.key
                ));
            }
            if !seen_keys.insert(spill.key.clone()) {
                return Err("a spill key appears more than once".to_owned());
            }
        }
        // Every ordinal is either covered by a part or explicitly empty.
        let spill_ordinals: BTreeSet<u32> = self
            .spills
            .iter()
            .map(|spill| spill.target_ordinal)
            .collect();
        let empty: BTreeSet<u32> = self.empty_ordinals.iter().copied().collect();
        if spill_ordinals.intersection(&empty).next().is_some() {
            return Err("an ordinal cannot be both spilled and empty".to_owned());
        }
        if empty.len() != self.empty_ordinals.len() {
            return Err("empty_ordinals contains duplicates".to_owned());
        }
        let all: BTreeSet<u32> = spill_ordinals.union(&empty).copied().collect();
        let expected: BTreeSet<u32> = (0..self.routing.num_segments).collect();
        if all != expected {
            return Err("spilled and empty ordinals do not exactly partition [0, S)".to_owned());
        }
        Ok(())
    }
}

/// What one Map attempt persisted, as the worker returns it to the driver.
#[derive(Clone, Debug)]
pub struct MapAttemptSuccess {
    pub task_id: u32,
    pub attempt: u32,
    pub record: MapTaskRecord,
}

/// Why a row cannot be encoded but the scan path can still serve it: the
/// whole file falls back (design §7.2).
#[derive(Debug)]
struct Unencodable(&'static str);

/// The outcome of encoding one row.
enum RowOutcome {
    Encoded(SpillRecord),
    Fallback(Unencodable),
}

/// Per-attempt visibility counters, the scan path's semantics.
#[derive(Default)]
struct ScanCounters {
    deleted: u64,
    null: u64,
    unencodable: u64,
}

/// One Map attempt's worker (design §7): scan the task's whole files once,
/// encode with the frozen parameters, spill by ordinal, then persist the
/// completion record. Any stop before the record leaves no record —
/// recovery retries the task with a fresh attempt; uploaded parts of a dead
/// attempt are inert orphans reclaimed later.
pub struct MapWorker<C: StageCheckpoint> {
    pub plan: BuildPlanRecord,
    pub source: ObjectStore,
    pub state: ObjectStore,
    pub training: tarn_index::training::Training,
    /// The frozen training identity in string form (record binding).
    pub training_id: String,
    pub routing: MapRouting,
    pub task: MapTaskAssignment,
    pub attempt: u32,
    pub budget: MapBudget,
    pub checkpoint: Arc<C>,
}

impl<C: StageCheckpoint> MapWorker<C> {
    /// Run the attempt: the §3 persistence order is encoded records →
    /// durable parts → completion record → success report.
    ///
    /// # Errors
    /// The checkpoint's stop verdicts, scan failures of the pinned inputs,
    /// and persistence faults. File-level fallbacks are outcomes, not
    /// errors.
    ///
    /// # Panics
    /// Never for a plan that passed its own validation: the vector column
    /// lookup asserts only the plan invariant `validate` already checked.
    #[allow(clippy::too_many_lines)] // the persistence order, spelled out once
    pub async fn run(self) -> Result<MapAttemptSuccess, StageStop> {
        let MapWorker {
            plan,
            source,
            state,
            training,
            training_id,
            routing,
            task,
            attempt,
            budget,
            checkpoint,
        } = self;
        let cluster_routing = ClusterRouting::new(routing.num_clusters, routing.num_segments)
            .map_err(|err| StageStop::Failed(format!("frozen routing is invalid: {err}")))?;
        budget.validate(plan.dimension).map_err(StageStop::Failed)?;
        let vector_field = plan
            .schema
            .field_by_name(&plan.vector_column)
            .cloned()
            .expect("plan validation pins the vector column into the schema");
        let factory = ParquetScannerFactory::new(
            source,
            ByteLimiter::new(budget.max_inflight_decode_bytes),
            vector_field,
        );

        // Position deletes: read once per attempt, grouped by target URI —
        // the scan path's rule, verbatim.
        let mut deleted_by_uri: BTreeMap<String, Vec<(i64, usize)>> = BTreeMap::new();
        for delete in &plan.position_deletes {
            let entries = factory
                .read_position_deletes(&DeleteFileInfo {
                    path: delete.path.clone(),
                    file_size_in_bytes: delete.file_size_in_bytes,
                    record_count: delete.record_count,
                    sequence_number: delete.sequence_number,
                })
                .await
                .map_err(|err| StageStop::Failed(format!("delete file read failed: {err}")))?;
            for PositionDelete { target_uri, pos } in entries {
                deleted_by_uri
                    .entry(target_uri)
                    .or_default()
                    .push((delete.sequence_number, pos));
            }
        }

        let mut encoder = Encoder::new(&training, &cluster_routing, plan.metric)?;
        let mut parts = PartPersister::new(
            &plan,
            &state,
            cluster_routing,
            &task,
            attempt,
            &training_id,
            &budget,
        )?;
        let mut counters = ScanCounters::default();
        let mut decisions = Vec::with_capacity(task.input_file_ids.len());

        for &file_id in &task.input_file_ids {
            checkpoint.checkpoint().await?;
            let file = &plan.input_files[file_id as usize];
            let decision = scan_file(
                &plan,
                &factory,
                &mut encoder,
                &mut parts,
                &mut deleted_by_uri,
                &mut counters,
                file,
                checkpoint.as_ref(),
            )
            .await?;
            decisions.push(decision);
        }
        drop(encoder);

        // Drain, finish and upload everything still open, then join every
        // in-flight upload: all parts are durable before the record exists.
        let (spills, empty_ordinals) = parts.finish().await?;
        // A gate between the parts and the record decides which shape a
        // mid-write invalidation takes: no record means "the task did not
        // complete", never "the task completed with missing parts".
        checkpoint.checkpoint().await?;
        let record = MapTaskRecord {
            schema_version: MAP_RECORD_SCHEMA_VERSION,
            index_id: plan.index_id.clone(),
            plan_id: plan.plan_id.clone(),
            index_generation: plan.index_generation.clone(),
            task_id: task.task_id,
            attempt,
            training_id: training_id.clone(),
            routing,
            files: decisions,
            spills,
            empty_ordinals,
            rows_deleted: counters.deleted,
            rows_null: counters.null,
            rows_unencodable: counters.unencodable,
            completed_at_unix: unix_now(),
        };
        record
            .validate(&plan, &task.input_file_ids, &training_id, routing)
            .map_err(|detail| {
                StageStop::Failed(format!("worker produced an invalid record: {detail}"))
            })?;
        let bytes = serde_json::to_vec_pretty(&record)
            .map_err(|err| StageStop::Failed(format!("record encoding failed: {err}")))?;
        let key = map_record_key(
            &plan.tenant,
            &plan.index_id,
            &plan.plan_id,
            task.task_id,
            attempt,
        );
        state
            .create_new(&key, &bytes)
            .await
            .map_err(|err| StageStop::Failed(format!("record persistence failed: {err}")))?;
        Ok(MapAttemptSuccess {
            task_id: task.task_id,
            attempt,
            record,
        })
    }
}

/// Scan one whole file: visibility semantics first, then encode-or-fallback
/// per row. Returns the file's decision. A value-level unencodable stops
/// the scan and falls the whole file back; an I/O, corruption or schema
/// failure fails the attempt.
///
/// # Errors
/// Scan failures, explicit unsupported semantics, spill write failures and
/// the checkpoint's stop verdicts.
#[allow(clippy::too_many_arguments)] // one scan pass over explicit inputs
#[allow(clippy::too_many_lines)] // one scan pass, spelled out once
async fn scan_file<C: StageCheckpoint>(
    plan: &BuildPlanRecord,
    factory: &ParquetScannerFactory,
    encoder: &mut Encoder<'_>,
    parts: &mut PartPersister<'_>,
    deleted_by_uri: &mut BTreeMap<String, Vec<(i64, usize)>>,
    counters: &mut ScanCounters,
    file: &PlanInputFile,
    checkpoint: &C,
) -> Result<MapFileDecision, StageStop> {
    let data_file = DataFileInfo {
        path: file.path.clone(),
        uri: file.uri.clone(),
        file_size_in_bytes: file.file_size_in_bytes,
        record_count: file.record_count,
        sequence_number: file.sequence_number,
        statistics: FileStatistics::default(),
    };
    let mut scanner = factory.open(&data_file).map_err(|err| {
        StageStop::Failed(format!("file `{}` cannot be opened: {err}", file.path))
    })?;
    let layout = scanner.metadata().await.map_err(|err| {
        StageStop::Failed(format!("file `{}` metadata read failed: {err}", file.path))
    })?;
    let deleted = deleted_rows_for(deleted_by_uri, file);
    let mut decision = MapFileDecision {
        input_file_id: file.input_file_id,
        indexed: true,
        indexed_rows: 0,
        fallback_reason: None,
    };
    let dimension = plan.dimension;
    let mut rows_start = 0usize;
    'file: for (row_group, group) in layout.row_groups.iter().enumerate() {
        // One checkpoint per row group: a cheap cancellation probe plus one
        // authoritative revision read per the checkpoint's own cadence.
        if checkpoint.cancelled() {
            return Err(StageStop::Cancelled);
        }
        checkpoint.checkpoint().await?;
        let rows_end = rows_start.checked_add(group.num_rows).ok_or_else(|| {
            StageStop::Failed(format!(
                "file `{}` row groups overflow the addressable row space",
                file.path
            ))
        })?;
        let rows = rows_start..rows_end;
        rows_start = rows_end;
        let batch = scanner
            .scan_batch(
                row_group,
                rows.clone(),
                &ScanColumns {
                    vector: true,
                    scalars: Vec::new(),
                },
            )
            .await
            .map_err(|err| {
                StageStop::Failed(format!(
                    "file `{}` row group {row_group} scan failed: {err}",
                    file.path
                ))
            })?;
        for row in 0..batch.vector.row_count() {
            // Row ids are file-local: the batch covers `rows` and indexes
            // its arrays batch-locally, so the physical row offset is the
            // group's file-local start plus the batch-local row.
            let physical = rows.start + row;
            if deleted
                .as_ref()
                .is_some_and(|deleted| deleted.binary_search(&physical).is_ok())
            {
                counters.deleted += 1;
                continue;
            }
            if !batch.vector.is_usable(row) {
                counters.null += 1;
                continue;
            }
            let vector = batch.vector.slice(row);
            if vector.len() != dimension as usize {
                return Err(StageStop::Failed(format!(
                    "file `{}` row {physical} carries a {}-dimensional vector; the plan pins \
                     {dimension}",
                    file.path,
                    vector.len()
                )));
            }
            match encoder.encode(vector, file.input_file_id, physical)? {
                RowOutcome::Encoded(record) => {
                    parts.push(record).await?;
                    decision.indexed_rows += 1;
                }
                RowOutcome::Fallback(reason) => {
                    counters.unencodable += 1;
                    decision = MapFileDecision {
                        input_file_id: file.input_file_id,
                        indexed: false,
                        indexed_rows: 0,
                        fallback_reason: Some(reason.0.to_owned()),
                    };
                    break 'file;
                }
            }
        }
        scanner.recycle_batch(batch);
    }
    scanner.finish_scan();
    Ok(decision)
}

/// Frozen-parameter encoder: preprocessing, rotation, cluster assignment
/// and `RaBitQ` quantization, all reproducing the trainer's conventions
/// exactly (design §7: workers use identical frozen parameter bytes).
struct Encoder<'a> {
    training: &'a tarn_index::training::Training,
    routing: &'a ClusterRouting,
    dimension: usize,
    metric: tarn_index::config::Metric,
    rotation: &'a [f32],
    centroids: &'a [f32],
    /// Per-cluster centroid norms for the L2 assignment score, computed
    /// once with the trainer's own ascending `f64` summation order.
    centroid_norms: Vec<f64>,
    /// Lazily restored per-cluster quantizer contexts.
    quantizers: Vec<Option<RaBitQ>>,
}

impl<'a> Encoder<'a> {
    /// # Errors
    /// An invalid frozen routing or a centroid table that disagrees with it.
    fn new(
        training: &'a tarn_index::training::Training,
        routing: &'a ClusterRouting,
        metric: tarn_core::mount::DistanceMetric,
    ) -> Result<Self, StageStop> {
        let index_metric = match metric {
            tarn_core::mount::DistanceMetric::L2 => tarn_index::config::Metric::SquaredL2,
            tarn_core::mount::DistanceMetric::Cosine | tarn_core::mount::DistanceMetric::Ip => {
                tarn_index::config::Metric::InnerProduct
            }
        };
        // The frozen artifact is the encoding contract; a metric that
        // disagrees with the plan it was trained under is a build defect,
        // not a value-level fallback.
        if training.metric() != index_metric {
            return Err(StageStop::Failed(
                "frozen training metric disagrees with the plan's metric".to_owned(),
            ));
        }
        let dimension = training.dimension() as usize;
        let clusters = routing.num_clusters() as usize;
        let centroids = training.centroids();
        if centroids.len() != clusters.saturating_mul(dimension) {
            return Err(StageStop::Failed(
                "frozen centroid table does not match K*D".to_owned(),
            ));
        }
        let centroid_norms = (0..clusters)
            .map(|cluster| {
                centroids[cluster * dimension..(cluster + 1) * dimension]
                    .iter()
                    .map(|&value| f64::from(value) * f64::from(value))
                    .sum::<f64>()
            })
            .collect();
        Ok(Self {
            training,
            routing,
            dimension,
            metric: index_metric,
            rotation: training.rotation(),
            centroids,
            centroid_norms,
            quantizers: (0..clusters).map(|_| None).collect(),
        })
    }

    /// Encode one usable row into a spill record, or report the file-level
    /// unencodable that falls it back.
    ///
    /// # Errors
    /// Only fatal representation errors (a factor that cannot be stored);
    /// value-level unencodables are `Ok(Fallback)`.
    fn encode(
        &mut self,
        vector: &[f32],
        input_file_id: u32,
        physical: usize,
    ) -> Result<RowOutcome, StageStop> {
        // Preprocessing is the trainer's kernel, byte for byte
        // (`tarn_index::preprocess`): cosine unit-normalizes in f64 and
        // cannot represent a zero norm; the other metrics keep raw values.
        let normalized =
            match tarn_index::preprocess::preprocess(self.training.normalization(), vector) {
                Ok(normalized) => normalized,
                Err(reason) => return Ok(RowOutcome::Fallback(Unencodable(reason.message()))),
            };
        let rotated = rotate(self.rotation, &normalized, self.dimension);
        let cluster = self.assign(&rotated);
        let quantizer = self.quantizer(cluster)?;
        let encoded = quantizer.encode(&rotated).map_err(|err| {
            StageStop::Failed(format!(
                "row {physical} cannot be represented by the frozen quantizer: {err}"
            ))
        })?;
        let [bias, multiplier] = encoded.factors();
        let physical = u32::try_from(physical).map_err(|_| {
            StageStop::Failed(
                "source row exceeds the locator codec's 2^32 physical-row domain".to_owned(),
            )
        })?;
        Ok(RowOutcome::Encoded(SpillRecord {
            global_cluster_id: GlobalClusterId::new(cluster),
            input_file_id: InputFileId::new(input_file_id),
            physical_row_offset: PhysicalRowOffset::new(physical),
            bias,
            multiplier,
            code: encoded.sign_bits().to_vec(),
        }))
    }

    /// The metric's assignment rule over the frozen centroids — the
    /// trainer's `nearest_centroid`, with the centroid norms hoisted out of
    /// the per-row loop (the same ascending `f64` summation over the same
    /// values, so the same score) and the same eight-lane `f64` dot kernel,
    /// so a row lands where the trainer would put it. Ascending scan keeps
    /// the lowest cluster id on exact ties.
    fn assign(&self, rotated: &[f32]) -> u32 {
        let dimension = self.dimension;
        let mut best = 0u32;
        let mut best_score = f64::NEG_INFINITY;
        for cluster in 0..self.routing.num_clusters() {
            let centroid =
                &self.centroids[cluster as usize * dimension..(cluster as usize + 1) * dimension];
            let dot = tarn_index::preprocess::dot(rotated, centroid);
            let score = match self.metric {
                tarn_index::config::Metric::SquaredL2 => {
                    2.0 * dot - self.centroid_norms[cluster as usize]
                }
                tarn_index::config::Metric::InnerProduct => dot,
            };
            if score > best_score {
                best_score = score;
                best = cluster;
            }
        }
        best
    }

    /// The lazily restored quantizer for one cluster.
    ///
    /// # Errors
    /// A centroid the quantizer rejects (a frozen-artifact defect).
    fn quantizer(&mut self, cluster: u32) -> Result<&RaBitQ, StageStop> {
        let index = cluster as usize;
        if self.quantizers[index].is_none() {
            let quantizer = self.training.quantizer(cluster).map_err(|err| {
                StageStop::Failed(format!("frozen artifact rejected cluster {cluster}: {err}"))
            })?;
            self.quantizers[index] = Some(quantizer);
        }
        Ok(self.quantizers[index]
            .as_ref()
            .expect("quantizer restored above"))
    }
}

/// One open spill part: a bounded in-memory writer plus the byte
/// accounting that decides rotation.
struct OpenPart {
    part_id: u32,
    writer: SpillWriter<Vec<u8>>,
    records: u32,
    header_bytes: u64,
}

/// Bounded spill persistence for one attempt (design §7.1): per-ordinal
/// parts under a byte budget, a global record buffer cap, and semaphore-
/// bounded immutable uploads that apply backpressure to the scan.
struct PartPersister<'a> {
    plan: &'a BuildPlanRecord,
    state: ObjectStore,
    routing: ClusterRouting,
    generation: IndexGeneration,
    training_id: TrainingId,
    plan_id: PlanId,
    task_id: u32,
    attempt: u32,
    input_files: Vec<SpillInputFile>,
    header_bytes: u64,
    record_bytes: u64,
    /// The most records one part can carry under the byte budget; the
    /// budget validation guarantees at least one.
    part_record_capacity: u64,
    budget: MapBudget,
    buffers: BTreeMap<u32, Vec<SpillRecord>>,
    buffered_total: usize,
    open: BTreeMap<u32, OpenPart>,
    next_part_id: BTreeMap<u32, u32>,
    finished: Vec<SpillDescriptor>,
    uploads: JoinSet<Result<SpillDescriptor, StageStop>>,
    permits: Arc<Semaphore>,
}

impl<'a> PartPersister<'a> {
    /// # Errors
    /// A plan identity that is not a UUID, or an unknown input file id.
    fn new(
        plan: &'a BuildPlanRecord,
        state: &ObjectStore,
        routing: ClusterRouting,
        task: &MapTaskAssignment,
        attempt: u32,
        training_id: &str,
        budget: &MapBudget,
    ) -> Result<Self, StageStop> {
        let parse = |value: &str, what: &'static str| {
            uuid::Uuid::parse_str(value)
                .map_err(|_| StageStop::Failed(format!("plan {what} is not a UUID")))
        };
        let generation = IndexGeneration::from_uuid(parse(&plan.index_generation, "generation")?);
        let training = TrainingId::from_uuid(parse(training_id, "training id")?);
        let plan_id = PlanId::from_uuid(parse(&plan.plan_id, "plan id")?);
        let input_files = task
            .input_file_ids
            .iter()
            .map(|&id| {
                let file = plan
                    .input_files
                    .get(id as usize)
                    .filter(|file| file.input_file_id == id)
                    .ok_or_else(|| {
                        StageStop::Failed(format!("assignment names unknown input_file_id {id}"))
                    })?;
                Ok::<_, StageStop>(SpillInputFile {
                    id: InputFileId::new(id),
                    identity: file.uri.clone(),
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mapping_bytes: u64 = input_files
            .iter()
            .map(|file| 8u64 + u64::try_from(file.identity.len()).unwrap_or(u64::MAX))
            .sum();
        Ok(Self {
            plan,
            state: state.clone(),
            routing,
            generation,
            training_id: training,
            plan_id,
            task_id: task.task_id,
            attempt,
            input_files,
            header_bytes: bytes_of(MIN_HEADER_LEN) + mapping_bytes,
            record_bytes: u64::from(record_len(plan.dimension)),
            part_record_capacity: budget
                .max_part_bytes
                .saturating_sub(bytes_of(MIN_HEADER_LEN) + mapping_bytes + bytes_of(TRAILER_LEN))
                / u64::from(record_len(plan.dimension)),
            budget: budget.clone(),
            buffers: BTreeMap::new(),
            buffered_total: 0,
            open: BTreeMap::new(),
            next_part_id: BTreeMap::new(),
            finished: Vec::new(),
            uploads: JoinSet::new(),
            permits: Arc::new(Semaphore::new(budget.max_inflight_uploads)),
        })
    }

    /// Buffer one encoded record; drains by the global cap.
    ///
    /// # Errors
    /// Spill write or upload failures surfaced by a drain.
    async fn push(&mut self, record: SpillRecord) -> Result<(), StageStop> {
        let ordinal = self.routing.ordinal(record.global_cluster_id.get());
        let buffer = self.buffers.entry(ordinal).or_default();
        buffer.push(record);
        self.buffered_total += 1;
        if self.buffered_total > self.budget.max_buffered_records {
            // Drain the largest buffer: fair amortized drains whose writes
            // append to that ordinal's open part, so drain frequency never
            // multiplies part count.
            let largest = self
                .buffers
                .iter()
                .max_by_key(|(_, buffer)| buffer.len())
                .map(|(&ordinal, _)| ordinal)
                .expect("a record was just buffered");
            self.drain(largest).await?;
        }
        Ok(())
    }

    /// Move one ordinal's buffer into its open part, rotating the part
    /// first when the byte budget demands it.
    async fn drain(&mut self, ordinal: u32) -> Result<(), StageStop> {
        let Some(buffer) = self.buffers.get_mut(&ordinal) else {
            return Ok(());
        };
        if buffer.is_empty() {
            return Ok(());
        }
        let records = std::mem::take(buffer);
        self.buffered_total -= records.len();
        // A drained buffer may exceed what one part can hold; write it out
        // as consecutive budget-sized parts instead of overflowing one.
        let capacity =
            usize::try_from(self.part_record_capacity).expect("part capacity fits usize");
        for chunk in records.chunks(capacity) {
            self.ensure_open(
                ordinal,
                u64::try_from(chunk.len())
                    .map_err(|_| StageStop::Failed("buffer size overflows u64".to_owned()))?,
            )
            .await?;
            let open = self.open.get_mut(&ordinal).expect("ensured above");
            for record in chunk {
                open.writer
                    .push(record)
                    .map_err(|err| StageStop::Failed(format!("spill part write failed: {err}")))?;
                open.records = open.records.checked_add(1).ok_or_else(|| {
                    StageStop::Failed("spill part record count overflow".to_owned())
                })?;
            }
        }
        Ok(())
    }

    /// Guarantee an open part for `ordinal` that can take `records` more
    /// records without exceeding the byte budget, finishing and uploading
    /// the previous part otherwise.
    async fn ensure_open(&mut self, ordinal: u32, records: u64) -> Result<(), StageStop> {
        let fits = self.open.get(&ordinal).is_some_and(|open| {
            open.header_bytes
                + u64::from(open.records) * self.record_bytes
                + records * self.record_bytes
                + bytes_of(TRAILER_LEN)
                <= self.budget.max_part_bytes
        });
        if self.open.contains_key(&ordinal) && !fits {
            let open = self.open.remove(&ordinal).expect("checked above");
            self.finish_part(ordinal, open).await?;
        }
        if self.open.contains_key(&ordinal) {
            return Ok(());
        }
        let next = self.next_part_id.entry(ordinal).or_insert(0);
        let part_id = *next;
        *next = next
            .checked_add(1)
            .ok_or_else(|| StageStop::Failed("spill part id exhausted".to_owned()))?;
        let identity = SpillIdentity {
            index_generation: self.generation,
            training_id: self.training_id,
            plan_id: self.plan_id,
            task_id: self.task_id,
            attempt_id: self.attempt,
            part_id,
            target_ordinal: SegmentOrdinal::new(ordinal),
            dimension: self.plan.dimension,
            num_clusters: self.routing.num_clusters(),
            num_segments: self.routing.num_segments(),
        };
        let writer = SpillWriter::new(Vec::new(), identity, &self.input_files)
            .map_err(|err| StageStop::Failed(format!("spill part open failed: {err}")))?;
        self.open.insert(
            ordinal,
            OpenPart {
                part_id,
                writer,
                records: 0,
                header_bytes: self.header_bytes,
            },
        );
        Ok(())
    }

    /// Finish one part and start its immutable upload. The permit is
    /// acquired before the upload spawns, so a saturated upload path
    /// backpressures the scan instead of accumulating encoded bytes.
    async fn finish_part(&mut self, ordinal: u32, open: OpenPart) -> Result<(), StageStop> {
        let (bytes, summary) = open
            .writer
            .finish()
            .map_err(|err| StageStop::Failed(format!("spill part finish failed: {err}")))?;
        debug_assert_eq!(
            u64::try_from(bytes.len()).expect("serialized part fits u64"),
            open.header_bytes
                + u64::from(summary.record_count) * self.record_bytes
                + bytes_of(TRAILER_LEN),
            "the byte accounting must match the serialized part"
        );
        let key = spill_part_key(
            &self.plan.tenant,
            &self.plan.index_id,
            &self.plan.plan_id,
            self.task_id,
            self.attempt,
            ordinal,
            open.part_id,
        );
        let descriptor = SpillDescriptor {
            key: key.clone(),
            target_ordinal: ordinal,
            part_id: open.part_id,
            record_count: summary.record_count,
            crc32c: summary.crc32c,
            length: u64::try_from(bytes.len())
                .map_err(|_| StageStop::Failed("part length overflows u64".to_owned()))?,
        };
        self.finished.push(descriptor.clone());
        let permit = self
            .permits
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| StageStop::Failed("upload semaphore closed".to_owned()))?;
        let state = self.state.clone();
        self.uploads.spawn(async move {
            let result = state.create_new(&key, &bytes).await.map_err(|err| {
                StageStop::Failed(format!(
                    "spill part `{}` upload failed: {err}",
                    descriptor.key
                ))
            });
            drop(permit);
            result.map(|()| descriptor)
        });
        Ok(())
    }

    /// Drain every buffer, finish every open part, and join every upload.
    /// Returns the durable descriptors plus the explicit empty ordinals.
    ///
    /// # Errors
    /// Any spill write or upload failure; the attempt never reports success
    /// with a missing part.
    async fn finish(mut self) -> Result<(Vec<SpillDescriptor>, Vec<u32>), StageStop> {
        let buffered: Vec<u32> = self.buffers.keys().copied().collect();
        for ordinal in buffered {
            self.drain(ordinal).await?;
        }
        let open: Vec<u32> = self.open.keys().copied().collect();
        for ordinal in open {
            let part = self.open.remove(&ordinal).expect("present");
            self.finish_part(ordinal, part).await?;
        }
        while let Some(joined) = self.uploads.join_next().await {
            joined
                .map_err(|err| StageStop::Failed(format!("spill upload task failed: {err}")))??;
        }
        let covered: BTreeSet<u32> = self
            .finished
            .iter()
            .map(|descriptor| descriptor.target_ordinal)
            .collect();
        let empty_ordinals = (0..self.routing.num_segments())
            .filter(|ordinal| !covered.contains(ordinal))
            .collect();
        Ok((self.finished, empty_ordinals))
    }
}

/// Verify one spill descriptor against durable truth: fresh read, exact
/// length, checksum, format binding, and the part identity the descriptor
/// claims (design §12: validate binding, length, checksum, selected
/// attempt).
///
/// # Errors
/// A description of the first violated invariant.
pub(crate) async fn verify_spill_part(
    state: &ObjectStore,
    plan: &BuildPlanRecord,
    record: &MapTaskRecord,
    assigned_files: &[u32],
    descriptor: &SpillDescriptor,
) -> Result<(), String> {
    let Some(bytes) = state
        .read_plain(&descriptor.key)
        .await
        .map_err(|err| err.to_string())?
    else {
        return Err(format!(
            "spill part `{}` named by the record is missing",
            descriptor.key
        ));
    };
    if u64::try_from(bytes.len()).map_err(|_| "object length overflows u64".to_owned())?
        != descriptor.length
    {
        return Err(format!(
            "spill part `{}` is {} bytes but the record pins {}",
            descriptor.key,
            bytes.len(),
            descriptor.length
        ));
    }
    let binding = SpillBinding {
        index_generation: IndexGeneration::from_uuid(
            uuid::Uuid::parse_str(&plan.index_generation)
                .map_err(|_| "plan index_generation is not a UUID".to_owned())?,
        ),
        training_id: TrainingId::from_uuid(
            uuid::Uuid::parse_str(&record.training_id)
                .map_err(|_| "record training_id is not a UUID".to_owned())?,
        ),
        plan_id: PlanId::from_uuid(
            uuid::Uuid::parse_str(&plan.plan_id)
                .map_err(|_| "plan plan_id is not a UUID".to_owned())?,
        ),
        target_ordinal: SegmentOrdinal::new(descriptor.target_ordinal),
        dimension: plan.dimension,
        num_clusters: record.routing.num_clusters,
        num_segments: record.routing.num_segments,
    };
    let reader = SpillReader::open(&bytes, &binding, &SpillLimits::default())
        .map_err(|err| format!("spill part `{}` failed validation: {err}", descriptor.key))?;
    if reader.identity().task_id != record.task_id {
        return Err(format!(
            "spill part `{}` claims task {} but the record names task {}",
            descriptor.key,
            reader.identity().task_id,
            record.task_id
        ));
    }
    if reader.identity().attempt_id != record.attempt {
        return Err(format!(
            "spill part `{}` claims attempt {} but the record names attempt {}",
            descriptor.key,
            reader.identity().attempt_id,
            record.attempt
        ));
    }
    if reader.identity().part_id != descriptor.part_id {
        return Err(format!(
            "spill part `{}` claims part {} but the descriptor names part {}",
            descriptor.key,
            reader.identity().part_id,
            descriptor.part_id
        ));
    }
    if reader.record_count() != descriptor.record_count {
        return Err(format!(
            "spill part `{}` carries {} records but the descriptor pins {}",
            descriptor.key,
            reader.record_count(),
            descriptor.record_count
        ));
    }
    let assigned: BTreeSet<u32> = assigned_files.iter().copied().collect();
    if !reader
        .input_files()
        .iter()
        .all(|file| assigned.contains(&file.id.get()))
    {
        return Err(format!(
            "spill part `{}` declares files outside the task's assignment",
            descriptor.key
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::{
        PLAN_SCHEMA_VERSION, PlanBinding, PlanInputFile, PlanRouting, PublishCondition,
    };
    use tarn_core::mount::DistanceMetric;
    use tarn_core::schema::{DataType, Field, FieldId, Schema};
    use tarn_index::routing::{RANGE_UNIFORM, ROUTING_VERSION};

    fn plan(files: usize) -> BuildPlanRecord {
        let config = crate::plan::IndexBuildConfig {
            num_clusters: 8,
            num_segments: 2,
            training_seed: 42,
            segment_target_bytes: 256 * 1024 * 1024,
            max_segments: 64,
            chunk_payload_target_bytes: 2 * 1024 * 1024,
        };
        let plan = BuildPlanRecord {
            schema_version: PLAN_SCHEMA_VERSION,
            tenant: "default".to_owned(),
            plan_id: uuid::Uuid::new_v4().to_string(),
            index_generation: uuid::Uuid::new_v4().to_string(),
            index_id: "01927441-8ea5-7f47-a2b5-6f42a2f79c1f".to_owned(),
            binding: PlanBinding {
                mount_path: "/x".to_owned(),
                mount_revision: "m".to_owned(),
                source_name: "s".to_owned(),
                source_revision: "r".to_owned(),
            },
            table_root: "table".to_owned(),
            metadata_location: "table/metadata/v1.metadata.json".to_owned(),
            snapshot_id: Some(1),
            schema: Schema {
                fields: vec![Field {
                    id: FieldId(3),
                    name: "embedding".to_owned(),
                    data_type: DataType::List {
                        element: Box::new(DataType::Float32),
                    },
                    nullable: true,
                }],
            },
            vector_column: "embedding".to_owned(),
            vector_field_id: FieldId(3),
            dimension: 8,
            metric: DistanceMetric::L2,
            bits_per_dim: 1,
            routing: PlanRouting {
                version: ROUTING_VERSION,
                strategy: RANGE_UNIFORM.to_owned(),
                num_clusters: config.num_clusters,
                num_segments: config.num_segments,
            },
            config,
            n_plan: files as u64 * 10,
            input_files: (0..files)
                .map(|index| PlanInputFile {
                    input_file_id: u32::try_from(index).expect("file count fits u32"),
                    uri: format!("s3://bucket/table/data/part-{index}.parquet"),
                    path: format!("table/data/part-{index}.parquet"),
                    file_size_in_bytes: 1024,
                    record_count: 10,
                    sequence_number: 0,
                })
                .collect(),
            position_deletes: Vec::new(),
            publish_condition: PublishCondition::CreateNew,
        };
        plan.validate().expect("fixture plan validates");
        plan
    }

    fn routing() -> MapRouting {
        MapRouting {
            num_clusters: 8,
            num_segments: 2,
        }
    }

    fn indexed_decision(file: u32, rows: u64) -> MapFileDecision {
        MapFileDecision {
            input_file_id: file,
            indexed: true,
            indexed_rows: rows,
            fallback_reason: None,
        }
    }

    fn fallback_decision(file: u32, reason: &str) -> MapFileDecision {
        MapFileDecision {
            input_file_id: file,
            indexed: false,
            indexed_rows: 0,
            fallback_reason: Some(reason.to_owned()),
        }
    }

    fn descriptor(
        plan: &BuildPlanRecord,
        task: u32,
        attempt: u32,
        ordinal: u32,
        part: u32,
        records: u32,
    ) -> SpillDescriptor {
        SpillDescriptor {
            key: spill_part_key(
                &plan.tenant,
                &plan.index_id,
                &plan.plan_id,
                task,
                attempt,
                ordinal,
                part,
            ),
            target_ordinal: ordinal,
            part_id: part,
            record_count: records,
            crc32c: 7,
            length: 128,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record(
        plan: &BuildPlanRecord,
        task: u32,
        attempt: u32,
        training_id: &str,
        files: Vec<MapFileDecision>,
        spills: Vec<SpillDescriptor>,
        empty: Vec<u32>,
    ) -> MapTaskRecord {
        MapTaskRecord {
            schema_version: MAP_RECORD_SCHEMA_VERSION,
            index_id: plan.index_id.clone(),
            plan_id: plan.plan_id.clone(),
            index_generation: plan.index_generation.clone(),
            task_id: task,
            attempt,
            training_id: training_id.to_owned(),
            routing: routing(),
            files,
            spills,
            empty_ordinals: empty,
            rows_deleted: 0,
            rows_null: 0,
            rows_unencodable: 0,
            completed_at_unix: 1,
        }
    }

    // ---- assignment ------------------------------------------------------

    #[test]
    fn the_assignment_packs_contiguous_whole_file_tasks() {
        let plan = plan(5);
        let assignment = MapAssignment::compute(&plan, 2);
        assert_eq!(assignment.tasks.len(), 3);
        let ids: Vec<Vec<u32>> = assignment
            .tasks
            .iter()
            .map(|task| task.input_file_ids.clone())
            .collect();
        assert_eq!(ids, vec![vec![0, 1], vec![2, 3], vec![4]]);
        assignment.validate(&plan).unwrap();
        // A width of zero clamps to one file per task.
        let assignment = MapAssignment::compute(&plan, 0);
        assert_eq!(assignment.tasks.len(), 5);
        assignment.validate(&plan).unwrap();
    }

    #[test]
    fn assignment_validation_rejects_repartitioning() {
        let plan = plan(3);
        let mut assignment = MapAssignment::compute(&plan, 2);
        assignment.validate(&plan).unwrap();

        assignment.rule = "OTHER".to_owned();
        assert!(assignment.validate(&plan).unwrap_err().contains("rule"));
        let mut assignment = MapAssignment::compute(&plan, 2);
        assignment.tasks[0].input_file_ids = vec![0];
        assert!(
            assignment
                .validate(&plan)
                .unwrap_err()
                .contains("cover exactly")
        );
        // A task owning more files than the recorded packing width.
        let mut assignment = MapAssignment::compute(&plan, 2);
        assignment.tasks[0].input_file_ids.push(2);
        assert!(
            assignment
                .validate(&plan)
                .unwrap_err()
                .contains("more files than files_per_task")
        );
        let mut assignment = MapAssignment::compute(&plan, 2);
        assignment.tasks[0].input_file_ids = vec![0, 0];
        assignment.tasks[1].input_file_ids = vec![1, 2];
        assert!(
            assignment
                .validate(&plan)
                .unwrap_err()
                .contains("more than once")
        );
        let mut assignment = MapAssignment::compute(&plan, 2);
        assignment.tasks[0].input_file_ids = vec![1, 0];
        assert!(
            assignment
                .validate(&plan)
                .unwrap_err()
                .contains("ascending")
        );
        let mut assignment = MapAssignment::compute(&plan, 2);
        assignment.tasks[1].task_id = 5;
        assert!(assignment.validate(&plan).unwrap_err().contains("0..m"));
    }

    /// The version gate is validate's first check: an assignment written by
    /// a different schema generation is refused before any field is read.
    #[test]
    fn an_assignment_with_a_wrong_schema_version_is_refused() {
        let plan = plan(2);
        let mut assignment = MapAssignment::compute(&plan, 2);
        assignment.validate(&plan).unwrap();
        assignment.schema_version = 99;
        assert_eq!(
            assignment.validate(&plan),
            Err("assignment schema version 99 is not supported".to_owned())
        );
    }

    #[test]
    fn a_map_record_with_a_wrong_schema_version_is_refused() {
        let plan = plan(1);
        let training_id = uuid::Uuid::new_v4().to_string();
        let mut record = record(
            &plan,
            0,
            1,
            &training_id,
            vec![indexed_decision(0, 4)],
            vec![descriptor(&plan, 0, 1, 0, 0, 4)],
            vec![1],
        );
        record
            .validate(&plan, &[0], &training_id, routing())
            .unwrap();
        record.schema_version = 99;
        assert_eq!(
            record.validate(&plan, &[0], &training_id, routing()),
            Err("map record schema version 99 is not supported".to_owned())
        );
    }

    // ---- task records ----------------------------------------------------

    #[test]
    fn task_record_identity_and_binding_mismatches_are_rejected() {
        let plan = plan(1);
        let training_id = uuid::Uuid::new_v4().to_string();
        let record = record(
            &plan,
            0,
            1,
            &training_id,
            vec![indexed_decision(0, 4)],
            vec![descriptor(&plan, 0, 1, 0, 0, 4)],
            vec![1],
        );
        record
            .validate(&plan, &[0], &training_id, routing())
            .unwrap();

        let mut other = record.clone();
        other.plan_id = "other".to_owned();
        assert!(
            other
                .validate(&plan, &[0], &training_id, routing())
                .unwrap_err()
                .contains("plan_id")
        );
        let mut other = record.clone();
        other.attempt = 0;
        assert!(
            other
                .validate(&plan, &[0], &training_id, routing())
                .unwrap_err()
                .contains("attempt")
        );
        let mut other = record.clone();
        other.training_id = uuid::Uuid::new_v4().to_string();
        assert!(
            other
                .validate(&plan, &[0], &training_id, routing())
                .unwrap_err()
                .contains("training")
        );
        let mut other = record.clone();
        other.routing.num_segments = 3;
        assert!(
            other
                .validate(&plan, &[0], &training_id, routing())
                .unwrap_err()
                .contains("routing")
        );
        let mut other = record.clone();
        other.files = vec![indexed_decision(0, 4), indexed_decision(1, 1)];
        assert!(
            other
                .validate(&plan, &[0], &training_id, routing())
                .unwrap_err()
                .contains("assigned set")
        );
    }

    #[test]
    fn task_record_file_decisions_are_validated() {
        let plan = plan(2);
        let training_id = uuid::Uuid::new_v4().to_string();
        // Indexed rows beyond the plan's pinned count.
        let claimed = record(
            &plan,
            0,
            1,
            &training_id,
            vec![indexed_decision(0, 11)],
            vec![descriptor(&plan, 0, 1, 0, 0, 11)],
            vec![1],
        );
        assert!(
            claimed
                .validate(&plan, &[0], &training_id, routing())
                .unwrap_err()
                .contains("pins 10 physical rows")
        );
        // A fallback file set that does not match the assignment.
        let claimed = record(
            &plan,
            0,
            1,
            &training_id,
            vec![
                fallback_decision(0, "reason"),
                fallback_decision(0, "reason"),
            ],
            vec![],
            vec![0, 1],
        );
        assert!(
            claimed
                .validate(&plan, &[0], &training_id, routing())
                .unwrap_err()
                .contains("assigned set")
        );
        // A fallback decision claiming rows.
        let claimed = record(
            &plan,
            0,
            1,
            &training_id,
            vec![MapFileDecision {
                input_file_id: 0,
                indexed: false,
                indexed_rows: 3,
                fallback_reason: Some("reason".to_owned()),
            }],
            vec![],
            vec![0, 1],
        );
        assert!(
            claimed
                .validate(&plan, &[0], &training_id, routing())
                .unwrap_err()
                .contains("contributes no indexed rows")
        );
        // A fallback decision without a reason.
        let claimed = record(
            &plan,
            0,
            1,
            &training_id,
            vec![MapFileDecision {
                input_file_id: 0,
                indexed: false,
                indexed_rows: 0,
                fallback_reason: None,
            }],
            vec![],
            vec![0, 1],
        );
        assert!(
            claimed
                .validate(&plan, &[0], &training_id, routing())
                .unwrap_err()
                .contains("must carry a reason")
        );
        // An indexed decision with a reason.
        let claimed = record(
            &plan,
            0,
            1,
            &training_id,
            vec![MapFileDecision {
                input_file_id: 0,
                indexed: true,
                indexed_rows: 1,
                fallback_reason: Some("stray".to_owned()),
            }],
            vec![descriptor(&plan, 0, 1, 0, 0, 1)],
            vec![1],
        );
        assert!(
            claimed
                .validate(&plan, &[0], &training_id, routing())
                .unwrap_err()
                .contains("must not carry a fallback reason")
        );
    }

    #[test]
    fn task_record_spills_are_validated() {
        let plan = plan(1);
        let training_id = uuid::Uuid::new_v4().to_string();
        let record = record(
            &plan,
            0,
            1,
            &training_id,
            vec![indexed_decision(0, 2)],
            vec![descriptor(&plan, 0, 1, 0, 0, 2)],
            vec![1],
        );
        record
            .validate(&plan, &[0], &training_id, routing())
            .unwrap();

        // A key that does not derive from the identity.
        let mut other = record.clone();
        other.spills[0].key.push('x');
        assert!(
            other
                .validate(&plan, &[0], &training_id, routing())
                .unwrap_err()
                .contains("derived key")
        );
        // An ordinal outside [0, S).
        let mut other = record.clone();
        other.spills[0] = descriptor(&plan, 0, 1, 5, 0, 2);
        other.empty_ordinals = vec![];
        assert!(
            other
                .validate(&plan, &[0], &training_id, routing())
                .unwrap_err()
                .contains("outside")
        );
        // An ordinal both spilled and empty.
        let mut other = record.clone();
        other.empty_ordinals = vec![0, 1];
        assert!(
            other
                .validate(&plan, &[0], &training_id, routing())
                .unwrap_err()
                .contains("both spilled and empty")
        );
        // An ordinal that is neither spilled nor empty.
        let mut other = record.clone();
        other.files[0].indexed_rows = 0;
        other.spills.clear();
        other.empty_ordinals = vec![1];
        assert!(
            other
                .validate(&plan, &[0], &training_id, routing())
                .unwrap_err()
                .contains("partition [0, S)")
        );
        // Duplicate empty declarations.
        let mut other = record.clone();
        other.files[0].indexed_rows = 0;
        other.spills.clear();
        other.empty_ordinals = vec![0, 0];
        assert!(
            other
                .validate(&plan, &[0], &training_id, routing())
                .unwrap_err()
                .contains("duplicates")
        );
        // Indexed rows outrunning the spill records.
        let mut other = record.clone();
        other.spills[0].record_count = 1;
        assert!(
            other
                .validate(&plan, &[0], &training_id, routing())
                .unwrap_err()
                .contains("records but the indexed files claim")
        );
    }

    // ---- budgets ---------------------------------------------------------

    #[test]
    fn map_budgets_are_validated() {
        let budget = MapBudget::default();
        assert_eq!(budget.validate(8).map_err(|_| ()), Ok(()));
        let budget = MapBudget {
            max_buffered_records: 0,
            ..MapBudget::default()
        };
        assert_eq!(
            budget.validate(8).unwrap_err(),
            "max_buffered_records must be positive"
        );
        let budget = MapBudget {
            max_inflight_uploads: 0,
            ..MapBudget::default()
        };
        assert_eq!(
            budget.validate(8).unwrap_err(),
            "max_inflight_uploads must be positive"
        );
        let budget = MapBudget {
            max_inflight_decode_bytes: 0,
            ..MapBudget::default()
        };
        assert_eq!(
            budget.validate(8).unwrap_err(),
            "max_inflight_decode_bytes must be positive"
        );
        let budget = MapBudget {
            check_every_row_groups: 0,
            ..MapBudget::default()
        };
        assert_eq!(
            budget.validate(8).unwrap_err(),
            "check_every_row_groups must be positive"
        );
        // A part budget below header + one record + the trailer is illegal.
        let smallest = bytes_of(MIN_HEADER_LEN) + u64::from(record_len(8)) + bytes_of(TRAILER_LEN);
        let budget = MapBudget {
            max_part_bytes: smallest - 1,
            ..MapBudget::default()
        };
        assert!(budget.validate(8).unwrap_err().contains("max_part_bytes"));
        // Exactly the smallest legal budget passes.
        let budget = MapBudget {
            max_part_bytes: smallest,
            ..MapBudget::default()
        };
        assert_eq!(budget.validate(8).map_err(|_| ()), Ok(()));
    }

    // ---- spill keys ------------------------------------------------------

    #[test]
    fn spill_keys_are_closed_and_attempt_unique() {
        let first = spill_part_key("default", "idx", "p", 1, 2, 3, 4);
        assert_eq!(
            first,
            "_tarn/v1/tenants/default/staging/idx/p/seg_3/from_task_1_2_4.spill"
        );
        let second = spill_part_key("default", "idx", "p", 1, 2, 3, 5);
        assert_ne!(first, second, "a new part never reuses a key");
        let other_attempt = spill_part_key("default", "idx", "p", 1, 3, 3, 4);
        assert_ne!(first, other_attempt, "a retry never reuses a key");
    }
}
