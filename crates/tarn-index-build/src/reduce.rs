//! Stage 3 — Reduce: bounded merge of accepted spills into immutable TIDX
//! segments, with explicit empty results and per-ordinal completion records
//! (index build design §3 Stage 3, §8, §9, §10).
//!
//! One Reduce task owns one segment ordinal. It consumes only the accepted
//! manifest's descriptors — never a prefix listing, never the source
//! Parquet: the worker holds no Source store at all, so a source read is
//! unrepresentable by construction. Each accepted spill part is read whole
//! (parts are byte-bounded by the Map budget), re-validated against the
//! frozen bindings, and filtered down to the manifest's indexed files,
//! which is where a mixed spill's whole-file-fallback contributions are
//! excluded. Filtered records flow into bounded sorted runs on local
//! temporary disk, then through a limited fan-in multiway merge that
//! streams one cluster after another into consecutive Chunks. Nothing
//! unbounded is ever held: not the partition, not a cluster, not all
//! spills — a run budget, a per-run read buffer, a fan-in cap, and a
//! chunk-payload target bound every working set, and lost local runs are
//! simply rebuilt from the accepted spills on the next attempt.
//!
//! Segment-local identities are assigned before the first chunk is written:
//! the ordinal's contributing files (collected during run formation) become
//! the segment's `FileManifest` in ascending `input_file_id` order, and a
//! locator's `file_id` is that rank — deterministic across retries, and
//! cross-segment grouping keys stay the plan's canonical URIs (pinned
//! Iceberg data files are immutable, so the URI doubles as the content
//! identity; a future hash scheme extends the opaque field without a
//! format change).
//!
//! Nonempty ordinals upload one immutable `.tidx` through a bounded
//! streaming writer (chunks, never the whole object), then validate the
//! remote object by bounded readback — identity, length, every required
//! section and chunk checksum, and the directory semantics — and only then
//! persist the completion record. Empty ordinals (no accepted parts, or
//! every record excluded by fallback) persist an explicit empty result and
//! produce no TIDX. Every attempt mints a fresh segment UUID and object
//! key; a completed upload without its record is an inert orphan, and
//! record acceptance is the driver's independent verification step.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tarn_index::crc32c::{Crc32c, crc32c};
use tarn_index::identity::{
    IndexGeneration, LocalClusterId, LocalFileId, PhysicalRowOffset, PlanId, SegmentId,
    SegmentOrdinal, TrainingId,
};
use tarn_index::routing::ClusterRouting;
use tarn_index::spill::{SpillBinding, SpillLimits, SpillReader, record_len};
use tarn_index::tidx::records::{
    ChunkDirEntry, ChunkRowSpec, ClusterDirEntry, FileManifest, ManifestFile, VectorConfig,
    chunk_payload_len,
};
use tarn_index::tidx::verify::{parse_footer, parse_tail};
use tarn_index::tidx::writer::{EncodedChunk, SegmentSpec, SegmentWriter, WriterLimits};
use tarn_index::tidx::{CHUNK_ALIGN, MIN_FILE_LEN, SectionKind, TRAILER_LEN};
use tarn_storage::opendal::ObjectStore;

use crate::manifest::{AcceptedManifest, AcceptedSpill};
use crate::map::MapRouting;
use crate::plan::{BuildPlanRecord, indexes_prefix, staging_prefix};
use crate::stage::{StageCheckpoint, StageStop, unix_now};

/// Reduce completion-record schema version. Changing the layout changes the
/// version.
pub const REDUCE_RECORD_SCHEMA_VERSION: u32 = 1;
/// The frozen output-list schema version.
pub const OUTPUTS_SCHEMA_VERSION: u32 = 1;
/// Local sorted-run file magic.
const RUN_MAGIC: [u8; 4] = *b"TRUN";
/// Local sorted-run header: magic, version, `record_len`, count, dimension.
const RUN_HEADER_LEN: usize = 16;
/// Fixed part of a run record, before the code bytes — the spill record's
/// layout without its header fields.
const RUN_RECORD_FIXED_LEN: usize = 20;

/// Prefix holding one ordinal's completion records; recovery lists it to
/// discover the attempts that ran.
#[must_use]
pub fn reduce_ordinal_prefix(tenant: &str, index_id: &str, plan_id: &str, ordinal: u32) -> String {
    format!(
        "{}reduce-results/{ordinal}/",
        staging_prefix(tenant, index_id, plan_id)
    )
}

/// Object key of one Reduce attempt's completion record. The
/// (ordinal, attempt) pair is the identity: retries never overwrite
/// another attempt's record.
#[must_use]
pub fn reduce_record_key(
    tenant: &str,
    index_id: &str,
    plan_id: &str,
    ordinal: u32,
    attempt: u32,
) -> String {
    format!(
        "{}reduce-results/{ordinal}/{attempt}.json",
        staging_prefix(tenant, index_id, plan_id)
    )
}

/// Object key of one published segment object under its generation — the
/// layout the eventual index meta references.
#[must_use]
pub fn segment_object_key(
    tenant: &str,
    index_id: &str,
    index_generation: &str,
    segment_id: &str,
) -> String {
    format!(
        "{}{index_id}/generations/{index_generation}/segments/{segment_id}.tidx",
        indexes_prefix(tenant)
    )
}

/// Object key of one build's frozen output list — the durable endpoint of
/// this stage and the generation validation's binding.
#[must_use]
pub fn completed_outputs_key(tenant: &str, index_id: &str, plan_id: &str) -> String {
    format!(
        "{}completed-outputs.json",
        staging_prefix(tenant, index_id, plan_id)
    )
}

/// The Reduce-stage resource knobs. Driver-level runtime knobs like the
/// Map and sampling budgets: the plan pins inputs, the budgets bound the
/// resources one run spends merging them.
#[derive(Clone, Debug)]
pub struct ReduceBudget {
    /// Sort-buffer byte budget for run formation: buffered records spill
    /// to a sorted local run once their bytes would exceed it.
    pub max_run_bytes: u64,
    /// One open run's read buffer during merging and write buffer during
    /// run output.
    pub merge_read_buffer_bytes: usize,
    /// Maximum runs merged in one pass; more runs merge in multiple passes.
    pub max_fan_in: usize,
    /// One upload chunk's byte size — the streaming writer's unit of
    /// transfer, never the object size.
    pub upload_chunk_bytes: usize,
    /// Concurrent multipart parts the backend may upload at once.
    pub upload_concurrency: usize,
    /// Root of the local temporary disk for sorted runs and the in-progress
    /// segment. Disposable: everything under it is rebuilt from the
    /// accepted spills.
    pub temp_dir: PathBuf,
    /// One authoritative revision check per this many spill-part reads,
    /// plus a cheap cancellation probe per read and per uploaded chunk.
    pub check_every_parts: u32,
}

impl Default for ReduceBudget {
    fn default() -> Self {
        Self {
            max_run_bytes: 64 * 1024 * 1024,
            merge_read_buffer_bytes: 256 * 1024,
            max_fan_in: 32,
            upload_chunk_bytes: 4 * 1024 * 1024,
            upload_concurrency: 2,
            temp_dir: std::env::temp_dir(),
            check_every_parts: 8,
        }
    }
}

impl ReduceBudget {
    /// Validate the budgets against the plan before any I/O.
    ///
    /// # Errors
    /// A description of the invalid parameter.
    pub fn validate(&self, plan: &BuildPlanRecord) -> Result<(), String> {
        let record = u64::from(record_len(plan.dimension));
        if self.max_run_bytes < record {
            return Err(format!(
                "max_run_bytes ({}) cannot hold one {record}-byte record",
                self.max_run_bytes
            ));
        }
        if self.merge_read_buffer_bytes < usize::try_from(record).unwrap_or(usize::MAX) {
            return Err(format!(
                "merge_read_buffer_bytes ({}) is smaller than one record ({record} bytes)",
                self.merge_read_buffer_bytes
            ));
        }
        if self.max_fan_in < 2 {
            return Err("max_fan_in must be at least 2".to_owned());
        }
        if self.upload_chunk_bytes == 0 {
            return Err("upload_chunk_bytes must be positive".to_owned());
        }
        if self.upload_concurrency == 0 {
            return Err("upload_concurrency must be positive".to_owned());
        }
        if self.check_every_parts == 0 {
            return Err("check_every_parts must be positive".to_owned());
        }
        let one_row = chunk_payload_len(1, plan.dimension)
            .map_err(|err| format!("the plan's dimension cannot form a chunk: {err}"))?;
        if plan.config.chunk_payload_target_bytes < one_row {
            return Err(format!(
                "chunk_payload_target_bytes ({}) cannot hold one chunk's fixed layout \
                 ({one_row} bytes)",
                plan.config.chunk_payload_target_bytes
            ));
        }
        Ok(())
    }
}

/// Per-file accepted-row accounting one Reduce result reports: the
/// generation coverage audit sums these across ordinals and compares them
/// per file against the accepted manifest — row totals alone cannot detect
/// a duplicate paired with an omission (design §10).
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ReduceFileCount {
    pub input_file_id: u32,
    pub rows: u64,
}

/// What one Reduce attempt produced for its ordinal.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum ReduceOutcome {
    /// One immutable TIDX object, uploaded and readback-validated before
    /// this record existed.
    Segment {
        segment_id: String,
        key: String,
        length: u64,
        total_vectors: u64,
        chunk_count: u32,
        nonempty_clusters: u32,
        /// The footer checksum the trailer carries — the driver's cheap
        /// independent identity/checksum recheck compares against it.
        footer_crc32c: u32,
        /// Streaming CRC32C over the uploaded bytes, computed while
        /// uploading. Recorded provenance for later audits.
        object_crc32c: u32,
        /// Per-file accepted-row counts, ascending by `input_file_id`.
        files: Vec<ReduceFileCount>,
    },
    /// The ordinal provably holds no accepted records: no spill parts name
    /// it, or every record its parts carry was excluded by whole-file
    /// fallback. No TIDX is produced.
    Empty {
        /// Always a statement about the accepted inputs, never about
        /// transient failures.
        reason: String,
    },
}

/// One Reduce attempt's completion record — the durable "this ordinal
/// succeeded" marker. Persisted after the outcome it names was uploaded
/// and validated, under [`reduce_record_key`]. The record binds the
/// accepted manifest it consumed: outputs of different manifests never
/// mix.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReduceTaskRecord {
    pub schema_version: u32,
    pub index_id: String,
    pub plan_id: String,
    pub index_generation: String,
    /// The accepted manifest this attempt consumed.
    pub manifest_id: String,
    pub training_id: String,
    pub routing: MapRouting,
    pub ordinal: u32,
    pub attempt: u32,
    pub outcome: ReduceOutcome,
    pub completed_at_unix: u64,
}

impl ReduceTaskRecord {
    /// Structural validation against the plan, the accepted manifest it
    /// must bind, and the frozen training/routing. Durable-truth checks
    /// (the remote object's envelope) are the caller's acceptance step.
    ///
    /// # Errors
    /// A description of the first violated invariant.
    ///
    /// # Panics
    /// Never: the trained-manifest routing access sits behind the identity
    /// checks that establish the build's own binding.
    #[allow(clippy::too_many_lines)] // one invariant table, walked once
    pub fn validate(
        &self,
        plan: &BuildPlanRecord,
        manifest: &AcceptedManifest,
        training_id: &str,
        routing: MapRouting,
    ) -> Result<(), String> {
        if self.schema_version != REDUCE_RECORD_SCHEMA_VERSION {
            return Err(format!(
                "reduce record schema version {} is not supported",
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
                    "reduce record claims {field} `{stored}` but the plan pins `{expected}`"
                ));
            }
        }
        if self.manifest_id != manifest.manifest_id {
            return Err(format!(
                "reduce record consumed manifest `{}` but the build froze `{}`",
                self.manifest_id, manifest.manifest_id
            ));
        }
        if self.training_id != training_id {
            return Err(format!(
                "reduce record encoded with training `{}` but the build froze `{training_id}`",
                self.training_id
            ));
        }
        if self.routing != routing {
            return Err(format!(
                "reduce record routing K={} S={} disagrees with the frozen routing K={} S={}",
                self.routing.num_clusters,
                self.routing.num_segments,
                routing.num_clusters,
                routing.num_segments
            ));
        }
        if self.ordinal >= routing.num_segments {
            return Err(format!(
                "reduce ordinal {} is outside [0, {})",
                self.ordinal, routing.num_segments
            ));
        }
        if self.attempt == 0 {
            return Err("attempt numbering starts at 1".to_owned());
        }
        match &self.outcome {
            ReduceOutcome::Segment {
                segment_id,
                key,
                length,
                total_vectors,
                chunk_count,
                nonempty_clusters,
                files,
                ..
            } => {
                let Ok(uuid) = uuid::Uuid::parse_str(segment_id) else {
                    return Err("segment_id is not a UUID".to_owned());
                };
                let derived = segment_object_key(
                    &plan.tenant,
                    &plan.index_id,
                    &plan.index_generation,
                    &uuid.to_string(),
                );
                if *key != derived {
                    return Err(format!(
                        "segment key `{key}` does not match the derived key `{derived}`"
                    ));
                }
                if *length < MIN_FILE_LEN {
                    return Err(format!(
                        "segment length {length} is below the format minimum {MIN_FILE_LEN}"
                    ));
                }
                if *total_vectors == 0 {
                    return Err("a segment outcome must carry vectors".to_owned());
                }
                if *chunk_count == 0 {
                    return Err("a segment outcome must carry chunks".to_owned());
                }
                if *nonempty_clusters == 0
                    || *nonempty_clusters > manifest.routing.expect("trained manifest").num_clusters
                {
                    return Err(format!(
                        "nonempty_clusters {nonempty_clusters} is outside 1..=K"
                    ));
                }
                if files.is_empty() {
                    return Err("a segment outcome must name contributing files".to_owned());
                }
                let indexed: BTreeMap<u32, u64> = manifest
                    .indexed_files
                    .iter()
                    .map(|file| (file.input_file_id, file.indexed_row_count))
                    .collect();
                let mut total = 0u64;
                for (index, file) in files.iter().enumerate() {
                    let Some(&allowed) = indexed.get(&file.input_file_id) else {
                        return Err(format!(
                            "segment outcome claims input file {} which the accepted manifest \
                             does not index",
                            file.input_file_id
                        ));
                    };
                    if file.rows == 0 {
                        return Err(format!(
                            "input file {} contributes no rows to the segment outcome",
                            file.input_file_id
                        ));
                    }
                    if file.rows > allowed {
                        return Err(format!(
                            "input file {} claims {} rows but the manifest indexes {allowed}",
                            file.input_file_id, file.rows
                        ));
                    }
                    if index > 0 && file.input_file_id <= files[index - 1].input_file_id {
                        return Err("segment outcome files are not strictly ascending".to_owned());
                    }
                    total += file.rows;
                }
                if total != *total_vectors {
                    return Err(format!(
                        "segment outcome files carry {total} rows but total_vectors is \
                         {total_vectors}"
                    ));
                }
            }
            ReduceOutcome::Empty { reason } => {
                if reason.is_empty() {
                    return Err("an empty outcome must carry a reason".to_owned());
                }
            }
        }
        Ok(())
    }
}

/// What one Reduce attempt persisted, as the worker returns it to the
/// driver.
#[derive(Clone, Debug)]
pub struct ReduceAttemptSuccess {
    pub ordinal: u32,
    pub attempt: u32,
    pub record: ReduceTaskRecord,
}

/// One accepted output of the frozen output list: exactly one per ordinal.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AcceptedOutput {
    pub ordinal: u32,
    pub attempt: u32,
    pub outcome: ReduceOutcome,
}

/// The frozen output list (design §3's `completed-outputs.json`): exactly
/// one selected completion per ordinal, all bound to the same accepted
/// manifest and training. Frozen once after every ordinal completed;
/// recovery verifies and reuses it, never replaces it. This is the stage's
/// durable endpoint and the generation validation's binding.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OutputsManifest {
    pub schema_version: u32,
    pub index_id: String,
    pub plan_id: String,
    pub index_generation: String,
    pub manifest_id: String,
    /// `None` for a declared scan-only generation, whose output list is
    /// empty (§5's null routing/training contract).
    pub training_id: Option<String>,
    pub routing: Option<MapRouting>,
    /// One entry per ordinal in `[0, S)`, ascending; empty for scan-only.
    pub outputs: Vec<AcceptedOutput>,
    /// Per-file accepted-row totals across every segment output. Equal, per
    /// file, to the accepted manifest's counts — checked at freeze time.
    pub indexed_file_rows: Vec<ReduceFileCount>,
    pub created_at_unix: u64,
}

impl OutputsManifest {
    /// Derive the output list from one accepted Reduce record per ordinal
    /// and cross-check the per-file accounting against the accepted
    /// manifest (design §10: per-file accounting, not just totals).
    ///
    /// # Errors
    /// A missing or duplicate ordinal, a record that does not validate, or
    /// per-file row totals that disagree with the manifest.
    ///
    /// # Panics
    /// Only on a caller contract violation: a routing without a training
    /// id, which never happens through the driver.
    #[allow(clippy::too_many_lines)] // the accounting cross-check, spelled out
    pub fn derive(
        plan: &BuildPlanRecord,
        manifest: &AcceptedManifest,
        training_id: Option<&str>,
        routing: Option<MapRouting>,
        accepted: &[(u32, u32, &ReduceTaskRecord)],
    ) -> Result<Self, String> {
        let mut outputs = Vec::new();
        let mut totals: BTreeMap<u32, u64> = BTreeMap::new();
        let Some(routing) = routing else {
            if !accepted.is_empty() {
                return Err("a scan-only build has no reduce records".to_owned());
            }
            return Ok(Self {
                schema_version: OUTPUTS_SCHEMA_VERSION,
                index_id: plan.index_id.clone(),
                plan_id: plan.plan_id.clone(),
                index_generation: plan.index_generation.clone(),
                manifest_id: manifest.manifest_id.clone(),
                training_id: None,
                routing: None,
                outputs: Vec::new(),
                indexed_file_rows: Vec::new(),
                created_at_unix: unix_now(),
            });
        };
        let training = training_id.expect("a trained manifest binds training");
        for ordinal in 0..routing.num_segments {
            let mut selected = accepted.iter().filter(|(o, _, _)| *o == ordinal);
            let Some((_, attempt, record)) = selected.next() else {
                return Err(format!("ordinal {ordinal} has no accepted reduce record"));
            };
            if selected.next().is_some() {
                return Err(format!(
                    "ordinal {ordinal} has more than one accepted record"
                ));
            }
            record
                .validate(plan, manifest, training, routing)
                .map_err(|err| format!("ordinal {ordinal}'s record is invalid: {err}"))?;
            if record.ordinal != ordinal {
                return Err(format!(
                    "accepted record names ordinal {} for ordinal {ordinal}",
                    record.ordinal
                ));
            }
            if let ReduceOutcome::Segment { files, .. } = &record.outcome {
                for file in files {
                    *totals.entry(file.input_file_id).or_default() += file.rows;
                }
            }
            outputs.push(AcceptedOutput {
                ordinal,
                attempt: *attempt,
                outcome: record.outcome.clone(),
            });
        }
        // Files the manifest indexes with zero rows (e.g. fully
        // position-deleted inputs) contribute nothing anywhere; every other
        // indexed file must appear in exactly the segment outputs that hold
        // its rows, with the exact per-file count.
        let mut indexed_nonzero = 0u64;
        for indexed in &manifest.indexed_files {
            if indexed.indexed_row_count == 0 {
                continue;
            }
            indexed_nonzero += 1;
            let Some(&total) = totals.get(&indexed.input_file_id) else {
                return Err(format!(
                    "no segment output carries input file {} which the manifest indexes",
                    indexed.input_file_id
                ));
            };
            if total != indexed.indexed_row_count {
                return Err(format!(
                    "input file {} totals {total} rows across segments but the manifest \
                     indexes {}",
                    indexed.input_file_id, indexed.indexed_row_count
                ));
            }
        }
        if u64::try_from(totals.len()).unwrap_or(u64::MAX) != indexed_nonzero {
            return Err(format!(
                "segment outputs account for {} files but the manifest indexes {indexed_nonzero} \
                 with rows",
                totals.len()
            ));
        }
        let indexed_file_rows = totals
            .into_iter()
            .map(|(input_file_id, rows)| ReduceFileCount {
                input_file_id,
                rows,
            })
            .collect();
        Ok(Self {
            schema_version: OUTPUTS_SCHEMA_VERSION,
            index_id: plan.index_id.clone(),
            plan_id: plan.plan_id.clone(),
            index_generation: plan.index_generation.clone(),
            manifest_id: manifest.manifest_id.clone(),
            training_id: Some(training.to_owned()),
            routing: Some(routing),
            outputs,
            indexed_file_rows,
            created_at_unix: unix_now(),
        })
    }

    /// Structural validation plus equality with the content the named
    /// records derive: a frozen output list is reused as a whole, never
    /// silently re-derived (the accepted manifest's rule).
    ///
    /// # Errors
    /// A description of the first violated invariant.
    pub fn validate(
        &self,
        plan: &BuildPlanRecord,
        manifest: &AcceptedManifest,
        training_id: Option<&str>,
        routing: Option<MapRouting>,
        accepted: &[(u32, u32, &ReduceTaskRecord)],
    ) -> Result<(), String> {
        if self.schema_version != OUTPUTS_SCHEMA_VERSION {
            return Err(format!(
                "output list schema version {} is not supported",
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
            ("manifest_id", &self.manifest_id, &manifest.manifest_id),
        ] {
            if stored != expected {
                return Err(format!(
                    "output list claims {field} `{stored}` but the build pins `{expected}`"
                ));
            }
        }
        if self.training_id.as_deref() != training_id {
            return Err("output list training binding disagrees with the build".to_owned());
        }
        if self.routing != routing {
            return Err("output list routing disagrees with the build".to_owned());
        }
        let mut derived = Self::derive(plan, manifest, training_id, routing, accepted)?;
        derived.created_at_unix = self.created_at_unix;
        if derived.outputs != self.outputs || derived.indexed_file_rows != self.indexed_file_rows {
            return Err(
                "the frozen output list does not match the content its records derive".to_owned(),
            );
        }
        Ok(())
    }
}

/// One Reduce attempt's worker (design §8): read the ordinal's accepted
/// parts, filter to the accepted files, form bounded sorted runs, merge
/// under a fan-in cap, stream clusters into chunks, upload through the
/// bounded streaming writer, validate the remote object, and persist the
/// completion record. Any stop before the record leaves an orphaned
/// segment and no record — recovery retries the ordinal with a fresh
/// segment identity.
pub struct ReduceWorker<C: StageCheckpoint> {
    pub plan: BuildPlanRecord,
    /// The catalog store the build's durable state lives in. The worker
    /// holds no Source store: Reduce never reads source Parquet.
    pub state: ObjectStore,
    pub manifest: Arc<AcceptedManifest>,
    pub training: tarn_index::training::Training,
    pub training_id: String,
    pub routing: MapRouting,
    pub ordinal: u32,
    pub attempt: u32,
    pub budget: ReduceBudget,
    pub checkpoint: Arc<C>,
}

impl<C: StageCheckpoint> ReduceWorker<C> {
    /// Run the attempt: the §3 persistence order is segment object →
    /// remote validation → completion record → success report.
    ///
    /// # Errors
    /// The checkpoint's stop verdicts, missing/corrupt accepted spills,
    /// and persistence faults.
    pub async fn run(self) -> Result<ReduceAttemptSuccess, StageStop> {
        self.budget
            .validate(&self.plan)
            .map_err(StageStop::Failed)?;
        let dir = self.budget.temp_dir.join(format!(
            "tarn-reduce-{}-{}-{}",
            self.plan.plan_id, self.ordinal, self.attempt
        ));
        // Everything under the attempt directory is disposable: a stale
        // directory from a dead process is removed, runs are rebuilt from
        // the accepted spills, and the directory is removed on both exit
        // paths.
        if dir.exists() {
            std::fs::remove_dir_all(&dir)
                .map_err(|err| StageStop::Failed(format!("temp dir cleanup failed: {err}")))?;
        }
        std::fs::create_dir_all(&dir)
            .map_err(|err| StageStop::Failed(format!("temp dir creation failed: {err}")))?;
        let outcome = self.execute(&dir).await;
        let _ = std::fs::remove_dir_all(&dir);
        let record = outcome?;
        Ok(ReduceAttemptSuccess {
            ordinal: self.ordinal,
            attempt: self.attempt,
            record,
        })
    }

    /// The attempt body: parts → runs → merge → segment → upload → verify
    /// → record.
    ///
    /// # Errors
    /// Any stage failure or stop verdict.
    async fn execute(&self, dir: &Path) -> Result<ReduceTaskRecord, StageStop> {
        let formation = self.read_parts_and_form_runs(dir).await?;
        // The gate between the parts and the record decides which shape a
        // mid-write invalidation takes: no record means the ordinal did not
        // complete, never that it completed with a missing outcome — the
        // same rule the segment path applies after its upload.
        self.checkpoint.checkpoint().await?;
        if formation.total == 0 {
            // Explicit empty result: no TIDX is produced (design §8). The
            // reason states which shape of emptiness this was.
            let reason = if formation.parts_read == 0 {
                format!(
                    "the accepted manifest declares no spill parts for ordinal {}",
                    self.ordinal
                )
            } else {
                format!(
                    "every record of ordinal {} was excluded by whole-file fallback",
                    self.ordinal
                )
            };
            let record = self.record(ReduceOutcome::Empty { reason });
            self.persist_record(&record).await?;
            return Ok(record);
        }

        let segment = self.assemble_segment(dir, formation).await?;
        // The gate between the validated upload and the record decides
        // which shape a mid-write invalidation takes: no record means the
        // ordinal did not complete, never that it completed without a
        // validated object.
        self.checkpoint.checkpoint().await?;
        let record = self.record(segment);
        self.persist_record(&record).await?;
        Ok(record)
    }

    fn record(&self, outcome: ReduceOutcome) -> ReduceTaskRecord {
        ReduceTaskRecord {
            schema_version: REDUCE_RECORD_SCHEMA_VERSION,
            index_id: self.plan.index_id.clone(),
            plan_id: self.plan.plan_id.clone(),
            index_generation: self.plan.index_generation.clone(),
            manifest_id: self.manifest.manifest_id.clone(),
            training_id: self.training_id.clone(),
            routing: self.routing,
            ordinal: self.ordinal,
            attempt: self.attempt,
            outcome,
            completed_at_unix: unix_now(),
        }
    }

    async fn persist_record(&self, record: &ReduceTaskRecord) -> Result<(), StageStop> {
        let bytes = serde_json::to_vec_pretty(record)
            .map_err(|err| StageStop::Failed(format!("record encoding failed: {err}")))?;
        let key = reduce_record_key(
            &self.plan.tenant,
            &self.plan.index_id,
            &self.plan.plan_id,
            self.ordinal,
            self.attempt,
        );
        self.state
            .create_new(&key, &bytes)
            .await
            .map_err(|err| StageStop::Failed(format!("record persistence failed: {err}")))
    }

    /// Read this ordinal's accepted spill descriptors, re-validate each
    /// against the frozen bindings, filter to the accepted indexed files,
    /// and form bounded sorted runs. Collects the contributing file set and
    /// per-file row counts as it goes.
    ///
    /// # Errors
    /// Missing, corrupt or misbound parts, I/O failures, and stop verdicts.
    #[allow(clippy::too_many_lines)] // the part contract, spelled out once
    async fn read_parts_and_form_runs(&self, dir: &Path) -> Result<RunFormation, StageStop> {
        let parts: Vec<&AcceptedSpill> = self
            .manifest
            .spills
            .iter()
            .filter(|spill| spill.target_ordinal == self.ordinal)
            .collect();
        let accepted: BTreeSet<u32> = self
            .manifest
            .indexed_files
            .iter()
            .map(|file| file.input_file_id)
            .collect();
        let generation = IndexGeneration::from_uuid(parse_uuid(
            &self.plan.index_generation,
            "plan index_generation",
        )?);
        let training = TrainingId::from_uuid(parse_uuid(&self.training_id, "training id")?);
        let plan_id = PlanId::from_uuid(parse_uuid(&self.plan.plan_id, "plan plan_id")?);
        ClusterRouting::new(self.routing.num_clusters, self.routing.num_segments)
            .map_err(|err| StageStop::Failed(format!("frozen routing is invalid: {err}")))?;
        let mut formation = RunFormation::new(
            dir,
            self.plan.dimension,
            self.budget.max_run_bytes,
            self.budget.merge_read_buffer_bytes,
        );

        for spill in parts {
            self.checkpoint.checkpoint().await?;
            let bytes = self
                .state
                .read_plain(&spill.key)
                .await
                .map_err(|err| StageStop::Failed(format!("accepted spill read failed: {err}")))?
                .ok_or_else(|| {
                    StageStop::Failed(format!("accepted spill part `{}` is missing", spill.key))
                })?;
            if u64::try_from(bytes.len())
                .map_err(|_| StageStop::Failed("object length overflows u64".to_owned()))?
                != spill.length
            {
                return Err(StageStop::Failed(format!(
                    "accepted spill part `{}` is {} bytes but the manifest pins {}",
                    spill.key,
                    bytes.len(),
                    spill.length
                )));
            }
            let binding = SpillBinding {
                index_generation: generation,
                training_id: training,
                plan_id,
                target_ordinal: SegmentOrdinal::new(self.ordinal),
                dimension: self.plan.dimension,
                num_clusters: self.routing.num_clusters,
                num_segments: self.routing.num_segments,
            };
            let reader =
                SpillReader::open(&bytes, &binding, &SpillLimits::default()).map_err(|err| {
                    StageStop::Failed(format!(
                        "accepted spill part `{}` failed validation: {err}",
                        spill.key
                    ))
                })?;
            if reader.identity().task_id != spill.task_id
                || reader.identity().attempt_id != spill.attempt
                || reader.identity().part_id != spill.part_id
            {
                return Err(StageStop::Failed(format!(
                    "accepted spill part `{}` claims task {}/{}/{} but the manifest pins \
                     {}/{}/{}",
                    spill.key,
                    reader.identity().task_id,
                    reader.identity().attempt_id,
                    reader.identity().part_id,
                    spill.task_id,
                    spill.attempt,
                    spill.part_id
                )));
            }
            if reader.record_count() != spill.record_count {
                return Err(StageStop::Failed(format!(
                    "accepted spill part `{}` carries {} records but the manifest pins {}",
                    spill.key,
                    reader.record_count(),
                    spill.record_count
                )));
            }
            for record in reader.records() {
                // The mixed-spill exclusion: only accepted indexed files
                // may contribute (design §7.2).
                let file = record.input_file_id.get();
                if !accepted.contains(&file) {
                    continue;
                }
                formation.push(RunRecord {
                    cluster: record.global_cluster_id.get(),
                    input_file_id: file,
                    physical_row_offset: record.physical_row_offset.get(),
                    bias: record.bias,
                    multiplier: record.multiplier,
                    code: record.code.to_vec(),
                })?;
            }
            formation.parts_read += 1;
        }
        formation.finish()?;
        Ok(formation)
    }

    /// Merge the formed runs and assemble, upload and validate the
    /// segment. Returns the segment outcome.
    ///
    /// # Errors
    /// Merge failures, format violations, upload or validation failures,
    /// and stop verdicts.
    #[allow(clippy::too_many_lines)] // the streaming assembly, spelled out once
    async fn assemble_segment(
        &self,
        dir: &Path,
        formation: RunFormation,
    ) -> Result<ReduceOutcome, StageStop> {
        let cluster_routing =
            ClusterRouting::new(self.routing.num_clusters, self.routing.num_segments)
                .map_err(|err| StageStop::Failed(format!("frozen routing is invalid: {err}")))?;
        let start = cluster_routing.interval_start(self.ordinal);
        let interval_len = cluster_routing.interval_len(self.ordinal);
        let dimension = usize::try_from(self.plan.dimension).expect("dimension fits usize");

        // Segment-local file ids: contributing files ascending; the rank is
        // the locator's file_id. Fixed before the first chunk is written.
        let contributors: Vec<u32> = formation.contributors.iter().copied().collect();
        let file_ids: BTreeMap<u32, u32> = contributors
            .iter()
            .enumerate()
            .map(|(rank, &id)| (id, u32::try_from(rank).expect("file count fits u32")))
            .collect();
        let manifest_files: Vec<ManifestFile> = contributors
            .iter()
            .map(|&id| {
                let file = &self.plan.input_files[usize::try_from(id).expect("file id fits usize")];
                ManifestFile {
                    uri: file.uri.clone(),
                    object_identity: file.uri.clone(),
                    byte_len: file.file_size_in_bytes,
                    physical_row_count: file.record_count,
                    sequence_number: file.sequence_number,
                }
            })
            .collect();

        let runs = self.merge_to_fan_in(dir, formation.runs)?;
        let readers = runs
            .iter()
            .map(|run| {
                RunReader::open(run, self.budget.merge_read_buffer_bytes)
                    .map_err(|err| StageStop::Failed(format!("run reopen failed: {err}")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut merger = RunMerger::new(readers)
            .map_err(|err| StageStop::Failed(format!("merge start failed: {err}")))?;

        let spec = SegmentSpec {
            index_generation: IndexGeneration::from_uuid(parse_uuid(
                &self.plan.index_generation,
                "plan index_generation",
            )?),
            segment_id: SegmentId::generate(),
            training_id: TrainingId::from_uuid(parse_uuid(&self.training_id, "training id")?),
            vector_field_id: self.plan.vector_field_id.0,
            dimension: self.plan.dimension,
            metric: self.training.metric(),
            normalization: self.training.normalization(),
            zero_vector_policy: self.training.zero_vector_policy(),
            transform_kind: self.training.transform_kind(),
            routing: cluster_routing,
            segment_ordinal: self.ordinal,
            files: manifest_files,
            rotation: self.training.rotation().to_vec(),
            centroids: {
                let centroids = self.training.centroids();
                let first = usize::try_from(start).expect("cluster id fits usize") * dimension;
                let last = usize::try_from(start + interval_len).expect("cluster id fits usize")
                    * dimension;
                centroids
                    .get(first..last)
                    .ok_or_else(|| {
                        StageStop::Failed(
                            "frozen centroid table does not cover the ordinal's interval"
                                .to_owned(),
                        )
                    })?
                    .to_vec()
            },
        };
        let path = dir.join("segment.tidx");
        let file = std::fs::File::create(&path).map_err(|err| {
            StageStop::Failed(format!("segment temp file creation failed: {err}"))
        })?;
        let limits = WriterLimits {
            max_chunk_payload_bytes: self.plan.config.chunk_payload_target_bytes,
        };
        let mut writer = SegmentWriter::new(file, spec, limits)
            .map_err(|err| StageStop::Failed(format!("segment writer start failed: {err}")))?;
        let max_rows_per_chunk = max_rows_per_chunk(
            self.plan.config.chunk_payload_target_bytes,
            self.plan.dimension,
        );

        // Stream the merged records cluster by cluster into consecutive
        // chunks; every cluster of the routing interval — empty ones
        // included — is written, in ascending local order.
        let mut completed_local = 0u32;
        let mut open_local: Option<u32> = None;
        let mut rows: Vec<ChunkRowSpec> = Vec::new();
        let mut last_key: Option<(u32, u32, u32)> = None;
        let mut nonempty_clusters = 0u32;
        let mut total_vectors = 0u64;
        let mut written_rows: BTreeMap<u32, u64> = BTreeMap::new();
        while let Some(record) = merger
            .next()
            .map_err(|err| StageStop::Failed(format!("merge failed: {err}")))?
        {
            let key = (
                record.cluster,
                record.input_file_id,
                record.physical_row_offset,
            );
            if Some(key) == last_key {
                return Err(StageStop::Failed(format!(
                    "duplicate source-row identity (cluster {}, file {}, row {}) in ordinal {}",
                    record.cluster, record.input_file_id, record.physical_row_offset, self.ordinal
                )));
            }
            last_key = Some(key);
            if record.cluster < start || record.cluster >= start + interval_len {
                return Err(StageStop::Failed(format!(
                    "record cluster {} is outside ordinal {}'s interval [{start}, {})",
                    record.cluster,
                    self.ordinal,
                    start + interval_len
                )));
            }
            let local = record.cluster - start;
            if open_local != Some(local) {
                // Close the previous cluster's open chunk, then declare
                // every skipped (empty) cluster before this one.
                if let Some(done) = open_local {
                    write_open_chunk(&mut writer, done, &mut rows)?;
                    completed_local = done + 1;
                }
                while completed_local < local {
                    declare_empty_cluster(&mut writer, completed_local)?;
                    completed_local += 1;
                }
                open_local = Some(local);
                nonempty_clusters += 1;
            }
            if rows.len() >= max_rows_per_chunk {
                write_open_chunk(
                    &mut writer,
                    open_local.expect("the cluster was just opened"),
                    &mut rows,
                )?;
            }
            let rank = *file_ids
                .get(&record.input_file_id)
                .expect("contributor file");
            rows.push(ChunkRowSpec {
                code: record.code,
                bias: record.bias,
                multiplier: record.multiplier,
                file_id: LocalFileId::new(rank),
                physical_row_offset: PhysicalRowOffset::new(record.physical_row_offset),
            });
            total_vectors += 1;
            *written_rows.entry(record.input_file_id).or_default() += 1;
            if self.checkpoint.cancelled() {
                return Err(StageStop::Cancelled);
            }
        }
        if let Some(done) = open_local {
            write_open_chunk(&mut writer, done, &mut rows)?;
            completed_local = done + 1;
        }
        while completed_local < interval_len {
            declare_empty_cluster(&mut writer, completed_local)?;
            completed_local += 1;
        }
        let length = writer
            .finish()
            .map_err(|err| StageStop::Failed(format!("segment finish failed: {err}")))?;
        if written_rows != formation.rows_per_file {
            return Err(StageStop::Failed(
                "merged row accounting disagrees with the run formation accounting".to_owned(),
            ));
        }

        let tail = segment_tail_info(&path, length)?;
        let key = segment_object_key(
            &self.plan.tenant,
            &self.plan.index_id,
            &self.plan.index_generation,
            &tail.segment_id,
        );
        let object_crc32c = self
            .upload_and_verify(
                &path,
                &key,
                length,
                &tail.segment_id,
                &formation.rows_per_file,
            )
            .await?;
        Ok(ReduceOutcome::Segment {
            segment_id: tail.segment_id,
            key,
            length,
            total_vectors,
            chunk_count: tail.chunk_count,
            nonempty_clusters,
            footer_crc32c: tail.footer_crc32c,
            object_crc32c,
            files: formation
                .rows_per_file
                .iter()
                .map(|(&input_file_id, &rows)| ReduceFileCount {
                    input_file_id,
                    rows,
                })
                .collect(),
        })
    }

    /// Reduce the run list to at most `max_fan_in` runs through bounded
    /// merge passes.
    ///
    /// # Errors
    /// Local I/O failures.
    fn merge_to_fan_in(&self, dir: &Path, runs: Vec<RunMeta>) -> Result<Vec<RunMeta>, StageStop> {
        let mut runs = runs;
        let mut pass = 0u32;
        while runs.len() > self.budget.max_fan_in {
            let mut merged = Vec::new();
            for (group_index, group) in runs.chunks(self.budget.max_fan_in).enumerate() {
                let path = dir.join(format!("merge-{pass}-{group_index}.run"));
                let out = std::fs::File::create(&path)
                    .map_err(|err| StageStop::Failed(format!("run creation failed: {err}")))?;
                let mut out = BufWriter::with_capacity(self.budget.merge_read_buffer_bytes, out);
                let count = group.iter().map(|run| u64::from(run.count)).sum::<u64>();
                write_run_header(
                    &mut out,
                    usize::try_from(count).map_err(|_| {
                        StageStop::Failed("run record count overflows usize".to_owned())
                    })?,
                    self.plan.dimension,
                )
                .map_err(|err| StageStop::Failed(format!("run write failed: {err}")))?;
                let readers = group
                    .iter()
                    .map(|run| {
                        RunReader::open(run, self.budget.merge_read_buffer_bytes)
                            .map_err(|err| StageStop::Failed(format!("run reopen failed: {err}")))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let mut pass_merger = RunMerger::new(readers)
                    .map_err(|err| StageStop::Failed(format!("merge start failed: {err}")))?;
                while let Some(record) = pass_merger
                    .next()
                    .map_err(|err| StageStop::Failed(format!("merge failed: {err}")))?
                {
                    write_run_record(&mut out, &record)
                        .map_err(|err| StageStop::Failed(format!("run write failed: {err}")))?;
                }
                out.flush()
                    .map_err(|err| StageStop::Failed(format!("run write failed: {err}")))?;
                merged.push(RunMeta {
                    path,
                    count: u32::try_from(count).expect("count fits u32"),
                    dimension: self.plan.dimension,
                });
            }
            runs = merged;
            pass += 1;
        }
        Ok(runs)
    }

    /// Stream the local segment file through the bounded streaming writer
    /// and validate the remote object by bounded readback.
    ///
    /// # Errors
    /// Upload failures, an existing object at the key, and any readback
    /// violation.
    #[allow(clippy::too_many_lines)] // the upload contract, spelled out once
    async fn upload_and_verify(
        &self,
        path: &Path,
        key: &str,
        length: u64,
        segment_id: &str,
        rows_per_file: &BTreeMap<u32, u64>,
    ) -> Result<u32, StageStop> {
        self.checkpoint.checkpoint().await?;
        let mut writer = self
            .state
            .create_new_streaming(
                key,
                self.budget.upload_chunk_bytes,
                self.budget.upload_concurrency,
            )
            .await
            .map_err(|err| StageStop::Failed(format!("segment upload open failed: {err}")))?;
        let mut file = std::fs::File::open(path)
            .map_err(|err| StageStop::Failed(format!("segment temp file open failed: {err}")))?;
        let mut chunk = vec![0u8; self.budget.upload_chunk_bytes];
        let mut crc = Crc32c::new();
        let mut failure: Option<StageStop> = None;
        loop {
            if self.checkpoint.cancelled() {
                failure = Some(StageStop::Cancelled);
                break;
            }
            let read = match file.read(&mut chunk) {
                Ok(0) => break,
                Ok(read) => read,
                Err(err) => {
                    failure = Some(StageStop::Failed(format!(
                        "segment temp file read failed: {err}"
                    )));
                    break;
                }
            };
            crc.update(&chunk[..read]);
            if let Err(err) = writer.write(chunk[..read].to_vec()).await {
                failure = Some(StageStop::Failed(format!("segment upload failed: {err}")));
                break;
            }
        }
        let object_crc32c = crc.finish();
        if let Some(stop) = failure {
            let _ = writer.abort().await;
            return Err(stop);
        }
        if let Err(err) = writer.close().await {
            return Err(StageStop::Failed(format!(
                "segment upload close failed: {err}"
            )));
        }
        verify_uploaded_segment(
            &self.state,
            &self.plan,
            &self.manifest,
            self.ordinal,
            segment_id,
            key,
            length,
            rows_per_file,
        )
        .await
        .map_err(StageStop::Failed)?;
        Ok(object_crc32c)
    }
}

fn write_open_chunk(
    writer: &mut SegmentWriter<std::fs::File>,
    cluster: u32,
    rows: &mut Vec<ChunkRowSpec>,
) -> Result<(), StageStop> {
    debug_assert!(!rows.is_empty(), "an open chunk holds rows");
    let chunk = EncodedChunk {
        cluster: LocalClusterId::new(cluster),
        rows: std::mem::take(rows),
    };
    writer
        .write_chunk(&chunk)
        .map_err(|err| StageStop::Failed(format!("chunk write failed: {err}")))
}

fn declare_empty_cluster(
    writer: &mut SegmentWriter<std::fs::File>,
    local: u32,
) -> Result<(), StageStop> {
    writer
        .write_chunk(&EncodedChunk {
            cluster: LocalClusterId::new(local),
            rows: Vec::new(),
        })
        .map_err(|err| StageStop::Failed(format!("empty cluster declaration failed: {err}")))
}

fn parse_uuid(value: &str, what: &'static str) -> Result<uuid::Uuid, StageStop> {
    uuid::Uuid::parse_str(value).map_err(|_| StageStop::Failed(format!("{what} is not a UUID")))
}

/// One run formation's accumulated state: bounded buffers, the sorted runs
/// they spilled to, and the per-file accounting the completion record
/// carries.
struct RunFormation {
    dir: PathBuf,
    dimension: u32,
    record_bytes: u64,
    max_run_bytes: u64,
    write_buffer_bytes: usize,
    buffer: Vec<RunRecord>,
    buffered_bytes: u64,
    runs: Vec<RunMeta>,
    contributors: BTreeSet<u32>,
    rows_per_file: BTreeMap<u32, u64>,
    total: u64,
    parts_read: usize,
}

impl RunFormation {
    fn new(dir: &Path, dimension: u32, max_run_bytes: u64, write_buffer_bytes: usize) -> Self {
        Self {
            dir: dir.to_path_buf(),
            dimension,
            record_bytes: u64::from(record_len(dimension)),
            max_run_bytes,
            write_buffer_bytes,
            buffer: Vec::new(),
            buffered_bytes: 0,
            runs: Vec::new(),
            contributors: BTreeSet::new(),
            rows_per_file: BTreeMap::new(),
            total: 0,
            parts_read: 0,
        }
    }

    /// Buffer one accepted record, spilling a sorted run when the byte
    /// budget would be exceeded.
    ///
    /// # Errors
    /// Local I/O failures while spilling.
    fn push(&mut self, record: RunRecord) -> Result<(), StageStop> {
        self.contributors.insert(record.input_file_id);
        *self.rows_per_file.entry(record.input_file_id).or_default() += 1;
        self.total += 1;
        self.buffer.push(record);
        self.buffered_bytes += self.record_bytes;
        if self.buffered_bytes > self.max_run_bytes {
            self.flush_run()?;
        }
        Ok(())
    }

    /// Sort the buffer and write it out as one local run.
    ///
    /// # Errors
    /// Local I/O failures.
    fn flush_run(&mut self) -> Result<(), StageStop> {
        if self.buffer.is_empty() {
            return Ok(());
        }
        self.buffer.sort_by_key(RunRecord::key);
        let index = self.runs.len();
        let path = self.dir.join(format!("part-{index}.run"));
        let count = u32::try_from(self.buffer.len())
            .map_err(|_| StageStop::Failed("run record count overflows u32".to_owned()))?;
        let file = std::fs::File::create(&path)
            .map_err(|err| StageStop::Failed(format!("run file creation failed: {err}")))?;
        let mut writer = BufWriter::with_capacity(self.write_buffer_bytes, file);
        write_run_header(&mut writer, self.buffer.len(), self.dimension)
            .map_err(|err| StageStop::Failed(format!("run write failed: {err}")))?;
        for record in &self.buffer {
            write_run_record(&mut writer, record)
                .map_err(|err| StageStop::Failed(format!("run write failed: {err}")))?;
        }
        writer
            .flush()
            .map_err(|err| StageStop::Failed(format!("run write failed: {err}")))?;
        self.runs.push(RunMeta {
            path,
            count,
            dimension: self.dimension,
        });
        self.buffer.clear();
        self.buffered_bytes = 0;
        Ok(())
    }

    fn finish(&mut self) -> Result<(), StageStop> {
        self.flush_run()
    }
}

/// One sorted local run's metadata.
struct RunMeta {
    path: PathBuf,
    count: u32,
    dimension: u32,
}

/// One record of a local sorted run: the spill record's fields. Ordered by
/// the source-row identity — `(cluster, input_file_id, physical_row_offset)`
/// — which is the merge order the chunk assembly consumes.
#[derive(Clone, Debug)]
struct RunRecord {
    cluster: u32,
    input_file_id: u32,
    physical_row_offset: u32,
    bias: f32,
    multiplier: f32,
    code: Vec<u8>,
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct RunKey {
    cluster: u32,
    input_file_id: u32,
    physical_row_offset: u32,
}

impl RunRecord {
    fn key(&self) -> RunKey {
        RunKey {
            cluster: self.cluster,
            input_file_id: self.input_file_id,
            physical_row_offset: self.physical_row_offset,
        }
    }
}

fn write_run_header<W: Write>(writer: &mut W, count: usize, dimension: u32) -> std::io::Result<()> {
    let count = u32::try_from(count)
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidData, "run count overflow"))?;
    let record_len = u16::try_from(
        RUN_RECORD_FIXED_LEN + usize::try_from(dimension.div_ceil(8)).expect("code length fits"),
    )
    .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidData, "record length overflow"))?;
    let mut header = Vec::with_capacity(RUN_HEADER_LEN);
    header.extend_from_slice(&RUN_MAGIC);
    header.extend_from_slice(&1u16.to_le_bytes());
    header.extend_from_slice(&record_len.to_le_bytes());
    header.extend_from_slice(&count.to_le_bytes());
    header.extend_from_slice(&dimension.to_le_bytes());
    debug_assert_eq!(header.len(), RUN_HEADER_LEN);
    writer.write_all(&header)
}

fn write_run_record<W: Write>(writer: &mut W, record: &RunRecord) -> std::io::Result<()> {
    let mut row = Vec::with_capacity(RUN_RECORD_FIXED_LEN + record.code.len());
    row.extend_from_slice(&record.cluster.to_le_bytes());
    row.extend_from_slice(&record.input_file_id.to_le_bytes());
    row.extend_from_slice(&record.physical_row_offset.to_le_bytes());
    row.extend_from_slice(&record.bias.to_le_bytes());
    row.extend_from_slice(&record.multiplier.to_le_bytes());
    row.extend_from_slice(&record.code);
    writer.write_all(&row)
}

/// A run reader over a local sorted run, with a bounded read buffer.
struct RunReader {
    inner: BufReader<std::fs::File>,
    record_len: usize,
    code_len: usize,
    remaining: u32,
    head: Option<RunRecord>,
}

impl RunReader {
    /// Open and prime: reads the header and the first record.
    ///
    /// # Errors
    /// Local I/O failures or a malformed header.
    fn open(meta: &RunMeta, buffer_bytes: usize) -> std::io::Result<Self> {
        let file = std::fs::File::open(&meta.path)?;
        let mut inner = BufReader::with_capacity(buffer_bytes, file);
        let mut header = [0u8; RUN_HEADER_LEN];
        inner.read_exact(&mut header)?;
        if header[0..4] != RUN_MAGIC {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "run file magic mismatch",
            ));
        }
        let version = u16::from_le_bytes(header[4..6].try_into().expect("run header"));
        if version != 1 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "unsupported run file version",
            ));
        }
        let record_len = usize::from(u16::from_le_bytes(header[6..8].try_into().expect("hdr")));
        let expected = RUN_RECORD_FIXED_LEN
            + usize::try_from(meta.dimension.div_ceil(8)).expect("code length fits usize");
        if record_len != expected {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "run file record length mismatch",
            ));
        }
        let dimension = u32::from_le_bytes(header[12..16].try_into().expect("run header"));
        if dimension != meta.dimension {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "run file dimension mismatch",
            ));
        }
        let code_len = usize::try_from(dimension.div_ceil(8)).expect("code length fits usize");
        Ok(Self {
            inner,
            record_len,
            code_len,
            remaining: u32::from_le_bytes(header[8..12].try_into().expect("run header")),
            head: None,
        })
    }

    /// Read the next record into the head.
    ///
    /// # Errors
    /// Local I/O failures.
    fn advance(&mut self) -> std::io::Result<bool> {
        if self.remaining == 0 {
            self.head = None;
            return Ok(false);
        }
        let mut row = vec![0u8; self.record_len];
        self.inner.read_exact(&mut row)?;
        self.head = Some(RunRecord {
            cluster: u32::from_le_bytes(row[0..4].try_into().expect("run record")),
            input_file_id: u32::from_le_bytes(row[4..8].try_into().expect("run record")),
            physical_row_offset: u32::from_le_bytes(row[8..12].try_into().expect("run record")),
            bias: f32::from_le_bytes(row[12..16].try_into().expect("run record")),
            multiplier: f32::from_le_bytes(row[16..20].try_into().expect("run record")),
            code: row[RUN_RECORD_FIXED_LEN..RUN_RECORD_FIXED_LEN + self.code_len].to_vec(),
        });
        self.remaining -= 1;
        Ok(true)
    }
}

/// A limited fan-in multiway merge over open run readers. Memory is
/// bounded by the per-run read buffers; the heap holds one record per run.
struct RunMerger {
    readers: Vec<RunReader>,
    heap: std::collections::BinaryHeap<std::cmp::Reverse<(RunKey, usize)>>,
}

impl RunMerger {
    /// # Errors
    /// Local I/O failures while priming the heads.
    fn new(mut readers: Vec<RunReader>) -> std::io::Result<Self> {
        let mut heap = std::collections::BinaryHeap::new();
        for (index, reader) in readers.iter_mut().enumerate() {
            if reader.advance()? {
                let key = reader.head.as_ref().expect("just advanced").key();
                heap.push(std::cmp::Reverse((key, index)));
            }
        }
        Ok(Self { readers, heap })
    }

    /// The next record in merged order.
    ///
    /// # Errors
    /// Local I/O failures.
    fn next(&mut self) -> std::io::Result<Option<RunRecord>> {
        let Some(std::cmp::Reverse((_, index))) = self.heap.pop() else {
            return Ok(None);
        };
        let record = self.readers[index]
            .head
            .take()
            .expect("the heap holds a live head");
        if self.readers[index].advance()? {
            let key = self.readers[index]
                .head
                .as_ref()
                .expect("just advanced")
                .key();
            self.heap.push(std::cmp::Reverse((key, index)));
        }
        Ok(Some(record))
    }
}

/// The largest chunk row count whose payload stays within `target`. At
/// least one: a single-row chunk is always representable (the budget
/// validation pins `chunk_payload_target_bytes` above one row's layout).
fn max_rows_per_chunk(target: u64, dimension: u32) -> usize {
    let mut rows = 1usize;
    while let Ok(next) = u32::try_from(rows + 1) {
        match chunk_payload_len(next, dimension) {
            Ok(len) if len <= target => rows += 1,
            _ => break,
        }
    }
    rows
}

/// The parsed tail of a finished local segment: the identities and
/// checksums the completion record carries.
struct SegmentTail {
    segment_id: String,
    footer_crc32c: u32,
    chunk_count: u32,
}

/// Read a finished segment's trailer and footer, recovering what the
/// completion record needs.
///
/// # Errors
/// Local I/O failures or a malformed trailer/footer.
fn segment_tail_info(path: &Path, length: u64) -> Result<SegmentTail, StageStop> {
    let mut file = std::fs::File::open(path)
        .map_err(|err| StageStop::Failed(format!("segment temp file open failed: {err}")))?;
    let mut trailer = vec![0u8; usize::try_from(TRAILER_LEN).expect("trailer fits usize")];
    file.seek(SeekFrom::End(
        -i64::try_from(TRAILER_LEN).expect("trailer fits i64"),
    ))
    .map_err(|err| StageStop::Failed(format!("segment trailer seek failed: {err}")))?;
    file.read_exact(&mut trailer)
        .map_err(|err| StageStop::Failed(format!("segment trailer read failed: {err}")))?;
    let tail = parse_tail(&trailer, Some(length))
        .map_err(|err| StageStop::Failed(format!("segment trailer is invalid: {err}")))?;
    let mut footer = vec![0u8; usize::try_from(tail.footer_len).expect("footer fits usize")];
    file.seek(SeekFrom::Start(tail.footer_offset))
        .map_err(|err| StageStop::Failed(format!("segment footer seek failed: {err}")))?;
    file.read_exact(&mut footer)
        .map_err(|err| StageStop::Failed(format!("segment footer read failed: {err}")))?;
    let catalog = parse_footer(&footer, tail.footer_offset)
        .map_err(|err| StageStop::Failed(format!("segment footer is invalid: {err}")))?;
    let chunk_count = catalog
        .sections
        .iter()
        .find(|entry| entry.kind_code == SectionKind::ChunkDirectory.code())
        .ok_or_else(|| StageStop::Failed("segment footer declares no chunk directory".to_owned()))?
        .item_count;
    let chunk_count = u32::try_from(chunk_count)
        .map_err(|_| StageStop::Failed("chunk count overflows u32".to_owned()))?;
    Ok(SegmentTail {
        segment_id: catalog.segment_id.to_string(),
        footer_crc32c: tail.footer_crc32c,
        chunk_count,
    })
}

/// The footer placement one validated envelope pins: the publication meta
/// references these as the segment descriptor's tail-read hint.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct SegmentTailInfo {
    pub footer_offset: u64,
    pub footer_len: u64,
}

/// The driver-side independent recheck of one recorded segment: identity,
/// length and checksum read fresh from the store, bounded to the trailer
/// and the footer (the worker's full readback covered every payload; the
/// driver re-verifies the envelope the record pins). Returns the footer
/// placement the validated envelope pins.
///
/// # Errors
/// A description of the first violated invariant.
pub(crate) async fn verify_segment_envelope(
    state: &ObjectStore,
    key: &str,
    expected_length: u64,
    expected_generation: uuid::Uuid,
    expected_segment: uuid::Uuid,
    expected_footer_crc: u32,
) -> Result<SegmentTailInfo, String> {
    let trailer = state
        .read_suffix(key, TRAILER_LEN)
        .await
        .map_err(|err| err.to_string())?;
    let tail = parse_tail(&trailer, Some(expected_length)).map_err(|err| err.to_string())?;
    if tail.footer_crc32c != expected_footer_crc {
        return Err(format!(
            "segment footer checksum {:#010x} does not match the record's \
             {expected_footer_crc:#010x}",
            tail.footer_crc32c
        ));
    }
    let footer = state
        .read_range(
            key,
            tail.footer_offset,
            tail.footer_offset + tail.footer_len,
        )
        .await
        .map_err(|err| err.to_string())?;
    if crc32c(&footer) != tail.footer_crc32c {
        return Err("segment footer bytes do not match the trailer's checksum".to_owned());
    }
    let catalog = parse_footer(&footer, tail.footer_offset).map_err(|err| err.to_string())?;
    if catalog.index_generation.as_uuid() != expected_generation {
        return Err("segment footer generation does not match the plan".to_owned());
    }
    if catalog.segment_id.as_uuid() != expected_segment {
        return Err("segment footer id does not match the record".to_owned());
    }
    Ok(SegmentTailInfo {
        footer_offset: tail.footer_offset,
        footer_len: tail.footer_len,
    })
}

/// The full bounded remote readback (design §10): identity, length, every
/// required section and chunk checksum, and the directory semantics — all
/// through bounded range reads, never the whole object.
///
/// # Errors
/// A description of the first violated invariant.
#[allow(clippy::too_many_lines)] // one readback contract, walked once
#[allow(clippy::too_many_arguments)] // one readback contract, explicit inputs
async fn verify_uploaded_segment(
    state: &ObjectStore,
    plan: &BuildPlanRecord,
    manifest: &AcceptedManifest,
    ordinal: u32,
    segment_id: &str,
    key: &str,
    length: u64,
    rows_per_file: &BTreeMap<u32, u64>,
) -> Result<(), String> {
    // The trailer: identity, length, footer placement, self-CRC.
    let trailer = state
        .read_suffix(key, TRAILER_LEN)
        .await
        .map_err(|err| err.to_string())?;
    let tail = parse_tail(&trailer, Some(length)).map_err(|err| err.to_string())?;
    // The footer: object identities and the section catalog.
    let footer = state
        .read_range(
            key,
            tail.footer_offset,
            tail.footer_offset + tail.footer_len,
        )
        .await
        .map_err(|err| err.to_string())?;
    if crc32c(&footer) != tail.footer_crc32c {
        return Err("segment footer checksum does not match the trailer".to_owned());
    }
    let catalog = parse_footer(&footer, tail.footer_offset).map_err(|err| err.to_string())?;
    let expected_generation = uuid::Uuid::parse_str(&plan.index_generation)
        .map_err(|_| "plan index_generation is not a UUID".to_owned())?;
    if catalog.index_generation.as_uuid() != expected_generation {
        return Err("segment footer generation does not match the plan".to_owned());
    }
    let expected_segment =
        uuid::Uuid::parse_str(segment_id).map_err(|_| "segment id is not a UUID".to_owned())?;
    if catalog.segment_id.as_uuid() != expected_segment {
        return Err("segment footer id does not match the record".to_owned());
    }

    // Every required section: checksummed payload, then semantics.
    let mut sections: BTreeMap<u16, SectionFetch> = BTreeMap::new();
    for entry in &catalog.sections {
        let bytes = state
            .read_range(key, entry.offset, entry.offset + entry.stored_len)
            .await
            .map_err(|err| err.to_string())?;
        if u64::try_from(bytes.len()).map_err(|_| "object length overflows u64".to_owned())?
            != entry.stored_len
        {
            return Err(format!(
                "section {} read {} bytes but the catalog pins {}",
                entry.section_id,
                bytes.len(),
                entry.stored_len
            ));
        }
        let payload_len = usize::try_from(entry.payload_len).expect("payload length fits usize");
        let computed = crc32c(&bytes[..payload_len]);
        if computed != entry.payload_crc32c {
            return Err(format!(
                "section {} checksum mismatch: stored {:#010x}, computed {computed:#010x}",
                entry.section_id, entry.payload_crc32c
            ));
        }
        sections.insert(
            entry.kind_code,
            SectionFetch {
                payload: bytes[..payload_len].to_vec(),
                item_count: entry.item_count,
            },
        );
    }

    let config = VectorConfig::decode(&section(&sections, SectionKind::VectorConfig)?)
        .map_err(|err| err.to_string())?;
    let routing = manifest.routing.expect("trained manifest");
    let cluster_routing = ClusterRouting::new(routing.num_clusters, routing.num_segments)
        .map_err(|err| format!("frozen routing is invalid: {err}"))?;
    let training_uuid = uuid::Uuid::parse_str(manifest.training_id.as_deref().expect("trained"))
        .map_err(|_| "training id is not a UUID".to_owned())?;
    if config.dimension != plan.dimension {
        return Err(format!(
            "segment dimension {} does not match {}",
            config.dimension, plan.dimension
        ));
    }
    if config.segment_ordinal != ordinal {
        return Err(format!(
            "segment ordinal {} does not match {ordinal}",
            config.segment_ordinal
        ));
    }
    if config.routing.num_clusters() != routing.num_clusters
        || config.routing.num_segments() != routing.num_segments
    {
        return Err("segment routing does not match the frozen routing".to_owned());
    }
    if config.total_vectors != rows_per_file.values().sum::<u64>() {
        return Err("segment total_vectors disagrees with the ordinal's row accounting".to_owned());
    }
    if config.vector_field_id != plan.vector_field_id.0 {
        return Err("segment vector field id does not match the plan".to_owned());
    }
    if config.training_id.as_uuid() != training_uuid {
        return Err("segment training binding does not match the manifest".to_owned());
    }

    // The file manifest must be exactly the ordinal's contributing plan
    // files, in ascending input_file_id order — the local file_id table
    // the locators index into.
    let segment_manifest = FileManifest::decode(
        &section(&sections, SectionKind::FileManifest)?,
        u32::try_from(manifest.indexed_files.len()).unwrap_or(u32::MAX),
        u64::MAX,
    )
    .map_err(|err| err.to_string())?;
    if segment_manifest.files.len() != rows_per_file.len() {
        return Err(format!(
            "segment file manifest holds {} entries but the ordinal's accounting has {}",
            segment_manifest.files.len(),
            rows_per_file.len()
        ));
    }
    for (entry, (&input_file_id, _rows)) in segment_manifest.files.iter().zip(rows_per_file) {
        let plan_file =
            &plan.input_files[usize::try_from(input_file_id).expect("file id fits usize")];
        if entry.uri != plan_file.uri
            || entry.physical_row_count != plan_file.record_count
            || entry.sequence_number != plan_file.sequence_number
        {
            return Err(format!(
                "segment file manifest entry `{}` disagrees with the plan's file {input_file_id}",
                entry.uri
            ));
        }
    }

    let interval_len = cluster_routing.interval_len(ordinal);
    let start = cluster_routing.interval_start(ordinal);
    let cluster_entries = ClusterDirEntry::decode_all(
        &section(&sections, SectionKind::ClusterDirectory)?,
        interval_len,
    )
    .map_err(|err| err.to_string())?;
    let mut vectors = 0u64;
    for (local, entry) in cluster_entries.iter().enumerate() {
        if entry.global_cluster_id.get()
            != start + u32::try_from(local).expect("cluster id fits u32")
        {
            return Err("cluster directory global ids are not the interval in order".to_owned());
        }
        if entry.chunk_count == 0 && (entry.vector_count != 0 || entry.first_chunk_id.get() != 0) {
            return Err("an empty cluster entry must use the zero convention".to_owned());
        }
        vectors += entry.vector_count;
    }
    if vectors != config.total_vectors {
        return Err(format!(
            "cluster directory totals {vectors} vectors but the config declares {}",
            config.total_vectors
        ));
    }

    let chunks = ChunkDirEntry::decode_all(
        &section(&sections, SectionKind::ChunkDirectory)?,
        u32::try_from(catalog_item(&sections, SectionKind::ChunkDirectory))
            .map_err(|_| "chunk count overflows u32".to_owned())?,
    )
    .map_err(|err| err.to_string())?;
    for (index, entry) in chunks.iter().enumerate() {
        if entry.chunk_id.get() != u32::try_from(index).expect("chunk count fits u32") {
            return Err("chunk directory ids are not positions".to_owned());
        }
        if entry.row_count == 0 {
            return Err("a chunk holds no rows".to_owned());
        }
        if entry.cluster_id.get() >= interval_len {
            return Err("chunk cluster id outside the interval".to_owned());
        }
        if entry.offset % CHUNK_ALIGN != 0 {
            return Err("chunk offset is not 4096 aligned".to_owned());
        }
        // Per-chunk payload: checksum, header fields, locators.
        let bytes = state
            .read_range(key, entry.offset, entry.offset + entry.stored_len)
            .await
            .map_err(|err| err.to_string())?;
        if u64::try_from(bytes.len()).map_err(|_| "object length overflows u64".to_owned())?
            != entry.stored_len
        {
            return Err(format!("chunk {index} read is short"));
        }
        let payload_len = usize::try_from(entry.payload_len).expect("payload length fits usize");
        let computed = crc32c(&bytes[..payload_len]);
        if computed != entry.payload_crc32c {
            return Err(format!(
                "chunk {index} checksum mismatch: stored {:#010x}, computed {computed:#010x}",
                entry.payload_crc32c
            ));
        }
        let cluster = u32::from_le_bytes(bytes[4..8].try_into().expect("chunk header"));
        let rows = u32::from_le_bytes(bytes[8..12].try_into().expect("chunk header"));
        if cluster != entry.cluster_id.get() || rows != entry.row_count {
            return Err(format!("chunk {index} header disagrees with the directory"));
        }
        verify_chunk_locators(&bytes[..payload_len], plan.dimension, &segment_manifest)?;
    }
    Ok(())
}

/// One fetched section's payload with its declared item count.
struct SectionFetch {
    payload: Vec<u8>,
    item_count: u64,
}

fn section(sections: &BTreeMap<u16, SectionFetch>, kind: SectionKind) -> Result<Vec<u8>, String> {
    sections
        .get(&kind.code())
        .map(|fetch| fetch.payload.clone())
        .ok_or_else(|| format!("missing required section kind {}", kind.code()))
}

fn catalog_item(sections: &BTreeMap<u16, SectionFetch>, kind: SectionKind) -> u64 {
    sections
        .get(&kind.code())
        .map_or(0, |fetch| fetch.item_count)
}

/// Validate one chunk payload's locators: every row's `file_id` indexes
/// the segment manifest, its offset is inside the file's physical rows,
/// and its code's tail bits are clear.
fn verify_chunk_locators(
    payload: &[u8],
    dimension: u32,
    manifest: &FileManifest,
) -> Result<(), String> {
    use tarn_index::tidx::{CHUNK_HEADER_LEN, SUBSECTION_ENTRY_LEN};
    let subsection_count = u16::from_le_bytes(payload[12..14].try_into().expect("header"));
    if subsection_count != 4 {
        return Err("chunk declares an unexpected subsection count".to_owned());
    }
    let mut offsets = [0u64; 4];
    for index in 0..4u64 {
        let base = usize::try_from(CHUNK_HEADER_LEN + SUBSECTION_ENTRY_LEN * index)
            .expect("entry offset fits usize");
        offsets[usize::try_from(index).expect("entry index fits usize")] =
            u64::from_le_bytes(payload[base + 8..base + 16].try_into().expect("entry"));
    }
    let rows = u32::from_le_bytes(payload[8..12].try_into().expect("header"));
    let locator_base = usize::try_from(offsets[3]).expect("locator offset fits usize");
    let code_len = usize::try_from(dimension.div_ceil(8)).expect("code length fits usize");
    let code_offset = usize::try_from(offsets[0]).expect("codes offset fits usize");
    let used = dimension % 8;
    let rows = usize::try_from(rows).expect("row count fits usize");
    for row in 0..rows {
        let base = locator_base + row * 8;
        let file_id = u32::from_le_bytes(payload[base..base + 4].try_into().expect("locator"));
        let offset = u32::from_le_bytes(payload[base + 4..base + 8].try_into().expect("locator"));
        let Some(file) = manifest
            .files
            .get(usize::try_from(file_id).unwrap_or(usize::MAX))
        else {
            return Err(format!(
                "chunk row {row} file_id {file_id} exceeds the manifest"
            ));
        };
        if u64::from(offset) >= file.physical_row_count {
            return Err(format!(
                "chunk row {row} offset {offset} exceeds file {}'s rows",
                file.uri
            ));
        }
        if used != 0 {
            let code_base = code_offset + row * code_len;
            let last = payload[code_base + code_len - 1];
            let keep = (1u16 << used) - 1;
            if (u16::from(last) & !keep) != 0 {
                return Err(format!("chunk row {row} code tail bits are set"));
            }
        }
    }
    Ok(())
}

/// The final `TidxReader`-level audit a test performs over one uploaded
/// segment: the whole-object reader over `read_plain` bytes.
///
/// # Errors
/// The reader's structural or semantic failures.
#[cfg(test)]
pub(crate) fn read_segment_whole(
    bytes: &[u8],
    index_generation: tarn_index::identity::IndexGeneration,
    segment_id: tarn_index::identity::SegmentId,
) -> Result<tarn_index::tidx::reader::TidxReader<'_>, tarn_index::tidx::TidxError> {
    use tarn_index::tidx::reader::{ReadLimits, SegmentIdentity};
    let identity = SegmentIdentity {
        file_len: u64::try_from(bytes.len()).expect("segment fits u64"),
        index_generation,
        segment_id,
    };
    tarn_index::tidx::reader::TidxReader::open(bytes, &identity, ReadLimits::default())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::map::{MapFileDecision, SpillDescriptor};
    use crate::plan::{
        PLAN_SCHEMA_VERSION, PlanBinding, PlanInputFile, PlanRouting, PublishCondition,
        indexes_prefix,
    };
    use crate::sampling::SampleOutcome;
    use crate::train::train;
    use tarn_core::mount::DistanceMetric;
    use tarn_core::schema::{DataType, Field, FieldId, Schema};
    use tarn_index::identity::{GlobalClusterId, InputFileId};
    use tarn_index::spill::{InputFile as SpillInputFile, SpillIdentity, SpillWriter};
    use tarn_index::training::{Training, TrainingLimits};

    fn plan(files: usize, dimension: u32) -> BuildPlanRecord {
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
            dimension,
            metric: DistanceMetric::L2,
            bits_per_dim: 1,
            routing: PlanRouting {
                version: tarn_index::routing::ROUTING_VERSION,
                strategy: tarn_index::routing::RANGE_UNIFORM.to_owned(),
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

    fn indexed_decision(file: u32, rows: u64) -> MapFileDecision {
        MapFileDecision {
            input_file_id: file,
            indexed: true,
            indexed_rows: rows,
            fallback_reason: None,
        }
    }

    /// Train over a synthetic sample spread across two directions so both
    /// clusters fill; the artifact is the worker's encoding contract.
    fn trained(plan: &BuildPlanRecord, rows: usize) -> (Training, String, MapRouting) {
        let mut vectors = Vec::with_capacity(rows);
        for index in 0..rows {
            let sign = if index % 2 == 0 { 1.0 } else { -1.0 };
            vectors.push(vec![sign, 0.5, 0.25]);
        }
        let sample = SampleOutcome {
            vectors,
            summary: crate::stage::SampleSummary {
                rows_sampled: u64::try_from(rows).expect("row count fits u64"),
                ..crate::stage::SampleSummary::default()
            },
            provenance: "fixture".to_owned(),
        };
        let trained = train(plan, &sample).expect("fixture training succeeds");
        let training =
            Training::read(&trained.artifact, &TrainingLimits::default()).expect("artifact valid");
        (
            training,
            trained.training_id.to_string(),
            MapRouting {
                num_clusters: trained.actual_clusters,
                num_segments: trained.actual_segments,
            },
        )
    }

    /// Write one spill part carrying the given records into the store and
    /// return its descriptor.
    #[allow(clippy::too_many_arguments)] // one fixture helper, explicit inputs
    async fn write_spill(
        store: &ObjectStore,
        plan: &BuildPlanRecord,
        training_id: &str,
        task: u32,
        attempt: u32,
        ordinal: u32,
        part: u32,
        records: &[SpillRecordShape],
    ) -> SpillDescriptor {
        let identity = SpillIdentity {
            index_generation: IndexGeneration::from_uuid(
                uuid::Uuid::parse_str(&plan.index_generation).unwrap(),
            ),
            training_id: TrainingId::from_uuid(uuid::Uuid::parse_str(training_id).unwrap()),
            plan_id: PlanId::from_uuid(uuid::Uuid::parse_str(&plan.plan_id).unwrap()),
            task_id: task,
            attempt_id: attempt,
            part_id: part,
            target_ordinal: SegmentOrdinal::new(ordinal),
            dimension: plan.dimension,
            num_clusters: plan.config.num_clusters,
            num_segments: plan.config.num_segments,
        };
        let input_files: Vec<SpillInputFile> = plan
            .input_files
            .iter()
            .map(|file| SpillInputFile {
                id: InputFileId::new(file.input_file_id),
                identity: file.uri.clone(),
            })
            .collect();
        let mut writer = SpillWriter::new(Vec::new(), identity, &input_files).unwrap();
        for record in records {
            writer
                .push(&tarn_index::spill::SpillRecord {
                    global_cluster_id: GlobalClusterId::new(record.cluster),
                    input_file_id: InputFileId::new(record.file),
                    physical_row_offset: PhysicalRowOffset::new(record.row),
                    bias: record.bias,
                    multiplier: record.multiplier,
                    code: record.code.clone(),
                })
                .unwrap();
        }
        let (bytes, summary) = writer.finish().unwrap();
        let key = crate::map::spill_part_key(
            &plan.tenant,
            &plan.index_id,
            &plan.plan_id,
            task,
            attempt,
            ordinal,
            part,
        );
        store.create_new(&key, &bytes).await.unwrap();
        SpillDescriptor {
            key,
            target_ordinal: ordinal,
            part_id: part,
            record_count: summary.record_count,
            crc32c: summary.crc32c,
            length: u64::try_from(bytes.len()).unwrap(),
        }
    }

    /// One record to spill, in test-literal form.
    #[derive(Clone)]
    struct SpillRecordShape {
        cluster: u32,
        file: u32,
        row: u32,
        bias: f32,
        multiplier: f32,
        code: Vec<u8>,
    }

    /// A synchronous executor shim: the worker is async but these tests run
    /// it directly.
    struct PassCheckpoint;

    #[allow(clippy::unused_async_trait_impl)] // the trait's contract is async
    impl StageCheckpoint for PassCheckpoint {
        async fn checkpoint(&self) -> Result<(), StageStop> {
            Ok(())
        }
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)] // the fixture is part of the proof
    async fn a_worker_attempt_produces_a_validated_segment() {
        let plan = plan(1, 3);
        let (training, training_id, routing) = trained(&plan, 8);
        let store = ObjectStore::from_source_spec(&tarn_core::source::SourceSpec::Ram).unwrap();
        let code_len = usize::try_from(plan.dimension.div_ceil(8)).unwrap();
        let ordinal = 0u32;
        let cluster_routing =
            ClusterRouting::new(routing.num_clusters, routing.num_segments).unwrap();
        let start = cluster_routing.interval_start(ordinal);
        let rows: Vec<SpillRecordShape> = (0..4u32)
            .map(|row| SpillRecordShape {
                cluster: start,
                file: 0,
                row,
                bias: 1.5,
                multiplier: 2.5,
                code: vec![0u8; code_len],
            })
            .collect();
        let spill = write_spill(&store, &plan, &training_id, 0, 1, ordinal, 0, &rows).await;
        let record = crate::map::MapTaskRecord {
            schema_version: crate::map::MAP_RECORD_SCHEMA_VERSION,
            index_id: plan.index_id.clone(),
            plan_id: plan.plan_id.clone(),
            index_generation: plan.index_generation.clone(),
            task_id: 0,
            attempt: 1,
            training_id: training_id.clone(),
            routing,
            files: vec![indexed_decision(0, 4)],
            spills: vec![spill],
            empty_ordinals: (0..routing.num_segments)
                .filter(|&o| o != ordinal)
                .collect(),
            rows_deleted: 0,
            rows_null: 0,
            rows_unencodable: 0,
            completed_at_unix: 1,
        };
        let manifest =
            AcceptedManifest::derive(&plan, Some(&training_id), Some(routing), &[(0, 1, &record)])
                .unwrap();

        let budget = ReduceBudget {
            temp_dir: std::env::temp_dir()
                .join(format!("tarn-reduce-test-{}", uuid::Uuid::new_v4())),
            ..ReduceBudget::default()
        };
        let worker = ReduceWorker {
            plan: plan.clone(),
            state: store.clone(),
            manifest: Arc::new(manifest),
            training,
            training_id: training_id.clone(),
            routing,
            ordinal,
            attempt: 1,
            budget,
            checkpoint: Arc::new(PassCheckpoint),
        };
        let success = worker
            .run()
            .await
            .unwrap_or_else(|stop| panic!("worker failed: {stop}"));
        let ReduceOutcome::Segment {
            segment_id,
            key,
            length,
            total_vectors,
            files,
            ..
        } = &success.record.outcome
        else {
            panic!("expected a segment outcome: {:?}", success.record.outcome)
        };
        assert_eq!(*total_vectors, 4);
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].input_file_id, 0);
        assert_eq!(files[0].rows, 4);

        // The remote object exists and reads back as a whole: independent
        // full verification through the whole-object reader.
        let bytes = store.read_plain(key).await.unwrap().unwrap();
        assert_eq!(u64::try_from(bytes.len()).unwrap(), *length);
        let reader = read_segment_whole(
            &bytes,
            IndexGeneration::from_uuid(uuid::Uuid::parse_str(&plan.index_generation).unwrap()),
            SegmentId::from_uuid(uuid::Uuid::parse_str(segment_id).unwrap()),
        )
        .unwrap();
        assert_eq!(reader.vector_config().total_vectors, 4);

        // The locators are exactly the accepted rows of the one
        // contributing file, in merge order, and the FileManifest is
        // exactly that file.
        let manifest = reader.file_manifest();
        assert_eq!(manifest.len(), 1);
        assert_eq!(manifest[0].uri, plan.input_files[0].uri);
        assert_eq!(
            manifest[0].physical_row_count,
            plan.input_files[0].record_count
        );
        let mut locators = Vec::new();
        for index in 0..reader.chunk_directory().len() {
            let chunk = reader
                .read_chunk(tarn_index::identity::ChunkId::new(
                    u32::try_from(index).expect("chunk count fits u32"),
                ))
                .unwrap();
            for (file_id, offset) in chunk.locators {
                locators.push((file_id.get(), offset.get()));
            }
        }
        assert_eq!(locators, vec![(0, 0), (0, 1), (0, 2), (0, 3)]);
    }

    /// A checkpoint with a scripted verdict per call, for crash-window and
    /// invalidation tests. The worker calls it once per spill-part read,
    /// once before the upload, and once before the record.
    struct ScriptedCheckpoint {
        fail_from: u32,
        verdict: StageStop,
        calls: std::sync::atomic::AtomicU32,
    }

    #[allow(clippy::unused_async_trait_impl)] // the trait's contract is async
    impl StageCheckpoint for ScriptedCheckpoint {
        async fn checkpoint(&self) -> Result<(), StageStop> {
            use std::sync::atomic::Ordering;
            if self.calls.fetch_add(1, Ordering::Relaxed) >= self.fail_from {
                return Err(self.verdict.clone());
            }
            Ok(())
        }
    }

    /// Run one worker attempt against a prepared manifest.
    #[allow(clippy::too_many_arguments)] // one fixture helper, explicit inputs
    async fn run_worker(
        plan: &BuildPlanRecord,
        store: &ObjectStore,
        manifest: AcceptedManifest,
        training: Training,
        training_id: &str,
        routing: MapRouting,
        ordinal: u32,
        attempt: u32,
        budget: ReduceBudget,
        checkpoint: Arc<impl StageCheckpoint + 'static>,
    ) -> Result<ReduceAttemptSuccess, StageStop> {
        ReduceWorker {
            plan: plan.clone(),
            state: store.clone(),
            manifest: Arc::new(manifest),
            training,
            training_id: training_id.to_owned(),
            routing,
            ordinal,
            attempt,
            budget,
            checkpoint,
        }
        .run()
        .await
    }

    /// Build the accepted manifest for one task record at `attempt`.
    fn freeze_manifest(
        plan: &BuildPlanRecord,
        training_id: &str,
        routing: MapRouting,
        record: &crate::map::MapTaskRecord,
    ) -> AcceptedManifest {
        AcceptedManifest::derive(
            plan,
            Some(training_id),
            Some(routing),
            &[(0, record.attempt, record)],
        )
        .expect("fixture manifest derives")
    }

    fn test_budget() -> ReduceBudget {
        ReduceBudget {
            temp_dir: std::env::temp_dir()
                .join(format!("tarn-reduce-test-{}", uuid::Uuid::new_v4())),
            ..ReduceBudget::default()
        }
    }

    fn collect_locators(reader: &tarn_index::tidx::reader::TidxReader<'_>) -> Vec<(u32, u32)> {
        let mut locators = Vec::new();
        for index in 0..reader.chunk_directory().len() {
            let chunk = reader
                .read_chunk(tarn_index::identity::ChunkId::new(
                    u32::try_from(index).expect("chunk count fits u32"),
                ))
                .unwrap();
            for (file_id, offset) in chunk.locators {
                locators.push((file_id.get(), offset.get()));
            }
        }
        locators
    }

    #[tokio::test]
    async fn an_ordinal_without_parts_persists_an_explicit_empty_result() {
        let plan = plan(1, 3);
        let (training, training_id, routing) = trained(&plan, 8);
        let store = ObjectStore::from_source_spec(&tarn_core::source::SourceSpec::Ram).unwrap();
        // The task accepted the file with zero rows (every row deleted): no
        // spill parts anywhere, every ordinal declared empty.
        let record = crate::map::MapTaskRecord {
            schema_version: crate::map::MAP_RECORD_SCHEMA_VERSION,
            index_id: plan.index_id.clone(),
            plan_id: plan.plan_id.clone(),
            index_generation: plan.index_generation.clone(),
            task_id: 0,
            attempt: 1,
            training_id: training_id.clone(),
            routing,
            files: vec![indexed_decision(0, 0)],
            spills: Vec::new(),
            empty_ordinals: (0..routing.num_segments).collect(),
            rows_deleted: 0,
            rows_null: 0,
            rows_unencodable: 0,
            completed_at_unix: 1,
        };
        let manifest = freeze_manifest(&plan, &training_id, routing, &record);

        let success = run_worker(
            &plan,
            &store,
            manifest,
            training,
            &training_id,
            routing,
            1,
            1,
            test_budget(),
            Arc::new(PassCheckpoint),
        )
        .await
        .expect("an empty ordinal completes");
        let ReduceOutcome::Empty { reason } = &success.record.outcome else {
            panic!("expected an empty outcome")
        };
        assert!(reason.contains("no spill parts"), "{reason}");
        // The record exists; no segment object was produced.
        let record_key = reduce_record_key(&plan.tenant, &plan.index_id, &plan.plan_id, 1, 1);
        assert!(store.read_plain(&record_key).await.unwrap().is_some());
        let segments = store
            .list(&format!(
                "{}{}/generations/{}/segments/",
                indexes_prefix(&plan.tenant),
                plan.index_id,
                plan.index_generation
            ))
            .await
            .unwrap();
        assert!(segments.is_empty(), "an empty ordinal produces no TIDX");
    }

    #[tokio::test]
    async fn records_excluded_by_fallback_produce_an_explicit_empty_result() {
        let plan = plan(1, 3);
        let (training, training_id, routing) = trained(&plan, 8);
        let store = ObjectStore::from_source_spec(&tarn_core::source::SourceSpec::Ram).unwrap();
        let code_len = usize::try_from(plan.dimension.div_ceil(8)).unwrap();
        // The part carries only file 0's records, but the accepted manifest
        // excludes file 0 (whole-file fallback): nothing may contribute.
        let rows: Vec<SpillRecordShape> = (0..3u32)
            .map(|row| SpillRecordShape {
                cluster: 0,
                file: 0,
                row,
                bias: 1.5,
                multiplier: 2.5,
                code: vec![0u8; code_len],
            })
            .collect();
        let spill = write_spill(&store, &plan, &training_id, 0, 1, 0, 0, &rows).await;
        let record = crate::map::MapTaskRecord {
            schema_version: crate::map::MAP_RECORD_SCHEMA_VERSION,
            index_id: plan.index_id.clone(),
            plan_id: plan.plan_id.clone(),
            index_generation: plan.index_generation.clone(),
            task_id: 0,
            attempt: 1,
            training_id: training_id.clone(),
            routing,
            files: vec![MapFileDecision {
                input_file_id: 0,
                indexed: false,
                indexed_rows: 0,
                fallback_reason: Some("unencodable".to_owned()),
            }],
            spills: vec![spill],
            empty_ordinals: (0..routing.num_segments).filter(|&o| o != 0).collect(),
            rows_deleted: 0,
            rows_null: 0,
            rows_unencodable: 3,
            completed_at_unix: 1,
        };
        let manifest = freeze_manifest(&plan, &training_id, routing, &record);

        let success = run_worker(
            &plan,
            &store,
            manifest,
            training,
            &training_id,
            routing,
            0,
            1,
            test_budget(),
            Arc::new(PassCheckpoint),
        )
        .await
        .expect("an all-excluded ordinal completes");
        let ReduceOutcome::Empty { reason } = &success.record.outcome else {
            panic!("expected an empty outcome")
        };
        assert!(
            reason.contains("excluded by whole-file fallback"),
            "{reason}"
        );
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)] // three refusals over one fixture
    async fn corrupt_missing_and_misbound_parts_fail_the_attempt() {
        let plan = plan(1, 3);
        let (training, training_id, routing) = trained(&plan, 8);
        let store = ObjectStore::from_source_spec(&tarn_core::source::SourceSpec::Ram).unwrap();
        let code_len = usize::try_from(plan.dimension.div_ceil(8)).unwrap();
        let rows: Vec<SpillRecordShape> = (0..2u32)
            .map(|row| SpillRecordShape {
                cluster: 0,
                file: 0,
                row,
                bias: 1.5,
                multiplier: 2.5,
                code: vec![0u8; code_len],
            })
            .collect();
        let spill = write_spill(&store, &plan, &training_id, 0, 1, 0, 0, &rows).await;
        let record = |spills: Vec<SpillDescriptor>, attempt: u32| crate::map::MapTaskRecord {
            schema_version: crate::map::MAP_RECORD_SCHEMA_VERSION,
            index_id: plan.index_id.clone(),
            plan_id: plan.plan_id.clone(),
            index_generation: plan.index_generation.clone(),
            task_id: 0,
            attempt,
            training_id: training_id.clone(),
            routing,
            files: vec![indexed_decision(0, 2)],
            spills,
            empty_ordinals: (0..routing.num_segments).filter(|&o| o != 0).collect(),
            rows_deleted: 0,
            rows_null: 0,
            rows_unencodable: 0,
            completed_at_unix: 1,
        };

        // A descriptor whose part does not exist is not an empty
        // contribution; the attempt fails.
        let ghost = SpillDescriptor {
            key: crate::map::spill_part_key(
                &plan.tenant,
                &plan.index_id,
                &plan.plan_id,
                0,
                1,
                0,
                9,
            ),
            target_ordinal: 0,
            part_id: 9,
            record_count: 2,
            crc32c: spill.crc32c,
            length: spill.length,
        };
        let manifest = freeze_manifest(&plan, &training_id, routing, &record(vec![ghost], 1));
        let err = run_worker(
            &plan,
            &store,
            manifest,
            training.clone(),
            &training_id,
            routing,
            0,
            1,
            test_budget(),
            Arc::new(PassCheckpoint),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("is missing"), "{err}");

        // A record of attempt 2 naming attempt 1's part: the header identity
        // disagrees with the descriptor.
        let manifest = freeze_manifest(
            &plan,
            &training_id,
            routing,
            &record(vec![spill.clone()], 2),
        );
        let err = run_worker(
            &plan,
            &store,
            manifest,
            training.clone(),
            &training_id,
            routing,
            0,
            1,
            test_budget(),
            Arc::new(PassCheckpoint),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("claims task"), "{err}");

        // Corrupt one record byte in the uploaded part: the worker's own
        // §7.1 re-validation refuses it. Corrupting is permanent on this
        // store, so this runs last.
        let mut bytes = store.read_plain(&spill.key).await.unwrap().unwrap();
        // The last record's first byte: the trailer's reserved field sits
        // behind the records and would only report a reserved-field error.
        let record_area = bytes.len() - tarn_index::spill::TRAILER_LEN - 1;
        bytes[record_area] ^= 0x01;
        store.put(&spill.key, &bytes).await.unwrap();
        let manifest = freeze_manifest(&plan, &training_id, routing, &record(vec![spill], 1));
        let err = run_worker(
            &plan,
            &store,
            manifest,
            training,
            &training_id,
            routing,
            0,
            1,
            test_budget(),
            Arc::new(PassCheckpoint),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("failed validation"), "{err}");
    }

    #[tokio::test]
    async fn duplicate_source_row_identities_fail_the_attempt() {
        let plan = plan(1, 3);
        let (training, training_id, routing) = trained(&plan, 8);
        let store = ObjectStore::from_source_spec(&tarn_core::source::SourceSpec::Ram).unwrap();
        let code_len = usize::try_from(plan.dimension.div_ceil(8)).unwrap();
        let row = |row: u32| SpillRecordShape {
            cluster: 0,
            file: 0,
            row,
            bias: 1.5,
            multiplier: 2.5,
            code: vec![0u8; code_len],
        };
        // Two parts of the same attempt carry the same source row.
        let part0 = write_spill(&store, &plan, &training_id, 0, 1, 0, 0, &[row(0), row(3)]).await;
        let part1 = write_spill(&store, &plan, &training_id, 0, 1, 0, 1, &[row(1), row(3)]).await;
        let record = crate::map::MapTaskRecord {
            schema_version: crate::map::MAP_RECORD_SCHEMA_VERSION,
            index_id: plan.index_id.clone(),
            plan_id: plan.plan_id.clone(),
            index_generation: plan.index_generation.clone(),
            task_id: 0,
            attempt: 1,
            training_id: training_id.clone(),
            routing,
            files: vec![indexed_decision(0, 4)],
            spills: vec![part0, part1],
            empty_ordinals: (0..routing.num_segments).filter(|&o| o != 0).collect(),
            rows_deleted: 0,
            rows_null: 0,
            rows_unencodable: 0,
            completed_at_unix: 1,
        };
        let manifest = freeze_manifest(&plan, &training_id, routing, &record);
        let err = run_worker(
            &plan,
            &store,
            manifest,
            training,
            &training_id,
            routing,
            0,
            1,
            test_budget(),
            Arc::new(PassCheckpoint),
        )
        .await
        .unwrap_err();
        assert!(
            err.to_string().contains("duplicate source-row identity"),
            "{err}"
        );
    }

    /// Twelve records spill in one-record runs through a two-way fan-in:
    /// the merge passes rebuild the exact sorted record order. The run and
    /// pass counts are internal to `merge_to_fan_in` and not observable
    /// from this level; this test pins the order and the total only.
    #[tokio::test]
    #[allow(clippy::too_many_lines)] // the fixture is part of the proof
    async fn over_budget_data_merges_into_the_sorted_order() {
        let plan = plan(2, 3);
        let (training, training_id, routing) = trained(&plan, 12);
        let store = ObjectStore::from_source_spec(&tarn_core::source::SourceSpec::Ram).unwrap();
        let code_len = usize::try_from(plan.dimension.div_ceil(8)).unwrap();
        let record_len = usize::try_from(tarn_index::spill::record_len(plan.dimension)).unwrap();
        // Two parts, one-record runs, fan-in two: run formation spills after
        // every record and the merge passes collapse the runs pairwise.
        // Each part feeds one file's rows so every locator stays inside the
        // plan's pinned row counts.
        let part0: Vec<SpillRecordShape> = (0..6u32)
            .map(|row| SpillRecordShape {
                cluster: 0,
                file: 0,
                row,
                bias: 1.5,
                multiplier: 2.5,
                code: vec![0u8; code_len],
            })
            .collect();
        let part1: Vec<SpillRecordShape> = (0..6u32)
            .map(|row| SpillRecordShape {
                cluster: 0,
                file: 1,
                row,
                bias: 1.5,
                multiplier: 2.5,
                code: vec![0u8; code_len],
            })
            .collect();
        let spill0 = write_spill(&store, &plan, &training_id, 0, 1, 0, 0, &part0).await;
        let spill1 = write_spill(&store, &plan, &training_id, 0, 1, 0, 1, &part1).await;
        let record = crate::map::MapTaskRecord {
            schema_version: crate::map::MAP_RECORD_SCHEMA_VERSION,
            index_id: plan.index_id.clone(),
            plan_id: plan.plan_id.clone(),
            index_generation: plan.index_generation.clone(),
            task_id: 0,
            attempt: 1,
            training_id: training_id.clone(),
            routing,
            files: vec![indexed_decision(0, 6), indexed_decision(1, 6)],
            spills: vec![spill0, spill1],
            empty_ordinals: (0..routing.num_segments).filter(|&o| o != 0).collect(),
            rows_deleted: 0,
            rows_null: 0,
            rows_unencodable: 0,
            completed_at_unix: 1,
        };
        let manifest = freeze_manifest(&plan, &training_id, routing, &record);
        let budget = ReduceBudget {
            max_run_bytes: u64::try_from(record_len).expect("record length fits u64"),
            merge_read_buffer_bytes: record_len,
            max_fan_in: 2,
            ..test_budget()
        };
        let success = run_worker(
            &plan,
            &store,
            manifest,
            training,
            &training_id,
            routing,
            0,
            1,
            budget,
            Arc::new(PassCheckpoint),
        )
        .await
        .expect("the over-budget ordinal completes");
        let ReduceOutcome::Segment {
            segment_id,
            key,
            total_vectors,
            ..
        } = &success.record.outcome
        else {
            panic!("expected a segment outcome")
        };
        assert_eq!(*total_vectors, 12);
        let bytes = store.read_plain(key).await.unwrap().unwrap();
        let reader = read_segment_whole(
            &bytes,
            IndexGeneration::from_uuid(uuid::Uuid::parse_str(&plan.index_generation).unwrap()),
            SegmentId::from_uuid(uuid::Uuid::parse_str(segment_id).unwrap()),
        )
        .unwrap();
        let locators = collect_locators(&reader);
        // Sorted order: file 0's rows, then file 1's, each ascending.
        let mut expected: Vec<(u32, u32)> = (0..6u32).map(|row| (0, row)).collect();
        expected.extend((0..6u32).map(|row| (1, row)));
        assert_eq!(locators, expected, "the merged order is the sorted input");
    }

    /// A chunk-payload target of one row splits a single cluster into one
    /// chunk per row while the cluster directory still sums the cluster.
    #[tokio::test]
    async fn a_small_chunk_target_splits_one_cluster_into_many_chunks() {
        let plan = plan(1, 3);
        let (training, training_id, routing) = trained(&plan, 8);
        let store = ObjectStore::from_source_spec(&tarn_core::source::SourceSpec::Ram).unwrap();
        let code_len = usize::try_from(plan.dimension.div_ceil(8)).unwrap();
        let rows: Vec<SpillRecordShape> = (0..4u32)
            .map(|row| SpillRecordShape {
                cluster: 0,
                file: 0,
                row,
                bias: 1.5,
                multiplier: 2.5,
                code: vec![0u8; code_len],
            })
            .collect();
        let spill = write_spill(&store, &plan, &training_id, 0, 1, 0, 0, &rows).await;
        let record = crate::map::MapTaskRecord {
            schema_version: crate::map::MAP_RECORD_SCHEMA_VERSION,
            index_id: plan.index_id.clone(),
            plan_id: plan.plan_id.clone(),
            index_generation: plan.index_generation.clone(),
            task_id: 0,
            attempt: 1,
            training_id: training_id.clone(),
            routing,
            files: vec![indexed_decision(0, 4)],
            spills: vec![spill],
            empty_ordinals: (0..routing.num_segments).filter(|&o| o != 0).collect(),
            rows_deleted: 0,
            rows_null: 0,
            rows_unencodable: 0,
            completed_at_unix: 1,
        };
        let manifest = freeze_manifest(&plan, &training_id, routing, &record);
        // The chunk target lives in the plan config; shrink it to exactly
        // one row's layout so every chunk holds a single row.
        let one_row = tarn_index::tidx::records::chunk_payload_len(1, plan.dimension).unwrap();
        let mut small_plan = plan.clone();
        small_plan.config.chunk_payload_target_bytes = one_row;
        let budget = test_budget();
        let success = run_worker(
            &small_plan,
            &store,
            manifest,
            training,
            &training_id,
            routing,
            0,
            1,
            budget,
            Arc::new(PassCheckpoint),
        )
        .await
        .expect("the one-row-chunk ordinal completes");
        let ReduceOutcome::Segment {
            segment_id,
            key,
            chunk_count,
            length,
            ..
        } = &success.record.outcome
        else {
            panic!("expected a segment outcome")
        };
        assert_eq!(*chunk_count, 4, "one chunk per row");
        let bytes = store.read_plain(key).await.unwrap().unwrap();
        assert_eq!(u64::try_from(bytes.len()).unwrap(), *length);
        let reader = read_segment_whole(
            &bytes,
            IndexGeneration::from_uuid(
                uuid::Uuid::parse_str(&small_plan.index_generation).unwrap(),
            ),
            SegmentId::from_uuid(uuid::Uuid::parse_str(segment_id).unwrap()),
        )
        .unwrap();
        let clusters = reader.cluster_directory();
        assert_eq!(clusters[0].vector_count, 4);
        assert_eq!(clusters[0].chunk_count, 4);
    }

    /// A mid-attempt invalidation surfaces through the worker's checkpoint
    /// and stops before any record exists: the ordinal did not complete.
    #[tokio::test]
    async fn a_mid_reduce_invalidation_stops_the_worker() {
        let plan = plan(1, 3);
        let (training, training_id, routing) = trained(&plan, 8);
        let store = ObjectStore::from_source_spec(&tarn_core::source::SourceSpec::Ram).unwrap();
        let code_len = usize::try_from(plan.dimension.div_ceil(8)).unwrap();
        let rows: Vec<SpillRecordShape> = (0..2u32)
            .map(|row| SpillRecordShape {
                cluster: 0,
                file: 0,
                row,
                bias: 1.5,
                multiplier: 2.5,
                code: vec![0u8; code_len],
            })
            .collect();
        let spill = write_spill(&store, &plan, &training_id, 0, 1, 0, 0, &rows).await;
        let record = crate::map::MapTaskRecord {
            schema_version: crate::map::MAP_RECORD_SCHEMA_VERSION,
            index_id: plan.index_id.clone(),
            plan_id: plan.plan_id.clone(),
            index_generation: plan.index_generation.clone(),
            task_id: 0,
            attempt: 1,
            training_id: training_id.clone(),
            routing,
            files: vec![indexed_decision(0, 2)],
            spills: vec![spill],
            empty_ordinals: (0..routing.num_segments).filter(|&o| o != 0).collect(),
            rows_deleted: 0,
            rows_null: 0,
            rows_unencodable: 0,
            completed_at_unix: 1,
        };
        let manifest = freeze_manifest(&plan, &training_id, routing, &record);

        let err = run_worker(
            &plan,
            &store,
            manifest,
            training,
            &training_id,
            routing,
            0,
            1,
            test_budget(),
            Arc::new(ScriptedCheckpoint {
                fail_from: 1,
                verdict: StageStop::Invalidated(
                    crate::plan::InvalidationReason::MountRevisionChanged {
                        mount_path: "/x".to_owned(),
                        planned: "planned".to_owned(),
                        current: "current".to_owned(),
                    },
                ),
                calls: std::sync::atomic::AtomicU32::new(0),
            }),
        )
        .await
        .unwrap_err();
        assert!(matches!(err, StageStop::Invalidated(_)), "{err}");
        assert!(
            store
                .read_plain(&reduce_record_key(
                    &plan.tenant,
                    &plan.index_id,
                    &plan.plan_id,
                    0,
                    1,
                ))
                .await
                .unwrap()
                .is_none(),
            "no record was persisted after invalidation"
        );
    }

    /// The empty clusters of an ordinal's routing interval are declared
    /// with the zero convention; the whole-object reader validates the
    /// topology independently.
    #[tokio::test]
    #[allow(clippy::too_many_lines)] // the fixture is part of the proof
    async fn empty_clusters_of_the_interval_are_declared() {
        let plan = plan(1, 3);
        // Eight sampled rows keep K=8; with S=2 ordinal 0 owns four
        // clusters, of which the spill fills only one.
        let (training, training_id, routing) = trained(&plan, 16);
        assert_eq!(routing.num_clusters, 8, "the fixture freezes K=8");
        let store = ObjectStore::from_source_spec(&tarn_core::source::SourceSpec::Ram).unwrap();
        let code_len = usize::try_from(plan.dimension.div_ceil(8)).unwrap();
        let cluster_routing =
            ClusterRouting::new(routing.num_clusters, routing.num_segments).unwrap();
        let start = cluster_routing.interval_start(0);
        let interval_len = cluster_routing.interval_len(0);
        assert!(
            interval_len >= 2,
            "the fixture's ordinal owns several clusters"
        );
        let rows: Vec<SpillRecordShape> = (0..2u32)
            .map(|row| SpillRecordShape {
                cluster: start,
                file: 0,
                row,
                bias: 1.5,
                multiplier: 2.5,
                code: vec![0u8; code_len],
            })
            .collect();
        let spill = write_spill(&store, &plan, &training_id, 0, 1, 0, 0, &rows).await;
        let record = crate::map::MapTaskRecord {
            schema_version: crate::map::MAP_RECORD_SCHEMA_VERSION,
            index_id: plan.index_id.clone(),
            plan_id: plan.plan_id.clone(),
            index_generation: plan.index_generation.clone(),
            task_id: 0,
            attempt: 1,
            training_id: training_id.clone(),
            routing,
            files: vec![indexed_decision(0, 2)],
            spills: vec![spill],
            empty_ordinals: (0..routing.num_segments).filter(|&o| o != 0).collect(),
            rows_deleted: 0,
            rows_null: 0,
            rows_unencodable: 0,
            completed_at_unix: 1,
        };
        let manifest = freeze_manifest(&plan, &training_id, routing, &record);
        let success = run_worker(
            &plan,
            &store,
            manifest,
            training,
            &training_id,
            routing,
            0,
            1,
            test_budget(),
            Arc::new(PassCheckpoint),
        )
        .await
        .expect("the sparse ordinal completes");
        let ReduceOutcome::Segment {
            segment_id, key, ..
        } = &success.record.outcome
        else {
            panic!("expected a segment outcome")
        };
        let bytes = store.read_plain(key).await.unwrap().unwrap();
        let reader = read_segment_whole(
            &bytes,
            IndexGeneration::from_uuid(uuid::Uuid::parse_str(&plan.index_generation).unwrap()),
            SegmentId::from_uuid(uuid::Uuid::parse_str(segment_id).unwrap()),
        )
        .unwrap();
        let clusters = reader.cluster_directory();
        assert_eq!(
            clusters.len(),
            usize::try_from(interval_len).expect("interval fits usize"),
            "every cluster of the interval appears"
        );
        assert_eq!(clusters[0].vector_count, 2);
        for entry in &clusters[1..] {
            assert_eq!(entry.vector_count, 0, "empty cluster convention");
            assert_eq!(entry.chunk_count, 0);
            assert_eq!(entry.first_chunk_id.get(), 0);
        }
    }

    /// A record consuming a different accepted manifest is refused, and a
    /// record whose per-file accounting overclaims rows is refused.
    #[test]
    fn records_binding_other_manifests_or_overclaiming_files_are_refused() {
        let plan = plan(2, 3);
        let (training, training_id, routing) = trained(&plan, 8);
        let _ = &training;
        let record = ReduceTaskRecord {
            schema_version: REDUCE_RECORD_SCHEMA_VERSION,
            index_id: plan.index_id.clone(),
            plan_id: plan.plan_id.clone(),
            index_generation: plan.index_generation.clone(),
            manifest_id: uuid::Uuid::new_v4().to_string(),
            training_id: training_id.clone(),
            routing,
            ordinal: 0,
            attempt: 1,
            outcome: ReduceOutcome::Empty {
                reason: "no parts".to_owned(),
            },
            completed_at_unix: 1,
        };
        // The descriptor is fabricated: this test checks structural
        // validation only, no durable truth.
        let spill = SpillDescriptor {
            key: crate::map::spill_part_key(
                &plan.tenant,
                &plan.index_id,
                &plan.plan_id,
                0,
                1,
                0,
                0,
            ),
            target_ordinal: 0,
            part_id: 0,
            record_count: 4,
            crc32c: 7,
            length: 128,
        };
        let map_record = crate::map::MapTaskRecord {
            schema_version: crate::map::MAP_RECORD_SCHEMA_VERSION,
            index_id: plan.index_id.clone(),
            plan_id: plan.plan_id.clone(),
            index_generation: plan.index_generation.clone(),
            task_id: 0,
            attempt: 1,
            training_id: training_id.clone(),
            routing,
            files: vec![indexed_decision(0, 2), indexed_decision(1, 2)],
            spills: vec![spill],
            empty_ordinals: (0..routing.num_segments).filter(|&o| o != 0).collect(),
            rows_deleted: 0,
            rows_null: 0,
            rows_unencodable: 0,
            completed_at_unix: 1,
        };
        let manifest = freeze_manifest(&plan, &training_id, routing, &map_record);
        let err = record
            .validate(&plan, &manifest, &training_id, routing)
            .unwrap_err();
        assert!(err.contains("consumed manifest"), "{err}");

        // A segment outcome claiming more rows for a file than the manifest
        // indexes.
        let mut segment = record.clone();
        let id = uuid::Uuid::new_v4().to_string();
        segment.manifest_id = manifest.manifest_id.clone();
        segment.outcome = ReduceOutcome::Segment {
            segment_id: id.clone(),
            key: segment_object_key(&plan.tenant, &plan.index_id, &plan.index_generation, &id),
            length: MIN_FILE_LEN + 1024,
            total_vectors: 5,
            chunk_count: 1,
            nonempty_clusters: 1,
            footer_crc32c: 7,
            object_crc32c: 8,
            files: vec![ReduceFileCount {
                input_file_id: 0,
                rows: 5,
            }],
        };
        let err = segment
            .validate(&plan, &manifest, &training_id, routing)
            .unwrap_err();
        assert!(err.contains("rows"), "{err}");
    }

    /// The segment outcome's identity and accounting checks: the object key
    /// must be the one the record's identities derive, the segment id must
    /// parse, and the per-file rows must sum to the claimed total.
    #[test]
    fn segment_outcome_identity_and_accounting_are_enforced() {
        let plan = plan(2, 3);
        let (_, training_id, routing) = trained(&plan, 8);
        let spill = SpillDescriptor {
            key: crate::map::spill_part_key(
                &plan.tenant,
                &plan.index_id,
                &plan.plan_id,
                0,
                1,
                0,
                0,
            ),
            target_ordinal: 0,
            part_id: 0,
            record_count: 4,
            crc32c: 7,
            length: 128,
        };
        let map_record = crate::map::MapTaskRecord {
            schema_version: crate::map::MAP_RECORD_SCHEMA_VERSION,
            index_id: plan.index_id.clone(),
            plan_id: plan.plan_id.clone(),
            index_generation: plan.index_generation.clone(),
            task_id: 0,
            attempt: 1,
            training_id: training_id.clone(),
            routing,
            files: vec![indexed_decision(0, 2), indexed_decision(1, 2)],
            spills: vec![spill],
            empty_ordinals: (0..routing.num_segments).filter(|&o| o != 0).collect(),
            rows_deleted: 0,
            rows_null: 0,
            rows_unencodable: 0,
            completed_at_unix: 1,
        };
        let manifest = freeze_manifest(&plan, &training_id, routing, &map_record);
        let record_for = |segment_id: &str, total: u64| ReduceTaskRecord {
            schema_version: REDUCE_RECORD_SCHEMA_VERSION,
            index_id: plan.index_id.clone(),
            plan_id: plan.plan_id.clone(),
            index_generation: plan.index_generation.clone(),
            manifest_id: manifest.manifest_id.clone(),
            training_id: training_id.clone(),
            routing,
            ordinal: 0,
            attempt: 1,
            outcome: ReduceOutcome::Segment {
                segment_id: segment_id.to_owned(),
                key: segment_object_key(
                    &plan.tenant,
                    &plan.index_id,
                    &plan.index_generation,
                    segment_id,
                ),
                length: MIN_FILE_LEN + 1024,
                total_vectors: total,
                chunk_count: 1,
                nonempty_clusters: 1,
                footer_crc32c: 7,
                object_crc32c: 8,
                files: vec![ReduceFileCount {
                    input_file_id: 0,
                    rows: 2,
                }],
            },
            completed_at_unix: 1,
        };

        // A non-UUID segment id is refused before the key is derived.
        let record = record_for("not-a-uuid", 2);
        assert_eq!(
            record
                .validate(&plan, &manifest, &training_id, routing)
                .unwrap_err(),
            "segment_id is not a UUID"
        );

        // A key the record's identities do not derive is refused.
        let id = uuid::Uuid::new_v4().to_string();
        let mut record = record_for(&id, 2);
        let ReduceOutcome::Segment { key, .. } = &mut record.outcome else {
            unreachable!()
        };
        *key = "_tarn/v1/tenants/default/indexes/x/segments/y.tidx".to_owned();
        let err = record
            .validate(&plan, &manifest, &training_id, routing)
            .unwrap_err();
        assert!(err.contains("does not match the derived key"), "{err}");

        // The per-file rows must sum to the claimed total.
        let record = record_for(&id, 5);
        let err = record
            .validate(&plan, &manifest, &training_id, routing)
            .unwrap_err();
        assert!(err.contains("carry 2 rows but total_vectors is 5"), "{err}");
    }

    /// The version gates on the reduce record and the frozen output list:
    /// records or lists from a different schema generation are refused
    /// before any field is read.
    #[test]
    #[allow(clippy::too_many_lines)] // two fixtures in one proof
    fn wrong_schema_versions_are_refused_on_records_and_output_lists() {
        let plan = plan(2, 3);
        let (_, training_id, routing) = trained(&plan, 8);
        let spill = SpillDescriptor {
            key: crate::map::spill_part_key(
                &plan.tenant,
                &plan.index_id,
                &plan.plan_id,
                0,
                1,
                0,
                0,
            ),
            target_ordinal: 0,
            part_id: 0,
            record_count: 4,
            crc32c: 7,
            length: 128,
        };
        let map_record = crate::map::MapTaskRecord {
            schema_version: crate::map::MAP_RECORD_SCHEMA_VERSION,
            index_id: plan.index_id.clone(),
            plan_id: plan.plan_id.clone(),
            index_generation: plan.index_generation.clone(),
            task_id: 0,
            attempt: 1,
            training_id: training_id.clone(),
            routing,
            files: vec![indexed_decision(0, 2), indexed_decision(1, 2)],
            spills: vec![spill],
            empty_ordinals: (0..routing.num_segments).filter(|&o| o != 0).collect(),
            rows_deleted: 0,
            rows_null: 0,
            rows_unencodable: 0,
            completed_at_unix: 1,
        };
        let manifest = freeze_manifest(&plan, &training_id, routing, &map_record);
        // Ordinal 0 produces the segment carrying both indexed files' rows;
        // ordinal 1 is the manifest's declared empty.
        let segment_id = uuid::Uuid::new_v4().to_string();
        let record = ReduceTaskRecord {
            schema_version: REDUCE_RECORD_SCHEMA_VERSION,
            index_id: plan.index_id.clone(),
            plan_id: plan.plan_id.clone(),
            index_generation: plan.index_generation.clone(),
            manifest_id: manifest.manifest_id.clone(),
            training_id: training_id.clone(),
            routing,
            ordinal: 0,
            attempt: 1,
            outcome: ReduceOutcome::Segment {
                key: segment_object_key(
                    &plan.tenant,
                    &plan.index_id,
                    &plan.index_generation,
                    &segment_id,
                ),
                segment_id,
                length: MIN_FILE_LEN + 1024,
                total_vectors: 4,
                chunk_count: 1,
                nonempty_clusters: 1,
                footer_crc32c: 7,
                object_crc32c: 8,
                files: vec![
                    ReduceFileCount {
                        input_file_id: 0,
                        rows: 2,
                    },
                    ReduceFileCount {
                        input_file_id: 1,
                        rows: 2,
                    },
                ],
            },
            completed_at_unix: 1,
        };
        record
            .validate(&plan, &manifest, &training_id, routing)
            .expect("the fixture record validates");
        let mut wrong_record = record.clone();
        wrong_record.schema_version = 99;
        assert_eq!(
            wrong_record.validate(&plan, &manifest, &training_id, routing),
            Err("reduce record schema version 99 is not supported".to_owned())
        );

        // One accepted record per segment ordinal freezes an output list.
        let ordinal_one = ReduceTaskRecord {
            ordinal: 1,
            outcome: ReduceOutcome::Empty {
                reason: "declared empty".to_owned(),
            },
            ..record.clone()
        };
        let accepted = [(0, 1, &record), (1, 1, &ordinal_one)];
        let outputs = OutputsManifest::derive(
            &plan,
            &manifest,
            Some(&training_id),
            Some(routing),
            &accepted,
        )
        .expect("the fixture output list derives");
        outputs
            .validate(
                &plan,
                &manifest,
                Some(&training_id),
                Some(routing),
                &accepted,
            )
            .expect("the fixture output list validates");
        let mut wrong_outputs = outputs.clone();
        wrong_outputs.schema_version = 99;
        assert_eq!(
            wrong_outputs.validate(
                &plan,
                &manifest,
                Some(&training_id),
                Some(routing),
                &accepted,
            ),
            Err("output list schema version 99 is not supported".to_owned())
        );
    }

    /// Segment keys are closed and deterministic: the meta validation and
    /// the audit both re-derive them from the same inputs, so the layout is
    /// pinned to a hand-written literal (mirrors the spill and stage key
    /// pins).
    #[test]
    fn segment_keys_follow_the_documented_layout() {
        assert_eq!(
            segment_object_key("default", "idx", "g", "s"),
            "_tarn/v1/tenants/default/indexes/idx/generations/g/segments/s.tidx"
        );
    }
}
