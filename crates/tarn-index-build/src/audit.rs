//! The generation-wide source-row identity audit (index-build design §10).
//!
//! Counts cannot prove coverage: a duplicate row paired with an omission
//! keeps every total intact. The publication gate therefore compares
//! identities — the source rows the accepted manifest admits into the
//! index (the spill records) against the source rows the final TIDX
//! locators address — per ordinal, expecting an exact match with no
//! duplicates, no omissions, no extras, and identical cluster assignments.
//!
//! Evidence rules:
//!
//! - The audit reads no source Parquet. Its inputs are the durable build
//!   artifacts only: the accepted manifest's spill descriptors and the
//!   finished segment objects — the same artifacts Reduce consumed, so a
//!   source snapshot's absence cannot turn into a false audit verdict.
//! - Every spill part and every chunk payload is re-verified (length,
//!   checksum, binding) before its identities are trusted: the audit is
//!   self-standing, not a replay of Reduce's in-process decisions.
//! - Both sides are sorted with bounded local runs and merged under a
//!   fan-in cap. A skewed ordinal with millions of rows audits with the
//!   same memory as an empty one; only the byte budget moves.
//! - A row excluded by whole-file fallback never enters either side's
//!   comparison: the spill side filters records down to the manifest's
//!   indexed files, exactly the filter Reduce merged with.

use std::collections::BTreeSet;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use tarn_index::crc32c::crc32c;
use tarn_index::identity::{PlanId, SegmentOrdinal, TrainingId};
use tarn_index::spill::{SpillBinding, SpillLimits, SpillReader};
use tarn_index::tidx::records::{ChunkDirEntry, ClusterDirEntry, FileManifest, VectorConfig};
use tarn_index::tidx::verify::{parse_footer, parse_tail};
use tarn_index::tidx::{CHUNK_HEADER_LEN, SectionKind, SubsectionKind, TRAILER_LEN};
use tarn_storage::opendal::ObjectStore;

use crate::manifest::AcceptedManifest;
use crate::plan::BuildPlanRecord;
use crate::reduce::{AcceptedOutput, ReduceFileCount, ReduceOutcome};
use crate::stage::{StageCheckpoint, StageStop};

/// Audit-run file magic.
const AUDIT_RUN_MAGIC: [u8; 4] = *b"TAUD";
/// Audit-run header: magic, version, record length, count, reserved.
const AUDIT_RUN_HEADER_LEN: usize = 16;
/// One audit record's fixed width.
const AUDIT_RECORD_LEN: usize = 12;

/// The audit's resource knobs — driver-level like the Map and Reduce
/// budgets: the plan pins inputs, the budget bounds the memory one audit
/// run spends sorting them.
#[derive(Clone, Debug)]
pub struct AuditBudget {
    /// Sort-buffer byte budget: buffered identities spill to a sorted
    /// local run once their bytes would exceed it.
    pub max_run_bytes: u64,
    /// One run's write buffer during formation and read buffer during
    /// merging.
    pub run_buffer_bytes: usize,
    /// Maximum runs merged in one pass; more runs merge in multiple
    /// passes.
    pub max_fan_in: usize,
    /// Root of the local temporary disk for the sorted runs. Disposable:
    /// everything under it is rebuilt from the durable artifacts.
    pub temp_dir: PathBuf,
    /// One authoritative revision check per this many artifact reads,
    /// plus a cheap cancellation probe per read.
    pub check_every_objects: u32,
}

impl Default for AuditBudget {
    fn default() -> Self {
        Self {
            max_run_bytes: 64 * 1024 * 1024,
            run_buffer_bytes: 256 * 1024,
            max_fan_in: 32,
            temp_dir: std::env::temp_dir(),
            check_every_objects: 8,
        }
    }
}

impl AuditBudget {
    /// Validate the budget before any I/O.
    ///
    /// # Errors
    /// A description of the invalid parameter.
    pub fn validate(&self) -> Result<(), String> {
        if self.max_run_bytes < AUDIT_RECORD_LEN as u64 {
            return Err(format!(
                "max_run_bytes ({}) cannot hold one {AUDIT_RECORD_LEN}-byte audit record",
                self.max_run_bytes
            ));
        }
        if self.run_buffer_bytes < AUDIT_RECORD_LEN {
            return Err(format!(
                "run_buffer_bytes ({}) is smaller than one audit record \
                 ({AUDIT_RECORD_LEN} bytes)",
                self.run_buffer_bytes
            ));
        }
        if self.max_fan_in < 2 {
            return Err("max_fan_in must be at least 2".to_owned());
        }
        if self.check_every_objects == 0 {
            return Err("check_every_objects must be positive".to_owned());
        }
        Ok(())
    }
}

/// One source-row identity with its cluster assignment: the comparison
/// unit. The sort key is the source-row identity
/// `(input_file_id, physical_row_offset)`; the cluster rides as payload
/// because "same row, wrong cluster" is exactly the misrouting a count
/// comparison would miss.
#[derive(Clone, Copy, Debug)]
struct AuditRow {
    input_file_id: u32,
    physical_row_offset: u32,
    global_cluster_id: u32,
}

impl AuditRow {
    fn encode(&self) -> [u8; AUDIT_RECORD_LEN] {
        let mut row = [0u8; AUDIT_RECORD_LEN];
        row[0..4].copy_from_slice(&self.input_file_id.to_le_bytes());
        row[4..8].copy_from_slice(&self.physical_row_offset.to_le_bytes());
        row[8..12].copy_from_slice(&self.global_cluster_id.to_le_bytes());
        row
    }

    fn decode(row: &[u8]) -> Self {
        Self {
            input_file_id: u32::from_le_bytes(row[0..4].try_into().expect("audit record")),
            physical_row_offset: u32::from_le_bytes(row[4..8].try_into().expect("audit record")),
            global_cluster_id: u32::from_le_bytes(row[8..12].try_into().expect("audit record")),
        }
    }

    fn key(&self) -> AuditKey {
        AuditKey {
            input_file_id: self.input_file_id,
            physical_row_offset: self.physical_row_offset,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct AuditKey {
    input_file_id: u32,
    physical_row_offset: u32,
}

/// One sorted local audit run's metadata.
struct AuditRunMeta {
    path: PathBuf,
    count: u64,
}

/// Bounded external sort over audit rows: buffer, spill sorted runs, then
/// merge under the fan-in cap (multi-pass when one pass would exceed it).
struct AuditSorter {
    dir: PathBuf,
    max_run_bytes: u64,
    buffer_bytes: usize,
    max_fan_in: usize,
    buffer: Vec<AuditRow>,
    buffered_bytes: u64,
    runs: Vec<AuditRunMeta>,
}

impl AuditSorter {
    /// # Errors
    /// Local I/O failures while creating the sorter's temporary directory.
    fn new(budget: &AuditBudget, tag: &str) -> Result<Self, StageStop> {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock after epoch")
            .as_nanos();
        let dir = budget.temp_dir.join(format!("tarn-audit-{tag}-{nanos}"));
        std::fs::create_dir_all(&dir)
            .map_err(|err| StageStop::Failed(format!("audit temp dir creation failed: {err}")))?;
        Ok(Self {
            dir,
            max_run_bytes: budget.max_run_bytes,
            buffer_bytes: budget.run_buffer_bytes,
            max_fan_in: budget.max_fan_in,
            buffer: Vec::new(),
            buffered_bytes: 0,
            runs: Vec::new(),
        })
    }

    /// Buffer one identity, spilling a sorted run when the budget would be
    /// exceeded.
    ///
    /// # Errors
    /// Local I/O failures while spilling.
    fn push(&mut self, row: AuditRow) -> Result<(), StageStop> {
        self.buffer.push(row);
        self.buffered_bytes += AUDIT_RECORD_LEN as u64;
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
        self.buffer.sort_by_key(AuditRow::key);
        let index = self.runs.len();
        let path = self.dir.join(format!("run-{index}.bin"));
        let count = self.buffer.len() as u64;
        write_run_file(&path, self.buffer_bytes, count, |writer| {
            for row in &self.buffer {
                writer.write_all(&row.encode())?;
            }
            Ok(())
        })
        .map_err(|err| StageStop::Failed(format!("audit run write failed: {err}")))?;
        self.runs.push(AuditRunMeta { path, count });
        self.buffer.clear();
        self.buffered_bytes = 0;
        Ok(())
    }

    /// Finish formation: flush the tail buffer.
    ///
    /// # Errors
    /// Local I/O failures.
    fn finish(&mut self) -> Result<(), StageStop> {
        self.flush_run()
    }

    /// Merge the formed runs down to at most `max_fan_in` runs, then open
    /// the final merged stream. An empty sorter yields an empty stream.
    ///
    /// # Errors
    /// Local I/O failures.
    fn merged_stream(&mut self) -> Result<AuditStream, StageStop> {
        while self.runs.len() > self.max_fan_in {
            let group: Vec<AuditRunMeta> = self.runs.drain(..self.max_fan_in).collect();
            let path = self.dir.join(format!("pass-{}.bin", self.runs.len()));
            let count = group.iter().map(|run| run.count).sum();
            write_run_file(&path, self.buffer_bytes, count, |writer| {
                merge_run_group(&group, writer)
            })
            .map_err(|err| StageStop::Failed(format!("audit run write failed: {err}")))?;
            self.runs.push(AuditRunMeta { path, count });
        }
        if self.runs.is_empty() {
            return Ok(AuditStream::Empty);
        }
        let readers = self
            .runs
            .iter()
            .map(AuditRunReader::open)
            .collect::<std::io::Result<Vec<_>>>()
            .map_err(|err| StageStop::Failed(format!("audit run open failed: {err}")))?;
        Ok(AuditStream::Merged(AuditMerger::new(readers)))
    }
}

/// Write one sorted audit run file: the fixed header, then whatever the
/// closure emits (the sorted buffer, or a merged pass's records).
///
/// # Errors
/// Local I/O failures.
fn write_run_file(
    path: &Path,
    buffer_bytes: usize,
    count: u64,
    emit: impl FnOnce(&mut dyn Write) -> std::io::Result<()>,
) -> std::io::Result<()> {
    let file = std::fs::File::create(path)?;
    let mut writer = BufWriter::with_capacity(buffer_bytes, file);
    let count = u32::try_from(count).map_err(|_| {
        std::io::Error::new(std::io::ErrorKind::InvalidData, "audit run count overflow")
    })?;
    let mut header = Vec::with_capacity(AUDIT_RUN_HEADER_LEN);
    header.extend_from_slice(&AUDIT_RUN_MAGIC);
    header.extend_from_slice(&1u16.to_le_bytes());
    header.extend_from_slice(
        &u16::try_from(AUDIT_RECORD_LEN)
            .expect("audit record length fits u16")
            .to_le_bytes(),
    );
    header.extend_from_slice(&count.to_le_bytes());
    header.extend_from_slice(&0u32.to_le_bytes());
    debug_assert_eq!(header.len(), AUDIT_RUN_HEADER_LEN);
    writer.write_all(&header)?;
    emit(&mut writer)?;
    writer.flush()?;
    Ok(())
}

/// One sorted run's bounded reader.
struct AuditRunReader {
    inner: BufReader<std::fs::File>,
    remaining: u64,
    head: Option<AuditRow>,
}

impl AuditRunReader {
    /// Open and prime: read the header and the first record.
    ///
    /// # Errors
    /// Local I/O failures or a malformed header.
    fn open(meta: &AuditRunMeta) -> std::io::Result<Self> {
        let file = std::fs::File::open(&meta.path)?;
        let mut inner = BufReader::new(file);
        let mut header = [0u8; AUDIT_RUN_HEADER_LEN];
        inner.read_exact(&mut header)?;
        if header[0..4] != AUDIT_RUN_MAGIC {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "audit run magic mismatch",
            ));
        }
        let version = u16::from_le_bytes(header[4..6].try_into().expect("audit header"));
        if version != 1 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "unsupported audit run version",
            ));
        }
        let record_len = usize::from(u16::from_le_bytes(header[6..8].try_into().expect("hdr")));
        if record_len != AUDIT_RECORD_LEN {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "audit run record length mismatch",
            ));
        }
        Ok(Self {
            inner,
            remaining: u64::from(u32::from_le_bytes(
                header[8..12].try_into().expect("audit header"),
            )),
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
        let mut row = [0u8; AUDIT_RECORD_LEN];
        self.inner.read_exact(&mut row)?;
        self.head = Some(AuditRow::decode(&row));
        self.remaining -= 1;
        Ok(true)
    }
}

/// A limited fan-in multiway merge over open run readers. Memory is
/// bounded by the per-run read buffers; the heap holds one record per run.
struct AuditMerger {
    readers: Vec<AuditRunReader>,
    heap: std::collections::BinaryHeap<std::cmp::Reverse<(AuditKey, usize)>>,
}

impl AuditMerger {
    fn new(mut readers: Vec<AuditRunReader>) -> Self {
        let mut heap = std::collections::BinaryHeap::new();
        for (index, reader) in readers.iter_mut().enumerate() {
            if reader.advance().expect("run readers opened successfully") {
                let key = reader.head.as_ref().expect("just advanced").key();
                heap.push(std::cmp::Reverse((key, index)));
            }
        }
        Self { readers, heap }
    }

    /// The next record in merged order.
    ///
    /// # Errors
    /// Local I/O failures.
    fn next(&mut self) -> std::io::Result<Option<AuditRow>> {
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

/// A merged audit stream: an open multiway merger, or the empty stream.
enum AuditStream {
    Empty,
    Merged(AuditMerger),
}

impl AuditStream {
    /// The next record in merged order.
    ///
    /// # Errors
    /// Local I/O failures.
    fn next(&mut self) -> std::io::Result<Option<AuditRow>> {
        match self {
            Self::Empty => Ok(None),
            Self::Merged(merger) => merger.next(),
        }
    }
}

/// Merge one group of runs' records in merged order into an open writer
/// (one multi-pass step).
///
/// # Errors
/// Local I/O failures.
fn merge_run_group(group: &[AuditRunMeta], writer: &mut dyn Write) -> std::io::Result<()> {
    let readers = group
        .iter()
        .map(AuditRunReader::open)
        .collect::<std::io::Result<Vec<_>>>()?;
    let mut merger = AuditMerger::new(readers);
    while let Some(row) = merger.next()? {
        writer.write_all(&row.encode())?;
    }
    Ok(())
}

/// Remove a sorter's whole temporary directory. Failures are logged and
/// never fatal: the runs are disposable.
fn cleanup_dir(dir: &Path) {
    if let Err(err) = std::fs::remove_dir_all(dir)
        && err.kind() != std::io::ErrorKind::NotFound
    {
        tracing::warn!(
            path = %dir.display(),
            error = %err,
            "audit temp cleanup failed"
        );
    }
}

/// One ordinal's audit inputs, as the driver's validation stage passes
/// them: the accepted manifest, the frozen training binding, and the
/// output list's selected completion for this ordinal.
pub struct AuditWorker<C: StageCheckpoint> {
    pub plan: BuildPlanRecord,
    /// The catalog store: spills and segments are durable build state. The
    /// worker holds no Source store — a source-Parquet read is
    /// unrepresentable, the same contract Reduce runs under.
    pub state: ObjectStore,
    pub manifest: Arc<AcceptedManifest>,
    pub training_id: String,
    pub ordinal: u32,
    /// The output list's selected completion for this ordinal; `None`
    /// before the output list exists (the structural audit only).
    pub output: Option<AcceptedOutput>,
    pub budget: AuditBudget,
    pub checkpoint: Arc<C>,
}

impl<C: StageCheckpoint> AuditWorker<C> {
    /// Run the ordinal's identity audit: expected stream (accepted spill
    /// records, fallback-filtered) vs actual stream (TIDX locators), an
    /// exact match with identical clusters. Returns the compared row
    /// count.
    ///
    /// # Errors
    /// A stop reason: any identity mismatch, duplicate, omission, extra
    /// row or misrouted cluster fails the audit (`Failed`); cancellation
    /// and invalidation pass through; an artifact that cannot be
    /// re-verified is a failure, never a silent pass.
    ///
    /// # Panics
    /// Never: fixed-width slices are guarded by length checks and the
    /// checked decodes of the spill and TIDX record formats.
    #[allow(clippy::too_many_lines)] // the two streams and their merge, spelled out
    pub async fn run(self) -> Result<u64, StageStop> {
        // The expected stream: every accepted spill record targeting this
        // ordinal, filtered down to the manifest's indexed files.
        let indexed: BTreeSet<u32> = self
            .manifest
            .indexed_files
            .iter()
            .map(|file| file.input_file_id)
            .collect();
        let mut expected = AuditSorter::new(&self.budget, "expected")?;
        let mut expected_count = 0u64;
        let ordinal = self.ordinal;
        for spill in &self.manifest.spills {
            if spill.target_ordinal != ordinal {
                continue;
            }
            self.checkpoint.checkpoint().await?;
            self.drain_part(spill, |row| {
                if !indexed.contains(&row.input_file_id) {
                    return Ok(());
                }
                expected
                    .push(row)
                    .map_err(|err| StageStop::Failed(format!("ordinal {ordinal} audit: {err}")))?;
                expected_count += 1;
                Ok(())
            })
            .await?;
        }
        expected
            .finish()
            .map_err(|err| StageStop::Failed(format!("ordinal {} audit: {err}", self.ordinal)))?;

        match self.output.as_ref().map(|output| output.outcome.clone()) {
            Some(ReduceOutcome::Segment {
                segment_id,
                key,
                length,
                files,
                ..
            }) => {
                // The actual stream: the segment's locators, sorted.
                self.checkpoint.checkpoint().await?;
                let mut actual = AuditSorter::new(&self.budget, "actual")?;
                let actual_count = collect_segment_locators(
                    &self.state,
                    &self.plan,
                    self.manifest.routing.expect("a trained manifest"),
                    &self.training_id,
                    self.ordinal,
                    &segment_id,
                    &key,
                    length,
                    &files,
                    &mut actual,
                )
                .await?;
                actual.finish().map_err(|err| {
                    StageStop::Failed(format!("ordinal {} audit: {err}", self.ordinal))
                })?;
                let compared = {
                    let mut expected_stream = expected.merged_stream()?;
                    let mut actual_stream = actual.merged_stream()?;
                    compare_streams(&mut expected_stream, &mut actual_stream, self.ordinal)
                        .map_err(|err| {
                            StageStop::Failed(format!("ordinal {} audit: {err}", self.ordinal))
                        })?
                };
                if compared != expected_count || compared != actual_count {
                    return Err(StageStop::Failed(format!(
                        "ordinal {} audit compared {compared} rows but expected {expected_count} \
                         and the segment carries {actual_count}",
                        self.ordinal
                    )));
                }
                cleanup_dir(&expected.dir);
                cleanup_dir(&actual.dir);
                Ok(compared)
            }
            Some(ReduceOutcome::Empty { .. }) => {
                // An explicit empty output must have an empty expected
                // stream: every record targeting this ordinal was
                // fallback-excluded, and no segment exists to audit.
                if expected_count != 0 {
                    return Err(StageStop::Failed(format!(
                        "ordinal {} declares an empty output but its accepted spills carry \
                         {expected_count} indexed records",
                        self.ordinal
                    )));
                }
                cleanup_dir(&expected.dir);
                Ok(0)
            }
            None => {
                // Structural mode: no output list yet — only the expected
                // side forms; the caller compares counts across ordinals.
                cleanup_dir(&expected.dir);
                Ok(expected_count)
            }
        }
    }

    /// Read one spill part, validate it against the frozen bindings and
    /// the manifest's descriptor (length, checksum over header + records,
    /// header identity, record count), and drain its records into `sink`
    /// as audit rows. Returns the number of records the part carries.
    ///
    /// # Errors
    /// Any violated invariant or a store fault.
    async fn drain_part<F: FnMut(AuditRow) -> Result<(), StageStop> + Send>(
        &self,
        spill: &crate::manifest::AcceptedSpill,
        mut sink: F,
    ) -> Result<u64, StageStop> {
        let bytes = self
            .state
            .read_plain(&spill.key)
            .await
            .map_err(|err| {
                StageStop::Failed(format!("spill part `{0}` read failed: {err}", spill.key))
            })?
            .ok_or_else(|| {
                StageStop::Failed(format!(
                    "spill part `{}` named by the accepted manifest is missing",
                    spill.key
                ))
            })?;
        if bytes.len() as u64 != spill.length {
            return Err(StageStop::Failed(format!(
                "spill part `{}` is {} bytes but the manifest pins {}",
                spill.key,
                bytes.len(),
                spill.length
            )));
        }
        let body = spill_body_len(bytes.len())
            .ok_or_else(|| StageStop::Failed(format!("spill part `{}` is truncated", spill.key)))?;
        if crc32c(&bytes[..body]) != spill.crc32c {
            return Err(StageStop::Failed(format!(
                "spill part `{}` checksum mismatch",
                spill.key
            )));
        }
        let routing = self.manifest.routing.expect("a trained manifest");
        let binding = SpillBinding {
            index_generation: tarn_index::identity::IndexGeneration::from_uuid(
                uuid::Uuid::parse_str(&self.plan.index_generation)
                    .map_err(|_| StageStop::Failed("plan generation is not a UUID".to_owned()))?,
            ),
            training_id: TrainingId::from_uuid(
                uuid::Uuid::parse_str(&self.training_id)
                    .map_err(|_| StageStop::Failed("training id is not a UUID".to_owned()))?,
            ),
            plan_id: PlanId::from_uuid(
                uuid::Uuid::parse_str(&self.plan.plan_id)
                    .map_err(|_| StageStop::Failed("plan id is not a UUID".to_owned()))?,
            ),
            target_ordinal: SegmentOrdinal::new(spill.target_ordinal),
            dimension: self.plan.dimension,
            num_clusters: routing.num_clusters,
            num_segments: routing.num_segments,
        };
        let reader =
            SpillReader::open(&bytes, &binding, &SpillLimits::default()).map_err(|err| {
                StageStop::Failed(format!(
                    "spill part `{}` failed validation: {err}",
                    spill.key
                ))
            })?;
        if reader.record_count() != spill.record_count {
            return Err(StageStop::Failed(format!(
                "spill part `{}` carries {} records but the manifest pins {}",
                spill.key,
                reader.record_count(),
                spill.record_count
            )));
        }
        if reader.identity().task_id != spill.task_id
            || reader.identity().attempt_id != spill.attempt
            || reader.identity().part_id != spill.part_id
        {
            return Err(StageStop::Failed(format!(
                "spill part `{}` identity does not match the manifest descriptor",
                spill.key
            )));
        }
        let mut count = 0u64;
        for record in reader.records() {
            sink(AuditRow {
                input_file_id: record.input_file_id.get(),
                physical_row_offset: record.physical_row_offset.get(),
                global_cluster_id: record.global_cluster_id.get(),
            })
            .map_err(|err| StageStop::Failed(format!("ordinal {} audit: {err}", self.ordinal)))?;
            count += 1;
        }
        Ok(count)
    }
}

/// The spill body length: everything before the fixed 16-byte trailer, at
/// least a minimal header.
fn spill_body_len(len: usize) -> Option<usize> {
    len.checked_sub(tarn_index::spill::TRAILER_LEN)
        .filter(|&body| body >= tarn_index::spill::MIN_HEADER_LEN)
}

/// Stream one segment's chunk payloads and sort its locators into the
/// actual-side runs. Re-verifies the segment's tail anchors, its file
/// manifest and cluster directory (global ids = the routing interval in
/// local order, canonical empty entries), and every chunk payload's
/// checksum before trusting its locators.
///
/// # Errors
/// Any violated invariant or a store fault, as [`StageStop::Failed`].
#[allow(clippy::too_many_lines)] // one readback contract, walked once
#[allow(clippy::too_many_arguments)] // one readback contract, explicit inputs
async fn collect_segment_locators(
    state: &ObjectStore,
    plan: &BuildPlanRecord,
    routing: crate::map::MapRouting,
    training_id: &str,
    ordinal: u32,
    segment_id: &str,
    key: &str,
    length: u64,
    files: &[ReduceFileCount],
    actual: &mut AuditSorter,
) -> Result<u64, StageStop> {
    let cluster_routing =
        tarn_index::routing::ClusterRouting::new(routing.num_clusters, routing.num_segments)
            .map_err(|err| StageStop::Failed(format!("frozen routing is invalid: {err}")))?;

    // Tail anchors and section catalog, read bounded.
    let trailer = state
        .read_suffix(key, TRAILER_LEN)
        .await
        .map_err(|err| StageStop::Failed(format!("segment `{key}` trailer read failed: {err}")))?;
    let tail = parse_tail(&trailer, Some(length))
        .map_err(|err| StageStop::Failed(format!("segment `{key}` trailer is invalid: {err}")))?;
    let footer = state
        .read_range(
            key,
            tail.footer_offset,
            tail.footer_offset + tail.footer_len,
        )
        .await
        .map_err(|err| StageStop::Failed(format!("segment `{key}` footer read failed: {err}")))?;
    if crc32c(&footer) != tail.footer_crc32c {
        return Err(StageStop::Failed(format!(
            "segment `{key}` footer bytes do not match the trailer's checksum"
        )));
    }
    let catalog = parse_footer(&footer, tail.footer_offset)
        .map_err(|err| StageStop::Failed(format!("segment `{key}` footer is invalid: {err}")))?;
    let generation = uuid::Uuid::parse_str(&plan.index_generation)
        .map_err(|_| StageStop::Failed("plan generation is not a UUID".to_owned()))?;
    let segment_uuid = uuid::Uuid::parse_str(segment_id)
        .map_err(|_| StageStop::Failed("segment id is not a UUID".to_owned()))?;
    if catalog.index_generation.as_uuid() != generation
        || catalog.segment_id.as_uuid() != segment_uuid
    {
        return Err(StageStop::Failed(format!(
            "segment `{key}` identity does not match the record"
        )));
    }

    // Required sections: bounded fetch, checksum, then semantics.
    let mut config = None;
    let mut file_manifest = None;
    let mut clusters = None;
    let mut chunks = None;
    for entry in &catalog.sections {
        let bytes = state
            .read_range(key, entry.offset, entry.offset + entry.stored_len)
            .await
            .map_err(|err| {
                StageStop::Failed(format!("segment `{key}` section read failed: {err}"))
            })?;
        let payload_len = usize::try_from(entry.payload_len).expect("payload length fits usize");
        if crc32c(&bytes[..payload_len]) != entry.payload_crc32c {
            return Err(StageStop::Failed(format!(
                "segment `{key}` section {} checksum mismatch",
                entry.section_id
            )));
        }
        let payload = &bytes[..payload_len];
        match SectionKind::from_code(entry.kind_code) {
            Some(SectionKind::VectorConfig) => {
                config = Some(VectorConfig::decode(payload).map_err(|err| {
                    StageStop::Failed(format!("segment `{key}` vector config is invalid: {err}"))
                })?);
            }
            Some(SectionKind::FileManifest) => {
                file_manifest = Some(FileManifest::decode(payload, u32::MAX, u64::MAX).map_err(
                    |err| {
                        StageStop::Failed(format!(
                            "segment `{key}` file manifest is invalid: {err}"
                        ))
                    },
                )?);
            }
            Some(SectionKind::ClusterDirectory) => {
                let count = u32::try_from(entry.item_count)
                    .map_err(|_| StageStop::Failed("cluster count overflows u32".to_owned()))?;
                clusters = Some(ClusterDirEntry::decode_all(payload, count).map_err(|err| {
                    StageStop::Failed(format!(
                        "segment `{key}` cluster directory is invalid: {err}"
                    ))
                })?);
            }
            Some(SectionKind::ChunkDirectory) => {
                let count = u32::try_from(entry.item_count)
                    .map_err(|_| StageStop::Failed("chunk count overflows u32".to_owned()))?;
                chunks = Some(ChunkDirEntry::decode_all(payload, count).map_err(|err| {
                    StageStop::Failed(format!("segment `{key}` chunk directory is invalid: {err}"))
                })?);
            }
            _ => {}
        }
    }
    let config = config
        .ok_or_else(|| StageStop::Failed(format!("segment `{key}` declares no vector config")))?;
    let file_manifest = file_manifest
        .ok_or_else(|| StageStop::Failed(format!("segment `{key}` declares no file manifest")))?;
    let clusters = clusters.ok_or_else(|| {
        StageStop::Failed(format!("segment `{key}` declares no cluster directory"))
    })?;
    let chunks = chunks
        .ok_or_else(|| StageStop::Failed(format!("segment `{key}` declares no chunk directory")))?;

    // Bindings and directory semantics: the cluster's ordinal, the local
    // numbering, and the file table's exact agreement with the plan.
    if config.segment_ordinal != ordinal {
        return Err(StageStop::Failed(format!(
            "segment `{key}` declares ordinal {} but the audit runs for {ordinal}",
            config.segment_ordinal
        )));
    }
    let training_uuid = TrainingId::from_uuid(
        uuid::Uuid::parse_str(training_id)
            .map_err(|_| StageStop::Failed("training id is not a UUID".to_owned()))?,
    );
    if config.training_id != training_uuid {
        return Err(StageStop::Failed(format!(
            "segment `{key}` training binding does not match the frozen training"
        )));
    }
    let start = cluster_routing.interval_start(ordinal);
    for (local, entry) in clusters.iter().enumerate() {
        if entry.global_cluster_id.get()
            != start + u32::try_from(local).expect("cluster id fits u32")
        {
            return Err(StageStop::Failed(format!(
                "segment `{key}` cluster directory global ids are not the interval in order"
            )));
        }
        if entry.chunk_count == 0 && (entry.vector_count != 0 || entry.first_chunk_id.get() != 0) {
            return Err(StageStop::Failed(format!(
                "segment `{key}` cluster {local} violates the empty-entry convention"
            )));
        }
    }
    if file_manifest.files.len() != files.len() {
        return Err(StageStop::Failed(format!(
            "segment `{key}` file manifest holds {} entries but the record names {} files",
            file_manifest.files.len(),
            files.len()
        )));
    }
    for (index, entry) in file_manifest.files.iter().enumerate() {
        let plan_file =
            &plan.input_files[usize::try_from(files[index].input_file_id).expect("file id fits")];
        if entry.uri != plan_file.uri
            || entry.object_identity != plan_file.uri
            || entry.physical_row_count != plan_file.record_count
        {
            return Err(StageStop::Failed(format!(
                "segment `{key}` file manifest entry {index} disagrees with the plan's file {}",
                files[index].input_file_id
            )));
        }
    }

    // Every chunk: checksum, then its locators, each mapped through the
    // file manifest into the plan's input-file identity space.
    let mut count = 0u64;
    for (index, chunk) in chunks.iter().enumerate() {
        let bytes = state
            .read_range(key, chunk.offset, chunk.offset + chunk.stored_len)
            .await
            .map_err(|err| {
                StageStop::Failed(format!("segment `{key}` chunk {index} read failed: {err}"))
            })?;
        if u64::try_from(bytes.len())
            .map_err(|_| StageStop::Failed("object length overflows u64".to_owned()))?
            != chunk.stored_len
        {
            return Err(StageStop::Failed(format!(
                "segment `{key}` chunk {index} read is short"
            )));
        }
        let payload_len = usize::try_from(chunk.payload_len).expect("payload length fits usize");
        if crc32c(&bytes[..payload_len]) != chunk.payload_crc32c {
            return Err(StageStop::Failed(format!(
                "segment `{key}` chunk {index} checksum mismatch"
            )));
        }
        let payload = &bytes[..payload_len];
        let rows = usize::try_from(chunk.row_count).expect("row count fits usize");
        let locator_base = locator_subsection_offset(payload, index, key)?;
        let cluster_global = start + chunk.cluster_id.get();
        for row in 0..rows {
            let base = locator_base + row * 8;
            let file_id = u32::from_le_bytes(
                payload[base..base + 4]
                    .try_into()
                    .expect("locator is 8 bytes"),
            );
            let offset = u32::from_le_bytes(
                payload[base + 4..base + 8]
                    .try_into()
                    .expect("locator is 8 bytes"),
            );
            let Some(file) = file_manifest
                .files
                .get(usize::try_from(file_id).expect("file id fits usize"))
            else {
                return Err(StageStop::Failed(format!(
                    "segment `{key}` chunk {index} row {row} file_id {file_id} exceeds the \
                     manifest"
                )));
            };
            if u64::from(offset) >= file.physical_row_count {
                return Err(StageStop::Failed(format!(
                    "segment `{key}` chunk {index} row {row} offset {offset} exceeds file {}'s \
                     rows",
                    file.uri
                )));
            }
            // The manifest's rank is the plan's contributing file id: the
            // segment-local table maps 1:1 onto the record's file list.
            let input_file_id = files
                .get(usize::try_from(file_id).expect("file id fits usize"))
                .expect("manifest checked equal to the record's file list")
                .input_file_id;
            actual
                .push(AuditRow {
                    input_file_id,
                    physical_row_offset: offset,
                    global_cluster_id: cluster_global,
                })
                .map_err(|err| StageStop::Failed(format!("ordinal {ordinal} audit: {err}")))?;
            count += 1;
        }
    }
    Ok(count)
}

/// The byte offset of the Locators subsection inside one chunk payload,
/// parsed from the chunk's own subsection directory (TIDX design §4.4).
///
/// # Errors
/// A truncated payload, a directory out of bounds, or a missing Locators
/// entry.
fn locator_subsection_offset(
    payload: &[u8],
    chunk_index: usize,
    key: &str,
) -> Result<usize, StageStop> {
    let parse = || -> Result<usize, String> {
        let header_len =
            usize::try_from(CHUNK_HEADER_LEN).map_err(|_| "chunk header overflow".to_owned())?;
        if payload.len() < header_len {
            return Err(format!(
                "segment `{key}` chunk {chunk_index} payload is truncated"
            ));
        }
        let header_len =
            usize::try_from(CHUNK_HEADER_LEN).map_err(|_| "chunk header overflow".to_owned())?;
        let entry_len = usize::try_from(tarn_index::tidx::SUBSECTION_ENTRY_LEN)
            .map_err(|_| "entry length overflow".to_owned())?;
        let subsection_count = u16::from_le_bytes(
            payload[12..14]
                .try_into()
                .expect("chunk header is 64 bytes"),
        );
        let directory_end = header_len + usize::from(subsection_count) * entry_len;
        if subsection_count == 0 || directory_end > payload.len() {
            return Err(format!(
                "segment `{key}` chunk {chunk_index} subsection directory is out of bounds"
            ));
        }
        let locators = SubsectionKind::Locators.code();
        for entry in 0..usize::from(subsection_count) {
            let base = header_len + entry * entry_len;
            let kind = u16::from_le_bytes(payload[base..base + 2].try_into().expect("entry"));
            let offset =
                u64::from_le_bytes(payload[base + 8..base + 16].try_into().expect("entry"));
            let length =
                u64::from_le_bytes(payload[base + 16..base + 24].try_into().expect("entry"));
            if kind == locators {
                let offset =
                    usize::try_from(offset).map_err(|_| "locator offset overflow".to_owned())?;
                let length =
                    usize::try_from(length).map_err(|_| "locator length overflow".to_owned())?;
                if offset + length > payload.len() || length % 8 != 0 {
                    return Err(format!(
                        "segment `{key}` chunk {chunk_index} locators are out of bounds or \
                         misaligned"
                    ));
                }
                return Ok(offset);
            }
        }
        Err(format!(
            "segment `{key}` chunk {chunk_index} declares no locators subsection"
        ))
    };
    parse().map_err(StageStop::Failed)
}

/// The final merge-compare over both streams: strictly ascending identity
/// keys on each side (duplicates fail), equal key sets, equal clusters.
///
/// # Errors
/// The first violated invariant.
fn compare_streams(
    expected: &mut AuditStream,
    actual: &mut AuditStream,
    ordinal: u32,
) -> std::io::Result<u64> {
    let mut last_expected: Option<AuditKey> = None;
    let mut last_actual: Option<AuditKey> = None;
    let mut current_expected = expected.next()?;
    let mut current_actual = actual.next()?;
    let mut compared = 0u64;
    loop {
        match (current_expected, current_actual) {
            (Some(row), Some(other)) => {
                let key = row.key();
                if last_expected.is_some_and(|last| last >= key) {
                    return Err(duplicate(
                        ordinal,
                        row.input_file_id,
                        row.physical_row_offset,
                        "expected",
                    ));
                }
                let other_key = other.key();
                if last_actual.is_some_and(|last| last >= other_key) {
                    return Err(duplicate(
                        ordinal,
                        other.input_file_id,
                        other.physical_row_offset,
                        "segment",
                    ));
                }
                last_expected = Some(key);
                last_actual = Some(other_key);
                if key != other_key {
                    return Err(mismatch(
                        ordinal,
                        &(if key < other_key {
                            format!(
                                "source row ({}, {}) is expected but the segment never addresses it",
                                row.input_file_id, row.physical_row_offset
                            )
                        } else {
                            format!(
                                "the segment addresses source row ({}, {}) which no accepted \
                                 spill carries",
                                other.input_file_id, other.physical_row_offset
                            )
                        }),
                    ));
                }
                if row.global_cluster_id != other.global_cluster_id {
                    return Err(mismatch(
                        ordinal,
                        &format!(
                            "source row ({}, {}) is expected in cluster {} but the segment \
                             places it in {}",
                            row.input_file_id,
                            row.physical_row_offset,
                            row.global_cluster_id,
                            other.global_cluster_id
                        ),
                    ));
                }
                compared += 1;
                current_expected = expected.next()?;
                current_actual = actual.next()?;
            }
            (Some(row), None) => {
                return Err(mismatch(
                    ordinal,
                    &format!(
                        "source row ({}, {}) is expected but the segment never addresses it",
                        row.input_file_id, row.physical_row_offset
                    ),
                ));
            }
            (None, Some(other)) => {
                return Err(mismatch(
                    ordinal,
                    &format!(
                        "the segment addresses source row ({}, {}) which no accepted spill \
                         carries",
                        other.input_file_id, other.physical_row_offset
                    ),
                ));
            }
            (None, None) => return Ok(compared),
        }
    }
}

fn mismatch(ordinal: u32, detail: &str) -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        format!("ordinal {ordinal}: {detail}"),
    )
}

fn duplicate(ordinal: u32, file: u32, row: u32, side: &str) -> std::io::Error {
    mismatch(
        ordinal,
        &format!("{side} stream repeats source row ({file}, {row})"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::map::{
        MAP_RECORD_SCHEMA_VERSION, MapFileDecision, MapRouting, MapTaskRecord, SpillDescriptor,
    };
    use crate::plan::{
        PLAN_SCHEMA_VERSION, PlanBinding, PlanInputFile, PlanRouting, PublishCondition,
    };
    use tarn_core::mount::DistanceMetric;
    use tarn_core::schema::{DataType, Field, FieldId, Schema};
    use tarn_index::identity::{
        GlobalClusterId, IndexGeneration, InputFileId, PhysicalRowOffset, PlanId, SegmentOrdinal,
        TrainingId,
    };
    use tarn_index::spill::{InputFile as SpillInputFile, SpillIdentity, SpillWriter};

    /// A minimal validated plan fixture: one file, three dimensions, the
    /// smallest two-segment routing.
    fn plan() -> BuildPlanRecord {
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
            dimension: 3,
            metric: DistanceMetric::L2,
            bits_per_dim: 1,
            routing: PlanRouting {
                version: tarn_index::routing::ROUTING_VERSION,
                strategy: tarn_index::routing::RANGE_UNIFORM.to_owned(),
                num_clusters: config.num_clusters,
                num_segments: config.num_segments,
            },
            config,
            n_plan: 10,
            input_files: vec![PlanInputFile {
                input_file_id: 0,
                uri: "s3://bucket/table/data/part-0.parquet".to_owned(),
                path: "table/data/part-0.parquet".to_owned(),
                file_size_in_bytes: 1024,
                record_count: 10,
                sequence_number: 0,
            }],
            position_deletes: Vec::new(),
            publish_condition: PublishCondition::CreateNew,
        };
        plan.validate().expect("fixture plan validates");
        plan
    }

    /// A test budget: a private temp root, records flushed every two rows,
    /// a fan-in of two so three or more runs merge in multiple passes.
    fn budget(max_run_bytes: u64) -> AuditBudget {
        AuditBudget {
            max_run_bytes,
            run_buffer_bytes: 4 * AUDIT_RECORD_LEN,
            max_fan_in: 2,
            temp_dir: std::env::temp_dir()
                .join(format!("tarn-audit-test-{}", uuid::Uuid::new_v4().simple())),
            check_every_objects: 1,
        }
    }

    fn row(file: u32, offset: u32, cluster: u32) -> AuditRow {
        AuditRow {
            input_file_id: file,
            physical_row_offset: offset,
            global_cluster_id: cluster,
        }
    }

    /// Form a sorter over `rows` and finish it, ready for `merged_stream`.
    fn sorter(rows: &[AuditRow], max_run_bytes: u64) -> AuditSorter {
        let mut sorter = AuditSorter::new(&budget(max_run_bytes), "test").expect("temp dir");
        for record in rows {
            sorter.push(*record).expect("push");
        }
        sorter.finish().expect("finish");
        sorter
    }

    /// Drain a sorter's merged stream and clean its temp directory.
    fn drained(sorter: &mut AuditSorter) -> Vec<AuditRow> {
        let mut stream = sorter.merged_stream().expect("merge");
        let mut out = Vec::new();
        while let Some(record) = stream.next().expect("stream read") {
            out.push(record);
        }
        cleanup_dir(&sorter.dir);
        out
    }

    /// One hand-built chunk payload: a 64-byte header carrying
    /// `subsections`' directory (kind, offset, length per 32-byte entry)
    /// plus `extra` zero bytes of payload space.
    fn chunk_payload(subsections: &[(u16, u64, u64)], extra: usize) -> Vec<u8> {
        let mut payload = vec![0u8; 64 + subsections.len() * 32 + extra];
        let count = u16::try_from(subsections.len()).expect("few subsections");
        payload[12..14].copy_from_slice(&count.to_le_bytes());
        for (index, (kind, offset, length)) in subsections.iter().enumerate() {
            let base = 64 + index * 32;
            payload[base..base + 2].copy_from_slice(&kind.to_le_bytes());
            payload[base + 8..base + 16].copy_from_slice(&offset.to_le_bytes());
            payload[base + 16..base + 24].copy_from_slice(&length.to_le_bytes());
        }
        payload
    }

    /// The failure message `locator_subsection_offset` produces, or a panic
    /// if it accepted the payload.
    fn locator_failure(payload: &[u8]) -> String {
        match locator_subsection_offset(payload, 0, "seg") {
            Err(StageStop::Failed(message)) => message,
            Ok(offset) => panic!("expected rejection, got offset {offset}"),
            Err(other) => panic!("expected Failed, got {other:?}"),
        }
    }

    #[test]
    fn budget_validation_rejects_each_invalid_knob() {
        let base = || AuditBudget {
            max_run_bytes: AUDIT_RECORD_LEN as u64,
            run_buffer_bytes: AUDIT_RECORD_LEN,
            max_fan_in: 2,
            temp_dir: std::env::temp_dir(),
            check_every_objects: 1,
        };
        base()
            .validate()
            .expect("the floor of every knob validates");

        let cannot_hold_one = AuditBudget {
            max_run_bytes: AUDIT_RECORD_LEN as u64 - 1,
            ..base()
        };
        assert_eq!(
            cannot_hold_one.validate(),
            Err("max_run_bytes (11) cannot hold one 12-byte audit record".to_owned())
        );

        let too_small = AuditBudget {
            run_buffer_bytes: AUDIT_RECORD_LEN - 1,
            ..base()
        };
        assert_eq!(
            too_small.validate(),
            Err("run_buffer_bytes (11) is smaller than one audit record (12 bytes)".to_owned())
        );

        let lonely_fan_in = AuditBudget {
            max_fan_in: 1,
            ..base()
        };
        assert_eq!(
            lonely_fan_in.validate(),
            Err("max_fan_in must be at least 2".to_owned())
        );

        let never_checks = AuditBudget {
            check_every_objects: 0,
            ..base()
        };
        assert_eq!(
            never_checks.validate(),
            Err("check_every_objects must be positive".to_owned())
        );
    }

    #[test]
    fn spill_body_len_pins_the_minimal_body() {
        // The spill format's fixed trailer is 16 bytes and the minimal
        // header 108, so 124 bytes is the smallest accepted part and
        // everything above it keeps exactly its body.
        assert_eq!(spill_body_len(123), None);
        assert_eq!(spill_body_len(124), Some(108));
        assert_eq!(spill_body_len(1000), Some(984));
    }

    #[test]
    fn run_file_headers_are_rejected_on_open() {
        let dir = budget(u64::MAX).temp_dir;
        std::fs::create_dir_all(&dir).expect("test dir");
        let path = dir.join("run.bin");
        write_run_file(&path, 64, 1, |writer| {
            writer.write_all(&row(3, 7, 9).encode())
        })
        .expect("run write");

        // The untampered run opens and reads back its one record.
        let mut reader = AuditRunReader::open(&AuditRunMeta {
            path: path.clone(),
            count: 1,
        })
        .expect("valid header");
        assert!(reader.advance().expect("record"));
        let head = reader.head.expect("just advanced");
        assert_eq!(
            (
                head.input_file_id,
                head.physical_row_offset,
                head.global_cluster_id
            ),
            (3, 7, 9)
        );
        assert!(!reader.advance().expect("eof"));

        // Each header field is checked independently.
        let tampered = |range: std::ops::Range<usize>, value: u16| {
            let mut bytes = std::fs::read(&path).expect("run read");
            bytes[range].copy_from_slice(&value.to_le_bytes());
            std::fs::write(&path, bytes).expect("run rewrite");
        };
        let open_failure = || {
            AuditRunReader::open(&AuditRunMeta {
                path: path.clone(),
                count: 1,
            })
            .err()
            .unwrap_or_else(|| panic!("the tampered run must not open"))
        };
        tampered(0..2, 0);
        assert_eq!(open_failure().to_string(), "audit run magic mismatch");

        tampered(
            0..2,
            u16::from(AUDIT_RUN_MAGIC[0]) | (u16::from(AUDIT_RUN_MAGIC[1]) << 8),
        );
        tampered(4..6, 2);
        assert_eq!(open_failure().to_string(), "unsupported audit run version");

        tampered(4..6, 1);
        tampered(6..8, 13);
        assert_eq!(
            open_failure().to_string(),
            "audit run record length mismatch"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn locator_subsection_offset_bounds_are_enforced() {
        // Truncated before the fixed 64-byte chunk header.
        let payload = vec![0u8; 63];
        assert!(locator_failure(&payload).contains("chunk 0 payload is truncated"));

        // Zero declared subsections.
        let payload = chunk_payload(&[], 0);
        assert!(
            locator_failure(&payload).contains("chunk 0 subsection directory is out of bounds")
        );

        // Directory declares two entries but the payload holds one.
        let mut payload = chunk_payload(&[(SubsectionKind::Codes.code(), 96, 8)], 0);
        payload[12..14].copy_from_slice(&2u16.to_le_bytes());
        assert!(
            locator_failure(&payload).contains("chunk 0 subsection directory is out of bounds")
        );

        let locators = SubsectionKind::Locators.code();

        // Locators subsection reaching past the payload.
        let payload = chunk_payload(&[(locators, 96, 1000)], 0);
        assert!(
            locator_failure(&payload).contains("chunk 0 locators are out of bounds or misaligned")
        );

        // A length that is not a whole number of 8-byte locators.
        let payload = chunk_payload(&[(locators, 96, 12)], 64);
        assert!(
            locator_failure(&payload).contains("chunk 0 locators are out of bounds or misaligned")
        );

        // A directory without any Locators entry.
        let payload = chunk_payload(&[(SubsectionKind::Codes.code(), 96, 8)], 8);
        assert!(locator_failure(&payload).contains("chunk 0 declares no locators subsection"));

        // A walk past a non-locators entry finds the second entry's offset.
        let payload = chunk_payload(
            &[(SubsectionKind::Codes.code(), 96, 8), (locators, 128, 32)],
            64,
        );
        assert_eq!(
            locator_subsection_offset(&payload, 0, "seg").expect("valid directory"),
            128
        );
    }

    #[test]
    fn compare_streams_rejects_a_misrouted_cluster() {
        // Same identity, different cluster: the misrouting a count-only
        // comparison would miss.
        let mut expected = sorter(&[row(1, 1, 5)], u64::MAX);
        let mut actual = sorter(&[row(1, 1, 6)], u64::MAX);
        let err = {
            let mut left = expected.merged_stream().expect("merge");
            let mut right = actual.merged_stream().expect("merge");
            compare_streams(&mut left, &mut right, 0)
        }
        .expect_err("cluster mismatch must fail");
        assert_eq!(
            err.to_string(),
            "ordinal 0: source row (1, 1) is expected in cluster 5 but the segment places it in 6"
        );
        cleanup_dir(&expected.dir);
        cleanup_dir(&actual.dir);

        // Agreement passes with the compared count.
        let mut expected = sorter(&[row(1, 1, 5), row(2, 0, 7)], u64::MAX);
        let mut actual = sorter(&[row(2, 0, 7), row(1, 1, 5)], u64::MAX);
        let compared = {
            let mut left = expected.merged_stream().expect("merge");
            let mut right = actual.merged_stream().expect("merge");
            compare_streams(&mut left, &mut right, 3)
        }
        .expect("equal streams compare");
        assert_eq!(compared, 2);
        cleanup_dir(&expected.dir);
        cleanup_dir(&actual.dir);
    }

    #[test]
    fn merged_stream_sorts_across_multi_pass_merges() {
        // Seven rows with a two-record run budget form four runs, so a
        // fan-in of two needs two merge passes before the final stream.
        let input = [
            row(2, 0, 0),
            row(0, 1, 0),
            row(1, 2, 0),
            row(0, 0, 0),
            row(3, 1, 0),
            row(2, 2, 0),
            row(1, 0, 0),
        ];
        let mut sorter = sorter(&input, AUDIT_RECORD_LEN as u64);
        assert!(sorter.runs.len() > sorter.max_fan_in, "multi-pass shape");
        let merged = drained(&mut sorter);
        let keys: Vec<(u32, u32)> = merged
            .iter()
            .map(|record| (record.input_file_id, record.physical_row_offset))
            .collect();
        assert_eq!(
            keys,
            vec![(0, 0), (0, 1), (1, 0), (1, 2), (2, 0), (2, 2), (3, 1)]
        );
    }

    /// A synchronous checkpoint shim: the worker is async but these tests
    /// run it directly.
    struct PassCheckpoint;

    #[allow(clippy::unused_async_trait_impl)] // the trait's contract is async
    impl StageCheckpoint for PassCheckpoint {
        async fn checkpoint(&self) -> Result<(), StageStop> {
            Ok(())
        }
    }

    #[tokio::test]
    async fn an_explicit_empty_output_with_indexed_spills_is_refused() {
        let plan = plan();
        let training_id = uuid::Uuid::new_v4().to_string();
        let routing = MapRouting {
            num_clusters: plan.config.num_clusters,
            num_segments: plan.config.num_segments,
        };
        let store = ObjectStore::from_source_spec(&tarn_core::source::SourceSpec::Ram).unwrap();

        // One spill part with two indexed records for ordinal 0.
        let identity = SpillIdentity {
            index_generation: IndexGeneration::from_uuid(
                uuid::Uuid::parse_str(&plan.index_generation).unwrap(),
            ),
            training_id: TrainingId::from_uuid(uuid::Uuid::parse_str(&training_id).unwrap()),
            plan_id: PlanId::from_uuid(uuid::Uuid::parse_str(&plan.plan_id).unwrap()),
            task_id: 0,
            attempt_id: 1,
            part_id: 0,
            target_ordinal: SegmentOrdinal::new(0),
            dimension: plan.dimension,
            num_clusters: routing.num_clusters,
            num_segments: routing.num_segments,
        };
        let input_files = vec![SpillInputFile {
            id: InputFileId::new(0),
            identity: plan.input_files[0].uri.clone(),
        }];
        let mut writer = SpillWriter::new(Vec::new(), identity, &input_files).unwrap();
        for offset in 0..2u32 {
            writer
                .push(&tarn_index::spill::SpillRecord {
                    global_cluster_id: GlobalClusterId::new(0),
                    input_file_id: InputFileId::new(0),
                    physical_row_offset: PhysicalRowOffset::new(offset),
                    bias: 1.5,
                    multiplier: 2.5,
                    code: vec![0u8; 1],
                })
                .unwrap();
        }
        let (bytes, summary) = writer.finish().unwrap();
        let key =
            crate::map::spill_part_key(&plan.tenant, &plan.index_id, &plan.plan_id, 0, 1, 0, 0);
        store.create_new(&key, &bytes).await.unwrap();

        let record = MapTaskRecord {
            schema_version: MAP_RECORD_SCHEMA_VERSION,
            index_id: plan.index_id.clone(),
            plan_id: plan.plan_id.clone(),
            index_generation: plan.index_generation.clone(),
            task_id: 0,
            attempt: 1,
            training_id: training_id.clone(),
            routing,
            files: vec![MapFileDecision {
                input_file_id: 0,
                indexed: true,
                indexed_rows: 2,
                fallback_reason: None,
            }],
            spills: vec![SpillDescriptor {
                key: key.clone(),
                target_ordinal: 0,
                part_id: 0,
                record_count: summary.record_count,
                crc32c: summary.crc32c,
                length: u64::try_from(bytes.len()).unwrap(),
            }],
            empty_ordinals: vec![1],
            rows_deleted: 0,
            rows_null: 0,
            rows_unencodable: 0,
            completed_at_unix: 0,
        };
        let manifest = Arc::new(
            AcceptedManifest::derive(&plan, Some(&training_id), Some(routing), &[(0, 1, &record)])
                .expect("fixture manifest derives"),
        );
        assert_eq!(manifest.spills.len(), 1, "the spill is accepted");

        let worker = AuditWorker {
            plan,
            state: store,
            manifest,
            training_id,
            ordinal: 0,
            output: Some(AcceptedOutput {
                ordinal: 0,
                attempt: 1,
                outcome: ReduceOutcome::Empty {
                    reason: "fixture".to_owned(),
                },
            }),
            budget: budget(u64::MAX),
            checkpoint: Arc::new(PassCheckpoint),
        };
        let Err(StageStop::Failed(message)) = worker.run().await else {
            panic!("an empty output over indexed spills must fail the audit");
        };
        assert_eq!(
            message,
            "ordinal 0 declares an empty output but its accepted spills carry 2 indexed records"
        );
    }
}
