//! The ANN access path (search design §14): published-index validation,
//! candidate generation over the bounded TIDX reader's coarse 1-bit codes,
//! SQ8 refine re-scoring over the chunks' refine blocks, the exact supplement
//! scan over `scan_files`, and the request-level fallback.
//!
//! Crate boundaries: this module consumes `tarn-index`'s shared vocabulary
//! (meta binding, training artifact, `RaBitQ`, the bounded segment reader)
//! and defines the [`IndexSource`] seam the composition site implements
//! with the index plane's storage handle. Nothing here depends on the
//! build crate, and storage I/O exists only behind the seam.
//!
//! Failure contract (§14.6): an index read/parse/validate fault aborts the
//! attempt once — all candidate, rerank and completed supplement work is
//! dropped and the full snapshot is scanned with the same bound query and
//! fixed view; counters, deadline and budgets keep accumulating. Source
//! data faults, cancellation and request-level resource exhaustion
//! terminate the request instead of triggering a rescan.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::sync::Arc;

use bytes::Bytes;
use tarn_core::mount::DistanceMetric;
use tarn_index::config::{Metric as IndexMetric, Normalization, ZeroVectorPolicy};
use tarn_index::meta::IndexMeta;
use tarn_index::preprocess::{self, Unencodable};
use tarn_index::routing::ClusterRouting;
use tarn_index::tidx::bounded::{self, SegmentCatalog};
use tarn_index::tidx::reader::{ReadLimits, SegmentIdentity};
use tarn_index::tidx::records::{RefineRowRef, refine_region_len};
use tarn_index::tidx::verify::parse_tail;
use tarn_index::training::{Training, TrainingLimits};
use uuid::Uuid;

use crate::ann_cache::{AnnMetaCache, SegmentCacheKey, TrainingCacheKey};
use crate::error::{ScanError, SearchError};
use crate::plan::FileRef;
use crate::source::ScanSource;

/// What the composition layer read from the published meta chain — the
/// planner's index input, with no storage I/O behind it (search design
/// §5.2). The head version is read once per request and fixed; execution
/// never re-reads it and never mixes generations.
#[derive(Clone, Debug)]
pub enum PublishedIndex<'a> {
    /// `exact` mode: the index plane was never consulted.
    NotConsulted,
    /// `auto`, but the chain holds no version yet.
    Absent,
    /// A head version exists but its bytes could not be read or parsed.
    Unreadable { detail: String },
    /// The head version's parsed meta, fixed for the request.
    Parsed(&'a IndexMeta),
}

/// The shared training artifact's meta descriptor, converted to execution
/// types (search design §14.1: wire strings become real integers and
/// UUIDs after validation).
#[derive(Clone, Debug)]
pub struct TrainingRef {
    pub training_id: Uuid,
    pub object_key: String,
    pub file_len: u64,
    pub crc32c: u32,
}

/// One nonempty partition's immutable segment, converted from its meta
/// descriptor. `referenced_files` carries the fixed snapshot's own file
/// indices — the identity rerank and tie-breaks use.
#[derive(Clone, Debug)]
pub struct SegmentRef {
    pub ordinal: u32,
    pub segment_id: Uuid,
    pub object_key: String,
    pub file_len: u64,
    pub footer_offset: u64,
    pub footer_len: u64,
    pub referenced_files: Vec<usize>,
}

/// One indexed file's coverage entry.
#[derive(Clone, Copy, Debug)]
pub struct IndexedFile {
    pub file_idx: usize,
    pub indexed_row_count: u64,
}

/// A published meta that passed structure and binding validation,
/// converted to the execution vocabulary (search design §5.2): every
/// segment references the fixed snapshot's own file indices, and the
/// routing arithmetic is frozen.
#[derive(Clone, Debug)]
pub struct ValidatedIndex {
    pub generation: String,
    pub training: TrainingRef,
    pub routing: ClusterRouting,
    /// Ordinals declared empty; their partitions open no segment.
    pub empty_ordinals: BTreeSet<u32>,
    pub segments: Vec<SegmentRef>,
    pub indexed_files: Vec<IndexedFile>,
    pub scan_files: Vec<FileRef>,
    pub vector_field_id: i32,
    pub dimension: u32,
}

impl ValidatedIndex {
    /// The generation's total indexed-row count (`N_indexed`).
    #[must_use]
    pub fn total_indexed_rows(&self) -> u64 {
        self.indexed_files
            .iter()
            .map(|file| file.indexed_row_count)
            .sum()
    }

    /// Convert a structure- and binding-validated meta into the execution
    /// vocabulary. Only decimal/UUID shapes and the fixed snapshot's file
    /// identity can fail here — the semantic checks already ran.
    ///
    /// # Errors
    /// A descriptor that is not a UUID/decimal, or a file URI the fixed
    /// snapshot does not pin (duplicated snapshot URIs surface here too).
    pub(crate) fn convert(source: &ScanSource, meta: &IndexMeta) -> Result<Self, String> {
        let mut by_uri = BTreeMap::new();
        for (file_idx, file) in source.files.iter().enumerate() {
            if by_uri.insert(file.uri.as_str(), file_idx).is_some() {
                return Err(format!(
                    "the fixed snapshot pins `{}` more than once",
                    file.uri
                ));
            }
        }
        let file_idx_of = |uri: &str| {
            by_uri
                .get(uri)
                .copied()
                .ok_or_else(|| format!("meta file `{uri}` is not pinned by the fixed snapshot"))
        };

        let (training_meta, routing_meta) = match (&meta.training, &meta.cluster_routing) {
            (Some(training), Some(routing)) => (training, routing),
            // The zero-row contract, already checked by validate_structure;
            // the caller routes it before this conversion matters.
            (None, None) => {
                return Err("a nonempty generation must name training and routing".to_owned());
            }
            _ => return Err("training and routing must be present together".to_owned()),
        };
        let training = TrainingRef {
            training_id: Uuid::parse_str(&training_meta.training_id)
                .map_err(|_| "training id is not a UUID".to_owned())?,
            object_key: training_meta.object_key.clone(),
            file_len: training_meta
                .file_len
                .parse::<u64>()
                .map_err(|_| "training file_len is not a decimal u64".to_owned())?,
            crc32c: u32::from_str_radix(&training_meta.crc32c, 16)
                .map_err(|_| "training crc32c is not eight hex digits".to_owned())?,
        };
        let routing = ClusterRouting::new(routing_meta.num_clusters, routing_meta.num_segments)
            .map_err(|err| err.to_string())?;
        let empty_ordinals: BTreeSet<u32> = routing_meta
            .empty_segment_ordinals
            .iter()
            .copied()
            .collect();

        let mut segments = Vec::with_capacity(meta.segments.len());
        for segment in &meta.segments {
            let mut referenced = BTreeSet::new();
            for file in &segment.referenced_files {
                referenced.insert(file_idx_of(&file.uri)?);
            }
            segments.push(SegmentRef {
                ordinal: segment.segment_ordinal,
                segment_id: Uuid::parse_str(&segment.segment_id)
                    .map_err(|_| "segment id is not a UUID".to_owned())?,
                object_key: segment.object_key.clone(),
                file_len: segment
                    .file_len
                    .parse::<u64>()
                    .map_err(|_| "segment file_len is not a decimal u64".to_owned())?,
                footer_offset: segment
                    .footer_offset
                    .parse::<u64>()
                    .map_err(|_| "segment footer_offset is not a decimal u64".to_owned())?,
                footer_len: segment
                    .footer_len
                    .parse::<u64>()
                    .map_err(|_| "segment footer_len is not a decimal u64".to_owned())?,
                referenced_files: referenced.into_iter().collect(),
            });
        }

        let mut indexed_files = Vec::with_capacity(meta.indexed_files.len());
        for file in &meta.indexed_files {
            indexed_files.push(IndexedFile {
                file_idx: file_idx_of(&file.uri)?,
                indexed_row_count: file
                    .indexed_row_count
                    .parse::<u64>()
                    .map_err(|_| "indexed row count is not a decimal u64".to_owned())?,
            });
        }
        let mut scan_files = Vec::with_capacity(meta.scan_files.len());
        for file in &meta.scan_files {
            scan_files.push(FileRef {
                file_idx: file_idx_of(&file.uri)?,
            });
        }

        Ok(Self {
            generation: meta.index_generation.clone(),
            training,
            routing,
            empty_ordinals,
            segments,
            indexed_files,
            scan_files,
            vector_field_id: meta.query_config.vector_field_id,
            dimension: meta.query_config.dimension,
        })
    }
}

/// The metric's query preprocessing under the index contract (TIDX design
/// §6.1): cosine unit-normalizes in `f64`, plain L2/IP widen unchanged.
/// The frozen rotation is applied afterwards with the training artifact's
/// own matrix — the build shares these functions, so there is no second
/// numeric rule to drift.
///
/// # Errors
/// [`Unencodable::ZeroNorm`] under cosine, [`Unencodable::NonFinite`] for
/// non-finite coordinates (already rejected upstream for queries).
pub(crate) fn preprocess_query(
    metric: DistanceMetric,
    query: &[f32],
) -> Result<Vec<f64>, Unencodable> {
    let normalization = match metric {
        DistanceMetric::Cosine => Normalization::UnitL2,
        DistanceMetric::L2 | DistanceMetric::Ip => Normalization::None,
    };
    preprocess::preprocess(normalization, query)
}

/// The index metric the mount's distance metric maps to.
pub(crate) fn index_metric(metric: DistanceMetric) -> IndexMetric {
    match metric {
        DistanceMetric::L2 => IndexMetric::SquaredL2,
        DistanceMetric::Ip | DistanceMetric::Cosine => IndexMetric::InnerProduct,
    }
}

/// The index-plane read seam (search design §3, §14.3): byte reads of the
/// immutable published artifacts, handed back as shared `Bytes` so a
/// read-through cache serves hits without a copy. The composition site owns
/// the index storage handle, its byte limiter and its meter; execution never
/// sees storage configuration or credentials, and reads only what the
/// validated generation names.
pub trait IndexSource: Send + Clone + 'static {
    /// Read an object fully (a meta version, a training artifact).
    ///
    /// # Errors
    /// A store fault; a missing object surfaces as the store's own error.
    fn read(&self, key: &str) -> impl Future<Output = Result<Bytes, ScanError>> + Send;

    /// Read the byte range `[start, end)` of an object.
    ///
    /// # Errors
    /// A store fault or a range past the object's end.
    fn read_range(
        &self,
        key: &str,
        start: u64,
        end: u64,
    ) -> impl Future<Output = Result<Bytes, ScanError>> + Send;
}

/// The ANN path's observability counters (search design §11): probed
/// clusters, opened segments, read chunks, scored rows, kept candidates,
/// reranked rows and row groups, and the supplement scan's files. The
/// index plane's I/O is metered separately by the composition site.
#[derive(Debug, Default, Clone)]
pub struct AnnCounters {
    pub probed_clusters: usize,
    pub empty_clusters: usize,
    pub segments_opened: usize,
    pub chunks_read: usize,
    pub rows_scored: usize,
    pub candidates_kept: usize,
    pub rerank_rows: usize,
    pub rerank_row_groups: usize,
    pub supplement_files: usize,
    /// The generation an aborted attempt ran under (search design §11: a
    /// failed ANN attempt is recorded with its generation, never reported
    /// as an ANN success).
    pub attempted_generation: Option<String>,
}

impl AnnCounters {
    pub(crate) fn merge(&mut self, other: &SegmentProgress) {
        self.probed_clusters += other.probed_clusters;
        self.empty_clusters += other.empty_clusters;
        self.segments_opened += other.segments_opened;
        self.chunks_read += other.chunks_read;
        self.rows_scored += other.rows_scored;
        self.candidates_kept += other.candidates;
    }
}

/// Why an executing ANN attempt cannot continue (search design §14.6): an
/// index fault triggers the one request-level fallback; a source fault
/// terminates the request.
pub(crate) enum AnnAbort {
    /// Discard all ANN and supplement work and scan the full snapshot.
    Fallback(String),
    /// Fail the request.
    Fatal(SearchError),
}

impl From<ScanError> for AnnAbort {
    fn from(err: ScanError) -> Self {
        // Errors from the source-scanning path are source faults: the
        // request fails instead of rescanning (search design §14.6).
        Self::Fatal(SearchError::from(err))
    }
}

/// One segment's share of the generation phase's work.
#[derive(Debug, Default, Clone)]
pub(crate) struct SegmentProgress {
    probed_clusters: usize,
    empty_clusters: usize,
    segments_opened: usize,
    chunks_read: usize,
    rows_scored: usize,
    candidates: usize,
}

/// One retained candidate of the generation phase, already resolved to the
/// fixed snapshot's identity (search design §14.4): the approximate score
/// is internal-only, the locator is the source file's own index and its
/// absolute physical row. The refine block data rides along, captured when
/// the candidate entered the bounded heap, so the refine stage re-scores
/// it without touching the source files (search design §14.5).
#[derive(Clone, Debug)]
pub(crate) struct AnnCandidate {
    pub internal_score: f32,
    pub global_cluster: u32,
    pub file_idx: usize,
    pub row: usize,
    pub refine: RefineCode,
}

/// One candidate row's refine block data: the signed SQ8 code bytes and the
/// per-vector scale — everything
/// [`tarn_index::rabitq::PreparedQuery::estimate_sq8_code`] scores.
#[derive(Clone, Debug)]
pub(crate) struct RefineCode {
    pub code: Box<[u8]>,
    pub scale: f32,
}

/// Heap entry ordering: a higher approximate score is better; an equal
/// score keeps the smaller `(global cluster, file, row)` — completion
/// order and chunk splitting never decide (search design §12).
#[derive(Clone)]
struct Scored {
    score: f32,
    candidate: AnnCandidate,
}

impl PartialEq for Scored {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == std::cmp::Ordering::Equal
    }
}

impl Eq for Scored {}

impl Ord for Scored {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.locator().cmp(&self.locator()))
    }
}

impl PartialOrd for Scored {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Scored {
    fn locator(&self) -> (u32, usize, usize) {
        (
            self.candidate.global_cluster,
            self.candidate.file_idx,
            self.candidate.row,
        )
    }
}

/// Per-participating-segment bounded candidate set: at most `R` rows by
/// estimated score (search design §14.4). The heap is the scan path's
/// Top-K shape, minus projection concerns.
struct CandidateHeap {
    heap: BinaryHeap<Reverse<Scored>>,
    capacity: usize,
}

impl CandidateHeap {
    fn new(capacity: usize) -> Self {
        Self {
            heap: BinaryHeap::with_capacity(capacity.min(1024) + 1),
            capacity,
        }
    }

    /// Offer one scored row with its refine block view. The refine data is
    /// cloned into the candidate only when the heap actually admits it —
    /// rejected rows cost no copies.
    fn offer(&mut self, candidate: AnnCandidate, refine: RefineRowRef<'_>) {
        if self.capacity == 0 {
            return;
        }
        if self.heap.len() >= self.capacity {
            let Some(Reverse(worst)) = self.heap.peek() else {
                return;
            };
            let scored = Scored {
                score: candidate.internal_score,
                candidate: candidate.clone(),
            };
            if scored <= *worst {
                return;
            }
            self.heap.pop();
        }
        let mut candidate = candidate;
        candidate.refine = RefineCode {
            code: refine.refine_code.into(),
            scale: refine.refine_scale,
        };
        self.heap.push(Reverse(Scored {
            score: candidate.internal_score,
            candidate,
        }));
    }

    fn into_sorted(self) -> Vec<AnnCandidate> {
        let mut candidates: Vec<AnnCandidate> = self
            .heap
            .into_iter()
            .map(|Reverse(scored)| scored.candidate)
            .collect();
        candidates.sort_by(|a, b| {
            let a = Scored {
                score: a.internal_score,
                candidate: a.clone(),
            };
            let b = Scored {
                score: b.internal_score,
                candidate: b.clone(),
            };
            b.cmp(&a)
        });
        candidates
    }
}

/// One segment's scoring job: everything a spawned task needs, by value.
pub(crate) struct SegmentJob {
    pub ordinal: u32,
    pub segment_id: Uuid,
    pub object_key: String,
    pub file_len: u64,
    /// The selected global clusters routed to this ordinal, ascending.
    pub clusters: Vec<u32>,
}

/// The validated references a segment task checks its local manifest
/// against: the meta's `(uri, object_identity)` pairs for this segment.
type ReferencedFiles = Arc<BTreeMap<String, String>>;

/// Load and validate one segment's directory catalog, serving from `cache`
/// when present. Missing or corrupt segments are never inserted.
async fn load_segment_catalog<I: IndexSource>(
    index_source: &I,
    job: &SegmentJob,
    expected: &SegmentIdentity,
    cache: Option<&AnnMetaCache>,
) -> Result<Arc<SegmentCatalog>, String> {
    let cache_key = SegmentCacheKey {
        index_generation: expected.index_generation.as_uuid(),
        segment_id: job.segment_id,
        object_key: job.object_key.clone(),
        file_len: job.file_len,
    };
    if let Some(cached) = cache.and_then(|cache| cache.get_segment(&cache_key)) {
        return Ok(cached);
    }

    let key = &job.object_key;
    // The tail anchors and the footer catalog, bounded and identity-bound
    // (TIDX design §3.5). The object length comes from the validated meta,
    // so no HEAD is needed.
    let trailer = index_source
        .read_range(
            key,
            job.file_len - tarn_index::tidx::TRAILER_LEN,
            job.file_len,
        )
        .await
        .map_err(|err| err.to_string())?;
    let tail = parse_tail(&trailer, Some(job.file_len)).map_err(|err| err.to_string())?;
    let footer = index_source
        .read_range(
            key,
            tail.footer_offset,
            tail.footer_offset + tail.footer_len,
        )
        .await
        .map_err(|err| err.to_string())?;
    let envelope = bounded::parse_envelope(&trailer, job.file_len, &footer, expected)
        .map_err(|err| err.to_string())?;
    // The four routing sections, fetched as bounded ranges. A section the
    // catalog omits is a fault — all four are required for this release.
    let mut sections = BTreeMap::new();
    for kind in SegmentCatalog::QUERY_SECTION_KINDS {
        let entry = envelope
            .sections
            .iter()
            .find(|entry| entry.kind_code == kind.code())
            .ok_or_else(|| format!("segment {} lacks section kind {}", job.ordinal, kind.code()))?;
        let end = entry
            .offset
            .checked_add(entry.stored_len)
            .ok_or_else(|| format!("section {} overflows the object", kind.code()))?;
        let bytes = index_source
            .read_range(key, entry.offset, end)
            .await
            .map_err(|err| err.to_string())?;
        // The routing sections are small; the catalog decodes from owned
        // buffers, so the shared cache bytes are copied per section here.
        sections.insert(kind.code(), bytes.to_vec());
    }
    let catalog = Arc::new(
        SegmentCatalog::open(&envelope, &sections, ReadLimits::default())
            .map_err(|err| err.to_string())?,
    );
    if let Some(cache) = cache {
        cache.insert_segment(cache_key, Arc::clone(&catalog));
    }
    Ok(catalog)
}

/// Score one segment's selected clusters against the bounded reader.
/// Every failure is an index fault (search design §14.3): the caller falls
/// back to a full snapshot scan.
#[allow(clippy::too_many_arguments)] // one scoring contract, explicit inputs
#[allow(clippy::too_many_lines)] // one scoring contract, walked in order
pub(crate) async fn score_segment<I: IndexSource>(
    index_source: &I,
    job: &SegmentJob,
    expected: &SegmentIdentity,
    query_rotated: &[f32],
    metric: IndexMetric,
    normalization: Normalization,
    training: &Training,
    routing: ClusterRouting,
    referenced: &ReferencedFiles,
    uri_to_idx: &BTreeMap<String, usize>,
    candidate_limit: usize,
    limits: &ReadLimits,
    meta_cache: Option<&AnnMetaCache>,
) -> Result<(Vec<AnnCandidate>, SegmentProgress), String> {
    let key = &job.object_key;
    let read_range = |start: u64, end: u64| {
        let key = key.to_owned();
        async move { index_source.read_range(&key, start, end).await }
    };

    let directory = load_segment_catalog(index_source, job, expected, meta_cache).await?;

    // The segment's local configuration must bind to the frozen shared
    // parameters — never a retrained or independently routed copy (search
    // design §14.2).
    let config = &directory.config;
    for (name, ok) in [
        (
            "training id",
            config.training_id.as_uuid() == training.training_id().as_uuid(),
        ),
        (
            "vector field id",
            config.vector_field_id == training.vector_field_id(),
        ),
        ("dimension", config.dimension == training.dimension()),
        ("metric", config.metric == metric),
        ("normalization", config.normalization == normalization),
        (
            "zero vector policy",
            config.zero_vector_policy == ZeroVectorPolicy::RawScanFallback,
        ),
        ("routing shape", config.routing == routing),
        ("segment ordinal", config.segment_ordinal == job.ordinal),
        (
            "local cluster count",
            config.num_clusters == routing.interval_len(job.ordinal),
        ),
    ] {
        if !ok {
            return Err(format!(
                "segment {} config disagrees with the frozen parameters on {name}",
                job.ordinal
            ));
        }
    }

    // The local FileManifest must name exactly the references the meta
    // declares for this segment (TIDX design §8.3): same set, same
    // identities.
    let manifest: BTreeMap<String, String> = directory
        .manifest
        .files
        .iter()
        .map(|file| (file.uri.clone(), file.object_identity.clone()))
        .collect();
    if manifest != **referenced {
        return Err(format!(
            "segment {} local manifest does not match its declared references",
            job.ordinal
        ));
    }

    let mut progress = SegmentProgress {
        segments_opened: 1,
        ..SegmentProgress::default()
    };
    let mut heap = CandidateHeap::new(candidate_limit);
    for cluster in &job.clusters {
        // One quantizer context per cluster, restored from the shared
        // training artifact (TIDX design §6.1: the codes must be scored in
        // the same context that validated them).
        let quantizer = training
            .quantizer(*cluster)
            .map_err(|err| err.to_string())?;
        let prepared = quantizer
            .prepare_query(query_rotated)
            .map_err(|err| err.to_string())?;
        let local = routing
            .global_to_local(*cluster)
            .map_err(|err| err.to_string())?;
        let entry = directory
            .cluster(local)
            .ok_or_else(|| format!("segment {} lacks cluster {local}", job.ordinal))?;
        if entry.vector_count == 0 {
            // A cluster the local directory proves empty: no Chunks to read.
            progress.empty_clusters += 1;
            continue;
        }
        progress.probed_clusters += 1;
        let first = entry.first_chunk_id.get();
        for chunk_id in first..first + entry.chunk_count {
            let entry = directory
                .chunk(chunk_id)
                .ok_or_else(|| format!("segment {} lacks chunk {chunk_id}", job.ordinal))?;
            let payload = read_range(entry.offset, entry.offset + entry.payload_len)
                .await
                .map_err(|err| err.to_string())?;
            let rows = bounded::chunk_rows(&payload, entry, &directory, limits)
                .map_err(|err| err.to_string())?;
            // The chunk's refine block: a second 4096-aligned extent whose
            // length derives from the row count and dimension. A fault here
            // is an index fault like any other.
            let refine_len = refine_region_len(entry.row_count, config.dimension);
            let refine_block = read_range(entry.refine_offset, entry.refine_offset + refine_len)
                .await
                .map_err(|err| err.to_string())?;
            let refine_rows = bounded::chunk_refine_rows(&refine_block, entry, &directory, limits)
                .map_err(|err| err.to_string())?;
            progress.chunks_read += 1;
            for index in 0..rows.row_count() {
                let row = rows.row(index).expect("validated row in range");
                progress.rows_scored += 1;
                let estimate = match prepared.estimate_code(row.code, row.bias, row.multiplier) {
                    Ok(estimate) => estimate,
                    // An overflowing estimate is one row's approximation
                    // failing, not index corruption (TIDX design §6.2):
                    // the row leaves the candidate set.
                    Err(tarn_index::rabitq::RabitqError::NumericOverflow) => continue,
                    Err(err) => return Err(err.to_string()),
                };
                if !estimate.is_finite() {
                    continue;
                }
                let file_id = usize::try_from(row.file_id.get())
                    .map_err(|_| "file id overflow".to_owned())?;
                let uri = directory
                    .manifest
                    .files
                    .get(file_id)
                    .ok_or_else(|| format!("row file id {file_id} exceeds the manifest"))?
                    .uri
                    .clone();
                let file_idx = uri_to_idx.get(&uri).copied().ok_or_else(|| {
                    format!("manifest uri `{uri}` is not pinned by the fixed snapshot")
                })?;
                // The heap's internal score is higher-is-better: the L2
                // estimate is a squared distance, so it enters negated.
                let internal_score = match metric {
                    IndexMetric::SquaredL2 => -estimate,
                    IndexMetric::InnerProduct => estimate,
                };
                heap.offer(
                    AnnCandidate {
                        internal_score,
                        global_cluster: *cluster,
                        file_idx,
                        row: usize::try_from(row.physical_row_offset.get())
                            .map_err(|_| "physical row overflow".to_owned())?,
                        refine: RefineCode {
                            code: Box::default(),
                            scale: 0.0,
                        },
                    },
                    refine_rows
                        .row(index)
                        .expect("validated refine row in range"),
                );
            }
        }
    }
    progress.candidates = heap.heap.len();
    Ok((heap.into_sorted(), progress))
}

/// Load and validate the shared training artifact the generation names
/// (search design §14.2): identity, length, checksum, field, dimension,
/// metric, normalization and cluster count must all match the validated
/// meta and the request's fixed view. When `meta_cache` holds the already
/// verified artifact, the byte read and CRC/parse are skipped while the
/// binding checks still run.
pub(crate) async fn load_training<I: IndexSource>(
    index_source: &I,
    index: &ValidatedIndex,
    source: &ScanSource,
    meta_cache: Option<&AnnMetaCache>,
) -> Result<Arc<Training>, String> {
    let cache_key = TrainingCacheKey {
        index_generation: index.generation.clone(),
        training_id: index.training.training_id,
        object_key: index.training.object_key.clone(),
        file_len: index.training.file_len,
        crc32c: index.training.crc32c,
    };
    let (training, from_cache) = if let Some(cached) =
        meta_cache.and_then(|cache| cache.get_training(&cache_key))
    {
        (cached, true)
    } else {
        let bytes = index_source
            .read(&index.training.object_key)
            .await
            .map_err(|err| err.to_string())?;
        let expected_len = index.training.file_len;
        if u64::try_from(bytes.len()).map_err(|_| "training artifact length overflow".to_owned())?
            != expected_len
        {
            return Err(format!(
                "training artifact is {} bytes, the meta pins {expected_len}",
                bytes.len()
            ));
        }
        let training =
            Training::read(&bytes, &TrainingLimits::default()).map_err(|err| err.to_string())?;
        // The meta descriptor's crc32c binds the artifact's bytes to the
        // published record; `Training::read` has already verified the same
        // value against the trailer.
        let crc = tarn_index::crc32c::crc32c(&bytes);
        if crc != index.training.crc32c {
            return Err("training artifact disagrees on training crc".to_owned());
        }
        (Arc::new(training), false)
    };

    let generation = Uuid::parse_str(&index.generation)
        .map_err(|_| "index generation is not a UUID".to_owned())?;
    let metric = index_metric(source.spec.vector_schema.metric);
    let normalization = match source.spec.vector_schema.metric {
        DistanceMetric::Cosine => Normalization::UnitL2,
        DistanceMetric::L2 | DistanceMetric::Ip => Normalization::None,
    };
    for (name, ok) in [
        (
            "index generation",
            training.index_generation().as_uuid() == generation,
        ),
        (
            "training id",
            training.training_id().as_uuid() == index.training.training_id,
        ),
        (
            "vector field id",
            training.vector_field_id() == index.vector_field_id,
        ),
        ("dimension", training.dimension() == index.dimension),
        ("metric", training.metric() == metric),
        ("normalization", training.normalization() == normalization),
        (
            "zero vector policy",
            training.zero_vector_policy() == ZeroVectorPolicy::RawScanFallback,
        ),
        (
            "cluster count",
            training.num_clusters() == index.routing.num_clusters(),
        ),
    ] {
        if !ok {
            return Err(format!("training artifact disagrees on {name}"));
        }
    }
    if !from_cache && let Some(cache) = meta_cache {
        cache.insert_training(cache_key, Arc::clone(&training));
    }
    Ok(training)
}

/// Select the globally probed clusters (search design §14.2): L2
/// maximizes `2·dot(q,c) − ‖c‖²` (never a plain dot), IP/cosine maximize
/// `dot(q,c)`; equal scores take the smaller global cluster id.
pub(crate) fn select_clusters(
    training: &Training,
    query_rotated: &[f32],
    nprobe: usize,
) -> Result<Vec<u32>, String> {
    let k = training.num_clusters();
    let mut scored = Vec::with_capacity(usize::try_from(k).map_err(|_| "cluster overflow")?);
    for cluster in 0..k {
        let centroid = training.centroid(cluster).map_err(|err| err.to_string())?;
        let dot = preprocess::dot(query_rotated, centroid);
        let score = match training.metric() {
            IndexMetric::SquaredL2 => 2.0 * dot - preprocess::dot(centroid, centroid),
            IndexMetric::InnerProduct => dot,
        };
        scored.push((score, cluster));
    }
    // Highest score first; ties keep the smaller global id.
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    scored.truncate(nprobe);
    Ok(scored.into_iter().map(|(_, cluster)| cluster).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tarn_index::tidx::records::RefineRowRef;

    /// A heap-offer helper: the refine row view carries a distinguishable
    /// scale so an admitted candidate's capture can be asserted.
    fn refine_view(scale: f32) -> RefineRowRef<'static> {
        RefineRowRef {
            refine_code: Box::leak(Box::new([0u8; 4])),
            refine_scale: scale,
        }
    }

    fn candidate(score: f32, cluster: u32, file: usize, row: usize) -> AnnCandidate {
        AnnCandidate {
            internal_score: score,
            global_cluster: cluster,
            file_idx: file,
            row,
            refine: RefineCode {
                code: Box::default(),
                scale: 0.0,
            },
        }
    }

    /// The candidate heap keeps at most `R` entries, best first, and never
    /// decides ties by insertion order: equal-score candidates keep the
    /// smaller locator. Admitted candidates capture their refine row.
    #[test]
    fn candidate_heap_keeps_a_bounded_deterministic_set() {
        let mut heap = CandidateHeap::new(3);
        heap.offer(candidate(1.0, 0, 0, 0), refine_view(10.0));
        heap.offer(candidate(5.0, 0, 0, 1), refine_view(11.0));
        heap.offer(candidate(5.0, 0, 0, 2), refine_view(12.0));
        heap.offer(candidate(3.0, 0, 0, 3), refine_view(13.0));
        heap.offer(candidate(5.0, 0, 0, 4), refine_view(14.0));
        let kept: Vec<(f32, usize, f32)> = heap
            .into_sorted()
            .into_iter()
            .map(|candidate| {
                (
                    candidate.internal_score,
                    candidate.row,
                    candidate.refine.scale,
                )
            })
            .collect();
        // The best scores win; among the equal 5.0s the smaller locators
        // survive (rows 1 and 2), and row 4 legitimately beats row 3.
        // Each survivor captured its own refine scale — rejected rows copy
        // nothing.
        assert_eq!(kept, vec![(5.0, 1, 11.0), (5.0, 2, 12.0), (5.0, 4, 14.0)]);
    }

    /// The retained set is a function of the candidate multiset, not of
    /// the offer order: async completion order and chunk splitting must
    /// not decide which rows survive truncation (search design 12).
    #[test]
    fn candidate_truncation_is_order_independent() {
        let multiset = [
            (5.0_f32, 0_u32, 0_usize, 1_usize),
            (5.0, 0, 0, 2),
            (5.0, 0, 0, 3),
            (4.0, 0, 0, 4),
            (3.0, 0, 0, 5),
        ];
        let mut forward = CandidateHeap::new(2);
        for (score, cluster, file, row) in multiset {
            forward.offer(candidate(score, cluster, file, row), refine_view(0.0));
        }
        let mut reverse = CandidateHeap::new(2);
        for (score, cluster, file, row) in multiset.into_iter().rev() {
            reverse.offer(candidate(score, cluster, file, row), refine_view(0.0));
        }
        let keys = |heap: CandidateHeap| {
            let mut rows: Vec<usize> = heap.into_sorted().into_iter().map(|c| c.row).collect();
            rows.sort_unstable();
            rows
        };
        // Equal 5.0 scores keep the two smallest rows whichever way the
        // offers arrived.
        let reverse_keys = keys(reverse);
        assert_eq!(keys(forward), reverse_keys);
        assert_eq!(reverse_keys, vec![1, 2]);
    }

    /// L2 selection maximizes `2·dot − ‖c‖²`, not the plain dot: a centroid
    /// with a huge norm but modest dot must lose to the closer one.
    #[test]
    fn l2_selection_uses_the_squared_distance_rule() {
        // Centroid A sits far away (large norm, small dot); B is close.
        let training_spec = training_with_centroids(&[vec![10.0, 0.0], vec![1.0, 0.0]]);
        let query_rotated = vec![1.0_f32, 0.0];
        let selected = select_clusters(&training_spec, &query_rotated, 1).unwrap();
        assert_eq!(selected, vec![1], "the close centroid must win");
    }

    fn training_with_centroids(centroids: &[Vec<f32>]) -> Training {
        let dimension = u32::try_from(centroids[0].len()).expect("dimensions fit u32");
        let identity = tarn_index::identity::TrainingId::generate();
        let rotation = vec![1.0, 0.0, 0.0, 1.0];
        let mut flat = Vec::new();
        for centroid in centroids {
            flat.extend_from_slice(centroid);
        }
        let spec = tarn_index::training::TrainingSpec {
            index_generation: tarn_index::identity::IndexGeneration::generate(),
            training_id: identity,
            vector_field_id: 1,
            dimension,
            num_clusters: u32::try_from(centroids.len()).expect("few clusters"),
            metric: IndexMetric::SquaredL2,
            normalization: Normalization::None,
            zero_vector_policy: ZeroVectorPolicy::RawScanFallback,
            assignment_rule: tarn_index::config::AssignmentRule::LowestClusterId,
            selection_rule: tarn_index::config::SelectionRule::MetricSpecificV1,
            transform_kind: tarn_index::config::TransformKind::Identity,
            diagnostics: "{}".to_owned(),
            rotation,
            centroids: flat,
        };
        Training::new(spec).unwrap()
    }
}
