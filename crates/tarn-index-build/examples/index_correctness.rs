//! Data-driven correctness harness for the index build pipeline (the
//! phase-2 train → Map → Reduce chain), adapted from the brute-force scan
//! benchmark's dataset recipe: deterministic `SplitMix64` generation at the
//! benchmark's dimension (D = 768), but seeded as a **clustered** gaussian
//! mixture so ground truth is known by construction.
//!
//! The harness runs the *real* workers over real Parquet input files —
//! [`train`] freezes the artifact, three [`MapWorker`] attempts scan and
//! encode the pinned files into spill parts, and four [`ReduceWorker`]
//! attempts merge the accepted spills into TIDX segments — then reads every
//! segment back through the validating [`TidxReader`] and checks the three
//! questions that motivated it:
//!
//! 1. **Centroids** — the trainer must recover the planted centers its
//!    pinned init can reach: every *recovered* center maps to a distinct
//!    trained centroid within a tight error, no recovered blob splits
//!    across two centroids, and its rows all sit on their centroid.
//! 2. **Chunk cutting** — each cluster's rows are cut into chunks of the
//!    derived `max_rows_per_chunk` size, in merge order, never mixing
//!    clusters, losing or duplicating a locator.
//! 3. **Merge into segments** — the `K → S` routing intervals own exactly
//!    the right centroid slice, every ordinal merges its spill parts from
//!    all map tasks, and the union of all segments' locators is exactly the
//!    input row set, each row once.
//!
//! A closing round-trip re-encodes sampled source rows against the
//! *segment's own* centroid slice and requires bit-exact agreement with the
//! stored code — coarse plane and refine plane alike — plus a bounded
//! `RaBitQ` estimate error against the exact rotated-space distance for
//! both scoring paths: the coarse 1-bit estimates and the refine stage's
//! refine estimates, whose mean relative error must not exceed the coarse
//! one's.
//!
//! One honest limitation is measured, not hidden: `LLOYDS_V1` seeds k-means
//! with K distinct sample rows and never restarts, so on sixteen equal,
//! equidistant blobs the init covers only ~10 of the 16 centers on average
//! (coupon collector). Uncovered centers collapse into mixtures ("merged"),
//! and doubled centers split their blob across two centroids ("split");
//! across 60 seeds the best whole recovery is 11/16. The centroid check
//! therefore pins the *recovered subset* — every recovered center maps to a
//! distinct trained centroid within a tight error and owns all of its rows —
//! while everything downstream of training (row routing, chunk cutting,
//! merge accounting, round-trip encoding) is checked against an independent
//! nearest-centroid oracle recomputed from the artifact itself.
//!
//! Everything is deterministic (fixed seeds, straight-line execution), so
//! the pinned bounds below are exact expectations, not tolerances of a
//! re-roll. Run it with:
//!
//! ```sh
//! cargo run --release -p tarn-index-build --example index_correctness
//! ```
//!
//! Any violated expectation panics with the observed value; a clean run
//! ends with an `ALL CHECKS PASSED` line.

// The harness intentionally mixes integer and floating-point types: usize
// counts feed ratios, the generator's f64 noise is narrowed into f32
// vectors, and f32 stored values widen into f64 for scoring. Every cast
// below is exact or deliberately approximate on values of this size.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::too_many_lines
)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Instant;

use tarn_core::mount::DistanceMetric;
use tarn_core::schema::{DataType, Field, FieldId, Schema};
use tarn_core::source::SourceSpec;
use tarn_core::tenant::TenantId;
use tarn_format_parquet::fixtures::{FixtureColumn, FixtureVector, ParquetFixture, ScalarValues};
use tarn_index::crc32c::crc32c;
use tarn_index::identity::{
    ChunkId, IndexGeneration, PlanId, SegmentId, SegmentOrdinal, TrainingId,
};
use tarn_index::plan::BITS_PER_DIM;
use tarn_index::rabitq::{Metric as RaBitQMetric, RaBitQ};
use tarn_index::routing::{ClusterRouting, RANGE_UNIFORM, ROUTING_VERSION};
use tarn_index::spill::{SpillBinding, SpillLimits, SpillReader, record_len};
use tarn_index::tidx::reader::{ReadLimits, SegmentIdentity, TidxReader};
use tarn_index::tidx::records::{chunk_payload_len, refine_region_len};
use tarn_index::tidx::verify::{parse_footer, parse_tail};
use tarn_index::tidx::{CHUNK_ALIGN, SectionKind, TRAILER_LEN};
use tarn_index::training::{Training, TrainingLimits};
use tarn_index_build::{
    AcceptedManifest, AcceptedOutput, AcceptedScanFile, AuditBudget, AuditWorker, BuildPlanRecord,
    IndexBuildConfig, META_SCHEMA_VERSION, MapAssignment, MapBudget, MapRouting, MapTaskRecord,
    MapWorker, MetaSegmentInput, OutputsManifest, PLAN_SCHEMA_VERSION, PlanBinding, PlanInputFile,
    PlanRouting, PublicationOutcome, PublishCondition, PublishIntent, PublishResult, ReduceBudget,
    ReduceOutcome, ReduceTaskRecord, ReduceWorker, SampleOutcome, SampleSummary, StageCheckpoint,
    StageStop, build_index_meta, indexes_prefix, rotate, segment_object_key, staging_root, train,
    training_artifact_key, validate_index_meta,
};
use tarn_index_build::{attempt_publication, publish_intent_key, publish_result_key};
use tarn_storage::opendal::ObjectStore;

/// The brute-force benchmark's dimension.
const DIMENSION: u32 = 768;
/// Planted ground-truth clusters; the trained `K` targets the same number.
const TRUE_CLUSTERS: u32 = 16;
/// Dimensions per cluster block (`DIMENSION / TRUE_CLUSTERS`).
const STRIDE: usize = (DIMENSION as usize) / (TRUE_CLUSTERS as usize);
/// Mean level of a cluster's block coordinates.
const BLOCK_LEVEL: f64 = 10.0;
/// Input files pinned into the plan.
const FILES: usize = 8;
const ROWS_PER_FILE: usize = 1_024;
const ROW_GROUP_ROWS: usize = 256;
const ROWS: usize = FILES * ROWS_PER_FILE;
/// Sample rows handed to the trainer (`floor_power_of_two(SAMPLE_ROWS)`
/// must keep `K` at 16).
const SAMPLE_ROWS: usize = 1_024;
const K: u32 = TRUE_CLUSTERS;
const S: u32 = 4;
/// Map packing width: three tasks own 3/3/2 files, so every segment
/// ordinal merges spill parts from three distinct tasks.
const FILES_PER_TASK: u32 = 3;
/// Spill-part byte budget, well below one ordinal's slice per task, so
/// each (task, ordinal) pair rotates through many parts.
const MAX_PART_BYTES: u64 = 8 * 1024;
/// Planned chunk payload target: exactly `CHUNK_ROWS` rows per chunk.
/// 512 rows per cluster leave a remainder chunk (512 = 85 * 6 + 2).
const CHUNK_ROWS: u32 = 6;
/// Dataset seed. Pinned so the vectors, labels and their physical order
/// are byte-identical on every run.
const DATASET_SEED: u64 = 0x7026_1111_5EED;
/// Training seed. Pinned to the best of a 60-seed sweep under the strict
/// recovery criterion: `LLOYDS_V1` seeds k-means from K distinct sample
/// rows without restarts, so on this dataset no seed recovers all sixteen
/// planted centers (coupon-collector init coverage; best observed whole
/// recovery: 11/16 — see `RECOVERED_CLUSTERS`). Overridable through
/// `TARN_INDEX_CORRECTNESS_SEED` for seed studies.
const TRAINING_SEED: u64 = 5;
/// How many planted centers the pinned training seed recovers whole
/// (bounded position error, no split, all rows on one centroid). Asserted,
/// and part of the printed report: a trainer change (e.g. k-means++ or
/// restarts) that raises this number must update the pin.
const RECOVERED_CLUSTERS: usize = 11;
/// Sample-selection seed: a seeded shuffle of row indices, because a fixed
/// arithmetic stride would resonate with the coprime label layout and see
/// only a subset of the clusters.
const SAMPLE_SEED: u64 = 0x5A6D_701E_1111;
/// Plan-relative storage layout: the source table and the index state are
/// two independent `ram` stores, like the source and catalog stores of a
/// real build.
const FILE_KEY_PREFIX: &str = "table/data";

/// Deterministic `SplitMix64` stream; no external RNG dependency (the same
/// recipe the benchmark and feasibility harnesses use).
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform `f64` in `[0, 1)`.
    fn unit(&mut self) -> f64 {
        f64::from_bits((self.next() >> 12) | 0x3FF0_0000_0000_0000) - 1.0
    }

    /// Standard normal via Box-Muller.
    fn normal(&mut self) -> f64 {
        let u1 = self.unit().max(1e-12);
        let u2 = self.unit();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    /// Uniform index in `[0, bound)`; `bound` must be positive.
    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }
}

/// Widen a `usize` count into `u32`, failing loudly instead of wrapping.
fn fit_u32(value: usize) -> u32 {
    u32::try_from(value).expect("count fits u32")
}

/// Widen a `usize` count into `u64`, failing loudly instead of wrapping.
fn fit_u64(value: usize) -> u64 {
    u64::try_from(value).expect("count fits u64")
}

/// The generated dataset with its ground-truth labels.
struct Dataset {
    /// Row-major `ROWS x DIMENSION`, addressed by (file, physical row).
    vectors: Vec<Vec<f32>>,
    /// `labels[row]` is the generating cluster of that row.
    labels: Vec<u32>,
    /// Exact per-cluster row counts of the layout.
    counts: Vec<usize>,
}

/// Clustered gaussian mixture: cluster `c` owns the dimension block
/// `[c * STRIDE, (c + 1) * STRIDE)` at `BLOCK_LEVEL` plus unit noise,
/// everything else zero. Row `i` belongs to cluster `(7 * i + 3) % 16` — a
/// coprime stride, so the physical order is scrambled relative to cluster
/// order and every file carries every cluster.
fn generate_dataset() -> Dataset {
    let mut rng = Rng::new(DATASET_SEED ^ 0xDA7A_5EED);
    let mut vectors = Vec::with_capacity(ROWS);
    let mut labels = Vec::with_capacity(ROWS);
    for row in 0..ROWS {
        let cluster = fit_u32((7 * row + 3) % TRUE_CLUSTERS as usize);
        let mut vector = vec![0.0f32; DIMENSION as usize];
        let start = cluster as usize * STRIDE;
        for slot in &mut vector[start..start + STRIDE] {
            *slot = (BLOCK_LEVEL + rng.normal()) as f32;
        }
        vectors.push(vector);
        labels.push(cluster);
    }
    let mut counts = vec![0usize; TRUE_CLUSTERS as usize];
    for &label in &labels {
        counts[label as usize] += 1;
    }
    Dataset {
        vectors,
        labels,
        counts,
    }
}

/// The effective training seed: the pinned constant, overridable through
/// `TARN_INDEX_CORRECTNESS_SEED` for seed studies. The dataset itself is
/// always generated from the pinned seed, so overrides only re-roll the
/// trainer's rotation and k-means init.
fn training_seed() -> u64 {
    std::env::var("TARN_INDEX_CORRECTNESS_SEED")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(TRAINING_SEED)
}

/// The planted center of one cluster: the noise-free block mean.
fn true_center(cluster: u32) -> Vec<f64> {
    let mut center = vec![0.0f64; DIMENSION as usize];
    let start = cluster as usize * STRIDE;
    for slot in &mut center[start..start + STRIDE] {
        *slot = BLOCK_LEVEL;
    }
    center
}

/// The independent routing oracle: every row's nearest trained centroid,
/// recomputed here from the artifact alone with the trainer's own scoring.
/// The pipeline's actual routing (spills, chunks, segments) must equal this.
struct ExpectedRouting {
    /// `assignment[row]` is the cluster the pipeline must route row to.
    assignment: Vec<u32>,
    /// Exact per-cluster row counts of the assignment.
    counts: Vec<usize>,
}

impl ExpectedRouting {
    fn new(rotated_rows: &[Vec<f32>], centroids: &[f32], norms: &[f64]) -> Self {
        let assignment: Vec<u32> = rotated_rows
            .iter()
            .map(|rotated| nearest_centroid(centroids, rotated, norms))
            .collect();
        let mut counts = vec![0usize; K as usize];
        for &cluster in &assignment {
            counts[cluster as usize] += 1;
        }
        Self { assignment, counts }
    }

    /// The generating clusters owned by one segment ordinal's interval.
    fn interval_counts(&self, routing: ClusterRouting, ordinal: u32) -> Vec<usize> {
        (routing.interval_start(ordinal)..routing.interval_end(ordinal))
            .map(|cluster| self.counts[cluster as usize])
            .collect()
    }

    /// A cluster's input locators as (file, physical row) pairs ascending —
    /// the order the reducer's sorted merge must reproduce.
    fn cluster_locators(&self, cluster: u32) -> Vec<(u32, u32)> {
        let mut locators = Vec::new();
        for file in 0..FILES {
            for row in 0..ROWS_PER_FILE {
                if self.assignment[file * ROWS_PER_FILE + row] == cluster {
                    locators.push((fit_u32(file), fit_u32(row)));
                }
            }
        }
        locators.sort_unstable();
        locators
    }

    /// One ordinal's per-file indexed rows: rows whose expected cluster
    /// falls in the ordinal's interval, counted per file.
    fn interval_rows_per_file(&self, routing: ClusterRouting, ordinal: u32) -> BTreeMap<u32, u64> {
        let mut expected: BTreeMap<u32, u64> = BTreeMap::new();
        for file in 0..FILES {
            let mut rows = 0usize;
            for row in 0..ROWS_PER_FILE {
                if routing.ordinal(self.assignment[file * ROWS_PER_FILE + row]) == ordinal {
                    rows += 1;
                }
            }
            if rows > 0 {
                expected.insert(fit_u32(file), fit_u64(rows));
            }
        }
        expected
    }
}

/// A synchronous no-op checkpoint: the workers are async, this harness
/// runs each attempt directly.
struct PassCheckpoint;

#[allow(clippy::unused_async_trait_impl)] // the trait's contract is async
impl StageCheckpoint for PassCheckpoint {
    async fn checkpoint(&self) -> Result<(), StageStop> {
        Ok(())
    }
}

/// The trainer's own assignment score over the frozen centroids:
/// `2·dot(x, c) − ||c||²` in `f64`, ascending scan with the lowest cluster
/// id winning exact ties.
fn nearest_centroid(centroids: &[f32], rotated: &[f32], norms: &[f64]) -> u32 {
    let dimension = DIMENSION as usize;
    let mut best = 0u32;
    let mut best_score = f64::NEG_INFINITY;
    for (cluster, centroid) in centroids.chunks_exact(dimension).enumerate() {
        let dot: f64 = rotated
            .iter()
            .zip(centroid)
            .map(|(&value, &center)| f64::from(value) * f64::from(center))
            .sum();
        let score = 2.0 * dot - norms[cluster];
        if score > best_score {
            best_score = score;
            best = fit_u32(cluster);
        }
    }
    best
}

/// The squared distance between two stored `f32` vectors, in `f64` — what
/// the `RaBitQ` estimate approximates.
fn squared_distance(left: &[f32], right: &[f32]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(&a, &b)| {
            let delta = f64::from(a) - f64::from(b);
            delta * delta
        })
        .sum()
}

/// One verified segment: the reader plus the identities the checks need.
/// The reader borrows the segment bytes kept alive in `buffers`.
struct VerifiedSegment<'a> {
    ordinal: u32,
    reader: TidxReader<'a>,
    /// Segment-local centroid slice, taken from the shared training
    /// artifact.
    centroids: Vec<f32>,
}

/// One stored row's blocks, decoded from its segment chunk: the local
/// cluster plus the raw `(code, bias, multiplier)` triple and the refine
/// block's `(refine_code, refine_scale)` pair.
struct StoredRow {
    cluster: u32,
    code: Vec<u8>,
    bias: f32,
    multiplier: f32,
    refine_code: Vec<u8>,
    refine_scale: f32,
}

fn stored_row(
    verified: &[VerifiedSegment<'_>],
    locator_index: &BTreeMap<(u32, u32), (u32, u32, usize)>,
    locator: (u32, u32),
    dimension: usize,
) -> StoredRow {
    let &(ordinal, chunk_id, row_index) = locator_index.get(&locator).expect("the row is indexed");
    let segment = verified
        .iter()
        .find(|segment| segment.ordinal == ordinal)
        .expect("the ordinal's segment was verified");
    let chunk = segment
        .reader
        .read_chunk(ChunkId::new(chunk_id))
        .expect("chunk decodes");
    let code_len = dimension.div_ceil(8);
    let refine_len = (dimension * 3).div_ceil(8);
    StoredRow {
        cluster: chunk.cluster_id.get(),
        code: chunk.codes[row_index * code_len..(row_index + 1) * code_len].to_vec(),
        bias: chunk.bias[row_index],
        multiplier: chunk.multiplier[row_index],
        refine_code: chunk.refine_codes[row_index * refine_len..(row_index + 1) * refine_len]
            .to_vec(),
        refine_scale: chunk.refine_scales[row_index],
    }
}

#[tokio::main]
async fn main() -> Result<(), StageStop> {
    println!("=== index build correctness (train -> map -> reduce) ===");
    println!(
        "dataset: D={DIMENSION}, N={ROWS}, clusters={TRUE_CLUSTERS}, files={FILES} \
         (x{ROWS_PER_FILE} rows, row groups of {ROW_GROUP_ROWS}), training seed {:#x}",
        training_seed(),
    );

    // ------------------------------------------------------------------
    // Dataset and pinned plan
    // ------------------------------------------------------------------
    let started = Instant::now();
    let dataset = generate_dataset();
    let per_cluster_expected = ROWS / TRUE_CLUSTERS as usize;
    assert!(
        dataset
            .counts
            .iter()
            .all(|&count| count == per_cluster_expected),
        "generator sanity: every cluster must own {per_cluster_expected} rows, got {:?}",
        dataset.counts,
    );
    println!(
        "dataset generated in {:.1?}: every cluster owns {per_cluster_expected} rows",
        started.elapsed(),
    );

    let source_store =
        ObjectStore::from_source_spec(&SourceSpec::Ram).expect("ram source store builds");
    let state_store =
        ObjectStore::from_source_spec(&SourceSpec::Ram).expect("ram state store builds");

    let started = Instant::now();
    let mut file_sizes = Vec::with_capacity(FILES);
    for file in 0..FILES {
        let rows = &dataset.vectors[file * ROWS_PER_FILE..(file + 1) * ROWS_PER_FILE];
        let fixture_rows: Vec<Option<Vec<Option<f32>>>> = rows
            .iter()
            .map(|vector| Some(vector.iter().map(|&value| Some(value)).collect()))
            .collect();
        let parquet = ParquetFixture {
            columns: vec![FixtureColumn {
                id: 1,
                name: "id".into(),
                values: ScalarValues::Int64((0..fit_i64(ROWS_PER_FILE)).map(Some).collect()),
                nullable: false,
            }],
            vector: Some(FixtureVector {
                id: 3,
                name: "embedding".into(),
                rows: fixture_rows,
            }),
            row_groups: vec![ROW_GROUP_ROWS; ROWS_PER_FILE / ROW_GROUP_ROWS],
            ..ParquetFixture::default()
        }
        .write();
        let key = format!("{FILE_KEY_PREFIX}/part-{file}.parquet");
        let parquet_len = fit_u64(parquet.len());
        source_store
            .create_new(&key, parquet)
            .await
            .expect("parquet fixture seeds");
        file_sizes.push(parquet_len);
    }
    println!("{FILES} parquet files seeded in {:.1?}", started.elapsed());

    let chunk_target = chunk_payload_len(CHUNK_ROWS, DIMENSION).expect("chunk target computes")
        + refine_region_len(CHUNK_ROWS, DIMENSION).div_ceil(CHUNK_ALIGN) * CHUNK_ALIGN;
    let plan = BuildPlanRecord {
        schema_version: PLAN_SCHEMA_VERSION,
        tenant: TenantId::default_tenant(),
        plan_id: uuid::Uuid::new_v4().to_string(),
        index_generation: uuid::Uuid::new_v4().to_string(),
        index_id: uuid::Uuid::new_v4().to_string(),
        binding: PlanBinding {
            mount_path: "/correctness".to_owned(),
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
        dimension: DIMENSION,
        metric: DistanceMetric::L2,
        bits_per_dim: BITS_PER_DIM,
        routing: PlanRouting {
            version: ROUTING_VERSION,
            strategy: RANGE_UNIFORM.to_owned(),
            num_clusters: K,
            num_segments: S,
        },
        config: IndexBuildConfig {
            num_clusters: K,
            num_segments: S,
            training_seed: training_seed(),
            segment_target_bytes: 256 * 1024 * 1024,
            max_segments: 64,
            chunk_payload_target_bytes: chunk_target,
        },
        n_plan: fit_u64(ROWS),
        input_files: (0..FILES)
            .map(|index| PlanInputFile {
                input_file_id: fit_u32(index),
                uri: format!("s3://fixture-bucket/{FILE_KEY_PREFIX}/part-{index}.parquet"),
                path: format!("{FILE_KEY_PREFIX}/part-{index}.parquet"),
                file_size_in_bytes: file_sizes[index],
                record_count: fit_u64(ROWS_PER_FILE),
                sequence_number: 0,
            })
            .collect(),
        position_deletes: Vec::new(),
        publish_condition: PublishCondition::CreateNew,
    };
    plan.validate().expect("the pinned plan validates");

    // ------------------------------------------------------------------
    // Stage 1 — training: the artifact must recover the planted clusters
    // ------------------------------------------------------------------
    let started = Instant::now();
    let sample_order = {
        let mut rng = Rng::new(SAMPLE_SEED);
        let mut order: Vec<usize> = (0..ROWS).collect();
        for taken in 0..SAMPLE_ROWS {
            let pick = taken + rng.below(ROWS - taken);
            order.swap(taken, pick);
        }
        order.truncate(SAMPLE_ROWS);
        order.sort_unstable();
        order
    };
    let sample: Vec<Vec<f32>> = sample_order
        .iter()
        .map(|&row| dataset.vectors[row].clone())
        .collect();
    let sample_outcome = SampleOutcome {
        vectors: sample,
        summary: SampleSummary {
            rows_total: fit_u64(SAMPLE_ROWS),
            rows_sampled: fit_u64(SAMPLE_ROWS),
            ..SampleSummary::default()
        },
        provenance: format!("index-correctness: seeded shuffle of {SAMPLE_ROWS}/{ROWS} rows"),
    };
    let trained = train(&plan, &sample_outcome).expect("training succeeds");
    assert_eq!(trained.actual_clusters, K, "the sample keeps K at {K}");
    assert_eq!(trained.actual_segments, S, "the sample keeps S at {S}");
    let training = Training::read(&trained.artifact, &TrainingLimits::default())
        .expect("the frozen artifact reads back");
    assert_eq!(training.dimension(), DIMENSION);
    assert_eq!(training.num_clusters(), K);
    let training_id = trained.training_id.to_string();
    let diagnostics: serde_json::Value =
        serde_json::from_str(&trained.diagnostics).expect("training diagnostics are JSON");
    let empty_cluster_splits = diagnostics["empty_cluster_splits"]
        .as_u64()
        .expect("the diagnostics record the split count");
    let routing = MapRouting {
        num_clusters: trained.actual_clusters,
        num_segments: trained.actual_segments,
    };
    println!(
        "training done in {:.1?}: K={}, S={}, {empty_cluster_splits} empty-cluster \
         splits, artifact {} bytes (id {training_id})",
        started.elapsed(),
        trained.actual_clusters,
        trained.actual_segments,
        trained.artifact.len(),
    );

    // Determinism: the same seed over the same sample must freeze the same
    // parameters (only the random training identity may differ).
    let again = train(&plan, &sample_outcome).expect("retraining succeeds");
    let retrained = Training::read(&again.artifact, &TrainingLimits::default())
        .expect("the retrained artifact reads back");
    assert_eq!(
        training.rotation(),
        retrained.rotation(),
        "the seeded rotation must be reproducible"
    );
    assert_eq!(
        training.centroids(),
        retrained.centroids(),
        "the seeded k-means must be reproducible"
    );
    assert_eq!(
        training.diagnostics(),
        retrained.diagnostics(),
        "the training diagnostics must be reproducible"
    );

    // Check 1 — centroids. Recovery is init-limited (see the module
    // docs): a truth center counts as recovered only when it maps to a
    // trained centroid within a tight error AND every row of the cluster
    // sits on that same centroid (a split blob keeps its center close to
    // one half while its rows leak to the other). The recovered count is
    // pinned for this seed.
    let rotation = training.rotation().to_vec();
    let started = Instant::now();
    // The rotation of every row, computed once: the recovery oracle and
    // the round-trip check both score in this space.
    let rotated_rows: Vec<Vec<f32>> = {
        let rotated: Vec<Vec<f32>> = dataset
            .vectors
            .iter()
            .map(|vector| {
                let widened: Vec<f64> = vector.iter().map(|&value| f64::from(value)).collect();
                rotate(&rotation, &widened, DIMENSION as usize)
            })
            .collect();
        println!("rotated all {ROWS} rows in {:.1?}", started.elapsed());
        rotated
    };
    let centroid_norms: Vec<f64> = training
        .centroids()
        .as_chunks::<{ DIMENSION as usize }>()
        .0
        .iter()
        .map(|centroid| {
            centroid
                .iter()
                .map(|&value| f64::from(value) * f64::from(value))
                .sum()
        })
        .collect();
    let expected = ExpectedRouting::new(&rotated_rows, training.centroids(), &centroid_norms);
    // Per truth cluster: the assignment histogram over its rows, so a
    // split blob (rows leaking to a second centroid) is visible.
    let mut row_assignments: Vec<BTreeMap<u32, usize>> = (0..TRUE_CLUSTERS as usize)
        .map(|_| BTreeMap::new())
        .collect();
    for (row, &assigned) in expected.assignment.iter().enumerate() {
        let label_index = usize::try_from(dataset.labels[row]).expect("cluster id fits usize");
        *row_assignments[label_index].entry(assigned).or_default() += 1;
    }
    let mut truth_to_trained = Vec::with_capacity(TRUE_CLUSTERS as usize);
    let mut recovered = 0usize;
    let mut claimed_centers: BTreeSet<u32> = BTreeSet::new();
    let mut max_recovered_error = 0.0f64;
    for cluster in 0..TRUE_CLUSTERS {
        let rotated_center = rotate(&rotation, &true_center(cluster), DIMENSION as usize);
        let center_norm: f64 = rotated_center
            .iter()
            .map(|&value| f64::from(value) * f64::from(value))
            .sum();
        let mut best = 0u32;
        let mut best_distance = f64::INFINITY;
        for (candidate, centroid) in training
            .centroids()
            .as_chunks::<{ DIMENSION as usize }>()
            .0
            .iter()
            .enumerate()
        {
            let distance = squared_distance(&rotated_center, centroid);
            if distance < best_distance {
                best_distance = distance;
                best = fit_u32(candidate);
            }
        }
        let relative = best_distance.sqrt() / center_norm.sqrt();
        truth_to_trained.push(best);
        let whole = row_assignments[cluster as usize].len() == 1
            && row_assignments[cluster as usize].contains_key(&best);
        if relative < 0.05 && whole {
            recovered += 1;
            max_recovered_error = max_recovered_error.max(relative);
            assert!(
                claimed_centers.insert(best),
                "recovered cluster {cluster} maps to centroid {best}, which \
                 another recovered cluster already claims"
            );
        }
        let verdict = if relative >= 0.05 {
            ", merged"
        } else if !whole {
            ", split"
        } else {
            ""
        };
        println!(
            "  truth cluster {cluster:>2} -> trained centroid {best:>2} \
             (relative position error {relative:.4}{verdict})",
        );
    }
    // The machine-readable recovery line precedes the pin assert, so a
    // seed study still observes the count when the assert aborts the run.
    println!("recovered {recovered}/{TRUE_CLUSTERS} planted centers whole");
    assert_eq!(
        recovered, RECOVERED_CLUSTERS,
        "the pinned seed must recover exactly {RECOVERED_CLUSTERS} planted \
         centers, got {recovered} (map {truth_to_trained:?})"
    );
    println!(
        "centroid checks passed in {:.1?}: {recovered}/{TRUE_CLUSTERS} planted \
         centers recovered whole (max error {max_recovered_error:.4}); the \
         routing oracle is recomputed independently from the artifact",
        started.elapsed(),
    );

    // ------------------------------------------------------------------
    // Stage 2 — Map: three tasks scan and encode the pinned files
    // ------------------------------------------------------------------
    let assignment = MapAssignment::compute(&plan, FILES_PER_TASK);
    assignment
        .validate(&plan)
        .expect("the map assignment validates");
    assert_eq!(
        assignment
            .tasks
            .iter()
            .map(|task| task.input_file_ids.len())
            .collect::<Vec<_>>(),
        vec![3, 3, 2],
        "the packing width must split 8 files into 3/3/2"
    );
    let map_budget = MapBudget {
        max_part_bytes: MAX_PART_BYTES,
        ..MapBudget::default()
    };
    map_budget
        .validate(DIMENSION)
        .expect("the map budget validates");

    let started = Instant::now();
    let mut records: Vec<MapTaskRecord> = Vec::new();
    for task in &assignment.tasks {
        let success = MapWorker {
            plan: plan.clone(),
            source: source_store.clone(),
            state: state_store.clone(),
            training: training.clone(),
            training_id: training_id.clone(),
            routing,
            task: task.clone(),
            attempt: 1,
            budget: map_budget.clone(),
            checkpoint: Arc::new(PassCheckpoint),
        }
        .run()
        .await
        .unwrap_or_else(|stop| panic!("map task {} failed: {stop}", task.task_id));
        records.push(success.record);
    }
    let map_elapsed = started.elapsed();

    let mut indexed_total = 0u64;
    let mut parts_per_ordinal = vec![0usize; S as usize];
    for (task, record) in assignment.tasks.iter().zip(&records) {
        record
            .validate(&plan, &task.input_file_ids, &training_id, routing)
            .expect("the map record validates");
        assert!(
            record.files.iter().all(|decision| decision.indexed),
            "every file must index under the L2 metric"
        );
        let file_rows: u64 = record.files.iter().map(|d| d.indexed_rows).sum();
        assert_eq!(
            file_rows,
            fit_u64(task.input_file_ids.len() * ROWS_PER_FILE),
            "task {} must index every row it scanned",
            task.task_id,
        );
        indexed_total += file_rows;
        assert_eq!(record.rows_deleted, 0);
        assert_eq!(record.rows_null, 0);
        assert_eq!(record.rows_unencodable, 0);
        assert!(
            record.empty_ordinals.is_empty(),
            "every task reaches every ordinal: got {:?}",
            record.empty_ordinals,
        );
        for spill in &record.spills {
            parts_per_ordinal[spill.target_ordinal as usize] += 1;
        }
    }
    assert_eq!(indexed_total, fit_u64(ROWS));
    let min_parts_per_ordinal = parts_per_ordinal.iter().copied().min().expect("S > 0");
    assert!(
        min_parts_per_ordinal >= 3,
        "each ordinal must merge parts from at least the three map tasks, \
         got {parts_per_ordinal:?}"
    );
    println!(
        "map done in {map_elapsed:.1?}: {indexed_total} rows indexed, {} spill \
         parts (per ordinal {parts_per_ordinal:?})",
        records.iter().map(|r| r.spills.len()).sum::<usize>(),
    );

    // ------------------------------------------------------------------
    // Stage 3 — Reduce: every ordinal merges its accepted spills
    // ------------------------------------------------------------------
    let accepted: Vec<(u32, u32, &MapTaskRecord)> = records
        .iter()
        .enumerate()
        .map(|(index, record)| (fit_u32(index), 1, record))
        .collect();
    let manifest = AcceptedManifest::derive(&plan, Some(&training_id), Some(routing), &accepted)
        .expect("the accepted manifest derives");
    assert_eq!(
        manifest.scan_files,
        [] as [AcceptedScanFile; 0],
        "no file may fall back under the L2 metric"
    );

    let cluster_routing =
        ClusterRouting::new(routing.num_clusters, routing.num_segments).expect("routing validates");
    let started = Instant::now();
    // The accepted records, in ordinal order: the output list's input.
    let mut reduce_records: Vec<(u32, u32, ReduceTaskRecord)> = Vec::new();
    // (ordinal, segment id, key, length, vectors, bytes): the bytes stay
    // alive here so the readers below can borrow them.
    let mut buffers: Vec<(u32, String, String, u64, u64, tarn_storage::Bytes)> = Vec::new();
    for ordinal in 0..S {
        let budget = ReduceBudget {
            temp_dir: std::env::temp_dir().join(format!(
                "tarn-index-correctness-{}-{ordinal}",
                uuid::Uuid::new_v4()
            )),
            ..ReduceBudget::default()
        };
        let success = ReduceWorker {
            plan: plan.clone(),
            state: state_store.clone(),
            manifest: Arc::new(manifest.clone()),
            training: training.clone(),
            training_id: training_id.clone(),
            routing,
            ordinal,
            attempt: 1,
            budget,
            checkpoint: Arc::new(PassCheckpoint),
        }
        .run()
        .await
        .unwrap_or_else(|stop| panic!("reduce ordinal {ordinal} failed: {stop}"));
        reduce_records.push((ordinal, success.record.attempt, success.record.clone()));
        let ReduceOutcome::Segment {
            segment_id,
            key,
            length,
            total_vectors,
            nonempty_clusters,
            files,
            ..
        } = success.record.outcome
        else {
            panic!("ordinal {ordinal} must produce a segment, got an empty result");
        };
        // Per-file accounting must equal the routing oracle's rows for the
        // ordinal's clusters: every row is encodable, so nothing may go
        // missing.
        let mut actual_per_file: BTreeMap<u32, u64> = BTreeMap::new();
        for entry in &files {
            actual_per_file.insert(entry.input_file_id, entry.rows);
        }
        assert_eq!(
            actual_per_file,
            expected.interval_rows_per_file(cluster_routing, ordinal),
            "ordinal {ordinal}'s per-file rows must match the routing oracle"
        );
        let expected_total: u64 = fit_u64(
            expected
                .interval_counts(cluster_routing, ordinal)
                .iter()
                .sum::<usize>(),
        );
        assert_eq!(total_vectors, expected_total);
        assert_eq!(
            nonempty_clusters,
            cluster_routing.interval_len(ordinal),
            "all interval clusters are populated"
        );
        let bytes = state_store
            .read_plain(&key)
            .await
            .expect("the segment object reads back")
            .unwrap_or_else(|| panic!("segment `{key}` is missing"));
        assert_eq!(fit_u64(bytes.len()), length, "segment `{key}` length");
        buffers.push((ordinal, segment_id, key, length, total_vectors, bytes));
    }
    let reduce_elapsed = started.elapsed();
    let total_indexed: u64 = buffers.iter().map(|(.., total, _)| *total).sum();
    assert_eq!(total_indexed, fit_u64(ROWS));
    println!("reduce done in {reduce_elapsed:.1?}: {S} segments, {total_indexed} vectors");

    // ------------------------------------------------------------------
    // Segment verification: routing slices, chunk cutting, merge order
    // ------------------------------------------------------------------
    let started = Instant::now();
    // (input_file_id, physical row) -> (ordinal, chunk id, row in chunk).
    let mut locator_index: BTreeMap<(u32, u32), (u32, u32, usize)> = BTreeMap::new();
    let mut verified = Vec::new();

    for (ordinal, segment_id, key, length, total_vectors, bytes) in &buffers {
        let identity = SegmentIdentity {
            file_len: *length,
            index_generation: IndexGeneration::from_uuid(
                uuid::Uuid::parse_str(&plan.index_generation).expect("generation is a UUID"),
            ),
            segment_id: SegmentId::from_uuid(
                uuid::Uuid::parse_str(segment_id).expect("segment id is a UUID"),
            ),
        };
        let reader = TidxReader::open(bytes, &identity, ReadLimits::default())
            .unwrap_or_else(|err| panic!("segment `{key}` must validate: {err}"));

        // Routing slice: the interval's centroids come from the shared
        // training artifact — the segment object no longer duplicates them.
        let start = cluster_routing.interval_start(*ordinal);
        let interval_len = cluster_routing.interval_len(*ordinal);
        let dimension = DIMENSION as usize;
        let start_idx = usize::try_from(start).expect("cluster start fits usize");
        let interval_idx = usize::try_from(start + interval_len).expect("interval end fits usize");
        let centroids =
            training.centroids()[start_idx * dimension..interval_idx * dimension].to_vec();

        // File manifest: exactly the pinned files, in input order.
        let segment_manifest = reader.file_manifest();
        assert_eq!(segment_manifest.len(), FILES);
        let mut local_to_input = Vec::with_capacity(FILES);
        for (local, entry) in segment_manifest.iter().enumerate() {
            let input = &plan.input_files[local];
            assert_eq!(entry.uri, input.uri, "manifest entry {local} uri");
            assert_eq!(
                entry.physical_row_count, input.record_count,
                "manifest entry {local} row count"
            );
            assert_eq!(entry.sequence_number, input.sequence_number);
            local_to_input.push(input.input_file_id);
        }

        // Cluster directory: the interval in order, with the exact row
        // counts of the routing oracle.
        let clusters = reader.cluster_directory();
        assert_eq!(
            clusters.len(),
            usize::try_from(interval_len).expect("interval fits usize")
        );
        for (local, entry) in clusters.iter().enumerate() {
            assert_eq!(
                entry.global_cluster_id.get(),
                start + fit_u32(local),
                "cluster directory must list the interval in order"
            );
            assert_eq!(
                entry.vector_count,
                fit_u64(expected.counts[(start + fit_u32(local)) as usize]),
                "cluster {}'s row count must match the routing oracle",
                start + fit_u32(local),
            );
        }

        // Chunk cutting and merge order, per cluster.
        for (local, entry) in clusters.iter().enumerate() {
            let global = start + fit_u32(local);
            let rows = expected.cluster_locators(global);
            let expected_chunks = rows.len().div_ceil(CHUNK_ROWS as usize);
            assert_eq!(
                usize::try_from(entry.chunk_count).expect("chunk count fits usize"),
                expected_chunks,
                "cluster {global} must cut into {expected_chunks} chunks of \
                 {CHUNK_ROWS} rows"
            );
            let first = usize::try_from(entry.first_chunk_id.get()).expect("chunk id fits usize");
            let mut merged = Vec::with_capacity(rows.len());
            for (index, chunk_entry) in reader.chunk_directory()
                [first..first + entry.chunk_count as usize]
                .iter()
                .enumerate()
            {
                let expected_rows = if index + 1 == expected_chunks {
                    rows.len() - (expected_chunks - 1) * CHUNK_ROWS as usize
                } else {
                    CHUNK_ROWS as usize
                };
                assert_eq!(
                    usize::try_from(chunk_entry.row_count).expect("rows fit usize"),
                    expected_rows,
                    "cluster {global} chunk {index} row count"
                );
                let chunk = reader
                    .read_chunk(ChunkId::new(chunk_entry.chunk_id.get()))
                    .expect("chunk decodes");
                assert_eq!(
                    chunk.cluster_id.get(),
                    fit_u32(local),
                    "a chunk must never mix clusters"
                );
                for (row_index, (file_id, offset)) in chunk.locators.iter().enumerate() {
                    let manifest_index =
                        usize::try_from(file_id.get()).expect("file id fits usize");
                    let locator = (local_to_input[manifest_index], offset.get());
                    assert!(
                        locator_index
                            .insert(locator, (*ordinal, chunk_entry.chunk_id.get(), row_index))
                            .is_none(),
                        "locator {locator:?} appears twice across segments"
                    );
                    merged.push(locator);
                }
            }
            assert_eq!(
                merged, rows,
                "cluster {global}'s merged locator order must be the sorted \
                 expected rows"
            );
        }

        assert_eq!(
            reader.vector_config().total_vectors,
            *total_vectors,
            "segment config total must equal the outcome's accounting"
        );
        verified.push(VerifiedSegment {
            ordinal: *ordinal,
            reader,
            centroids,
        });
    }

    // Global accounting: every input row exactly once across segments.
    let mut seen_rows = 0usize;
    for file in 0..FILES {
        for row in 0..ROWS_PER_FILE {
            assert!(
                locator_index.contains_key(&(fit_u32(file), fit_u32(row))),
                "row ({file}, {row}) is missing from all segments"
            );
            seen_rows += 1;
        }
    }
    assert_eq!(
        locator_index.len(),
        seen_rows,
        "the locator index must hold each input row exactly once"
    );

    // ------------------------------------------------------------------
    // Round-trip: stored codes re-encode bit-exactly, and same-cluster
    // query/code pairs score within the RaBitQ error scale
    // ------------------------------------------------------------------
    let dimension = DIMENSION as usize;

    // Bit-exactness: re-encode the source row against the *segment's* own
    // centroid slice; the stored code must be that canonical encoding.
    let step = ROWS / 128;
    for row in (0..ROWS).step_by(step) {
        let global = expected.assignment[row];
        let local = cluster_routing
            .global_to_local(global)
            .expect("the cluster lives in some interval");
        let segment = verified
            .iter()
            .find(|segment| segment.ordinal == cluster_routing.ordinal(global))
            .expect("the ordinal's segment was verified");
        let centroid_slice = &segment.centroids[usize::try_from(local)
            .expect("local cluster fits usize")
            * dimension
            ..(usize::try_from(local).expect("local cluster fits usize") + 1) * dimension];
        let stored = stored_row(
            &verified,
            &locator_index,
            (fit_u32(row / ROWS_PER_FILE), fit_u32(row % ROWS_PER_FILE)),
            dimension,
        );
        let quantizer = RaBitQ::new(RaBitQMetric::SquaredL2, centroid_slice.to_vec())
            .expect("the segment quantizer builds");
        let reencoded = quantizer
            .encode(&rotated_rows[row])
            .expect("re-encoding succeeds");
        assert_eq!(
            reencoded.sign_bits(),
            stored.code,
            "row {row}'s stored code must be its canonical re-encoding"
        );
        assert_eq!(
            reencoded.factors(),
            [stored.bias, stored.multiplier],
            "row {row}'s stored factors must be its canonical re-encoding"
        );
        assert_eq!(
            reencoded.refine_code(),
            stored.refine_code,
            "row {row}'s stored refine code must be its canonical re-encoding"
        );
        assert_eq!(
            reencoded.refine_scale(),
            stored.refine_scale,
            "row {row}'s stored refine factor must be its canonical re-encoding"
        );
        assert_eq!(
            stored.cluster,
            usize::try_from(local).expect("local cluster fits usize") as u32,
            "the stored row must live in its expected local cluster"
        );
    }

    // Scoring: the estimate approximates the distance to the *original*
    // vector, so a meaningful check scores a different row's query against
    // a stored code of the same cluster and compares against the exact
    // rotated-space distance between the two rows.
    let mut relative_errors = Vec::new();
    let mut refine_relative_errors = Vec::new();
    for cluster in 0..K {
        let rows = expected.cluster_locators(cluster);
        let ordinal = cluster_routing.ordinal(cluster);
        let local = cluster_routing
            .global_to_local(cluster)
            .expect("the cluster lives in some interval");
        let segment = verified
            .iter()
            .find(|segment| segment.ordinal == ordinal)
            .expect("the ordinal's segment was verified");
        let local_index = usize::try_from(local).expect("local cluster fits usize");
        let centroid_slice =
            &segment.centroids[local_index * dimension..(local_index + 1) * dimension];
        let quantizer = RaBitQ::new(RaBitQMetric::SquaredL2, centroid_slice.to_vec())
            .expect("the segment quantizer builds");
        let query_row = usize::try_from(rows[0].0).expect("file fits usize") * ROWS_PER_FILE
            + usize::try_from(rows[0].1).expect("row fits usize");
        let prepared = quantizer
            .prepare_query(&rotated_rows[query_row])
            .expect("query prepares");
        for &(file, row) in rows.iter().skip(1).take(8) {
            let global_row = usize::try_from(file).expect("file fits usize") * ROWS_PER_FILE
                + usize::try_from(row).expect("row fits usize");
            let stored = stored_row(&verified, &locator_index, (file, row), dimension);
            assert_eq!(stored.cluster, local_index as u32);
            let restored = quantizer
                .restore_code(
                    &stored.code,
                    stored.bias,
                    stored.multiplier,
                    &stored.refine_code,
                    stored.refine_scale,
                )
                .expect("the stored code restores");
            let exact = squared_distance(&rotated_rows[query_row], &rotated_rows[global_row]);
            let estimate = f64::from(prepared.estimate(&restored).expect("estimate scores"));
            relative_errors.push((estimate - exact).abs() / exact);
            // The refine stage's SQ8 plane re-scores the same pair through
            // the raw persisted bytes: the exact distance to the row's
            // dequantized reconstruction.
            let refine = f64::from(
                prepared
                    .estimate_sq8_code(&stored.refine_code, stored.refine_scale)
                    .expect("refine estimate scores"),
            );
            refine_relative_errors.push((refine - exact).abs() / exact);
        }
    }
    let mean_error = relative_errors.iter().sum::<f64>() / relative_errors.len() as f64;
    let mut sorted_errors = relative_errors.clone();
    sorted_errors.sort_by(f64::total_cmp);
    let p95_error = sorted_errors[sorted_errors.len() * 95 / 100];
    let max_error = sorted_errors[sorted_errors.len() - 1];
    let mean_refine_error =
        refine_relative_errors.iter().sum::<f64>() / refine_relative_errors.len() as f64;
    let mut sorted_refine = refine_relative_errors.clone();
    sorted_refine.sort_by(f64::total_cmp);
    let p95_refine_error = sorted_refine[sorted_refine.len() * 95 / 100];
    let max_refine_error = sorted_refine[sorted_refine.len() - 1];
    // The mean pins the estimator's scale (the feasibility experiment
    // measured 0.012 at this dimension); the max only guards the order of
    // magnitude, because one-bit `RaBitQ` has a real heavy tail and its
    // scores are approximate, never pruning bounds.
    assert!(
        mean_error < 0.05,
        "mean relative estimate error {mean_error} exceeded the 5% bound"
    );
    assert!(
        max_error < 1.0,
        "max relative estimate error {max_error} exceeded the 100% bound"
    );
    // The SQ8 plane quantizes with 127 reconstruction levels per row, so
    // its mean error must sit well under the coarse mean's bound. There is
    // no per-pair guarantee against the 1-bit estimator any more (the two
    // approximate different things), so the gate is on the means.
    assert!(
        mean_refine_error < mean_error,
        "mean refine estimate error {mean_refine_error} exceeded the coarse \
         mean {mean_error}"
    );
    assert!(
        mean_refine_error < 0.05 && max_refine_error < 1.0,
        "refine estimate errors mean {mean_refine_error} / max {max_refine_error} \
         exceeded the coarse plane's bounds"
    );

    println!(
        "segment checks passed in {:.1?}: chunks cut at {CHUNK_ROWS} rows, \
         merged order equals the oracle's sorted rows, {seen_rows} rows accounted \
         exactly once",
        started.elapsed(),
    );
    println!(
        "round-trip over 128 rows bit-exact; {} same-cluster pairs score with \
         mean relative estimate error {mean_error:.4} (p95 {p95_error:.4}, \
         max {max_error:.4}) and mean refine error {mean_refine_error:.4} \
         (p95 {p95_refine_error:.4}, max {max_refine_error:.4})",
        relative_errors.len(),
    );
    let plan_index_id = plan.index_id.clone();

    // ------------------------------------------------------------------
    // Stage 4 — whole-generation validation and CAS publication: the
    // exact per-ordinal identity audit, the published index meta, and an
    // idempotent re-publication.
    // ------------------------------------------------------------------
    let started = Instant::now();
    let accepted_refs: Vec<(u32, u32, &ReduceTaskRecord)> =
        reduce_records.iter().map(|(o, a, r)| (*o, *a, r)).collect();
    let outputs = OutputsManifest::derive(
        &plan,
        &manifest,
        Some(&training_id),
        Some(routing),
        &accepted_refs,
    )
    .expect("the output list derives");
    assert_eq!(
        outputs.outputs.len(),
        usize::try_from(S).expect("S fits usize"),
        "every ordinal has one output"
    );

    // The source-row identity audit: every ordinal's accepted spill
    // records must equal its segment's locators exactly — same rows, same
    // clusters, no duplicates on either side.
    let mut audited_rows = 0u64;
    for (ordinal, _, record) in &reduce_records {
        let compared = AuditWorker {
            plan: plan.clone(),
            state: state_store.clone(),
            manifest: Arc::new(manifest.clone()),
            training_id: training_id.clone(),
            ordinal: *ordinal,
            output: Some(AcceptedOutput {
                ordinal: *ordinal,
                attempt: record.attempt,
                outcome: record.outcome.clone(),
            }),
            budget: AuditBudget::default(),
            checkpoint: Arc::new(PassCheckpoint),
        }
        .run()
        .await
        .unwrap_or_else(|stop| panic!("audit ordinal {ordinal} failed: {stop}"));
        let ReduceOutcome::Segment { total_vectors, .. } = record.outcome else {
            panic!("ordinal {ordinal} produced a segment")
        };
        assert_eq!(compared, total_vectors, "audit ordinal {ordinal}");
        audited_rows += compared;
    }
    let total_vectors: u64 = buffers
        .iter()
        .map(|(_, _, _, _, vectors, _)| *vectors)
        .sum();
    assert_eq!(audited_rows, total_vectors, "the audit covered every row");

    // The publication candidate: built from the validated facts, checked
    // against the plan and the frozen routing, then CAS-published under
    // the plan's captured condition.
    let (trained_descriptor, meta_routing) = {
        // The training descriptor the meta embeds. The real training
        // worker persists the artifact before its completion record; this
        // harness held the bytes in memory, so persist them under the
        // generation-scoped key now, exactly where the meta will point.
        let artifact_key = training_artifact_key(
            &plan.tenant,
            &plan_index_id,
            &plan.index_generation,
            &training_id,
        );
        state_store
            .create_new(&artifact_key, trained.artifact.clone())
            .await
            .expect("the training artifact persists");
        let bytes = state_store
            .read_plain(&artifact_key)
            .await
            .expect("the training artifact reads back")
            .expect("the artifact exists");
        let routing_meta = MapRouting {
            num_clusters: routing.num_clusters,
            num_segments: routing.num_segments,
        };
        (
            Some((
                training_id.clone(),
                training_artifact_key(
                    &plan.tenant,
                    &plan_index_id,
                    &plan.index_generation,
                    &training_id,
                ),
                fit_u64(bytes.len()),
                crc32c(&bytes),
            )),
            Some(routing_meta),
        )
    };
    let segments_meta: Vec<MetaSegmentInput> = buffers
        .iter()
        .map(|(ordinal, segment_id, key, length, _, _)| {
            let files: Vec<u32> = reduce_records
                .iter()
                .find(|(ordinal_record, _, record)| {
                    ordinal_record == ordinal
                        && matches!(record.outcome, ReduceOutcome::Segment { .. })
                })
                .map(|(_, _, record)| match &record.outcome {
                    ReduceOutcome::Segment { files, .. } => {
                        files.iter().map(|entry| entry.input_file_id).collect()
                    }
                    ReduceOutcome::Empty { .. } => Vec::new(),
                })
                .expect("the ordinal's record");
            MetaSegmentInput {
                ordinal: *ordinal,
                segment_id: segment_id.clone(),
                object_key: key.clone(),
                length: *length,
                footer_offset: 0,
                footer_len: 0,
                referenced_files: files,
            }
        })
        .collect();
    let mut meta = build_index_meta(
        &plan,
        trained_descriptor,
        meta_routing,
        &[],
        &segments_meta,
        &manifest
            .indexed_files
            .iter()
            .map(|file| (file.input_file_id, file.indexed_row_count))
            .collect::<Vec<_>>(),
        &manifest
            .scan_files
            .iter()
            .map(|file| file.input_file_id)
            .collect::<Vec<_>>(),
    )
    .expect("the publication candidate builds");
    // The footer hints come from the real trailers, not guesses.
    for segment in &mut meta.segments {
        let trailer = state_store
            .read_suffix(&segment.object_key, tarn_index::tidx::TRAILER_LEN)
            .await
            .expect("trailer read");
        let tail = tarn_index::tidx::verify::parse_tail(&trailer, None).expect("trailer parses");
        segment.footer_offset = tail.footer_offset.to_string();
        segment.footer_len = tail.footer_len.to_string();
    }
    validate_index_meta(
        &meta,
        &plan,
        Some((routing.num_clusters, routing.num_segments)),
    )
    .expect("the candidate validates");
    assert_eq!(meta.meta_version, META_SCHEMA_VERSION);
    let meta_bytes =
        tarn_storage::Bytes::from(serde_json::to_vec_pretty(&meta).expect("the candidate encodes"));

    let (verdict, intent) = attempt_publication(&state_store, &plan, meta_bytes.clone())
        .await
        .expect("the publication lands");
    assert_eq!(
        verdict,
        PublicationOutcome::Published { created: true },
        "the first publication creates the meta"
    );
    assert_eq!(intent.condition, PublishCondition::CreateNew);
    let result: PublishResult = serde_json::from_slice(
        &state_store
            .read_plain(&publish_result_key(
                &plan.tenant,
                &plan_index_id,
                &plan.plan_id,
            ))
            .await
            .expect("result read")
            .expect("result record"),
    )
    .expect("the result decodes");
    assert_eq!(result.candidate_crc32c, crc32c(&meta_bytes));

    // Idempotence: a resume re-derives the same candidate and confirms
    // through the current meta without a second write.
    let (verdict, _intent) = attempt_publication(&state_store, &plan, meta_bytes)
        .await
        .expect("the re-publication reconciles");
    assert_eq!(verdict, PublicationOutcome::Published { created: true });
    let intent: PublishIntent = serde_json::from_slice(
        &state_store
            .read_plain(&publish_intent_key(
                &plan.tenant,
                &plan_index_id,
                &plan.plan_id,
            ))
            .await
            .expect("intent read")
            .expect("intent record"),
    )
    .expect("the intent decodes");
    assert_eq!(intent.condition, PublishCondition::CreateNew);
    println!(
        "stage 4 passed in {:.1?}: {audited_rows} rows audited exactly once, index meta published for generation {}",
        started.elapsed(),
        meta.index_generation,
    );

    println!(
        "
ALL CHECKS PASSED"
    );
    if let Ok(dir) = std::env::var("TARN_INDEX_CORRECTNESS_DUMP") {
        dump_artifacts(&state_store, &plan, &training_id, &routing, &dir).await?;
    }
    Ok(())
}

/// Copy every durable object out of the state store into `dir`, then
/// decode one spill part and one segment into a readable structure dump.
/// Gated behind `TARN_INDEX_CORRECTNESS_DUMP=<dir>`; a normal run keeps
/// the ram store transient.
#[allow(clippy::too_many_lines)] // one inspection dump, spelled out once
async fn dump_artifacts(
    store: &ObjectStore,
    plan: &BuildPlanRecord,
    training_id: &str,
    routing: &MapRouting,
    dir: &str,
) -> Result<(), StageStop> {
    // The dump dir holds exactly one run's artifacts: wiping it first
    // keeps a previous run's UUIDs from masquerading as this run's output.
    if std::fs::remove_dir_all(dir).is_ok() {
        println!("(cleared stale dump dir {dir})");
    }
    std::fs::create_dir_all(dir)
        .map_err(|err| StageStop::Failed(format!("dump dir create failed: {err}")))?;
    let staging = format!(
        "{}{}/{}/",
        staging_root(&plan.tenant),
        plan.index_id,
        plan.plan_id
    );
    let mut spill_keys = store
        .list(&staging)
        .await
        .map_err(|err| StageStop::Failed(format!("staging list failed: {err}")))?;
    spill_keys.sort();
    for key in &spill_keys {
        let bytes = store
            .read_plain(key)
            .await
            .map_err(|err| StageStop::Failed(format!("spill read failed: {err}")))?
            .unwrap_or_else(|| panic!("spill `{key}` is missing"));
        let ordinal = key
            .split("seg_")
            .nth(1)
            .and_then(|s| s.split('/').next())
            .unwrap_or("?");
        let tail = key.rsplit('/').next().unwrap_or("part.spill");
        std::fs::write(format!("{dir}/ordinal{ordinal}-{tail}"), &bytes)
            .map_err(|err| StageStop::Failed(format!("spill write failed: {err}")))?;
    }
    let segments_prefix = format!(
        "{}/{}/generations/{}/segments/",
        indexes_prefix(&plan.tenant),
        plan.index_id,
        plan.index_generation
    );
    let mut segment_keys = store
        .list(&segments_prefix)
        .await
        .map_err(|err| StageStop::Failed(format!("segments list failed: {err}")))?;
    segment_keys.sort();
    let mut segment_ordinal_of: Vec<(u32, String)> = Vec::new();
    for key in &segment_keys {
        let bytes = store
            .read_plain(key)
            .await
            .map_err(|err| StageStop::Failed(format!("segment read failed: {err}")))?
            .unwrap_or_else(|| panic!("segment `{key}` is missing"));
        let segment_id = key.rsplit('/').next().unwrap_or("segment.tidx");
        let generation = IndexGeneration::from_uuid(
            uuid::Uuid::parse_str(&plan.index_generation).expect("uuid"),
        );
        let id = SegmentId::from_uuid(
            uuid::Uuid::parse_str(segment_id.trim_end_matches(".tidx")).expect("uuid"),
        );
        let identity = SegmentIdentity {
            file_len: u64::try_from(bytes.len()).expect("len fits u64"),
            index_generation: generation,
            segment_id: id,
        };
        let reader = TidxReader::open(&bytes, &identity, ReadLimits::default())
            .expect("dumped segment validates");
        let ordinal = reader.vector_config().segment_ordinal;
        std::fs::write(format!("{dir}/ordinal{ordinal}-{segment_id}"), &bytes)
            .map_err(|err| StageStop::Failed(format!("segment write failed: {err}")))?;
        segment_ordinal_of.push((ordinal, segment_id.trim_end_matches(".tidx").to_owned()));
    }
    segment_ordinal_of.sort();
    println!(
        "\nDUMP: {} spill parts + {} segments written to {dir}",
        spill_keys.len(),
        segment_keys.len(),
    );

    // Decode one spill part of ordinal 0, byte level up.
    let inspect_spill = spill_keys
        .iter()
        .find(|key| key.contains("seg_0/"))
        .expect("ordinal 0 has spill parts");
    let bytes = store
        .read_plain(inspect_spill)
        .await
        .map_err(|err| StageStop::Failed(format!("spill read failed: {err}")))?
        .expect("the inspected part exists");
    let binding = SpillBinding {
        index_generation: IndexGeneration::from_uuid(
            uuid::Uuid::parse_str(&plan.index_generation).expect("uuid"),
        ),
        training_id: TrainingId::from_uuid(uuid::Uuid::parse_str(training_id).expect("uuid")),
        plan_id: PlanId::from_uuid(uuid::Uuid::parse_str(&plan.plan_id).expect("uuid")),
        target_ordinal: SegmentOrdinal::new(0),
        dimension: DIMENSION,
        num_clusters: routing.num_clusters,
        num_segments: routing.num_segments,
    };
    let reader = SpillReader::open(&bytes, &binding, &SpillLimits::default())
        .expect("the inspected part validates");
    let id = reader.identity();
    println!(
        "\n--- spill part `{}` ({} bytes) ---",
        inspect_spill.rsplit('/').next().unwrap_or("?"),
        bytes.len()
    );
    println!(
        "header: task {} attempt {} target ordinal {} | D={}, K={}, S={}",
        id.task_id,
        id.attempt_id,
        id.target_ordinal.get(),
        id.dimension,
        id.num_clusters,
        id.num_segments,
    );
    println!(
        "input files: {}",
        reader
            .input_files()
            .iter()
            .map(|f| format!("{}={}", f.id.get(), f.identity))
            .collect::<Vec<_>>()
            .join(", "),
    );
    println!(
        "trailer: {} records x {} B/record (CRC32C-protected), first rows:",
        reader.record_count(),
        record_len(DIMENSION),
    );
    for record in reader.records().take(5) {
        println!(
            "  cluster {:>2} file {} row {:>4} bias {:>9.3} multiplier {:>8.3} code[0..6]={:02x?}",
            record.global_cluster_id.get(),
            record.input_file_id.get(),
            record.physical_row_offset.get(),
            record.bias,
            record.multiplier,
            &record.code[..6.min(record.code.len())],
        );
    }

    // Decode the ordinal-0 segment: byte envelope, section catalog, then
    // the semantic view through the validating reader.
    let segment_id = segment_ordinal_of
        .iter()
        .find(|(ordinal, _)| *ordinal == 0)
        .map(|(_, id)| id.clone())
        .expect("ordinal 0 has a segment");
    let bytes = store
        .read_plain(&segment_object_key(
            &plan.tenant,
            &plan.index_id,
            &plan.index_generation,
            &segment_id,
        ))
        .await
        .map_err(|err| StageStop::Failed(format!("segment read failed: {err}")))?
        .expect("the inspected segment exists");
    let trailer =
        &bytes[bytes.len() - usize::try_from(TRAILER_LEN).expect("trailer len fits usize")..];
    let tail = parse_tail(
        trailer,
        Some(u64::try_from(bytes.len()).expect("len fits u64")),
    )
    .expect("trailer parses");
    let footer = &bytes[usize::try_from(tail.footer_offset).expect("offset fits usize")
        ..usize::try_from(tail.footer_offset + tail.footer_len).expect("end fits usize")];
    let catalog = parse_footer(footer, tail.footer_offset).expect("footer parses");
    println!("\n--- segment `{segment_id}` ({} bytes) ---", bytes.len());
    println!(
        "prefix: {:?} | trailer @{}: footer_offset={} footer_len={} footer_crc={:#010x}",
        String::from_utf8_lossy(&bytes[..4.min(bytes.len())]),
        bytes.len() - usize::try_from(TRAILER_LEN).expect("trailer len fits usize"),
        tail.footer_offset,
        tail.footer_len,
        tail.footer_crc32c,
    );
    println!(
        "footer: generation {} segment {}",
        catalog.index_generation.as_uuid(),
        catalog.segment_id.as_uuid()
    );
    println!("sections (offset / payload_len / items):");
    for section in &catalog.sections {
        println!(
            "  {:<17} @{:<8} len {:>7} items {}",
            section_name(section.kind_code),
            section.offset,
            section.payload_len,
            section.item_count,
        );
    }
    let generation =
        IndexGeneration::from_uuid(uuid::Uuid::parse_str(&plan.index_generation).expect("uuid"));
    let id = SegmentId::from_uuid(
        uuid::Uuid::parse_str(segment_id.trim_end_matches(".tidx")).expect("uuid"),
    );
    let identity = SegmentIdentity {
        file_len: u64::try_from(bytes.len()).expect("len fits u64"),
        index_generation: generation,
        segment_id: id,
    };
    let reader = TidxReader::open(&bytes, &identity, ReadLimits::default()).expect("segment opens");
    let config = reader.vector_config();
    println!(
        "vector config: total_vectors={} dimension={} field_id={} transform={:?}",
        config.total_vectors, config.dimension, config.vector_field_id, config.transform_kind,
    );
    println!(
        "file manifest: {}",
        reader
            .file_manifest()
            .iter()
            .map(|f| f.uri.rsplit('/').next().unwrap_or(f.uri.as_str()))
            .collect::<Vec<_>>()
            .join(", "),
    );
    println!("cluster directory (local ordinal -> global, vectors, chunks):");
    for (local, entry) in reader.cluster_directory().iter().enumerate() {
        println!(
            "  local {local}: global {} vectors {} chunks {} (first chunk {})",
            entry.global_cluster_id.get(),
            entry.vector_count,
            entry.chunk_count,
            entry.first_chunk_id.get(),
        );
    }
    let chunks = reader.chunk_directory();
    println!("chunk directory: {} chunks; first 6:", chunks.len());
    for entry in chunks.iter().take(6) {
        println!(
            "  chunk {:>3}: cluster {} rows {} @{} payload {} B",
            entry.chunk_id.get(),
            entry.cluster_id.get(),
            entry.row_count,
            entry.offset,
            entry.payload_len,
        );
    }
    let first = reader.read_chunk(ChunkId::new(0)).expect("chunk 0 decodes");
    println!(
        "chunk 0 decode: cluster {} row_start {} rows {}",
        first.cluster_id.get(),
        first.cluster_row_start,
        first.row_count,
    );
    let code_len = (DIMENSION as usize).div_ceil(8);
    for (row, (file_id, offset)) in first.locators.iter().enumerate().take(4) {
        let code = &first.codes[row * code_len..row * code_len + 6];
        println!(
            "  row {row}: file {} offset {:>4} bias {:>9.3} mult {:>8.3} code[0..6]={:02x?}",
            file_id.get(),
            offset.get(),
            first.bias[row],
            first.multiplier[row],
            code,
        );
    }
    Ok(())
}

/// Map a footer kind code onto this release's section vocabulary.
fn section_name(kind_code: u16) -> &'static str {
    match kind_code {
        x if x == SectionKind::VectorConfig.code() => "VectorConfig",
        x if x == SectionKind::FileManifest.code() => "FileManifest",
        x if x == SectionKind::ClusterDirectory.code() => "ClusterDirectory",
        x if x == SectionKind::ChunkDirectory.code() => "ChunkDirectory",
        _ => "unknown",
    }
}

/// Widen a `usize` row count into `i64` for the fixture id column.
fn fit_i64(value: usize) -> i64 {
    i64::try_from(value).expect("count fits i64")
}
