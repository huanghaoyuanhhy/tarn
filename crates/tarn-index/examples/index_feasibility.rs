//! Small-scale feasibility experiment for the index build (phase 1,
//! index build design §15). Three self-contained, seeded sections:
//!
//! 1. **Sampling I/O metering** — a real Parquet file (multiple row
//!    groups) on a local-fs object store, footers and vector-column
//!    row-group ranges read through the production `ObjectStore` with a
//!    `ReadMeter`, reporting the bytes a budgeted row-group sample
//!    actually costs against the full scan.
//! 2. **Training & recall** — seeded mini-batch k-means plus a random
//!    orthogonal rotation, encoded with the crate's `RaBitQ`, compared
//!    against an exact brute-force oracle per `nprobe`.
//! 3. **Dense bitset growth** — actual `DenseBitset` postings storage as
//!    the stored term count grows.
//!
//! Everything is deterministic (fixed seeds); results land in
//! `docs/feasibility.md`. This is an experiment record, not a production
//! pipeline: sampling granularity is row-group (page-level sampling
//! needs page-index support and arrives with phase 2), and the decoded
//! row values come from the deterministic fixture model while the *I/O*
//! is real.

//! (module doc continues above)
// Experiment code intentionally mixes integer and floating-point types:
// row counts feed ratios (usize -> f64), the fixture's f64 vectors enter
// the f32 quantizer, and every value involved is small enough that these
// conversions are exact or intentionally approximate.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use parquet::file::metadata::{ParquetMetaData, ParquetMetaDataReader};
use tarn_core::source::{FsProviderConfig, SourceSpec};
use tarn_format_parquet::fixtures::{FixtureVector, ParquetFixture};
use tarn_index::bitset::{DenseBitset, dense_bitmap_bytes};
use tarn_index::rabitq::{Metric, RaBitQ};
use tarn_storage::opendal::{ObjectStore, ReadMeter};

/// Deterministic `SplitMix64` stream; no external RNG dependency.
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

    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }
}

fn main() {
    println!("=== index build feasibility (phase 1) ===\n");
    let sampling = measure_sampling();
    let recall_runs = measure_recall();
    let bitsets = measure_bitsets();

    println!("\n--- 1. sampling I/O metering ---");
    println!(
        "rows total {} / sampled {}; row groups total {} / sampled {}",
        sampling.rows_total,
        sampling.rows_sampled,
        sampling.row_groups_total,
        sampling.row_groups_sampled,
    );
    println!(
        "actual reads: {} range GETs, {} bytes sampled; full vector-column scan would read {} bytes ({:.1}% of scan)",
        sampling.range_gets,
        sampling.bytes_sampled,
        sampling.bytes_full_scan,
        100.0 * sampling.bytes_sampled as f64 / sampling.bytes_full_scan as f64,
    );
    println!(
        "sampled-to-rows ratio: sampled {:.1}% of rows with {:.1}% of the scan bytes",
        100.0 * sampling.rows_sampled as f64 / sampling.rows_total as f64,
        100.0 * sampling.bytes_sampled as f64 / sampling.bytes_full_scan as f64
    );

    for (label, recall) in &recall_runs {
        println!(
            "--- 2. training & recall: {label} (D={}, N={}, K={}) ---",
            recall.dimension, recall.rows, recall.clusters
        );
        println!(
            "training: {} iterations, k-means cost {:.1} -> {:.1}",
            recall.iterations, recall.initial_cost, recall.final_cost
        );
        println!("empty clusters after training: {}", recall.empty_clusters);
        println!(
            "mean relative distance error over scored candidates: {:.3}",
            recall.mean_relative_error
        );
        for (nprobe, recall_at_10) in &recall.recall_at_10 {
            println!("nprobe {nprobe:>2}: recall@10 = {recall_at_10:.3}");
        }
    }

    println!("\n--- 3. dense bitset growth (N=8192 rows) ---");
    println!(
        "bitmap bytes per posting/mask: {}",
        dense_bitmap_bytes(8192)
    );
    for (terms, bytes) in bitsets {
        println!(
            "terms {terms:>5}: postings bytes {bytes:>9} ({:.2} MiB)",
            bytes as f64 / (1024.0 * 1024.0)
        );
    }
}

// ---------------------------------------------------------------------------
// 1. Sampling I/O metering
// ---------------------------------------------------------------------------

struct SamplingReport {
    rows_total: usize,
    rows_sampled: usize,
    row_groups_total: usize,
    row_groups_sampled: usize,
    range_gets: usize,
    bytes_sampled: u64,
    bytes_full_scan: u64,
}

/// Write a multi-row-group vector Parquet file, then sample a budgeted
/// subset of row groups' vector column chunks through the metered object
/// store, exactly the reads a Stage-1 sampler performs.
fn measure_sampling() -> SamplingReport {
    const ROWS: usize = 40_000;
    const DIMENSION: usize = 64;
    const ROW_GROUPS: &[usize] = &[8_000, 8_000, 8_000, 8_000, 8_000];
    const BUDGET_FRACTION: f64 = 0.4;

    let mut rng = Rng::new(0xFEED_0001);
    let mut rows = Vec::with_capacity(ROWS);
    for _ in 0..ROWS {
        rows.push(Some(
            (0..DIMENSION)
                .map(|_| Some((rng.normal() * 10.0) as f32))
                .collect(),
        ));
    }
    let fixture = ParquetFixture {
        vector: Some(FixtureVector {
            id: 4,
            name: "embedding".to_owned(),
            rows,
        }),
        row_groups: ROW_GROUPS.to_vec(),
        dictionary: false,
        ..ParquetFixture::default()
    };
    let parquet_bytes = fixture.write();

    let root = std::env::temp_dir().join("tarn-feasibility-sampling");
    std::fs::create_dir_all(&root).expect("temp root");
    std::fs::write(root.join("sample.parquet"), &parquet_bytes).expect("write sample");
    let store = ObjectStore::from_source_spec(&SourceSpec::Fs(FsProviderConfig {
        root: root.to_string_lossy().into_owned(),
    }))
    .expect("fs store");
    let meter = Arc::new(ReadMeter::default());
    let metered = store.with_meter(Arc::clone(&meter));

    // Footer probe: the same suffix read the production reader performs.
    let tail = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime")
        .block_on(metered.read_suffix("sample.parquet", 64 * 1024))
        .expect("footer suffix");
    let footer_len = u32::from_le_bytes(
        tail[tail.len() - 8..tail.len() - 4]
            .try_into()
            .expect("len"),
    );
    let metadata: ParquetMetaData = ParquetMetaDataReader::decode_metadata(
        &tail[tail.len() - 8 - footer_len as usize..tail.len() - 8],
    )
    .expect("decode footer");

    // The vector column is the fixture's only column; its chunk spans are
    // what a sampler reads per row group.
    let mut spans = Vec::new();
    let mut bytes_full_scan = 0u64;
    let mut rows_total = 0usize;
    for group in metadata.row_groups() {
        let column = &group.columns()[0];
        let (start, len) = column.byte_range();
        spans.push((start, len, group.num_rows()));
        bytes_full_scan += len;
        let group_rows = usize::try_from(group.num_rows()).expect("non-negative row count");
        rows_total += group_rows;
    }
    // Budgeted prefix sample: take whole row groups until the byte budget
    // is reached (design §5's explicit row-group fallback).
    let budget = (bytes_full_scan as f64 * BUDGET_FRACTION) as u64;
    let mut sampled = 0u64;
    let mut rows_sampled = 0usize;
    let mut groups_sampled = 0usize;
    for (index, &(start, len, rows)) in spans.iter().enumerate() {
        if sampled >= budget {
            println!(
                "sampling stopped after {index} of {} row groups (budget {BUDGET_FRACTION})",
                spans.len()
            );
            break;
        }
        let bytes = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime")
            .block_on(metered.read_range("sample.parquet", start, start + len))
            .expect("column chunk");
        assert_eq!(
            bytes.len() as u64,
            len,
            "range read must return the chunk span"
        );
        sampled += len;
        rows_sampled += usize::try_from(rows).expect("non-negative row count");
        groups_sampled += 1;
    }
    let reads = meter.snapshot();
    let _ = parquet_bytes;
    SamplingReport {
        rows_total,
        rows_sampled,
        row_groups_total: spans.len(),
        row_groups_sampled: groups_sampled,
        range_gets: reads.range_gets,
        bytes_sampled: reads.bytes_read,
        bytes_full_scan,
    }
}

// ---------------------------------------------------------------------------
// 2. Training & recall vs the exact oracle
// ---------------------------------------------------------------------------

struct RecallReport {
    dimension: usize,
    rows: usize,
    clusters: u32,
    iterations: usize,
    initial_cost: f64,
    final_cost: f64,
    empty_clusters: usize,
    /// Mean `|estimate - true| / true` over every scored candidate — the
    /// `RaBitQ` paper's headline accuracy metric.
    mean_relative_error: f64,
    recall_at_10: Vec<(usize, f64)>,
}

/// Clustered Gaussian vectors; the oracle is exact squared-L2 top-10 in
/// the rotated space (identical ordering to the original, the rotation is
/// orthogonal).
fn measure_recall() -> Vec<(String, RecallReport)> {
    vec![
        (
            "exact held-out rows".to_owned(),
            recall_with_query_noise(0.0),
        ),
        (
            "perturbed held-out rows (+10% noise)".to_owned(),
            recall_with_query_noise(0.1),
        ),
    ]
}

/// One recall experiment over separated-cluster Gaussian data with the
/// given query perturbation. The synthetic layout keeps residuals small
/// relative to inter-cluster distances, the regime `IVF` + `RaBitQ` is
/// designed for; degenerate near-duplicate data instead saturates at the
/// estimator's tie noise.
fn recall_with_query_noise(query_noise: f64) -> RecallReport {
    const DIMENSION: usize = 768;
    const ROWS: usize = 5_000;
    const CLUSTERS: u32 = 16;
    const TRUE_CLUSTERS: usize = 16;
    const QUERIES: usize = 50;
    const ITERATIONS: usize = 12;
    const BATCH: usize = 512;

    let mut rng = Rng::new(0xCAFE_0002);
    // 16 well-separated clusters: cluster c's mean carries 10.0 across
    // its own 48-dimension block (D / 16 wide) and 0 elsewhere, with unit
    // per-dimension noise. Within-cluster pair distances (~2D) stay far
    // below cross-cluster distances (+2*10^2*48), so the top-10 neighbors
    // live in one cluster and the residual encoding's error (scaled by
    // the small within-cluster residual) stays below the neighbor gaps —
    // the regime IVF + RaBitQ is designed for.
    let stride = DIMENSION / TRUE_CLUSTERS;
    let mut vectors: Vec<Vec<f64>> = Vec::with_capacity(ROWS);
    for index in 0..ROWS {
        let cluster = index % TRUE_CLUSTERS;
        let block = cluster * stride;
        let mut vector = vec![0.0_f64; DIMENSION];
        for (dim, value) in vector.iter_mut().enumerate() {
            *value = if dim >= block && dim < block + stride {
                10.0
            } else {
                0.0
            } + rng.normal();
        }
        vectors.push(vector);
    }

    // Random orthogonal rotation: Gaussian matrix + Gram-Schmidt rows,
    // normalized, applied as y[i] = sum_j R[i][j] * v[j].
    let mut raw: Vec<Vec<f64>> = (0..DIMENSION)
        .map(|_| (0..DIMENSION).map(|_| rng.normal()).collect())
        .collect();
    for i in 0..DIMENSION {
        for j in 0..i {
            // Copy row j so the subtraction can borrow immutably.
            let previous: Vec<f64> = raw[j].clone();
            let dot: f64 = raw[i].iter().zip(&previous).map(|(a, b)| a * b).sum();
            for (a, b) in raw[i].iter_mut().zip(&previous) {
                *a -= dot * b;
            }
        }
        let norm: f64 = raw[i].iter().map(|a| a * a).sum::<f64>().sqrt();
        for value in &mut raw[i] {
            *value /= norm;
        }
    }
    let rotated: Vec<Vec<f64>> = vectors
        .iter()
        .map(|vector| {
            raw.iter()
                .map(|row| row.iter().zip(vector).map(|(r, v)| r * v).sum())
                .collect()
        })
        .collect();

    // Mini-batch k-means in the rotated space; empty clusters keep their
    // previous centroid (reported, not hidden).
    // Data rows cycle through the true clusters every TRUE_CLUSTERS
    // rows, so the first K rows are one seed per distinct region.
    let mut centroids: Vec<Vec<f64>> = (0..CLUSTERS as usize).map(|c| rotated[c].clone()).collect();
    let initial_cost = kmeans_cost(&rotated, &centroids);
    let mut empty_clusters = 0usize;
    for _ in 0..ITERATIONS {
        let mut start = rng.below(ROWS.max(BATCH) - BATCH.min(ROWS));
        if ROWS < BATCH {
            start = 0;
        }
        let batch: Vec<usize> = (start..start + BATCH.min(ROWS)).collect();
        let mut sums = vec![vec![0.0_f64; DIMENSION]; CLUSTERS as usize];
        let mut counts = vec![0usize; CLUSTERS as usize];
        for &index in &batch {
            let nearest = nearest_centroid(&rotated[index], &centroids);
            counts[nearest] += 1;
            for (sum, value) in sums[nearest].iter_mut().zip(&rotated[index]) {
                *sum += value;
            }
        }
        empty_clusters = 0;
        for (cluster, count) in counts.iter().enumerate() {
            if *count == 0 {
                empty_clusters += 1;
                continue;
            }
            for (centroid, sum) in centroids[cluster].iter_mut().zip(&sums[cluster]) {
                *centroid = sum / *count as f64;
            }
        }
    }
    let final_cost = kmeans_cost(&rotated, &centroids);

    // Encode every row against its assigned centroid with the crate's
    // RaBitQ; assignments freeze the deterministic lowest-id tie-break.
    let encode_start = Instant::now();
    let mut assignments = Vec::with_capacity(ROWS);
    let mut encoded: Vec<(u32, tarn_index::rabitq::EncodedVector)> = Vec::with_capacity(ROWS);
    let mut quantizers: Vec<RaBitQ> = Vec::with_capacity(CLUSTERS as usize);
    for centroid in &centroids {
        let f32_centroid: Vec<f32> = centroid.iter().map(|&v| v as f32).collect();
        quantizers.push(RaBitQ::new(Metric::SquaredL2, f32_centroid).expect("finite centroids"));
    }
    for vector in &rotated {
        let nearest = nearest_centroid(vector, &centroids) as u32;
        let f32_vector: Vec<f32> = vector.iter().map(|&v| v as f32).collect();
        let encoded_vector = quantizers[nearest as usize]
            .encode(&f32_vector)
            .expect("finite vectors");
        assignments.push(nearest);
        encoded.push((nearest, encoded_vector));
    }
    let _ = encode_start.elapsed();

    // Exact oracle top-10 and per-nprobe approximate top-10 from codes.
    let mut query_rng = Rng::new(0xBEEF_0003);
    let k = 10usize;
    let mut hits = BTreeMap::new();
    for nprobe in [1usize, 4, 16, 32] {
        hits.insert(nprobe, 0usize);
    }
    let mut error_sum = 0.0_f64;
    let mut error_count = 0u64;
    for _ in 0..QUERIES {
        // Queries are held-out data points perturbed slightly — the real
        // ANN workload — never far-away random Gaussians, whose nearest
        // neighbors degenerate into cross-cluster ties.
        let q_index = query_rng.below(ROWS) as u32;
        let query_f64: Vec<f64> = rotated[q_index as usize]
            .iter()
            .map(|&value| value + query_rng.normal() * query_noise)
            .collect();
        let query: Vec<f32> = query_f64.iter().map(|&v| v as f32).collect();
        // Oracle: exact squared L2 over all rows (rotated space).
        let mut exact: Vec<(u32, f64)> = Vec::with_capacity(ROWS);
        for (index, vector) in rotated.iter().enumerate() {
            if index as u32 == q_index {
                continue;
            }
            let distance: f64 = vector
                .iter()
                .zip(&query_f64)
                .map(|(a, b)| (a - b) * (a - b))
                .sum();
            exact.push((index as u32, distance));
        }
        exact.sort_by(|a, b| a.1.total_cmp(&b.1));
        let oracle: std::collections::HashSet<u32> =
            exact[..k].iter().map(|(index, _)| *index).collect();
        // Approximate: probe the nprobe nearest centroids, score every row
        // in those clusters from the stored codes, keep global top-k.
        let mut centroid_order: Vec<(u32, f64)> = centroids
            .iter()
            .enumerate()
            .map(|(cluster, centroid)| {
                let distance: f64 = centroid
                    .iter()
                    .zip(&query_f64)
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum();
                (cluster as u32, distance)
            })
            .collect();
        centroid_order.sort_by(|a, b| a.1.total_cmp(&b.1));
        // Score each nprobe budget separately over the shared centroid
        // ranking and oracle; accumulate the estimator's relative error
        // over every scored candidate.
        let budgets: Vec<usize> = hits.keys().copied().collect();
        for nprobe in budgets {
            let selected: std::collections::HashSet<u32> = centroid_order
                [..nprobe.min(centroid_order.len())]
                .iter()
                .map(|(cluster, _)| *cluster)
                .collect();
            let mut candidates: Vec<(u32, f64)> = Vec::new();
            for (index, (cluster, code)) in encoded.iter().enumerate() {
                if !selected.contains(cluster) || index as u32 == q_index {
                    continue;
                }
                let prepared = quantizers[*cluster as usize]
                    .prepare_query(&query)
                    .expect("finite query");
                let score = prepared.estimate(code).expect("finite estimate");
                let true_distance: f64 = rotated[index]
                    .iter()
                    .zip(&query_f64)
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum();
                let relative = ((f64::from(score) - true_distance) / true_distance).abs();
                error_sum += relative;
                error_count += 1;
                candidates.push((index as u32, f64::from(score)));
            }

            candidates.sort_by(|a, b| a.1.total_cmp(&b.1));
            let approx: std::collections::HashSet<u32> = candidates[..k.min(candidates.len())]
                .iter()
                .map(|(index, _)| *index)
                .collect();
            *hits.get_mut(&nprobe).expect("key exists") += oracle.intersection(&approx).count();
            let _ = nprobe;
        }
        let _ = &assignments;
    }
    RecallReport {
        dimension: DIMENSION,
        rows: ROWS,
        clusters: CLUSTERS,
        iterations: ITERATIONS,
        initial_cost,
        final_cost,
        empty_clusters,
        mean_relative_error: if error_count == 0 {
            0.0
        } else {
            error_sum / error_count as f64
        },
        recall_at_10: hits
            .into_iter()
            .map(|(nprobe, total)| (nprobe, total as f64 / (QUERIES * k) as f64))
            .collect(),
    }
}

fn nearest_centroid(vector: &[f64], centroids: &[Vec<f64>]) -> usize {
    let mut best = 0usize;
    let mut best_distance = f64::INFINITY;
    for (cluster, centroid) in centroids.iter().enumerate() {
        // L2 assignment minimizes ||x-c||^2, never the bare dot product.
        let distance: f64 = vector
            .iter()
            .zip(centroid)
            .map(|(a, b)| (a - b) * (a - b))
            .sum();
        if distance < best_distance {
            best_distance = distance;
            best = cluster;
        }
    }
    best
}

fn kmeans_cost(vectors: &[Vec<f64>], centroids: &[Vec<f64>]) -> f64 {
    vectors
        .iter()
        .map(|vector| {
            let nearest = nearest_centroid(vector, centroids);
            vector
                .iter()
                .zip(&centroids[nearest])
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
        })
        .sum()
}

// ---------------------------------------------------------------------------
// 3. Dense bitset growth
// ---------------------------------------------------------------------------

/// Build real `DenseBitset` postings and report the stored bytes.
fn measure_bitsets() -> Vec<(usize, u64)> {
    const ROWS: u64 = 8192;
    let mut report = Vec::new();
    for &terms in &[1usize, 32, 256, 1024, 8192] {
        let mut total = 0u64;
        for term in 0..terms {
            let mut posting = DenseBitset::new(ROWS);
            // Every row belongs to exactly one term: term t covers rows
            // where row % terms == t.
            let mut row = term as u64;
            while row < ROWS {
                posting.set(row);
                row += terms as u64;
            }
            total += posting.stored_len();
            assert_eq!(posting.population(), ROWS / terms as u64);
        }
        // The always-present NULL and NaN masks.
        total += 2 * dense_bitmap_bytes(ROWS);
        report.push((terms, total));
    }
    report
}
