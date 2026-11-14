//! Deterministic training: seeded rotation plus Lloyds k-means, frozen
//! into the `tarn-index` training artifact (index build design §6).
//!
//! The trainer is the first *real* implementation behind §6's contract, so
//! every choice below is recorded where the record can verify it (the
//! artifact's diagnostics JSON) and in the design document:
//!
//! - **Trainer** `LLOYDS_V1`: full-batch Lloyds k-means, at most
//!   [`TRAINER_ITERATIONS`] iterations, seeded distinct random init from
//!   the sample, metric-specific assignment with the lowest-cluster-id
//!   tie-break (`AssignmentRule::LowestClusterId`). Empty clusters are
//!   refilled after every mean update the way FAISS does it: the largest
//!   cluster is split in two by copying its centroid and perturbing the
//!   pair symmetrically, so the next assignment sees two distinct
//!   centroids; a cluster no donor can spare (fewer than two points) keeps
//!   its previous centroid, so empty clusters remain legal. Dot products
//!   are summed in eight independent `f64` lanes instead of one ascending
//!   chain, which is the shape the backend can vectorize without a
//!   `target_feature` gate (see [`dot`]).
//! - **Metric conventions**: L2 assigns by minimizing `||x-c||²`
//!   (equivalently maximizing `2·dot(x,c) − ||c||²` — never a plain dot);
//!   plain IP assigns by maximizing `dot(x,c)` and keeps vector norms;
//!   cosine unit-normalizes every vector *before* the rotation and trains
//!   as IP over unit vectors (`Normalization::UnitL2`). Zero-norm vectors
//!   cannot be normalized: they are excluded as unencodable and counted.
//! - **Rotation** `GAUSS_GRAM_SCHMIDT_V1`: a seeded `f64` Gaussian matrix
//!   orthonormalized by Gram–Schmidt, stored row-major as `f32`
//!   (`TransformKind::DenseF32RowMajor`), applied as
//!   `y[i] = Σ_j R[i][j]·v[j]` — the artifact's own convention.
//! - **Actual `K`/`S`**: the §4.2 rule on an insufficient accepted sample —
//!   `K = min(plan K, floor_power_of_two(sample))`, `S = min(plan S, K)`.
//!   The immutable plan is never rewritten; the completion record carries
//!   the actual routing and the finalized-plan object Map consumes is a
//!   later stage's artifact.
//!
//! All accumulation runs in `f64`; only stored parameters are narrowed to
//! `f32`. Dot products are summed in a fixed number of independent `f64`
//! lanes rather than one ascending chain, so the backend may pick any packed
//! width while the lane fold order stays a source-level constant: the same
//! sample and seed produce byte-identical artifacts on every target.
//!
//! Training is observable while it runs and after it is frozen. Every
//! Lloyds iteration reports its convergence telemetry through `tracing`
//! (changed rows, the metric's objective, empty clusters, splits, centroid
//! movement), and the run's final summary — converged or capped, the last
//! objective, and the cluster-size distribution — is frozen into the
//! artifact's diagnostics JSON, so an operator can judge parameter quality
//! without re-deriving it from the centroids.

use tarn_core::mount::DistanceMetric;
use tarn_index::config::{
    AssignmentRule, Metric as IndexMetric, Normalization, SelectionRule, TransformKind,
    ZeroVectorPolicy,
};
use tarn_index::identity::{IndexGeneration, TrainingId};
pub use tarn_index::preprocess::rotate;
use tarn_index::preprocess::{Unencodable, dot, preprocess};
use tarn_index::training::{Training, TrainingSpec};

use crate::rng::SplitMix64;
use crate::sampling::SampleOutcome;

/// The trainer implementation this module freezes, recorded in diagnostics.
pub const TRAINER_ALGORITHM: &str = "LLOYDS_V1";
/// The empty-cluster policy this module freezes, recorded in diagnostics.
pub const EMPTY_CLUSTER_POLICY: &str = "FAISS_SPLIT_V1";
/// The rotation implementation this module freezes, recorded in diagnostics.
pub const ROTATION_ALGORITHM: &str = "GAUSS_GRAM_SCHMIDT_V1";
/// Full-batch Lloyds iteration cap. Iterating to convergence is bounded by
/// this constant so build time stays predictable.
pub const TRAINER_ITERATIONS: u32 = 10;

/// A completed training run: the frozen artifact bytes plus everything the
/// completion record must carry.
#[derive(Clone, Debug)]
pub struct TrainedParameters {
    pub training_id: TrainingId,
    /// The artifact's canonical bytes (`Training::write`).
    pub artifact: Vec<u8>,
    /// CRC32C over the artifact bytes — the same value the artifact's
    /// trailer carries, recorded in the completion record.
    pub artifact_crc32c: u32,
    pub actual_clusters: u32,
    pub actual_segments: u32,
    pub diagnostics: String,
}

/// Training failures. Every variant is a retryable attempt failure: the
/// pinned inputs and budgets, not identity, decide them.
#[derive(Debug, thiserror::Error)]
pub enum TrainError {
    #[error("training rejected the sample: {0}")]
    Sample(String),
    #[error("training arithmetic overflow: {0}")]
    Overflow(String),
    #[error("the training artifact was rejected: {0}")]
    Artifact(String),
}

/// Highest power of two `<= n`; `n >= 1` by contract, result `>= 1`.
#[must_use]
pub fn floor_power_of_two(n: u64) -> u64 {
    debug_assert!(n >= 1, "floor_power_of_two needs a positive input");
    // n >= 1 pins the leading-zero count at <= 63, so the shift never
    // overflows.
    1u64 << n.ilog2()
}

/// Train on the sample and freeze the parameters. The sample must carry at
/// least one usable vector; the caller handles the empty-sample outcomes.
///
/// # Errors
/// [`TrainError::Sample`] when the sample cannot support any clustering
/// under the plan's metric, [`TrainError::Overflow`] for dimension
/// arithmetic, and [`TrainError::Artifact`] when the frozen artifact
/// violates the format's own validation (a bug, not an input property).
#[allow(clippy::too_many_lines)] // one frozen-parameter assembly, spelled out once
pub fn train(
    plan: &crate::plan::BuildPlanRecord,
    sample: &SampleOutcome,
) -> Result<TrainedParameters, TrainError> {
    let dimension = usize::try_from(plan.dimension)
        .map_err(|_| TrainError::Overflow("dimension exceeds the platform".to_owned()))?;
    let seed = plan.config.training_seed;
    let (metric, normalization) = match plan.metric {
        DistanceMetric::L2 => (IndexMetric::SquaredL2, Normalization::None),
        DistanceMetric::Cosine => (IndexMetric::InnerProduct, Normalization::UnitL2),
        DistanceMetric::Ip => (IndexMetric::InnerProduct, Normalization::None),
    };
    let (usable, unencodable) = preprocess_sample(normalization, sample)?;

    // Actual K/S per §4.2: the sample caps the cluster count, never below 1.
    let sample_len = u64::try_from(usable.len())
        .map_err(|_| TrainError::Overflow("sample rows exceed u64".to_owned()))?;
    let actual_clusters = u64::from(plan.routing.num_clusters)
        .min(floor_power_of_two(sample_len))
        .min(u64::from(u32::MAX));
    let actual_clusters =
        u32::try_from(actual_clusters).map_err(|_| TrainError::Overflow("K".to_owned()))?;
    let actual_segments = plan.routing.num_segments.min(actual_clusters);

    let started = std::time::Instant::now();
    tracing::info!(
        plan = %plan.plan_id,
        dimension,
        sample_rows = usable.len(),
        clusters = actual_clusters,
        segments = actual_segments,
        metric = ?plan.metric,
        seed,
        iteration_cap = TRAINER_ITERATIONS,
        "lloyds training started"
    );
    let rotation = seeded_rotation(seed, dimension);
    let rotated: Vec<Vec<f32>> = usable
        .iter()
        .map(|vector| rotate(&rotation, vector, dimension))
        .collect();
    let LloydsOutcome {
        centroids,
        iterations,
        empty_cluster_splits,
        converged,
        objective,
        changed_rows,
        cluster_sizes,
    } = lloyds(&plan.plan_id, &rotated, actual_clusters, seed, metric);
    let clusters_usize =
        usize::try_from(actual_clusters).map_err(|_| TrainError::Overflow("K".to_owned()))?;
    let centroid_count = clusters_usize
        .checked_mul(dimension)
        .ok_or_else(|| TrainError::Overflow("K*D".to_owned()))?;
    if centroids.len() != centroid_count {
        return Err(TrainError::Overflow(
            "centroid table does not match K*D".to_owned(),
        ));
    }

    let diagnostics = serde_json::json!({
        "trainer": TRAINER_ALGORITHM,
        "rotation": ROTATION_ALGORITHM,
        "seed": seed,
        "iterations": iterations,
        "converged": converged,
        "objective_kind": objective_kind(metric),
        "final_objective": objective,
        "final_changed_rows": changed_rows,
        "cluster_sizes": cluster_size_summary(&cluster_sizes),
        "metric": match plan.metric {
            DistanceMetric::L2 => "squared_l2",
            DistanceMetric::Cosine => "cosine_as_ip_unit_l2",
            DistanceMetric::Ip => "inner_product",
        },
        "normalization": match normalization {
            Normalization::None => "none",
            Normalization::UnitL2 => "unit_l2",
        },
        "assignment_rule": "lowest_cluster_id",
        "empty_cluster_policy": EMPTY_CLUSTER_POLICY,
        "empty_cluster_splits": empty_cluster_splits,
        "sample_rows": sample.vectors.len(),
        "sample_rows_preprocessing_excluded": unencodable,
        "actual_clusters": actual_clusters,
        "actual_segments": actual_segments,
        "sampling": serde_json::from_str::<serde_json::Value>(&sample.provenance)
            .unwrap_or(serde_json::Value::Null),
    })
    .to_string();

    let generation = uuid::Uuid::parse_str(&plan.index_generation)
        .map_err(|_| TrainError::Sample("plan index_generation is not a UUID".to_owned()))?;
    let spec = TrainingSpec {
        index_generation: IndexGeneration::from_uuid(generation),
        training_id: TrainingId::generate(),
        vector_field_id: plan.vector_field_id.0,
        dimension: plan.dimension,
        num_clusters: actual_clusters,
        metric,
        normalization,
        zero_vector_policy: ZeroVectorPolicy::RawScanFallback,
        assignment_rule: AssignmentRule::LowestClusterId,
        selection_rule: SelectionRule::MetricSpecificV1,
        transform_kind: TransformKind::DenseF32RowMajor,
        diagnostics,
        rotation,
        centroids,
    };
    let artifact = Training::new(spec).map_err(|err| TrainError::Artifact(err.to_string()))?;
    let bytes = artifact
        .write()
        .map_err(|err| TrainError::Artifact(err.to_string()))?;
    let crc32c = tarn_index::crc32c::crc32c(&bytes);
    tracing::info!(
        plan = %plan.plan_id,
        training_id = %artifact.training_id(),
        artifact_bytes = bytes.len(),
        iterations,
        converged,
        empty_cluster_splits,
        final_objective = objective,
        objective_kind = %objective_kind(metric),
        elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        "training artifacts frozen"
    );
    Ok(TrainedParameters {
        training_id: artifact.training_id(),
        artifact: bytes,
        artifact_crc32c: crc32c,
        actual_clusters,
        actual_segments,
        diagnostics: artifact.diagnostics().to_owned(),
    })
}

/// Metric preprocessing before the rotation (design §6): cosine
/// unit-normalizes every vector in `f64`; zero-norm vectors cannot be
/// normalized and leave the sample as unencodable.
///
/// # Errors
/// [`TrainError::Sample`] when every sampled vector is unencodable — the
/// sample cannot support training under the plan's metric.
fn preprocess_sample(
    normalization: Normalization,
    sample: &SampleOutcome,
) -> Result<(Vec<Vec<f64>>, u64), TrainError> {
    let mut unencodable = 0u64;
    let mut usable: Vec<Vec<f64>> = Vec::with_capacity(sample.vectors.len());
    for vector in &sample.vectors {
        match preprocess(normalization, vector) {
            Ok(usable_row) => usable.push(usable_row),
            Err(Unencodable::ZeroNorm | Unencodable::NonFinite) => unencodable += 1,
        }
    }
    if usable.is_empty() {
        return Err(TrainError::Sample(format!(
            "every one of the {} sampled vectors is unencodable (zero-norm under cosine \
             normalization); the sample cannot support training",
            sample.vectors.len()
        )));
    }
    Ok((usable, unencodable))
}

/// Seed an orthonormal `D×D` rotation: Gaussian rows orthonormalized by
/// Gram–Schmidt in `f64`, returned row-major as `f32`. Degenerate draws are
/// redrawn deterministically; the basis fallback below them is unreachable
/// for Gaussian rows in practice but keeps the function total.
#[must_use]
pub fn seeded_rotation(seed: u64, dimension: usize) -> Vec<f32> {
    let mut rng = SplitMix64::new(seed ^ 0x0052_4F54_5031); // "ROTP1"
    let mut rows: Vec<Vec<f64>> = Vec::with_capacity(dimension);
    for _ in 0..dimension {
        let mut row = gaussian_row(&mut rng, dimension);
        let mut redraws = 0u32;
        loop {
            for previous in &rows {
                let projection: f64 = row.iter().zip(previous).map(|(&a, &b)| a * b).sum();
                for (value, basis) in row.iter_mut().zip(previous) {
                    *value -= projection * basis;
                }
            }
            let norm = row.iter().map(|value| value * value).sum::<f64>().sqrt();
            if norm > 1e-6 && norm.is_finite() {
                for value in &mut row {
                    *value /= norm;
                }
                break;
            }
            redraws += 1;
            if redraws > 8 {
                // Unreachable for continuous Gaussian draws; fall back to a
                // canonical basis vector re-orthogonalized against the
                // previous rows so the function stays total.
                row = (0..dimension)
                    .map(|index| f64::from(index == rows.len()))
                    .collect();
                continue;
            }
            row = gaussian_row(&mut rng, dimension);
        }
        rows.push(row);
    }
    rows.into_iter()
        .flatten()
        .map(|value| {
            #[allow(clippy::cast_possible_truncation)]
            {
                value as f32
            }
        })
        .collect()
}

/// One standard-normal row via Box–Muller over uniform pairs.
fn gaussian_row(rng: &mut SplitMix64, dimension: usize) -> Vec<f64> {
    let mut row = Vec::with_capacity(dimension);
    let mut pending: Option<f64> = None;
    while row.len() < dimension {
        let Some(spare) = pending.take() else {
            let u1 = rng.next_f64().max(f64::EPSILON);
            let u2 = rng.next_f64();
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * std::f64::consts::PI * u2;
            row.push(r * theta.cos());
            pending = Some(r * theta.sin());
            if row.len() > dimension {
                row.truncate(dimension);
            }
            continue;
        };
        row.push(spare);
        if row.len() > dimension {
            row.truncate(dimension);
        }
    }
    row.truncate(dimension);
    row
}

/// One Lloyds run's frozen centroids plus the convergence telemetry the
/// diagnostics and the per-iteration log report.
struct LloydsOutcome {
    /// Flattened `k × dimension` centroids in cluster order.
    centroids: Vec<f32>,
    /// Iterations actually run, `1 ..= TRAINER_ITERATIONS`.
    iterations: u32,
    /// Total empty-cluster splits performed across all iterations.
    empty_cluster_splits: u32,
    /// Whether an assignment pass found nothing to change (an exact fixpoint).
    converged: bool,
    /// Mean objective over the last assignment pass, in the metric's own
    /// direction: mean squared distance to the assigned centroid for
    /// `SquaredL2` (lower is better), mean inner product for
    /// `InnerProduct` (higher is better).
    objective: f64,
    /// Rows whose assignment changed in the last pass; zero exactly when
    /// `converged`.
    changed_rows: usize,
    /// Rows assigned to each cluster in the last pass. When the iteration
    /// cap cut the run short these counts describe the assignment the last
    /// pass made, before that iteration's mean update moved the centroids.
    cluster_sizes: Vec<usize>,
}

/// The diagnostics/log name of the metric's objective direction.
const fn objective_kind(metric: IndexMetric) -> &'static str {
    match metric {
        IndexMetric::SquaredL2 => "mean_squared_distance",
        IndexMetric::InnerProduct => "mean_inner_product",
    }
}

/// Full-batch Lloyds k-means in the rotated space: metric-specific
/// assignment with the lowest-cluster-id tie-break, `f64` means, and empty
/// clusters split off the largest cluster after every mean update (see
/// [`split_empty_clusters`]). Sample counts and stored parameters sit far
/// below `f64`/`f32`'s exact ranges, so the casts below carry those
/// invariants.
///
/// Every iteration reports its convergence telemetry at `info`; the returned
/// outcome freezes the final summary (see [`LloydsOutcome`]). The reported
/// objective and centroid movement are observations only — they never feed
/// the assignment or the means, so the frozen parameters stay byte-identical
/// to the unobserved run.
///
/// # Panics
/// Never: `k >= 1`, `TRAINER_ITERATIONS >= 1` and every vector's dimension
/// matches.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn lloyds(
    plan_id: &str,
    vectors: &[Vec<f32>],
    k: u32,
    seed: u64,
    metric: IndexMetric,
) -> LloydsOutcome {
    let dimension = vectors[0].len();
    let k = usize::try_from(k).expect("k fits usize");

    // Seeded distinct init: a partial Fisher–Yates draw over the sample.
    let mut rng = SplitMix64::new(seed ^ 0x4B4D_4541_4E53); // "KMEANS"
    let mut init = crate::rng::seeded_subset(&mut rng, vectors.len(), k);
    init.sort_unstable();
    // One flat `k × dimension` f64 table: centroid `c` is the contiguous
    // stride slice `c * dimension ..`. The arithmetic per centroid is
    // unchanged — the same slice, visited in the same lane order — so the
    // frozen parameters stay bit-identical; only the pointer chase through
    // `k` separate allocations goes away.
    let mut centroids: Vec<f64> = Vec::with_capacity(k * dimension);
    for &index in &init {
        centroids.extend(vectors[index].iter().map(|&value| f64::from(value)));
    }

    let mut assignments = vec![usize::MAX; vectors.len()];
    let mut iterations = 0u32;
    let mut empty_cluster_splits = 0u32;
    let mut converged = false;
    let mut objective = 0.0_f64;
    let mut changed_rows = 0usize;
    for iteration in 1..=TRAINER_ITERATIONS {
        let iteration_started = std::time::Instant::now();
        iterations = iteration;
        // ||c||² moves with the means, so it is rebuilt once per iteration
        // instead of inside the (row, cluster) pair loop that would repeat
        // it `vectors.len()` times. Same ascending `f64` expression, so the
        // same score.
        let norms: Vec<f64> = (0..k)
            .map(|cluster| squared_norm(&centroids[cluster * dimension..(cluster + 1) * dimension]))
            .collect();
        let mut iteration_changed = 0usize;
        for (row, vector) in vectors.iter().enumerate() {
            let best = nearest_centroid(vector, &centroids, dimension, &norms, metric);
            if assignments[row] != best {
                assignments[row] = best;
                iteration_changed += 1;
            }
        }
        changed_rows = iteration_changed;
        // The objective of the assignment just made, against the centroids
        // it chose (before the means move). Report-only, never a training
        // input.
        objective = mean_objective(vectors, &centroids, &assignments, dimension, metric);
        if changed_rows == 0 {
            converged = true;
            tracing::info!(
                plan = %plan_id,
                iteration,
                changed_rows,
                objective,
                objective_kind = %objective_kind(metric),
                elapsed_ms = elapsed_ms(iteration_started),
                "lloyds iteration converged"
            );
            break;
        }
        // Means in f64; empty clusters are split off the largest cluster
        // instead of keeping a centroid no point chose.
        let (max_centroid_shift, empty_clusters, splits) =
            update_means(vectors, &assignments, &mut centroids, dimension);
        empty_cluster_splits += splits;
        tracing::info!(
            plan = %plan_id,
            iteration,
            changed_rows,
            changed_fraction = changed_rows as f64 / vectors.len() as f64,
            objective,
            objective_kind = %objective_kind(metric),
            empty_clusters,
            splits,
            max_centroid_shift,
            elapsed_ms = elapsed_ms(iteration_started),
            "lloyds iteration"
        );
    }
    let mut cluster_sizes = vec![0usize; k];
    for &cluster in &assignments {
        cluster_sizes[cluster] += 1;
    }
    let flat = centroids
        .into_iter()
        .map(|value| {
            #[allow(clippy::cast_possible_truncation)]
            {
                value as f32
            }
        })
        .collect();
    LloydsOutcome {
        centroids: flat,
        iterations,
        empty_cluster_splits,
        converged,
        objective,
        changed_rows,
        cluster_sizes,
    }
}

/// One mean-update step: recompute every nonempty centroid from its rows'
/// `f64` means, then refill the empty ones by splitting the largest (see
/// [`split_empty_clusters`]). Returns the largest centroid movement, how many
/// clusters the assignment left empty, and the splits performed — the
/// iteration's observation, never an input to the means.
#[allow(clippy::cast_precision_loss)]
fn update_means(
    vectors: &[Vec<f32>],
    assignments: &[usize],
    centroids: &mut [f64],
    dimension: usize,
) -> (f64, usize, u32) {
    let k = centroids.len() / dimension;
    let mut sums = vec![0.0_f64; k * dimension];
    let mut counts = vec![0_usize; k];
    for (vector, &cluster) in vectors.iter().zip(assignments) {
        counts[cluster] += 1;
        let offset = cluster * dimension;
        for (sum, &value) in sums[offset..offset + dimension].iter_mut().zip(vector) {
            *sum += f64::from(value);
        }
    }
    let mut max_centroid_shift = 0.0_f64;
    for (cluster, &count) in counts.iter().enumerate() {
        if count == 0 {
            continue;
        }
        let offset = cluster * dimension;
        let divisor = count as f64;
        let mut shift = 0.0_f64;
        for (centroid, sum) in centroids[offset..offset + dimension]
            .iter_mut()
            .zip(&sums[offset..offset + dimension])
        {
            let next = sum / divisor;
            let delta = next - *centroid;
            shift += delta * delta;
            *centroid = next;
        }
        max_centroid_shift = max_centroid_shift.max(shift.sqrt());
    }
    let empty_clusters = counts.iter().filter(|&&count| count == 0).count();
    let splits = split_empty_clusters(centroids, dimension, &mut counts);
    (max_centroid_shift, empty_clusters, splits)
}

/// Mean objective of one assignment pass, in the metric's own direction.
/// Accumulated in `f64` in ascending row order; a report value, never a
/// training input.
#[allow(clippy::cast_precision_loss)]
fn mean_objective(
    vectors: &[Vec<f32>],
    centroids: &[f64],
    assignments: &[usize],
    dimension: usize,
    metric: IndexMetric,
) -> f64 {
    let mut total = 0.0_f64;
    for (vector, &cluster) in vectors.iter().zip(assignments) {
        let centroid = &centroids[cluster * dimension..(cluster + 1) * dimension];
        total += match metric {
            IndexMetric::SquaredL2 => vector
                .iter()
                .zip(centroid)
                .map(|(&value, &center)| {
                    let delta = f64::from(value) - center;
                    delta * delta
                })
                .sum::<f64>(),
            IndexMetric::InnerProduct => dot(vector, centroid),
        };
    }
    total / vectors.len() as f64
}

/// The frozen cluster-size distribution: the rows the last assignment pass
/// gave each cluster, summarized. `zero` counts clusters no row chose; an
/// exhausted split budget leaves those on their previous centroid
/// (design §6 permits empty clusters).
fn cluster_size_summary(sizes: &[usize]) -> serde_json::Value {
    let mut sorted = sizes.to_vec();
    sorted.sort_unstable();
    let at = |index: usize| sorted.get(index).copied().unwrap_or(0);
    let last = sorted.len().saturating_sub(1);
    serde_json::json!({
        "min": at(0),
        "median": at(sorted.len() / 2),
        "p90": at((sorted.len() * 9 / 10).min(last)),
        "max": at(last),
        "zero": sorted.iter().filter(|&&size| size == 0).count(),
    })
}

/// Milliseconds since `started`, saturating instead of wrapping: a log
/// field, never a budget.
fn elapsed_ms(started: std::time::Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

/// Perturbation applied to a split pair, FAISS's own constant: "a bit above
/// machine epsilon for float16". The child scales up where the donor scales
/// down, coordinate by coordinate, so the pair stays centered on the donor
/// centroid while becoming distinguishable to the next assignment.
const SPLIT_PERTURBATION: f64 = 1.0 / 1024.0;

/// Refill empty clusters the way FAISS's `split_clusters` does: copy the
/// largest cluster's centroid into the empty slot, perturb the pair
/// symmetrically by [`SPLIT_PERTURBATION`] with the sign alternating by
/// coordinate index, and book an even split of the donor's count so later
/// splits in the same pass see the reduced population.
///
/// The perturbation is what makes the copy useful: for `SquaredL2` the
/// bisection plane between the pair passes through the donor centroid, so
/// the split cuts the donor's region instead of duplicating it. FAISS draws
/// the donor with probability proportional to its population (from an RNG
/// seeded 1234) and falls back to the largest cluster; this trainer always
/// takes the largest, lowest id on ties, so the frozen parameters depend
/// only on the plan's seed and the sample.
///
/// A donor must own at least two points. When no cluster can spare one, the
/// empty clusters keep their previous centroids: empty clusters are legal
/// (design §6), just not free.
///
/// Returns the number of splits performed.
fn split_empty_clusters(centroids: &mut [f64], dimension: usize, counts: &mut [usize]) -> u32 {
    let mut splits = 0;
    for empty in 0..counts.len() {
        if counts[empty] != 0 {
            continue;
        }
        let Some(donor) = largest_donor(counts) else {
            // Every cluster owns at most one point, so no split can move
            // one of them into the empty cell.
            break;
        };
        let empty_offset = empty * dimension;
        let donor_offset = donor * dimension;
        let source = centroids[donor_offset..donor_offset + dimension].to_vec();
        for (coordinate, &value) in source.iter().enumerate() {
            let (child_scale, donor_scale) = if coordinate % 2 == 0 {
                (1.0 + SPLIT_PERTURBATION, 1.0 - SPLIT_PERTURBATION)
            } else {
                (1.0 - SPLIT_PERTURBATION, 1.0 + SPLIT_PERTURBATION)
            };
            centroids[empty_offset + coordinate] = value * child_scale;
            centroids[donor_offset + coordinate] = value * donor_scale;
        }
        // Assume an even split of the donor, as FAISS does; the next
        // assignment recounts from the real assignments.
        counts[empty] = counts[donor] / 2;
        counts[donor] -= counts[empty];
        splits += 1;
    }
    splits
}

/// The donor for a split: the largest cluster, the lowest id on ties.
/// Clusters with fewer than two points cannot spare one and are never
/// donors.
fn largest_donor(counts: &[usize]) -> Option<usize> {
    let mut donor = None;
    let mut largest = 1; // a donor needs at least two points
    for (cluster, &count) in counts.iter().enumerate() {
        if count > largest {
            donor = Some(cluster);
            largest = count;
        }
    }
    donor
}

/// The metric's assignment rule: `SquaredL2` maximizes
/// `2·dot(x,c) − ||c||²` (the exact `||x−c||²` minimum without per-pair
/// norm work), `InnerProduct` maximizes `dot(x,c)`. Ascending scan keeps
/// the lowest cluster id on exact ties.
fn nearest_centroid(
    vector: &[f32],
    centroids: &[f64],
    dimension: usize,
    norms: &[f64],
    metric: IndexMetric,
) -> usize {
    if dimension == 0 {
        // Every score is the same; the lowest id wins, as in the loop below.
        return 0;
    }
    let mut best = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    for (cluster, centroid) in centroids.chunks_exact(dimension).enumerate() {
        let dot = dot(vector, centroid);
        let score = match metric {
            IndexMetric::SquaredL2 => 2.0 * dot - norms[cluster],
            IndexMetric::InnerProduct => dot,
        };
        if score > best_score {
            best_score = score;
            best = cluster;
        }
    }
    best
}

/// `||centroid||²` in ascending `f64` order. One centroid per iteration is
/// amortized over every sample row, so this stays scalar and matches the
/// frozen-artifact side's own norm computation.
fn squared_norm(centroid: &[f64]) -> f64 {
    centroid.iter().map(|&value| value * value).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::IndexBuildConfig;
    use crate::plan::PlanBinding;
    use crate::plan::PlanInputFile;
    use crate::plan::PlanRouting;
    use crate::plan::{BuildPlanRecord, PLAN_SCHEMA_VERSION, PublishCondition};
    use tarn_core::schema::{DataType, Field, FieldId, Schema};
    use tarn_index::routing::{RANGE_UNIFORM, ROUTING_VERSION};
    use tarn_index::training::TrainingLimits;

    fn plan(dimension: u32, k: u32, s: u32, metric: DistanceMetric) -> BuildPlanRecord {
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
            metric,
            bits_per_dim: 1,
            routing: PlanRouting {
                version: ROUTING_VERSION,
                strategy: RANGE_UNIFORM.to_owned(),
                num_clusters: k,
                num_segments: s,
            },
            config: IndexBuildConfig {
                num_clusters: k,
                num_segments: s,
                training_seed: 42,
                segment_target_bytes: 256 * 1024 * 1024,
                max_segments: 64,
                chunk_payload_target_bytes: 2 * 1024 * 1024,
            },
            n_plan: 0,
            input_files: vec![PlanInputFile {
                input_file_id: 0,
                uri: "s3://bucket/table/data/part-a.parquet".to_owned(),
                path: "table/data/part-a.parquet".to_owned(),
                file_size_in_bytes: 1,
                record_count: 0,
                sequence_number: 0,
            }],
            position_deletes: Vec::new(),
            publish_condition: PublishCondition::CreateNew,
        };
        plan.validate().expect("fixture plan validates");
        plan
    }

    fn sample(vectors: Vec<Vec<f32>>) -> SampleOutcome {
        SampleOutcome {
            vectors,
            summary: crate::stage::SampleSummary::default(),
            provenance: r#"{"algorithm":"ROW_GROUP_PRIORITY_V1"}"#.to_owned(),
        }
    }

    /// Two point masses at +10 and -10 on the first axis: Lloyd's must put
    /// every frozen centroid on one of the two masses, with both masses
    /// populated. The rotation is orthonormal, so the expected masses are
    /// ±10 * column 0 of the frozen rotation, derived here without calling
    /// the rotation code.
    #[test]
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)] // small synthetic coordinates
    fn kmeans_separates_two_point_masses() {
        let plan = plan(3, 8, 2, DistanceMetric::L2);
        let mut vectors = Vec::new();
        for _ in 0..40 {
            vectors.push(vec![10.0, 0.0, 0.0]);
        }
        for _ in 0..40 {
            vectors.push(vec![-10.0, 0.0, 0.0]);
        }
        let trained = train(&plan, &sample(vectors)).unwrap();
        assert_eq!(
            trained.actual_clusters,
            8.min(floor_power_of_two(80)) as u32
        );
        let parsed = Training::read(&trained.artifact, &TrainingLimits::default()).unwrap();
        assert_eq!(parsed.num_clusters(), trained.actual_clusters);
        assert_eq!(parsed.dimension(), 3);
        assert_eq!(parsed.metric(), IndexMetric::SquaredL2);

        let dimension = parsed.dimension() as usize;
        let rotation = parsed.rotation();
        // R * [10, 0, 0] = 10 * R[:, 0]; row i starts at rotation[i * D].
        let mass: Vec<f64> = (0..dimension)
            .map(|row| 10.0 * f64::from(rotation[row * dimension]))
            .collect();
        let centroids = parsed.centroids();
        let mut positive = 0;
        let mut negative = 0;
        for cluster in 0..parsed.num_clusters() as usize {
            let row = &centroids[cluster * dimension..(cluster + 1) * dimension];
            let to_positive: f64 = row
                .iter()
                .zip(&mass)
                .map(|(&value, &expected)| (f64::from(value) - expected).powi(2))
                .sum();
            let to_negative: f64 = row
                .iter()
                .zip(&mass)
                .map(|(&value, &expected)| (f64::from(value) + expected).powi(2))
                .sum();
            // Splits may stack a 2^-10 perturbation per generation; the
            // masses are 20 apart, so a 0.5 distance budget is generous.
            assert!(
                to_positive.min(to_negative) < 0.25,
                "centroid {cluster} sits between the two masses: {row:?}"
            );
            if to_positive < to_negative {
                positive += 1;
            } else {
                negative += 1;
            }
        }
        assert!(positive > 0, "no centroid settled on the positive mass");
        assert!(negative > 0, "no centroid settled on the negative mass");
    }

    /// Training is deterministic for the same seed and sample: the frozen
    /// parameters (rotation, centroids, diagnostics) are byte-identical
    /// across runs. The artifacts as a whole are not — each run mints a
    /// fresh random `TrainingId`, which is exactly why the completion
    /// record, not the bytes, is the identity a consumer references.
    #[test]
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)] // small synthetic coordinates
    fn training_is_deterministic_for_the_same_seed_and_sample() {
        let plan = plan(4, 4, 2, DistanceMetric::L2);
        let vectors: Vec<Vec<f32>> = (0..32)
            .map(|i| vec![i as f32, (i * 7 % 13) as f32, (i % 5) as f32, 1.0])
            .collect();
        let first = train(&plan, &sample(vectors.clone())).unwrap();
        let second = train(&plan, &sample(vectors)).unwrap();
        assert_ne!(first.artifact, second.artifact, "fresh training ids differ");
        let a = Training::read(&first.artifact, &TrainingLimits::default()).unwrap();
        let b = Training::read(&second.artifact, &TrainingLimits::default()).unwrap();
        assert_eq!(a.rotation(), b.rotation());
        assert_eq!(a.centroids(), b.centroids());
        assert_eq!(a.diagnostics(), b.diagnostics());
        assert_eq!(a.num_clusters(), b.num_clusters());
    }

    /// The convergence summary is a measured fact, not a mirror of the loop:
    /// `K = 1` over two points makes the fixpoint, the iteration count and
    /// the objective hand-computable. The rotation is orthonormal, so the
    /// mean squared distance to the mean is preserved; only `f32` rounding
    /// after the rotation moves it, hence the tolerance.
    #[test]
    fn training_freezes_a_hand_derived_convergence_summary() {
        let plan = plan(2, 1, 1, DistanceMetric::L2);
        let trained = train(&plan, &sample(vec![vec![0.0, 0.0], vec![3.0, 4.0]])).unwrap();
        let diagnostics: serde_json::Value = serde_json::from_str(&trained.diagnostics).unwrap();
        assert_eq!(diagnostics["converged"], true, "{diagnostics}");
        assert_eq!(diagnostics["iterations"], 2, "{diagnostics}");
        assert_eq!(diagnostics["objective_kind"], "mean_squared_distance");
        assert_eq!(diagnostics["final_changed_rows"], 0);
        // Two points, mean [1.5, 2.0]: each sits 6.25 squared units away.
        let objective = diagnostics["final_objective"].as_f64().unwrap();
        assert!(
            (objective - 6.25).abs() < 1e-3,
            "mean squared distance to the single centroid: {objective}"
        );
        assert_eq!(diagnostics["cluster_sizes"]["min"], 2);
        assert_eq!(diagnostics["cluster_sizes"]["median"], 2);
        assert_eq!(diagnostics["cluster_sizes"]["p90"], 2);
        assert_eq!(diagnostics["cluster_sizes"]["max"], 2);
        assert_eq!(diagnostics["cluster_sizes"]["zero"], 0);
    }

    /// The IP objective is the dot product the assignment maximizes, not a
    /// distance: `[3,4]` against the mean `[1.5,2]` is 12.5, halved by the
    /// origin.
    #[test]
    fn ip_convergence_reports_the_inner_product_objective() {
        let plan = plan(2, 1, 1, DistanceMetric::Ip);
        let trained = train(&plan, &sample(vec![vec![3.0, 4.0], vec![0.0, 0.0]])).unwrap();
        let diagnostics: serde_json::Value = serde_json::from_str(&trained.diagnostics).unwrap();
        assert_eq!(diagnostics["converged"], true, "{diagnostics}");
        assert_eq!(diagnostics["iterations"], 2);
        assert_eq!(diagnostics["objective_kind"], "mean_inner_product");
        let objective = diagnostics["final_objective"].as_f64().unwrap();
        assert!(
            (objective - 6.25).abs() < 1e-3,
            "mean dot with the single centroid: {objective}"
        );
    }

    #[test]
    fn cosine_normalizes_and_excludes_zero_vectors() {
        let plan = plan(2, 2, 1, DistanceMetric::Cosine);
        let vectors = vec![
            vec![3.0, 0.0], // normalizes to [1, 0]
            vec![0.0, 4.0], // normalizes to [0, 1]
            vec![0.0, 0.0], // zero-norm: unencodable under cosine
        ];
        let trained = train(&plan, &sample(vectors)).unwrap();
        let diagnostics: serde_json::Value = serde_json::from_str(&trained.diagnostics).unwrap();
        assert_eq!(diagnostics["sample_rows"], 3);
        assert_eq!(diagnostics["sample_rows_preprocessing_excluded"], 1);
        assert_eq!(diagnostics["normalization"], "unit_l2");
        let parsed = Training::read(&trained.artifact, &TrainingLimits::default()).unwrap();
        assert_eq!(parsed.normalization(), Normalization::UnitL2);
        assert_eq!(parsed.metric(), IndexMetric::InnerProduct);
    }

    #[test]
    fn all_zero_vectors_fail_explicitly_under_cosine() {
        let plan = plan(2, 2, 1, DistanceMetric::Cosine);
        let vectors = vec![vec![0.0, 0.0], vec![0.0, 0.0]];
        let err = train(&plan, &sample(vectors)).unwrap_err();
        assert!(err.to_string().contains("unencodable"), "{err}");
    }

    #[test]
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)] // small synthetic coordinates
    fn insufficient_sample_reduces_k_and_s() {
        // Plan K=8/S=4 over a 5-row sample: floor_power_of_two(5) = 4, so
        // the frozen parameters are K=4, S=min(4,4)=4. The plan record is
        // never touched.
        let plan = plan(2, 8, 4, DistanceMetric::L2);
        let vectors: Vec<Vec<f32>> = (0..5).map(|i| vec![i as f32, 1.0]).collect();
        let trained = train(&plan, &sample(vectors)).unwrap();
        assert_eq!(trained.actual_clusters, 4);
        assert_eq!(trained.actual_segments, 4);
        // A 3-row sample: floor_power_of_two(3) = 2, S = min(4, 2) = 2.
        let vectors: Vec<Vec<f32>> = (0..3).map(|i| vec![i as f32, 1.0]).collect();
        let trained = train(&plan, &sample(vectors)).unwrap();
        assert_eq!(trained.actual_clusters, 2);
        assert_eq!(trained.actual_segments, 2);
    }

    #[test]
    fn rotation_is_orthonormal_and_deterministic() {
        for dimension in [1usize, 2, 3, 8, 17] {
            let rotation = seeded_rotation(42, dimension);
            assert_eq!(rotation.len(), dimension * dimension);
            for i in 0..dimension {
                for j in 0..dimension {
                    let dot: f64 = (0..dimension)
                        .map(|k| {
                            f64::from(rotation[i * dimension + k])
                                * f64::from(rotation[j * dimension + k])
                        })
                        .sum();
                    let expected = if i == j { 1.0 } else { 0.0 };
                    assert!(
                        (dot - expected).abs() < 1e-5,
                        "R[{i}][·]·R[{j}][·] = {dot} at D={dimension}"
                    );
                }
            }
            let again = seeded_rotation(42, dimension);
            assert_eq!(rotation, again);
        }
    }

    #[test]
    fn floor_power_of_two_matches_its_definition() {
        for (n, expected) in [
            (1u64, 1u64),
            (2, 2),
            (3, 2),
            (4, 4),
            (5, 4),
            (1023, 512),
            (1024, 1024),
        ] {
            assert_eq!(floor_power_of_two(n), expected, "n={n}");
        }
    }

    #[test]
    fn ip_assignment_uses_the_dot_product() {
        // Plain IP retains norms: the nearest centroid by dot product is
        // the longest one pointing the same way, which L2 would reject.
        let centroids = [1.0, 0.0, 3.0, 0.0];
        let norms = [1.0, 9.0];
        let vector = vec![1.0, 0.0];
        assert_eq!(
            nearest_centroid(&vector, &centroids, 2, &norms, IndexMetric::InnerProduct),
            1
        );
        assert_eq!(
            nearest_centroid(&vector, &centroids, 2, &norms, IndexMetric::SquaredL2),
            0
        );
    }

    #[test]
    fn ties_go_to_the_lowest_cluster_id() {
        let centroids = [1.0, 0.0, 1.0, 0.0];
        let norms = [1.0, 1.0];
        assert_eq!(
            nearest_centroid(&[1.0, 0.0], &centroids, 2, &norms, IndexMetric::SquaredL2),
            0
        );
    }

    /// FAISS's split, pinned with hand-derived values: the child copies the
    /// largest donor, the pair is scaled apart coordinate by coordinate (even
    /// coordinates scale the child up and the donor down, odd coordinates the
    /// reverse) and the donor's count is halved. Dropping the perturbation,
    /// picking the runner-up, or keeping the stale centroid fails an
    /// assertion here.
    #[test]
    fn empty_cluster_split_copies_perturbs_and_halves_the_largest_donor() {
        let mut centroids = vec![
            8.0, 20.0, -4.0, // seven points: the donor
            -1.0, 2.0, 3.0, // two points: the runner-up
            0.5, 0.5, 0.5, // empty: overwritten
        ];
        let mut counts = vec![7usize, 2, 0];
        assert_eq!(split_empty_clusters(&mut centroids, 3, &mut counts), 1);
        assert_eq!(counts, vec![4, 2, 3], "the donor's seven points split 3/4");
        let eps = SPLIT_PERTURBATION;
        assert_eq!(
            &centroids[6..9],
            &[8.0 * (1.0 + eps), 20.0 * (1.0 - eps), -4.0 * (1.0 + eps)]
        );
        assert_eq!(
            &centroids[0..3],
            &[8.0 * (1.0 - eps), 20.0 * (1.0 + eps), -4.0 * (1.0 - eps)]
        );
        assert_eq!(
            &centroids[3..6],
            &[-1.0, 2.0, 3.0],
            "the runner-up is untouched"
        );
    }

    /// A donor must own at least two points. With one point per cluster no
    /// split can move a point, so the empty cluster keeps its previous
    /// centroid instead of duplicating a singleton (FAISS rejects this case
    /// with an `n > k` assertion; the artifact's empties stay legal).
    #[test]
    fn no_donor_with_two_points_leaves_the_empty_cluster_alone() {
        let mut centroids = vec![1.0, 2.0, 3.0, 4.0];
        let mut counts = vec![1usize, 0];
        assert_eq!(split_empty_clusters(&mut centroids, 2, &mut counts), 0);
        assert_eq!(centroids, vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(counts, vec![1, 0]);
    }

    /// Two empty clusters split the same donor twice: after the first split
    /// the donor's booked count halves, so the second pass re-picks it on the
    /// 4/4 tie with its own child (lowest id) and the perturbation stacks on
    /// the first one. This is FAISS's bookkeeping, and the reason the helper
    /// updates `counts` at all.
    #[test]
    fn successive_splits_halve_the_donor_count() {
        let mut centroids = vec![10.0, 20.0, 0.0, 0.0];
        let mut counts = vec![8usize, 4, 0, 0];
        assert_eq!(split_empty_clusters(&mut centroids, 1, &mut counts), 2);
        let eps = SPLIT_PERTURBATION;
        assert_eq!(counts, vec![2, 4, 4, 2], "8/2 = 4, then 4/2 = 2");
        assert_eq!(centroids[2], 10.0 * (1.0 + eps));
        assert_eq!(centroids[3], 10.0 * (1.0 - eps) * (1.0 + eps));
        assert_eq!(centroids[0], 10.0 * (1.0 - eps) * (1.0 - eps));
        assert_eq!(centroids[1], 20.0, "the runner-up never donates");
    }

    /// The split is wired into the loop, not just available: eight identical
    /// vectors give two centroids on the same point, so the first assignment
    /// leaves cluster 1 empty and the split must replace its stale centroid
    /// with the perturbed copy of the donor. Without the split the frozen
    /// slot is the duplicated init point and the pair never differs. The
    /// outcome's telemetry must describe that same run: one split, a fixpoint
    /// on the second assignment, and every point on the surviving cluster.
    #[test]
    fn lloyds_splits_empty_clusters_inside_the_iteration_loop() {
        let vectors = vec![vec![10.0_f32, 10.0]; 8];
        let outcome = lloyds("test-plan", &vectors, 2, 7, IndexMetric::SquaredL2);
        assert_eq!(
            outcome.iterations, 2,
            "the second assignment finds no change"
        );
        assert_eq!(
            outcome.empty_cluster_splits, 1,
            "exactly one empty cluster on the first update"
        );
        assert!(outcome.converged, "the second assignment changed nothing");
        assert_eq!(outcome.changed_rows, 0);
        assert_eq!(
            outcome.cluster_sizes,
            vec![8, 0],
            "identical vectors all choose the lowest id"
        );
        assert_eq!(
            outcome.centroids,
            vec![
                9.990_234_f32, // 10 * (1 - 1/1024), stored as f32
                10.009_766,    // 10 * (1 + 1/1024), stored as f32
                10.009_766,    // 10 * (1 + 1/1024), stored as f32
                9.990_234,     // 10 * (1 - 1/1024), stored as f32
            ],
            "the frozen pair is the perturbed donor, not the stale duplicate"
        );
    }

    /// The artifact records the policy and the split count, and the frozen
    /// centroids come out perturbed: three identical vectors under `K = 2`
    /// force an empty cluster on the first update, so at least one split
    /// runs and the two frozen centroid rows differ.
    #[test]
    fn training_records_and_applies_the_empty_cluster_split() {
        let plan = plan(2, 2, 1, DistanceMetric::L2);
        let vectors = vec![vec![10.0_f32, 10.0]; 3];
        let trained = train(&plan, &sample(vectors)).unwrap();
        assert_eq!(trained.actual_clusters, 2);
        let diagnostics: serde_json::Value = serde_json::from_str(&trained.diagnostics).unwrap();
        assert_eq!(diagnostics["trainer"], TRAINER_ALGORITHM);
        assert_eq!(diagnostics["empty_cluster_policy"], EMPTY_CLUSTER_POLICY);
        assert!(
            diagnostics["empty_cluster_splits"].as_u64().unwrap_or(0) >= 1,
            "the first update leaves a cluster empty: {diagnostics}"
        );
        // The three points are bit-identical, so they always choose one
        // cluster and the other stays empty; the distribution the
        // diagnostics freeze must say exactly that.
        assert_eq!(diagnostics["cluster_sizes"]["zero"], 1, "{diagnostics}");
        assert_eq!(diagnostics["cluster_sizes"]["min"], 0);
        assert_eq!(diagnostics["cluster_sizes"]["max"], 3);
        let parsed = Training::read(&trained.artifact, &TrainingLimits::default()).unwrap();
        let centroids = parsed.centroids();
        assert_ne!(
            centroids[0..2],
            centroids[2..4],
            "an empty split pair would be identical"
        );
    }
}
