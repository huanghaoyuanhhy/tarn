//! Compare the public kernels with an independent scalar f64 reference.
//!
//! Run `cargo run -p tarn-index --release --example precision_quality`.
//! These deterministic synthetic vectors are already in the working coordinate
//! system. No rotation is generated, and the reported exact-neighbor recall is
//! a numerical regression check, not a real-dataset quality claim. Timing this
//! program is not a kernel performance benchmark.

use std::cmp::Ordering;

use tarn_index::rabitq::{Metric, RaBitQ};

const CANDIDATES: usize = 1024;
const QUERIES: usize = 16;
const TOP_K: usize = 10;
const SCALED_ERROR_LIMIT: f64 = 1e-5;

struct Random(u64);

impl Random {
    #[allow(clippy::cast_precision_loss)] // The shifted integer has only 24 bits.
    fn coordinate(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^= value >> 31;
        (value >> 40) as f32 * (2.0 / 16_777_216.0) - 1.0
    }
}

fn count(value: usize) -> f64 {
    f64::from(u32::try_from(value).expect("small fixed workload"))
}

fn squared_norm(values: &[f32]) -> f64 {
    values.iter().map(|&value| f64::from(value).powi(2)).sum()
}

// Intentionally uses scalar sums and the normalized-vector equation rather
// than copying the production reduction layout or its algebraic shortcuts.
struct ReferenceCode {
    positive: Vec<bool>,
    factors: [f32; 2],
    factor_scales: [f64; 2],
}

impl ReferenceCode {
    #[allow(clippy::cast_possible_truncation)] // Model the public f32 storage.
    fn encode(metric: Metric, vector: &[f32], centroid: &[f32]) -> Self {
        let residual: Vec<f64> = vector
            .iter()
            .zip(centroid)
            .map(|(&value, &center)| f64::from(value) - f64::from(center))
            .collect();
        let norm_squared: f64 = residual.iter().map(|value| value * value).sum();
        let norm = norm_squared.sqrt();
        let sqrt_dimension = count(vector.len()).sqrt();
        let multiplier = if norm == 0.0 {
            0.0
        } else {
            let cosine: f64 = residual
                .iter()
                .map(|value| value.abs() / norm / sqrt_dimension)
                .sum();
            norm / cosine
        };
        let vector_squared = squared_norm(vector);
        let (bias, bias_scale) = match metric {
            Metric::SquaredL2 => (norm_squared, norm_squared),
            Metric::InnerProduct => (norm_squared - vector_squared, norm_squared + vector_squared),
        };
        Self {
            positive: residual.iter().map(|value| *value > 0.0).collect(),
            factors: [bias as f32, multiplier as f32],
            factor_scales: [bias_scale, multiplier],
        }
    }
}

struct ReferenceQuery {
    residual: Vec<f64>,
    residual_squared: f64,
    query_squared: f64,
    centroid_dot_query: f64,
}

impl ReferenceQuery {
    fn new(query: &[f32], centroid: &[f32]) -> Self {
        let residual: Vec<_> = query
            .iter()
            .zip(centroid)
            .map(|(&value, &center)| f64::from(value) - f64::from(center))
            .collect();
        Self {
            residual_squared: residual.iter().map(|value| value * value).sum(),
            residual,
            query_squared: squared_norm(query),
            centroid_dot_query: query
                .iter()
                .zip(centroid)
                .map(|(&value, &center)| f64::from(value) * f64::from(center))
                .sum(),
        }
    }

    #[allow(clippy::cast_possible_truncation)] // Model the public f32 result.
    fn estimate(&self, metric: Metric, code: &ReferenceCode) -> (f32, f64) {
        let [bias, multiplier] = code.factors.map(f64::from);
        if metric == Metric::InnerProduct && multiplier == 0.0 {
            return (
                self.centroid_dot_query as f32,
                self.centroid_dot_query.abs(),
            );
        }
        let projection: f64 = self
            .residual
            .iter()
            .zip(&code.positive)
            .map(|(&value, &positive)| if positive { value } else { -value })
            .sum();
        let cross = multiplier * projection / count(self.residual.len()).sqrt();
        let (score, scale) = match metric {
            Metric::SquaredL2 => (
                (bias + self.residual_squared - 2.0 * cross).max(0.0),
                bias.abs() + self.residual_squared + 2.0 * cross.abs(),
            ),
            Metric::InnerProduct => (
                0.5 * (self.query_squared - self.residual_squared - bias) + cross,
                0.5 * (self.query_squared + self.residual_squared + bias.abs()) + cross.abs(),
            ),
        };
        (score as f32, scale)
    }
}

fn exact_score(metric: Metric, query: &[f32], vector: &[f32]) -> f64 {
    query
        .iter()
        .zip(vector)
        .map(|(&query, &value)| {
            let (query, value) = (f64::from(query), f64::from(value));
            match metric {
                Metric::SquaredL2 => (query - value).powi(2),
                Metric::InnerProduct => query * value,
            }
        })
        .sum()
}

fn top_k(metric: Metric, scores: &[f64]) -> Vec<usize> {
    let mut indices: Vec<_> = (0..scores.len()).collect();
    indices.sort_unstable_by(|&left, &right| {
        let order = scores[left].total_cmp(&scores[right]);
        let order = match metric {
            Metric::SquaredL2 => order,
            Metric::InnerProduct => order.reverse(),
        };
        if order == Ordering::Equal {
            left.cmp(&right)
        } else {
            order
        }
    });
    indices.truncate(TOP_K);
    indices
}

fn overlap(selected: &[usize], reference: &[usize]) -> f64 {
    count(
        selected
            .iter()
            .filter(|index| reference.contains(index))
            .count(),
    ) / count(TOP_K)
}

fn scaled_error(actual: f32, expected: f32, scale: f64) -> f64 {
    assert!(actual.is_finite() && expected.is_finite());
    let error = (f64::from(actual) - f64::from(expected)).abs();
    if scale == 0.0 {
        assert_eq!(error, 0.0);
        0.0
    } else {
        error / scale
    }
}

#[derive(Default)]
struct Report {
    factor_error: f64,
    score_error: f64,
    score_absolute_error: f64,
    overlap: f64,
    tie_aware_overlap: f64,
    reference_recall: f64,
    actual_recall: f64,
    max_recall_delta: f64,
}

impl Report {
    fn finish(mut self) -> Self {
        self.overlap /= count(QUERIES);
        self.tie_aware_overlap /= count(QUERIES);
        self.reference_recall /= count(QUERIES);
        self.actual_recall /= count(QUERIES);
        assert!(
            self.factor_error <= SCALED_ERROR_LIMIT,
            "factor error exceeds tolerance"
        );
        assert!(
            self.score_error <= SCALED_ERROR_LIMIT,
            "score error exceeds tolerance"
        );
        assert!(
            self.tie_aware_overlap >= 0.99,
            "top-k drift exceeds tolerance"
        );
        assert!(
            (self.actual_recall - self.reference_recall).abs() <= 0.01,
            "synthetic recall drift exceeds tolerance",
        );
        self
    }

    fn compare_rankings(
        &mut self,
        metric: Metric,
        actual_scores: &[f64],
        reference_scores: &[f64],
        score_scales: &[f64],
        exact_scores: &[f64],
    ) {
        let actual_top = top_k(metric, actual_scores);
        let reference_top = top_k(metric, reference_scores);
        let exact_top = top_k(metric, exact_scores);
        self.overlap += overlap(&actual_top, &reference_top);
        let boundary = reference_top[TOP_K - 1];
        let tolerance = 8.0 * f64::from(f32::EPSILON) * score_scales[boundary];
        self.tie_aware_overlap += count(
            actual_top
                .iter()
                .filter(|&&index| {
                    reference_top.contains(&index)
                        || (reference_scores[index] - reference_scores[boundary]).abs() <= tolerance
                })
                .count(),
        ) / count(TOP_K);
        let reference_recall = overlap(&reference_top, &exact_top);
        let actual_recall = overlap(&actual_top, &exact_top);
        self.reference_recall += reference_recall;
        self.actual_recall += actual_recall;
        self.max_recall_delta = self
            .max_recall_delta
            .max((actual_recall - reference_recall).abs());
    }
}

fn check(
    metric: Metric,
    dimension: usize,
    scale: f32,
) -> Result<Report, Box<dyn std::error::Error>> {
    let mut random = Random(0x27d4_eb2f_1656_67c5);
    let centroid: Vec<_> = (0..dimension)
        .map(|_| random.coordinate() * 0.25 * scale)
        .collect();
    let mut vectors = Vec::with_capacity(CANDIDATES);
    vectors.push(centroid.clone()); // Exercise the exact-centroid IP path.
    for _ in 1..CANDIDATES {
        let radius = 1.0 + 0.25 * random.coordinate();
        vectors.push(
            centroid
                .iter()
                .map(|&center| center + radius * random.coordinate() * scale)
                .collect(),
        );
    }
    let quantizer = RaBitQ::new(metric, centroid.clone())?;
    let actual_codes = vectors
        .iter()
        .map(|vector| quantizer.encode(vector))
        .collect::<Result<Vec<_>, _>>()?;
    let reference_codes: Vec<_> = vectors
        .iter()
        .map(|vector| ReferenceCode::encode(metric, vector, &centroid))
        .collect();
    let mut report = Report::default();
    for (actual, reference) in actual_codes.iter().zip(&reference_codes) {
        for ((actual, expected), scale) in actual
            .factors()
            .into_iter()
            .zip(reference.factors)
            .zip(reference.factor_scales)
        {
            report.factor_error = report
                .factor_error
                .max(scaled_error(actual, expected, scale));
        }
        for (coordinate, &positive) in reference.positive.iter().enumerate() {
            assert_eq!(
                actual.sign_bits()[coordinate / 8] & (1 << (coordinate % 8)) != 0,
                positive,
            );
        }
    }
    for query_index in 0..QUERIES {
        let neighbor = &vectors[1 + query_index * 61];
        let query: Vec<_> = centroid
            .iter()
            .zip(neighbor)
            .map(|(&center, &value)| {
                center + 0.8 * (value - center) + 0.2 * random.coordinate() * scale
            })
            .collect();
        let actual_query = quantizer.prepare_query(&query)?;
        let reference_query = ReferenceQuery::new(&query, &centroid);
        let mut actual_scores = Vec::with_capacity(CANDIDATES);
        let mut reference_scores = Vec::with_capacity(CANDIDATES);
        let mut score_scales = Vec::with_capacity(CANDIDATES);
        for (actual_code, reference_code) in actual_codes.iter().zip(&reference_codes) {
            let actual = actual_query.estimate(actual_code)?;
            let (expected, score_scale) = reference_query.estimate(metric, reference_code);
            report.score_error =
                report
                    .score_error
                    .max(scaled_error(actual, expected, score_scale));
            report.score_absolute_error = report
                .score_absolute_error
                .max((f64::from(actual) - f64::from(expected)).abs());
            actual_scores.push(f64::from(actual));
            reference_scores.push(f64::from(expected));
            score_scales.push(score_scale);
        }
        let exact_scores: Vec<_> = vectors
            .iter()
            .map(|vector| exact_score(metric, &query, vector))
            .collect();
        report.compare_rankings(
            metric,
            &actual_scores,
            &reference_scores,
            &score_scales,
            &exact_scores,
        );
    }
    Ok(report.finish())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("# deterministic synthetic data; no claim about real-dataset recall");
    println!("# reference: scalar f64 calculations, rounded f32 factors and scores");
    println!("# scaled error: absolute difference divided by the sum-of-terms magnitude");
    println!(
        "# tie-aware overlap credits scores within 8*f32::EPSILON*scale of the reference top-10 boundary"
    );
    println!(
        "scenario,metric,dimension,candidates,queries,max_factor_scaled_error,max_score_scaled_error,max_score_absolute_error,mean_top10_overlap,mean_top10_tie_aware_overlap,reference_exact_recall10,actual_exact_recall10,max_query_recall_delta"
    );
    for (scenario, scale) in [("unit", 1.0), ("small", 1e-4)] {
        for dimension in [128, 767, 768, 1536] {
            for (label, metric) in [("l2", Metric::SquaredL2), ("ip", Metric::InnerProduct)] {
                let report = check(metric, dimension, scale)?;
                println!(
                    "{scenario},{label},{dimension},{CANDIDATES},{QUERIES},{:.9e},{:.9e},{:.9e},{:.6},{:.6},{:.6},{:.6},{:.6}",
                    report.factor_error,
                    report.score_error,
                    report.score_absolute_error,
                    report.overlap,
                    report.tie_aware_overlap,
                    report.reference_recall,
                    report.actual_recall,
                    report.max_recall_delta,
                );
            }
        }
    }
    Ok(())
}
