//! Distance kernels (search design §7). One internal convention: the score
//! the heap sees is always higher-is-better — cosine similarity and inner
//! product as-is, L2 as negative squared distance. The response reports each
//! metric's native value.
//!
//! Each metric gets the cheapest kernel that computes it:
//!
//! - L2 takes the direct difference `Σ(q - v)²`: three flops per element, and
//!   no cancellation. The algebraically equivalent expansion
//!   `Σq² + Σv² - 2·dot` subtracts O(|v|²) terms to produce an O(|q-v|²)
//!   result, which f32 cannot represent once the vectors are close — near
//!   duplicates collapse to 0 or even go negative.
//! - Inner product needs the dot product only (two flops per element).
//! - Cosine is the only metric that also needs `Σv²`, so it keeps the fused
//!   dot + squared-norm pass; `Σq²` is computed once per query.
//!
//! Kernels are plain loops with fixed-size accumulator arrays, which the LLVM
//! vectorizer packs into baseline SIMD — the same stance as `DuckDB`'s
//! baseline compile. No `unsafe`, no `target_feature`, no nightly.
//!
//! Every kernel walks `min(query.len(), vector.len())` elements; the executor
//! validates the dimension per row before scoring, so ragged input never
//! reaches them.

use tarn_core::mount::DistanceMetric;

/// The NaN guard: a row whose score is not a number is dropped rather than
/// allowed to corrupt the Top-K.
#[inline]
#[must_use]
pub fn guard(score: f32) -> Option<f32> {
    if score.is_nan() { None } else { Some(score) }
}

/// The dot product `Σqᵢvᵢ`, eight independent accumulators per group so the
/// vectorizer has two interleaved 4-lane chains to work with.
#[inline]
#[must_use]
pub fn dot_product(query: &[f32], vector: &[f32]) -> f32 {
    let len = query.len().min(vector.len());
    let (query, vector) = (&query[..len], &vector[..len]);
    let (q_chunks, q_tail) = query.as_chunks::<8>();
    let (v_chunks, v_tail) = vector.as_chunks::<8>();
    let mut acc = [0.0f32; 8];
    for (q, v) in q_chunks.iter().zip(v_chunks) {
        for lane in 0..8 {
            acc[lane] += q[lane] * v[lane];
        }
    }
    let mut total = acc.iter().sum::<f32>();
    for (q, v) in q_tail.iter().zip(v_tail) {
        total += q * v;
    }
    total
}

/// The squared L2 distance `Σ(qᵢ - vᵢ)²`. Direct differencing keeps every
/// intermediate term at the scale of the actual difference, so the result is
/// usable for near-duplicate vectors.
#[inline]
#[must_use]
pub fn l2_squared(query: &[f32], vector: &[f32]) -> f32 {
    let len = query.len().min(vector.len());
    let (query, vector) = (&query[..len], &vector[..len]);
    let (q_chunks, q_tail) = query.as_chunks::<8>();
    let (v_chunks, v_tail) = vector.as_chunks::<8>();
    let mut acc = [0.0f32; 8];
    for (q, v) in q_chunks.iter().zip(v_chunks) {
        for lane in 0..8 {
            let diff = q[lane] - v[lane];
            acc[lane] += diff * diff;
        }
    }
    let mut total = acc.iter().sum::<f32>();
    for (q, v) in q_tail.iter().zip(v_tail) {
        let diff = q - v;
        total += diff * diff;
    }
    total
}

/// `dot(q, v)` and `Σvᵢ²` in one pass, four accumulators per group so the
/// vectorizer has independent chains to interleave.
#[inline]
#[must_use]
pub fn fused_dot_sqnorm(query: &[f32], vector: &[f32]) -> (f32, f32) {
    let (mut dot0, mut dot1, mut dot2, mut dot3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut norm0, mut norm1, mut norm2, mut norm3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let chunks = query.len().min(vector.len()) / 4 * 4;
    for i in (0..chunks).step_by(4) {
        let (q, v) = (&query[i..i + 4], &vector[i..i + 4]);
        dot0 += q[0] * v[0];
        dot1 += q[1] * v[1];
        dot2 += q[2] * v[2];
        dot3 += q[3] * v[3];
        norm0 += v[0] * v[0];
        norm1 += v[1] * v[1];
        norm2 += v[2] * v[2];
        norm3 += v[3] * v[3];
    }
    for i in chunks..query.len().min(vector.len()) {
        dot0 += query[i] * vector[i];
        norm0 += vector[i] * vector[i];
    }
    (dot0 + dot1 + dot2 + dot3, norm0 + norm1 + norm2 + norm3)
}

/// Cosine similarity. Zero-norm rows (or a zero-norm query) score 0: nothing
/// is distinguishable. `query_sqnorm` is `Σq²`, computed once per query.
#[inline]
#[must_use]
pub fn cosine(query_sqnorm: f32, query: &[f32], vector: &[f32]) -> f32 {
    let (dot, sqnorm) = fused_dot_sqnorm(query, vector);
    if sqnorm == 0.0 || query_sqnorm == 0.0 {
        0.0
    } else {
        dot / (query_sqnorm * sqnorm).sqrt()
    }
}

/// The score for one row under the metric. Returns `None` for rows the heap
/// must not see (NaN propagation guard: drop rather than corrupt Top-K). The
/// guard is applied here once for every metric; the kernels themselves return
/// raw `f32`.
///
/// `query_sqnorm` may be precomputed once per query; L2 and inner product
/// ignore it (L2 loses it to cancellation, inner product never needs it).
#[inline]
#[must_use]
pub fn score(
    metric: DistanceMetric,
    query_sqnorm: f32,
    query: &[f32],
    vector: &[f32],
) -> Option<f32> {
    let raw = match metric {
        DistanceMetric::Ip => dot_product(query, vector),
        DistanceMetric::Cosine => cosine(query_sqnorm, query, vector),
        DistanceMetric::L2 => -l2_squared(query, vector),
    };
    guard(raw)
}

/// `Σvᵢ²`, computed once per query for cosine.
#[must_use]
pub fn sqnorm(vector: &[f32]) -> f32 {
    fused_dot_sqnorm(vector, vector).0
}

#[cfg(test)]
mod tests {
    #![allow(clippy::cast_precision_loss)]

    use super::*;

    /// Naive scalar reference with exact-order summation.
    fn naive_dot(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    fn naive_l2_squared(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
    }

    fn naive_sqnorm(v: &[f32]) -> f32 {
        v.iter().map(|x| x * x).sum()
    }

    fn fixture(dim: usize) -> Vec<f32> {
        (0..dim).map(|i| ((i % 11) as f32) - 5.0).collect()
    }

    /// A second, different vector: comparing the fixture against itself
    /// would zero out every L2 difference (kernel and oracle both see
    /// `a - a`), letting a dropped square or a dropped tail pass.
    fn offset_fixture(dim: usize) -> Vec<f32> {
        (0..dim).map(|i| ((i % 7) as f32) - 3.0).collect()
    }

    #[test]
    fn every_kernel_matches_the_scalar_oracle() {
        for dim in [1, 3, 4, 7, 8, 63, 64, 100, 768] {
            let a = fixture(dim);
            let b = offset_fixture(dim);
            let tolerance = 1e-3 * dim as f32;
            assert!(
                (dot_product(&a, &b) - naive_dot(&a, &b)).abs() <= tolerance,
                "dot dim {dim}"
            );
            assert!(
                (l2_squared(&a, &b) - naive_l2_squared(&a, &b)).abs() <= tolerance,
                "l2 dim {dim}"
            );
            let (dot, fused_sqnorm) = fused_dot_sqnorm(&a, &b);
            assert!(
                (dot - naive_dot(&a, &b)).abs() <= tolerance,
                "fused dot dim {dim}"
            );
            assert!(
                (fused_sqnorm - naive_sqnorm(&b)).abs() <= tolerance,
                "fused sqnorm dim {dim}"
            );
            assert!(
                (sqnorm(&b) - naive_sqnorm(&b)).abs() <= tolerance,
                "query sqnorm dim {dim}"
            );
        }
    }

    #[test]
    fn scores_follow_the_metric_contract() {
        let query = [3.0, 4.0];
        let q_sq = sqnorm(&query); // 25

        // Inner product: as-is.
        assert_eq!(
            score(DistanceMetric::Ip, q_sq, &query, &[1.0, 1.0]),
            Some(7.0)
        );

        // L2: negative squared distance, lower is better natively.
        // dist² = (3-1)² + (4-1)² = 13
        let l2 = score(DistanceMetric::L2, q_sq, &query, &[1.0, 1.0]).unwrap();
        assert!((l2 - (-13.0)).abs() < 1e-5, "{l2}");

        // Cosine of parallel vectors is 1; zero-norm rows score 0.
        let cos = score(DistanceMetric::Cosine, q_sq, &query, &[6.0, 8.0]).unwrap();
        assert!((cos - 1.0).abs() < 1e-6, "{cos}");
        assert_eq!(
            score(DistanceMetric::Cosine, q_sq, &query, &[0.0, 0.0]),
            Some(0.0)
        );

        // NaN guards: infinity minus infinity would be NaN → row dropped.
        let huge = f32::MAX;
        assert_eq!(
            score(DistanceMetric::Ip, q_sq, &[huge, huge], &[huge, -huge]),
            None
        );
    }

    /// Regression: the expansion `Σq² + Σv² − 2·dot` rounds this pair to 0
    /// (every term is O(1e8), the result is O(1e-6)); direct differencing
    /// keeps the difference exact.
    #[test]
    fn l2_survives_near_duplicate_vectors() {
        let query = [10_000.0f32, 0.0];
        let vector = [10_000.001f32, 0.0];
        let expected = (1.0f32 / 1024.0) * (1.0 / 1024.0);
        let distance = l2_squared(&query, &vector);
        assert_eq!(distance, expected, "{distance}");
        assert_eq!(
            score(DistanceMetric::L2, 1.0, &query, &vector),
            Some(-expected)
        );
    }

    #[test]
    fn zero_vectors_and_empty_inputs_score_defined_values() {
        assert_eq!(dot_product(&[], &[]), 0.0);
        assert_eq!(l2_squared(&[1.0], &[1.0]), 0.0);
        // Ragged input is truncated to the shorter side by contract; the
        // executor rejects it before the kernel runs.
        assert_eq!(l2_squared(&[1.0, 2.0], &[1.0]), 0.0);
        assert_eq!(
            score(DistanceMetric::Cosine, 0.0, &[1.0], &[1.0]),
            Some(0.0)
        );
    }
}
