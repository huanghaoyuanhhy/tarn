//! Distance kernels (search design §7). One internal convention: the score
//! the heap sees is always higher-is-better — cosine similarity and inner
//! product as-is, L2 as negative squared distance. The response reports each
//! metric's native value.
//!
//! Kernels are plain loops unrolled with independent accumulators, which the
// LLVM vectorizer packs into baseline SIMD — the same stance as DuckDB's
//! baseline compile. No `unsafe`, no `target_feature`, no nightly.

use tarn_core::mount::DistanceMetric;

/// `dot(q, v)` and `Σv²` in one pass, four accumulators per group so the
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

/// The score for one row under the metric. Returns `None` for rows the heap
/// must not see (NaN propagation guard: drop rather than corrupt Top-K).
///
/// Zero-norm rows score 0 for cosine; a zero-norm query scores every row 0
/// (nothing is distinguishable). `query_sqnorm` may be precomputed once per
/// query.
#[must_use]
pub fn score(metric: DistanceMetric, query_sqnorm: f32, query: &[f32], vector: &[f32]) -> Option<f32> {
    let (dot, sqnorm) = fused_dot_sqnorm(query, vector);
    let score = match metric {
        DistanceMetric::Ip => dot,
        DistanceMetric::Cosine => {
            if sqnorm == 0.0 || query_sqnorm == 0.0 {
                0.0
            } else {
                dot / (query_sqnorm * sqnorm).sqrt()
            }
        }
        DistanceMetric::L2 => -(query_sqnorm + sqnorm - 2.0 * dot),
    };
    if score.is_nan() {
        None
    } else {
        Some(score)
    }
}

/// `Σq²`, computed once per query.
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

    fn naive_sqnorm(v: &[f32]) -> f32 {
        v.iter().map(|x| x * x).sum()
    }

    fn fixture(dim: usize) -> Vec<f32> {
        (0..dim).map(|i| ((i % 11) as f32) - 5.0).collect()
    }

    #[test]
    fn fused_kernel_matches_the_scalar_oracle() {
        for dim in [1, 3, 4, 7, 8, 63, 64, 100, 768] {
            let a = fixture(dim);
            let b = fixture(dim);
            let (dot, sqnorm) = fused_dot_sqnorm(&a, &b);
            let tolerance = 1e-3 * dim as f32;
            assert!((dot - naive_dot(&a, &b)).abs() <= tolerance, "dot dim {dim}");
            assert!(
                (sqnorm - naive_sqnorm(&b)).abs() <= tolerance,
                "sqnorm dim {dim}"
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
}
