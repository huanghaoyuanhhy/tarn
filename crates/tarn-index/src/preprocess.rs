//! Metric preprocessing, the rotation and its dot kernel (TIDX design §6.1,
//! search design §14.2).
//!
//! A Chunk's code is only searchable if the query preprocesses the vector the
//! same way the build did, down to the `f64`/`f32` rounding, so build and
//! query share this module instead of keeping parallel copies. It lives in
//! the IO-free leaf for that reason: nothing here may depend on a plan, a
//! record or a store handle.

use crate::config::Normalization;

/// Why one row cannot enter the frozen representation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Unencodable {
    /// Cosine normalization has no norm to divide by: zero, or one that
    /// overflowed to a non-finite value.
    ZeroNorm,
    /// A coordinate is `NaN` or infinite; the stored form cannot hold it.
    NonFinite,
}

impl Unencodable {
    /// The row-level diagnostic the build reports when a file falls back
    /// because of it.
    #[must_use]
    pub const fn message(self) -> &'static str {
        match self {
            Self::ZeroNorm => "the vector norm is zero or non-finite under cosine normalization",
            Self::NonFinite => "non-finite vector coordinates are unencodable",
        }
    }
}

/// Apply the metric's preprocessing, widening to `f64` for the rotation
/// (TIDX design §6.1): cosine unit-normalizes in `f64`; plain L2/IP are
/// widened unchanged. A `NaN`/infinite coordinate is unencodable under
/// every metric — training or indexing it would only carry the poison
/// forward.
///
/// # Errors
/// [`Unencodable::ZeroNorm`] when cosine normalization cannot divide by the
/// vector's norm, [`Unencodable::NonFinite`] for a non-finite coordinate
/// under plain storage.
pub fn preprocess(normalization: Normalization, vector: &[f32]) -> Result<Vec<f64>, Unencodable> {
    match normalization {
        Normalization::UnitL2 => {
            let norm = vector
                .iter()
                .map(|value| f64::from(*value) * f64::from(*value))
                .sum::<f64>()
                .sqrt();
            if !norm.is_finite() || norm == 0.0 {
                return Err(Unencodable::ZeroNorm);
            }
            Ok(vector
                .iter()
                .map(|value| f64::from(*value) / norm)
                .collect())
        }
        Normalization::None => {
            if vector.iter().any(|value| !value.is_finite()) {
                return Err(Unencodable::NonFinite);
            }
            Ok(vector.iter().map(|value| f64::from(*value)).collect())
        }
    }
}

/// Independent `f64` accumulators in [`dot`]. Eight is the width Zen-class
/// cores saturate with packed `f64` adds; the value is a source constant so
/// the summation order never depends on what the backend decides to emit.
const DOT_LANES: usize = 8;

/// `Σ a[i]·b[i]` over [`DOT_LANES`] independent `f64` accumulators.
///
/// Each lane is updated elementwise and the lanes fold in a fixed order, so
/// there is no floating-point reassociation for the backend to invent: LLVM
/// emits packed multiply/add for whatever vector width the target has, with
/// no `target_feature`, intrinsic or dispatch table here. The result is the
/// same on every target, vectorized or not.
///
/// The right-hand side is generic so the trainer's `f64` centroids and the
/// frozen `f32` centroid table share one kernel: `f32 -> f64` widening is
/// exact, so both monomorphizations compute the same values.
///
/// # Panics
/// Never: the caller guarantees equal lengths, and a shorter right-hand side
/// only shortens the two `zip`s (the `debug_assert` catches it in tests).
#[inline]
pub fn dot<B: Copy + Into<f64>>(a: &[f32], b: &[B]) -> f64 {
    debug_assert_eq!(a.len(), b.len(), "dot operands must have one length");
    let mut lanes = [0.0_f64; DOT_LANES];
    let (a_chunks, a_tail) = a.as_chunks::<DOT_LANES>();
    let (b_chunks, b_tail) = b.as_chunks::<DOT_LANES>();
    for (left, right) in a_chunks.iter().zip(b_chunks) {
        for (lane, (&value, &center)) in lanes.iter_mut().zip(left.iter().zip(right)) {
            *lane += f64::from(value) * center.into();
        }
    }
    let mut sum = 0.0_f64;
    for lane in lanes {
        sum += lane;
    }
    for (&value, center) in a_tail.iter().zip(b_tail) {
        sum += f64::from(value) * (*center).into();
    }
    sum
}

/// Apply the row-major rotation: `y[i] = Σ_j R[i][j]·v[j]`, accumulated in
/// `f64`, stored as `f32` — the frozen matrix's convention
/// ([`crate::training::Training::apply_rotation`] reads the same matrix).
#[must_use]
pub fn rotate(rotation: &[f32], vector: &[f64], dimension: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(dimension);
    for row in rotation.chunks_exact(dimension) {
        let sum = dot(row, vector);
        // The frozen convention stores the rotated vector as f32.
        #[allow(clippy::cast_possible_truncation)]
        out.push(sum as f32);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The lane kernel must keep every element: ten elements exercise one
    /// full eight-lane chunk plus a two-element tail, and small integers are
    /// exact in `f64`, so the hand-derived sums are exact assertions. A
    /// kernel that dropped the tail or only accumulated lane zero fails.
    #[test]
    fn dot_kernel_covers_full_lanes_and_tail() {
        let values = [1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        assert_eq!(dot(&values, &[1.0_f64; 10]), 55.0);
        assert_eq!(dot(&values, &[1.0_f32; 10]), 55.0);
        let lanes = [1.0_f32, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0];
        let weights = [1.0_f64, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0];
        assert_eq!(dot(&lanes, &weights), 30.0);
    }

    /// Hand-built asymmetric matrix: reading the matrix column-major would
    /// yield `[7, 4, 7]` instead, so this pins the row-major convention the
    /// frozen artifact documents.
    #[test]
    fn rotation_applies_rows_to_the_vector() {
        let rotation = vec![1.0, 2.0, 0.0, 0.0, 1.0, 2.0, 2.0, 0.0, 1.0];
        let vector = [1.0_f64, 2.0, 3.0];
        assert_eq!(rotate(&rotation, &vector, 3), vec![5.0, 8.0, 5.0]);
    }

    /// Cosine halves the work only if the widened vector is divided by the
    /// norm the same way on both sides: 3-4-5 is exact in `f64`, so the
    /// expected unit vector is `[0.6, 0.8]` exactly.
    #[test]
    fn cosine_normalization_divides_by_the_norm() {
        assert_eq!(
            preprocess(Normalization::UnitL2, &[3.0, 4.0]),
            Ok(vec![0.6, 0.8])
        );
        assert_eq!(
            preprocess(Normalization::UnitL2, &[0.0, 0.0]),
            Err(Unencodable::ZeroNorm)
        );
    }

    /// Plain storage must widen `f32` exactly and keep the raw values: the
    /// `0.1_f32` widening is not the `0.1_f64` literal, so a kernel that
    /// re-parsed decimal text or narrowed early fails here.
    #[test]
    fn plain_storage_widens_without_repruning() {
        let widened = preprocess(Normalization::None, &[0.1_f32, -2.0]).unwrap();
        assert_eq!(widened, vec![f64::from(0.1_f32), -2.0]);
        assert_ne!(widened[0], 0.1_f64);
        assert_eq!(
            preprocess(Normalization::None, &[f32::INFINITY]),
            Err(Unencodable::NonFinite)
        );
        assert_eq!(
            preprocess(Normalization::None, &[f32::NAN]),
            Err(Unencodable::NonFinite)
        );
    }

    /// A non-finite coordinate under cosine surfaces as the norm diagnostic:
    /// both sides report the same reason for the same row, and neither
    /// variant's message may drift (the build's fallback reason is stored).
    #[test]
    fn unencodable_reasons_keep_their_messages() {
        assert_eq!(
            Unencodable::ZeroNorm.message(),
            "the vector norm is zero or non-finite under cosine normalization"
        );
        assert_eq!(
            Unencodable::NonFinite.message(),
            "non-finite vector coordinates are unencodable"
        );
    }
}
