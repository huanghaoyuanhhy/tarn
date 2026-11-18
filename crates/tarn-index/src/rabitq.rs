//! One-bit `RaBitQ` with floating-point queries.
//!
//! All vectors, queries and the centroid must already have undergone the
//! **same orthogonal rotation**. This module does not train or apply it.
//! Rotation is necessary for the statistical quality of the estimator;
//! encoding unrotated data is useful for reference tests but does not supply
//! the randomized algorithm's guarantees.
//!
//! For residual `r = x - c`, let `a = ||r||²`, `l = ||r||₁`, and let `s` be
//! the sign vector (strictly positive coordinates are +1, all others -1).
//! Store packed signs and two f32 factors:
//!
//! - `b = a` for squared L2, or `b = a - ||x||²` for inner product;
//! - `m = a * sqrt(d) / l`, or zero when the residual is exactly zero.
//!
//! For `t = q - c`, `z = dot(s, t) / sqrt(d)`, the squared-L2 estimate is
//! `max(0, b + ||t||² - 2*m*z)`. The inner-product estimate is
//! `-0.5 * (b + ||t||² - 2*m*z - ||q||²)`; it is not clamped.
//!
//! The refine codes quantize the same residual with **signed 8-bit scalar
//! quantization and a per-vector scale**: `s = max|u_d| / 127` and
//! `q8_d = round(u_d / s)` stored as two's-complement bytes, one byte per
//! dimension plus the f32 scale. The refine stage scores the exact metric
//! against the *dequantized reconstruction* `x̂ = c + s·q8` — for squared
//! L2 the estimate `‖r̂‖² + ‖t‖² − 2·s·⟨q8, t⟩` is that true squared
//! distance (the `Σq8²` term is derived from the code bytes at query time,
//! so no second factor is stored and no `s²·Σq8²` value can underflow);
//! for inner product it is `⟨q, c⟩ + s·(⟨q8, t⟩ + ⟨q8, c⟩)`. The
//! maximum-magnitude coordinate is exactly ±127 by construction, so no
//! clamping ever fires. A scale too small to represent as a positive f32
//! degrades to the sentinel: zero scale and all-zero bytes, the row
//! scoring as exactly the centroid. The coarse ranking stage keeps its
//! 1-bit estimates while the refine stage re-scores retained candidates
//! through [`PreparedQuery::estimate_sq8_code`]. A zero residual keeps
//! the sentinel convention: zero scale and all-zero code bytes.
//!
//! The coarse 1-bit scores are approximate estimator values, not
//! reconstructed distances and not safe pruning bounds; the refine SQ8
//! scores are exact for `x̂` but inherit `‖x̂ − x‖` as ranking noise. The
//! L2 clamp follows Faiss and means the coarse value is not itself an
//! unbiased estimator. See the crate README for pinned upstream references
//! and the intentional numerical differences.

use std::sync::Arc;

use crate::plan::refine_code_len_bytes;

/// Native score returned by [`PreparedQuery::estimate`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Metric {
    /// Nonnegative squared Euclidean distance; smaller is better.
    SquaredL2,
    /// Inner product; larger is better. Negative estimates are preserved.
    ///
    /// For cosine, normalize the original vectors and queries before their
    /// common rotation, and use this metric. Zero-vector semantics belong to
    /// the caller; this quantizer does not perform normalization.
    InnerProduct,
}

/// Invalid inputs or an estimate that cannot be represented as finite f32.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum RabitqError {
    #[error("RaBitQ requires a nonempty centroid")]
    EmptyDimension,
    #[error("expected dimension {expected}, got {actual}")]
    DimensionMismatch { expected: usize, actual: usize },
    #[error("coordinate {index} is not finite")]
    NonFiniteInput { index: usize },
    #[error("RaBitQ factors or estimate exceed the finite f32 range")]
    NumericOverflow,
    #[error("RaBitQ code does not satisfy the encoding invariants")]
    InvalidCode,
    #[error("RaBitQ query and code were prepared by different quantizers")]
    ContextMismatch,
}

#[derive(Debug)]
struct Parameters {
    metric: Metric,
    centroid: Box<[f32]>,
    sqrt_dimension: f64,
    centroid_norm_squared: f64,
    min_normal_squared: f64,
}

/// One metric and one centroid in an externally chosen rotation space.
///
/// Cloning shares the immutable context. Codes and queries from those clones
/// can be mixed; those from independently constructed quantizers cannot,
/// even if their dimensions or centroids happen to match. This catches
/// accidental mixing of clusters or metrics without comparing centroids on
/// every score. The caller must still ensure a consistent external rotation.
#[derive(Clone, Debug)]
pub struct RaBitQ {
    parameters: Arc<Parameters>,
}

impl RaBitQ {
    /// Construct a quantizer with the already-rotated centroid.
    ///
    /// # Errors
    /// Returns [`RabitqError::EmptyDimension`] for an empty centroid, or
    /// [`RabitqError::NonFiniteInput`] for a NaN or infinite coordinate.
    #[allow(clippy::cast_precision_loss)] // Dimension is backed by an allocated slice.
    pub fn new(metric: Metric, centroid: Vec<f32>) -> Result<Self, RabitqError> {
        if centroid.is_empty() {
            return Err(RabitqError::EmptyDimension);
        }
        if let Some(index) = tarn_core::query::validate_finite(&centroid) {
            return Err(RabitqError::NonFiniteInput { index });
        }
        let sqrt_dimension = (centroid.len() as f64).sqrt();
        let centroid_norm_squared = centroid.iter().map(|&x| f64::from(x).powi(2)).sum();
        let min_normal_squared = f64::from(f32::MIN_POSITIVE) * centroid.len() as f64;
        Ok(Self {
            parameters: Arc::new(Parameters {
                metric,
                centroid: centroid.into_boxed_slice(),
                sqrt_dimension,
                centroid_norm_squared,
                min_normal_squared,
            }),
        })
    }

    #[must_use]
    pub fn dimension(&self) -> usize {
        self.parameters.centroid.len()
    }

    #[must_use]
    pub fn metric(&self) -> Metric {
        self.parameters.metric
    }

    /// The centroid in the externally chosen rotation space.
    #[must_use]
    pub fn centroid(&self) -> &[f32] {
        &self.parameters.centroid
    }

    /// Logical bytes per encoded row: packed signs plus two f32 factors.
    ///
    /// This excludes the in-memory context/allocations and does not define
    /// an on-disk format or a native struct layout.
    #[must_use]
    pub fn code_size(&self) -> usize {
        self.dimension().div_ceil(8) + 2 * size_of::<f32>()
    }

    /// Re-attach code bytes restored from a persisted format to this
    /// quantizer's context.
    ///
    /// Persistence restores parameters and codes as bytes; the restored
    /// quantizer is a *fresh* context — an `Arc` identity is never
    /// serialized — so codes read back from disk must be attached through
    /// this constructor instead of deserializing Rust objects. It performs
    /// the same validation [`RaBitQ::encode`] outputs satisfy: the byte
    /// length is exactly `ceil(d / 8)`, the last byte's unused high bits
    /// are clear, the multiplier is finite and nonnegative (it is a
    /// product of nonnegative terms), and the bias is finite and, for
    /// squared L2, nonnegative (`||x-c||²`). The inner-product bias may be
    /// negative. The refine code and scale are validated the same way
    /// (length `d`, a finite nonnegative scale), and both sentinels must
    /// agree: a zero residual is a zero multiplier *and* a zero refine
    /// scale. Scoring a restored code through [`PreparedQuery::estimate`]
    /// or [`PreparedQuery::estimate_sq8_code`] keeps the existing
    /// context-mismatch and numeric checks; a code attached to a
    /// different quantizer instance still fails with
    /// [`RabitqError::ContextMismatch`].
    ///
    /// # Errors
    /// Returns [`RabitqError::InvalidCode`] for wrong lengths, set tail bits or
    /// invalid factor values.
    pub fn restore_code(
        &self,
        sign_bits: &[u8],
        bias: f32,
        multiplier: f32,
        refine_code: &[u8],
        refine_scale: f32,
    ) -> Result<EncodedVector, RabitqError> {
        let code_len = self.dimension().div_ceil(8);
        if sign_bits.len() != code_len {
            return Err(RabitqError::InvalidCode);
        }
        if crate::bitset::code_tail_bits_set(
            sign_bits,
            u64::try_from(self.dimension() % 8).unwrap_or(0),
        ) {
            return Err(RabitqError::InvalidCode);
        }
        if !bias.is_finite() || !multiplier.is_finite() || multiplier < 0.0 {
            return Err(RabitqError::InvalidCode);
        }
        // A zero multiplier identifies an exactly-zero residual, whose
        // sign bits are all clear; anything else would corrupt the
        // inner product's zero-residual special case.
        if multiplier == 0.0 && sign_bits.iter().any(|&byte| byte != 0) {
            return Err(RabitqError::InvalidCode);
        }
        if self.metric() == Metric::SquaredL2 && bias < 0.0 {
            return Err(RabitqError::InvalidCode);
        }
        let refine = validate_refine_bytes(self.dimension(), refine_code, refine_scale)?;
        if (multiplier == 0.0) != (refine_scale == 0.0) {
            return Err(RabitqError::InvalidCode);
        }
        Ok(EncodedVector {
            parameters: Arc::clone(&self.parameters),
            sign_bits: sign_bits.into(),
            factors: [bias, multiplier],
            refine_code: refine_code.into(),
            refine_scale: refine,
        })
    }

    /// Encode an already-rotated vector relative to this centroid.
    ///
    /// Signs use LSB-first packing, with bit `i % 8` in byte `i / 8` set
    /// exactly when the residual coordinate is positive. Unused high bits
    /// of the last byte are zero. A vector equal to the centroid is valid.
    /// Complete blocks use eight independent f32 accumulation lanes; tails
    /// and factor finalization use f64. Extreme residual norms and nonfinite
    /// statistics are recomputed in f64 from the original inputs. Rounding
    /// may differ from a sequential f64 sum, including subnormal products.
    ///
    /// # Errors
    /// Returns [`RabitqError::DimensionMismatch`] or [`RabitqError::NonFiniteInput`] for
    /// invalid input, and [`RabitqError::NumericOverflow`] if a stored factor would
    /// overflow f32.
    pub fn encode(&self, vector: &[f32]) -> Result<EncodedVector, RabitqError> {
        self.validate(vector)?;
        match self.metric() {
            Metric::SquaredL2 => self.encode_impl::<false>(vector),
            Metric::InnerProduct => self.encode_impl::<true>(vector),
        }
    }

    fn encode_impl<const IP: bool>(&self, vector: &[f32]) -> Result<EncodedVector, RabitqError> {
        let mut sign_bits = vec![0u8; self.dimension().div_ceil(8)];
        let mut residuals = vec![0.0_f32; self.dimension()];
        let (blocks, tail) = vector.as_chunks::<8>();
        let (centers, center_tail) = self.centroid().as_chunks::<8>();
        let (residual_blocks, _) = residuals.as_chunks_mut::<8>();
        let [squared, l1, ip_bias] =
            encode_blocks::<IP>(blocks, centers, &mut sign_bits, residual_blocks);
        let mut norm_squared = squared.into_iter().map(f64::from).sum::<f64>();
        let mut norm_l1 = l1.into_iter().map(f64::from).sum::<f64>();
        let mut bias = ip_bias.into_iter().map(f64::from).sum::<f64>();
        for (lane, (&value, &center)) in tail.iter().zip(center_tail).enumerate() {
            sign_bits[blocks.len()] |= u8::from(value > center) << lane;
            residuals[blocks.len() * 8 + lane] = value - center;
            let (value, center) = (f64::from(value), f64::from(center));
            let residual = value - center;
            norm_squared += residual * residual;
            norm_l1 += residual.abs();
            if IP {
                bias += center * (center - 2.0 * value);
            }
        }
        let bias = if IP { bias } else { norm_squared };
        // Recompute nonfinite statistics and extreme residual norms from the
        // original inputs. A tiny nonzero residual must not become a centroid
        // code. This does not recover every small term lost to f32 rounding.
        if !self.use_narrow_norm(norm_squared) || !norm_l1.is_finite() || !bias.is_finite() {
            return self.encode_wide::<IP>(vector);
        }
        let multiplier = norm_squared / norm_l1 * self.parameters.sqrt_dimension;
        let (Ok(bias), Ok(multiplier)) = (finite_f32(bias), finite_f32(multiplier)) else {
            return self.encode_wide::<IP>(vector);
        };
        let residuals: Vec<f64> = residuals.into_iter().map(f64::from).collect();
        let (refine_code, refine_scale) = sq8_codes(&residuals)?;
        Ok(EncodedVector {
            parameters: Arc::clone(&self.parameters),
            sign_bits: sign_bits.into_boxed_slice(),
            factors: [bias, multiplier],
            refine_code,
            refine_scale,
        })
    }

    #[cold]
    fn encode_wide<const IP: bool>(&self, vector: &[f32]) -> Result<EncodedVector, RabitqError> {
        let mut sign_bits = vec![0u8; self.dimension().div_ceil(8)];
        let mut residuals = vec![0.0_f64; self.dimension()];
        // Four lanes per statistic keep the three reductions independent
        // without the register pressure of three eight-lane accumulators.
        let mut squared = [0.0; 4];
        let mut l1 = [0.0; 4];
        let mut ip_bias = [0.0; 4];
        let (blocks, tail) = vector.as_chunks::<8>();
        let (centers, center_tail) = self.centroid().as_chunks::<8>();
        for (((values, centers), bits), residual_block) in blocks
            .iter()
            .zip(centers)
            .zip(&mut sign_bits)
            .zip(residuals.as_chunks_mut::<8>().0)
        {
            let mut signs = 0u8;
            for lane in 0..8 {
                // For finite inputs this comparison is equivalent to testing
                // the f64 residual, without narrowing the subtraction to f32.
                signs |= u8::from(values[lane] > centers[lane]) << lane;
            }
            for offset in [0, 4] {
                for lane in 0..4 {
                    let value = f64::from(values[offset + lane]);
                    let center = f64::from(centers[offset + lane]);
                    let residual = value - center;
                    residual_block[offset + lane] = residual;
                    squared[lane] += residual * residual;
                    l1[lane] += residual.abs();
                    if IP {
                        // ||x-c||² - ||x||² = Σ c*(c-2*x), avoiding cancellation
                        // between large squared norms when the centroid is small.
                        ip_bias[lane] += center * (center - 2.0 * value);
                    }
                }
            }
            *bits = signs;
        }
        for (lane, (&value, &center)) in tail.iter().zip(center_tail).enumerate() {
            let (value, center) = (f64::from(value), f64::from(center));
            let residual = value - center;
            sign_bits[blocks.len()] |= u8::from(residual > 0.0) << lane;
            residuals[blocks.len() * 8 + lane] = residual;
            let lane = lane % 4;
            squared[lane] += residual * residual;
            l1[lane] += residual.abs();
            if IP {
                ip_bias[lane] += center * (center - 2.0 * value);
            }
        }
        let norm_squared = squared.iter().sum::<f64>();
        let norm_l1 = l1.iter().sum::<f64>();
        let multiplier = if norm_l1 == 0.0 {
            0.0
        } else {
            norm_squared / norm_l1 * self.parameters.sqrt_dimension
        };
        let bias = if IP {
            ip_bias.iter().sum::<f64>()
        } else {
            norm_squared
        };
        let (refine_code, refine_scale) = sq8_codes(&residuals)?;
        Ok(EncodedVector {
            parameters: Arc::clone(&self.parameters),
            sign_bits: sign_bits.into_boxed_slice(),
            factors: [finite_f32(bias)?, finite_f32(multiplier)?],
            refine_code,
            refine_scale,
        })
    }

    /// Prepare an already-rotated query once for scoring this cluster.
    ///
    /// The residual remains floating point (Faiss's `qb = 0` path). Query
    /// preparation is independent of the number of encoded vectors.
    /// Normal-range residuals and norm accumulators use f32. Extreme norms
    /// fall back to f64 residuals and arithmetic. The centroid inner product
    /// always uses f64 to preserve the zero-residual code's special case.
    ///
    /// # Errors
    /// Returns [`RabitqError::DimensionMismatch`] or [`RabitqError::NonFiniteInput`] for
    /// invalid input. A later estimate may return [`RabitqError::NumericOverflow`].
    pub fn prepare_query(&self, query: &[f32]) -> Result<PreparedQuery, RabitqError> {
        self.validate(query)?;
        Ok(match self.metric() {
            Metric::SquaredL2 => self.prepare_query_impl::<false>(query),
            Metric::InnerProduct => self.prepare_query_impl::<true>(query),
        })
    }

    fn prepare_query_impl<const IP: bool>(&self, query: &[f32]) -> PreparedQuery {
        let mut residual = vec![0.0_f32; self.dimension()];
        let mut squared = [0.0_f32; 8];
        let mut centroid_dot_query = [0.0_f64; 4];
        let (blocks, tail) = query.as_chunks::<8>();
        let (centers, center_tail) = self.centroid().as_chunks::<8>();
        let (outputs, output_tail) = residual.as_chunks_mut::<8>();
        for ((values, centers), output) in blocks.iter().zip(centers).zip(outputs) {
            let differences = std::array::from_fn(|lane| values[lane] - centers[lane]);
            for lane in 0..8 {
                squared[lane] += differences[lane] * differences[lane];
            }
            if IP {
                // Preserve the centroid's exact-score special case, including
                // cancellation that is finite but inaccurate in f32.
                for offset in [0, 4] {
                    for lane in 0..4 {
                        centroid_dot_query[lane] +=
                            f64::from(values[offset + lane]) * f64::from(centers[offset + lane]);
                    }
                }
            }
            *output = differences;
        }
        let mut norm_squared = squared.into_iter().map(f64::from).sum::<f64>();
        let mut centroid_dot_query = centroid_dot_query.into_iter().sum::<f64>();
        for ((&value, &center), output) in tail.iter().zip(center_tail).zip(output_tail) {
            let diff = value - center;
            *output = diff;
            norm_squared += f64::from(diff).powi(2);
            if IP {
                centroid_dot_query += f64::from(value) * f64::from(center);
            }
        }
        if !self.use_narrow_norm(norm_squared) {
            return self.prepare_query_wide::<IP>(query);
        }
        PreparedQuery {
            parameters: Arc::clone(&self.parameters),
            residual: QueryResidual::Narrow(residual.into_boxed_slice()),
            additive: if IP {
                2.0 * centroid_dot_query - self.parameters.centroid_norm_squared
            } else {
                norm_squared
            },
            centroid_dot_query,
        }
    }

    #[cold]
    fn prepare_query_wide<const IP: bool>(&self, query: &[f32]) -> PreparedQuery {
        // Initialize the entire output once, removing Vec::push capacity
        // checks and possible growth calls from the arithmetic loop.
        let mut residual = vec![0.0; self.dimension()];
        let mut additive = [0.0; 4];
        let mut centroid_dot_query = [0.0; 4];
        let (blocks, tail) = query.as_chunks::<8>();
        let (centers, center_tail) = self.centroid().as_chunks::<8>();
        let (outputs, output_tail) = residual.as_chunks_mut::<8>();
        for ((values, centers), output) in blocks.iter().zip(centers).zip(outputs) {
            // Stage a complete block before writing it: interleaving scalar
            // output stores with the reductions inhibits SLP vectorization.
            let values = values.map(f64::from);
            let centers = centers.map(f64::from);
            let differences = std::array::from_fn(|lane| values[lane] - centers[lane]);
            for offset in [0, 4] {
                for lane in 0..4 {
                    let value = values[offset + lane];
                    let center = centers[offset + lane];
                    let diff = differences[offset + lane];
                    if IP {
                        additive[lane] += center * (2.0 * value - center);
                        centroid_dot_query[lane] += center * value;
                    } else {
                        additive[lane] += diff * diff;
                    }
                }
            }
            *output = differences;
        }
        for (lane, ((&value, &center), output)) in
            tail.iter().zip(center_tail).zip(output_tail).enumerate()
        {
            let (value, center) = (f64::from(value), f64::from(center));
            let diff = value - center;
            *output = diff;
            let lane = lane % 4;
            if IP {
                additive[lane] += center * (2.0 * value - center);
                centroid_dot_query[lane] += center * value;
            } else {
                additive[lane] += diff * diff;
            }
        }
        PreparedQuery {
            parameters: Arc::clone(&self.parameters),
            residual: QueryResidual::Wide(residual.into_boxed_slice()),
            additive: additive.iter().sum(),
            centroid_dot_query: centroid_dot_query.iter().sum(),
        }
    }

    fn validate(&self, vector: &[f32]) -> Result<(), RabitqError> {
        if vector.len() != self.dimension() {
            return Err(RabitqError::DimensionMismatch {
                expected: self.dimension(),
                actual: vector.len(),
            });
        }
        match tarn_core::query::validate_finite(vector) {
            Some(index) => Err(RabitqError::NonFiniteInput { index }),
            None => Ok(()),
        }
    }

    fn use_narrow_norm(&self, squared: f64) -> bool {
        // Keep away from both underflow and the f32 overflow rounding boundary.
        // The upper bound also limits every signed-dot partial sum, including
        // queries whose positive and negative coordinates nearly cancel.
        squared >= self.parameters.min_normal_squared && squared <= f64::from(f32::MAX) * 0.5
    }
}

// Keep horizontal reductions in the caller. Inlining them into this loop
// makes LLVM pack unrelated statistics instead of adjacent coordinates.
#[inline(never)]
fn encode_blocks<const IP: bool>(
    vectors: &[[f32; 8]],
    centers: &[[f32; 8]],
    signs: &mut [u8],
    residuals: &mut [[f32; 8]],
) -> [[f32; 8]; 3] {
    let mut squared = [0.0; 8];
    let mut l1 = [0.0; 8];
    let mut ip_bias = [0.0; 8];
    for (((values, centers), bits), out) in vectors
        .iter()
        .zip(centers)
        .zip(signs)
        .zip(residuals.iter_mut())
    {
        let diffs = std::array::from_fn(|lane| values[lane] - centers[lane]);
        *out = diffs;
        let mut byte = 0;
        for lane in 0..8 {
            byte |= u8::from(values[lane] > centers[lane]) << lane;
            let residual = diffs[lane];
            squared[lane] += residual * residual;
            l1[lane] += residual.abs();
            if IP {
                ip_bias[lane] += centers[lane] * (centers[lane] - 2.0 * values[lane]);
            }
        }
        *bits = byte;
    }
    [squared, l1, ip_bias]
}

/// Packed one-bit residual signs, the SQ8 refine codes, and the metric-specific
/// f32 factors.
///
/// Construction is restricted to [`RaBitQ::encode`], keeping dimensions,
/// padding, finite factors and context valid. This is an in-memory algorithm
/// value; its Rust layout is not a serialization contract.
#[derive(Clone, Debug)]
pub struct EncodedVector {
    parameters: Arc<Parameters>,
    sign_bits: Box<[u8]>,
    factors: [f32; 2],
    refine_code: Box<[u8]>,
    refine_scale: f32,
}

impl EncodedVector {
    /// LSB-first signs. Zero residual coordinates and padding bits are zero.
    #[must_use]
    pub fn sign_bits(&self) -> &[u8] {
        &self.sign_bits
    }

    /// `[bias, multiplier]` in Faiss's one-bit factor convention.
    ///
    /// `bias` is `||x-c||²` for L2, or `||x-c||² - ||x||²` for IP.
    /// `multiplier` is `||x-c||² * sqrt(d) / ||x-c||₁` (zero for `x=c`).
    #[must_use]
    pub fn factors(&self) -> [f32; 2] {
        self.factors
    }

    /// The SQ8 refine codes: one signed byte per dimension, two's-complement,
    /// all zero exactly when the residual is zero.
    #[must_use]
    pub fn refine_code(&self) -> &[u8] {
        &self.refine_code
    }

    /// The refine scale `max|u_d| / 127`; zero exactly for a zero residual,
    /// where it pairs with the coarse multiplier's zero sentinel.
    #[must_use]
    pub fn refine_scale(&self) -> f32 {
        self.refine_scale
    }
}

/// Floating-point query residual and precomputed additive term for a cluster.
#[derive(Clone, Debug)]
pub struct PreparedQuery {
    parameters: Arc<Parameters>,
    residual: QueryResidual,
    additive: f64,
    centroid_dot_query: f64,
}

#[derive(Clone, Debug)]
enum QueryResidual {
    Narrow(Box<[f32]>),
    Wide(Box<[f64]>),
}

impl PreparedQuery {
    /// Estimate a native-metric score using the packed code directly.
    ///
    /// Squared L2 is clamped to zero; inner product preserves its sign.
    /// The kernel uses eight independent accumulators over fixed-size blocks
    /// so LLVM can vectorize across lanes without reordering their sums.
    /// The partial final byte is handled separately. No CPU-specific
    /// instructions or relaxed floating-point semantics are required.
    ///
    /// # Errors
    /// Returns [`RabitqError::ContextMismatch`] for a code from another quantizer
    /// and [`RabitqError::NumericOverflow`] if the score cannot fit in finite f32.
    pub fn estimate(&self, code: &EncodedVector) -> Result<f32, RabitqError> {
        if !Arc::ptr_eq(&self.parameters, &code.parameters) {
            return Err(RabitqError::ContextMismatch);
        }
        self.estimate_code(&code.sign_bits, code.factors[0], code.factors[1])
    }

    /// Score raw code bytes against this prepared query — the batch entry
    /// point for readers that validated the row invariants against the
    /// persisted format (code length, clear tail bits, finite factors)
    /// before borrowing the bytes. Equivalent to scoring an
    /// [`EncodedVector`] restored into this context, without the per-row
    /// allocation.
    ///
    /// # Errors
    /// Returns [`RabitqError::InvalidCode`] for code bytes whose length or
    /// factor values cannot satisfy the encoding invariants, and
    /// [`RabitqError::NumericOverflow`] if the score cannot fit in finite
    /// f32.
    pub fn estimate_code(
        &self,
        sign_bits: &[u8],
        bias: f32,
        multiplier: f32,
    ) -> Result<f32, RabitqError> {
        let expected_len = self.parameters.centroid.len().div_ceil(8);
        if sign_bits.len() != expected_len {
            return Err(RabitqError::InvalidCode);
        }
        if !bias.is_finite() || !multiplier.is_finite() || multiplier < 0.0 {
            return Err(RabitqError::InvalidCode);
        }
        // A zero multiplier identifies an exactly-zero residual, whose sign
        // bits are all clear — the same invariant [`RaBitQ::restore_code`]
        // enforces for restored codes.
        if multiplier == 0.0 && sign_bits.iter().any(|&byte| byte != 0) {
            return Err(RabitqError::InvalidCode);
        }
        if self.parameters.metric == Metric::SquaredL2 && bias < 0.0 {
            return Err(RabitqError::InvalidCode);
        }
        // A zero residual represents the known centroid exactly. Avoid
        // cancellation between its rounded f32 bias and the f64 query term:
        // with c=12345 and q=0, that subtraction would incorrectly give -0.5.
        // For finite f32 inputs, a nonzero residual's multiplier is at least
        // the smallest positive f32, so zero identifies this case exactly.
        if self.parameters.metric == Metric::InnerProduct && multiplier == 0.0 {
            return finite_f32(self.centroid_dot_query);
        }
        let dot = match &self.residual {
            QueryResidual::Narrow(values) => signed_dot(values, sign_bits),
            QueryResidual::Wide(values) => signed_dot_wide(values, sign_bits),
        } / self.parameters.sqrt_dimension;
        let [bias, multiplier] = [bias, multiplier].map(f64::from);
        let cross = multiplier * dot;
        let estimate = match self.parameters.metric {
            Metric::SquaredL2 => (bias + self.additive - 2.0 * cross).max(0.0),
            Metric::InnerProduct => 0.5 * (self.additive - bias) + cross,
        };
        finite_f32(estimate)
    }

    /// Score persisted refine code bytes against this prepared query — the
    /// refine stage's batch entry point. The bytes and the scale follow the
    /// same validated conventions [`RaBitQ::restore_code`] enforces for the
    /// coarse code: exact `d` length, a finite nonnegative scale whose zero
    /// value pairs with all-zero code bytes.
    ///
    /// The estimate is the exact metric against the dequantized
    /// reconstruction `x̂ = c + s·q8`: squared L2 returns
    /// `‖r̂‖² + ‖t‖² − 2·s·⟨q8, t⟩` with `‖r̂‖² = s²·Σq8²` derived from the
    /// code bytes (never stored, so it cannot underflow or disagree with
    /// the scale), and inner product returns `⟨q, c⟩ + s·(⟨q8, t⟩ +
    /// ⟨q8, c⟩)`. Unlike the coarse estimator these are true distances to
    /// a representable vector; their ranking noise is only `‖x̂ − x‖`.
    ///
    /// # Errors
    /// Returns [`RabitqError::InvalidCode`] for code bytes whose length or
    /// scale values cannot satisfy the encoding invariants, and
    /// [`RabitqError::NumericOverflow`] if the score cannot fit in finite
    /// f32.
    pub fn estimate_sq8_code(
        &self,
        refine_code: &[u8],
        refine_scale: f32,
    ) -> Result<f32, RabitqError> {
        let scale =
            validate_refine_bytes(self.parameters.centroid.len(), refine_code, refine_scale)?;
        // A zero scale marks the known centroid exactly — the same special
        // case the coarse estimate keeps for its inner-product cancellation
        // hazard.
        if self.parameters.metric == Metric::InnerProduct && scale == 0.0 {
            return finite_f32(self.centroid_dot_query);
        }
        let scale = f64::from(scale);
        let estimate = match self.parameters.metric {
            Metric::SquaredL2 => {
                let (dot, sum_squares) = match &self.residual {
                    QueryResidual::Narrow(values) => sq8_stats(values, refine_code),
                    QueryResidual::Wide(values) => sq8_stats_wide(values, refine_code),
                };
                // ‖r̂ − t‖² = s²·Σq8² + ‖t‖² − 2·s·⟨q8, t⟩: exact for the
                // reconstruction, nonnegative in real arithmetic. The clamp
                // only absorbs f32 rounding at zero.
                (scale * scale * sum_squares + self.additive - 2.0 * scale * dot).max(0.0)
            }
            Metric::InnerProduct => {
                let dot = match &self.residual {
                    QueryResidual::Narrow(values) => sq8_dot(values, refine_code),
                    QueryResidual::Wide(values) => sq8_dot_wide(values, refine_code),
                };
                // ⟨q, x̂⟩ = ⟨q, c⟩ + s·(⟨q8, t⟩ + ⟨q8, c⟩).
                let centroid_dot = sq8_dot(&self.parameters.centroid, refine_code);
                self.centroid_dot_query + scale * (dot + centroid_dot)
            }
        };
        finite_f32(estimate)
    }
}

/// Signed-byte dot of the query values against the SQ8 codes: `dot(q8, t)`
/// over the codes interpreted as i8. Same eight-lane accumulation shape as
/// [`signed_dot`]; the i8 widening replaces the sign-flip trick.
fn sq8_dot(values: &[f32], codes: &[u8]) -> f64 {
    let mut sums = [0.0_f32; 8];
    let (blocks, tail) = values.as_chunks::<8>();
    for (block_index, values) in blocks.iter().enumerate() {
        let codes = &codes[block_index * 8..block_index * 8 + 8];
        for (lane, &value) in values.iter().enumerate() {
            sums[lane] += value * f32::from(i8::from_le_bytes([codes[lane]]));
        }
    }
    let mut tail_sum = 0.0;
    for (offset, &value) in tail.iter().enumerate() {
        let quantized = f64::from(i8::from_le_bytes([codes[blocks.len() * 8 + offset]]));
        tail_sum += f64::from(value) * quantized;
    }
    sums.into_iter().map(f64::from).sum::<f64>() + tail_sum
}

/// The [`sq8_dot`] shape over the wide residual path.
#[cold]
fn sq8_dot_wide(values: &[f64], codes: &[u8]) -> f64 {
    let mut sums = [0.0; 8];
    let (blocks, tail) = values.as_chunks::<8>();
    for (block_index, values) in blocks.iter().enumerate() {
        let codes = &codes[block_index * 8..block_index * 8 + 8];
        for (lane, &value) in values.iter().enumerate() {
            sums[lane] += value * f64::from(i8::from_le_bytes([codes[lane]]));
        }
    }
    let mut tail_sum = 0.0;
    for (offset, &value) in tail.iter().enumerate() {
        let quantized = f64::from(i8::from_le_bytes([codes[blocks.len() * 8 + offset]]));
        tail_sum += value * quantized;
    }
    sums.iter().sum::<f64>() + tail_sum
}

/// The [`sq8_dot`] kernel with a second accumulator for `Σq8²`, sharing one
/// pass over the code bytes. The squared sum feeds the reconstruction norm
/// `s²·Σq8²` on the L2 estimate; it is discarded for the centroid dot.
fn sq8_stats(values: &[f32], codes: &[u8]) -> (f64, f64) {
    let mut sums = [0.0_f32; 8];
    let mut squares = [0.0_f32; 8];
    let (blocks, tail) = values.as_chunks::<8>();
    for (block_index, values) in blocks.iter().enumerate() {
        let codes = &codes[block_index * 8..block_index * 8 + 8];
        for (lane, &value) in values.iter().enumerate() {
            let quantized = f32::from(i8::from_le_bytes([codes[lane]]));
            sums[lane] += value * quantized;
            squares[lane] += quantized * quantized;
        }
    }
    let mut tail_dot = 0.0;
    let mut tail_squares = 0.0;
    for (offset, &value) in tail.iter().enumerate() {
        let quantized = f64::from(i8::from_le_bytes([codes[blocks.len() * 8 + offset]]));
        tail_dot += f64::from(value) * quantized;
        tail_squares += quantized * quantized;
    }
    (
        sums.into_iter().map(f64::from).sum::<f64>() + tail_dot,
        squares.into_iter().map(f64::from).sum::<f64>() + tail_squares,
    )
}

/// The [`sq8_stats`] shape over the wide residual path.
#[cold]
fn sq8_stats_wide(values: &[f64], codes: &[u8]) -> (f64, f64) {
    let mut sums = [0.0; 8];
    let mut squares = [0.0; 8];
    let (blocks, tail) = values.as_chunks::<8>();
    for (block_index, values) in blocks.iter().enumerate() {
        let codes = &codes[block_index * 8..block_index * 8 + 8];
        for (lane, &value) in values.iter().enumerate() {
            let quantized = f64::from(i8::from_le_bytes([codes[lane]]));
            sums[lane] += value * quantized;
            squares[lane] += quantized * quantized;
        }
    }
    let mut tail_dot = 0.0;
    let mut tail_squares = 0.0;
    for (offset, &value) in tail.iter().enumerate() {
        let quantized = f64::from(i8::from_le_bytes([codes[blocks.len() * 8 + offset]]));
        tail_dot += value * quantized;
        tail_squares += quantized * quantized;
    }
    (
        sums.iter().sum::<f64>() + tail_dot,
        squares.iter().sum::<f64>() + tail_squares,
    )
}

/// Validate persisted refine code bytes against the dimension's encoding
/// invariants and return the scale. Zero scale pairs with all-zero code
/// bytes exactly as the coarse multiplier's sentinel does.
///
/// # Errors
/// [`RabitqError::InvalidCode`] for wrong lengths or invalid scale values.
fn validate_refine_bytes(dimension: usize, code: &[u8], scale: f32) -> Result<f32, RabitqError> {
    let expected_len =
        refine_code_len_bytes(u32::try_from(dimension).map_err(|_| RabitqError::InvalidCode)?);
    if code.len() != usize::try_from(expected_len).map_err(|_| RabitqError::InvalidCode)? {
        return Err(RabitqError::InvalidCode);
    }
    if !scale.is_finite() || scale < 0.0 {
        return Err(RabitqError::InvalidCode);
    }
    if scale == 0.0 && code.iter().any(|&byte| byte != 0) {
        return Err(RabitqError::InvalidCode);
    }
    Ok(scale)
}

/// Encode one residual as signed 8-bit scalar-quantized codes with a
/// per-vector scale: `s = max|u_d| / 127` and `q8_d = round(u_d / s)`,
/// stored two's-complement, one byte per dimension. The
/// maximum-magnitude coordinate quantizes to exactly ±127, so no clamping
/// ever fires and no value can overflow i8. A residual so small that its
/// scale cannot be a positive f32 degrades to the zero sentinel — the row
/// scores as exactly the centroid, mirroring how the coarse stage treats
/// residuals below its narrow-norm floor.
///
/// Deterministic: every step is a pure function of the input, so identical
/// residuals encode to identical bytes.
///
/// # Errors
/// [`RabitqError::NumericOverflow`] when the scale exceeds the finite f32
/// range (only reachable on the wide residual path).
fn sq8_codes(residuals: &[f64]) -> Result<(Box<[u8]>, f32), RabitqError> {
    let dimension = residuals.len();
    u32::try_from(dimension).map_err(|_| RabitqError::InvalidCode)?;
    let max_absolute = residuals
        .iter()
        .fold(0.0_f64, |acc, &residual| acc.max(residual.abs()));
    let scale = finite_f32(max_absolute / 127.0)?;
    // A scale that rounds to zero cannot pair with nonzero code bytes: the
    // sentinel (all-zero bytes, zero scale) is the only consistent
    // representation for a residual this small.
    if scale == 0.0 {
        return Ok((vec![0u8; dimension].into_boxed_slice(), 0.0));
    }
    // Quantize against the stored (f32-rounded) scale so the reconstruction
    // the query scores is exactly `s·q8` with the bytes it reads.
    let scale = f64::from(scale);
    let mut code = Vec::with_capacity(dimension);
    for &residual in residuals {
        let quantized = (residual / scale).round().clamp(-127.0, 127.0);
        // The clamp bounds the value to i8's range exactly.
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let byte = quantized as i8;
        code.push(i8::cast_unsigned(byte));
    }
    Ok((code.into_boxed_slice(), finite_f32(scale)?))
}

fn signed_dot(values: &[f32], signs: &[u8]) -> f64 {
    let mut sums = [0.0_f32; 8];
    let (blocks, tail) = values.as_chunks::<8>();
    let (block_codes, tail_codes) = signs.split_at(blocks.len());
    for (&bits, values) in block_codes.iter().zip(blocks) {
        let inverted = u32::from(!bits);
        for lane in 0..8 {
            // Flip only the IEEE-754 sign bit. Widening the byte before the
            // shift lets LLVM use packed integer shifts without byte inserts.
            let sign = (inverted << (31 - lane)) & 0x8000_0000;
            sums[lane] += f32::from_bits(values[lane].to_bits() ^ sign);
        }
    }
    // Updating individual entries of `sums` here inhibits full-width SLP.
    let mut tail_sum = 0.0;
    if let Some(&bits) = tail_codes.first() {
        for (lane, &value) in tail.iter().enumerate() {
            tail_sum += if bits & (1 << lane) == 0 {
                -f64::from(value)
            } else {
                f64::from(value)
            };
        }
    }
    sums.into_iter().map(f64::from).sum::<f64>() + tail_sum
}

#[cold]
fn signed_dot_wide(values: &[f64], signs: &[u8]) -> f64 {
    let mut sums = [0.0; 8];
    let (blocks, tail) = values.as_chunks::<8>();
    let (block_codes, tail_codes) = signs.split_at(blocks.len());
    for (&bits, values) in block_codes.iter().zip(blocks) {
        for lane in 0..8 {
            sums[lane] += if bits & (1 << lane) == 0 {
                -values[lane]
            } else {
                values[lane]
            };
        }
    }
    if let Some(&bits) = tail_codes.first() {
        for (lane, &value) in tail.iter().enumerate() {
            sums[lane] += if bits & (1 << lane) == 0 {
                -value
            } else {
                value
            };
        }
    }
    sums.iter().sum::<f64>()
}

#[allow(clippy::cast_possible_truncation)] // The narrowing is explicitly checked.
fn finite_f32(value: f64) -> Result<f32, RabitqError> {
    let value = value as f32;
    if value.is_finite() {
        Ok(value)
    } else {
        Err(RabitqError::NumericOverflow)
    }
}
