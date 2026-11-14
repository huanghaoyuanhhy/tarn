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
//! These are approximate scores, not distances between reconstructed vectors
//! and not safe pruning bounds. The L2 clamp follows Faiss and means the
//! returned value is not itself an unbiased estimator. See the crate README
//! for pinned upstream references and the intentional numerical differences.

use std::sync::Arc;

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
    /// negative. Scoring a restored code through
    /// [`PreparedQuery::estimate`] keeps the existing context-mismatch and
    /// numeric checks; a code attached to a different quantizer instance
    /// still fails with [`RabitqError::ContextMismatch`].
    ///
    /// # Errors
    /// Returns [`RabitqError::InvalidCode`] for wrong lengths, set tail bits or
    /// invalid factor values.
    pub fn restore_code(
        &self,
        sign_bits: &[u8],
        bias: f32,
        multiplier: f32,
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
        Ok(EncodedVector {
            parameters: Arc::clone(&self.parameters),
            sign_bits: sign_bits.into(),
            factors: [bias, multiplier],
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
        let (blocks, tail) = vector.as_chunks::<8>();
        let (centers, center_tail) = self.centroid().as_chunks::<8>();
        let [squared, l1, ip_bias] = encode_blocks::<IP>(blocks, centers, &mut sign_bits);
        let mut norm_squared = squared.into_iter().map(f64::from).sum::<f64>();
        let mut norm_l1 = l1.into_iter().map(f64::from).sum::<f64>();
        let mut bias = ip_bias.into_iter().map(f64::from).sum::<f64>();
        for (lane, (&value, &center)) in tail.iter().zip(center_tail).enumerate() {
            sign_bits[blocks.len()] |= u8::from(value > center) << lane;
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
        Ok(EncodedVector {
            parameters: Arc::clone(&self.parameters),
            sign_bits: sign_bits.into_boxed_slice(),
            factors: [bias, multiplier],
        })
    }

    #[cold]
    fn encode_wide<const IP: bool>(&self, vector: &[f32]) -> Result<EncodedVector, RabitqError> {
        let mut sign_bits = vec![0u8; self.dimension().div_ceil(8)];
        // Four lanes per statistic keep the three reductions independent
        // without the register pressure of three eight-lane accumulators.
        let mut squared = [0.0; 4];
        let mut l1 = [0.0; 4];
        let mut ip_bias = [0.0; 4];
        let (blocks, tail) = vector.as_chunks::<8>();
        let (centers, center_tail) = self.centroid().as_chunks::<8>();
        for ((values, centers), bits) in blocks.iter().zip(centers).zip(&mut sign_bits) {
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
        Ok(EncodedVector {
            parameters: Arc::clone(&self.parameters),
            sign_bits: sign_bits.into_boxed_slice(),
            factors: [finite_f32(bias)?, finite_f32(multiplier)?],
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
) -> [[f32; 8]; 3] {
    let mut squared = [0.0; 8];
    let mut l1 = [0.0; 8];
    let mut ip_bias = [0.0; 8];
    for ((values, centers), bits) in vectors.iter().zip(centers).zip(signs) {
        let mut byte = 0;
        for lane in 0..8 {
            byte |= u8::from(values[lane] > centers[lane]) << lane;
            let residual = values[lane] - centers[lane];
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

/// Packed one-bit residual signs and two metric-specific f32 factors.
///
/// Construction is restricted to [`RaBitQ::encode`], keeping dimensions,
/// padding, finite factors and context valid. This is an in-memory algorithm
/// value; its Rust layout is not a serialization contract.
#[derive(Clone, Debug)]
pub struct EncodedVector {
    parameters: Arc<Parameters>,
    sign_bits: Box<[u8]>,
    factors: [f32; 2],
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
