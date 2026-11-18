//! Capacity planning for one index build (index build design §4.2).
//!
//! Planning turns the *planned* physical row count `N_plan` and the accepted
//! sample count into the frozen shared parameters: dimension `D`, the two
//! code widths (`B = 1` coarse, 8 bits refine), the row base size, the global
//! cluster count `K` and the logical partition count `S`. All arithmetic is
//! overflow-checked; budgets must be positive; a non-empty plan always
//! satisfies `1 <= S <= K`.
//!
//! `N_plan` is a conservative capacity input summed from the plan's data
//! files' physical row counts — it neither promises visible nor encodable
//! rows. The *audited* count `N_indexed` only exists after whole-file
//! acceptance in a real build (phase 2); [`sum_indexed_rows`] provides its
//! overflow-checked accumulation so the two counts never get conflated.
//! Deletes, NULLs and trailing whole-file fallbacks can make the two
//! diverge widely.

/// The coarse ranking stage freezes one bit per dimension (`RaBitQ`, 1 bit).
pub const BITS_PER_DIM: u8 = 1;

/// Bytes per row of refine (refine) codes: the SQ8 encoding stores one
/// signed byte per dimension (`crates/tarn-index/src/rabitq.rs`), pinned by
/// `VectorConfig`'s `refine_encoding` byte.
#[must_use]
pub fn refine_code_len_bytes(dimension: u32) -> u64 {
    u64::from(dimension)
}

/// The default `K` heuristic's lower clamp (index build design §4.2).
pub const K_MIN: u32 = 256;
/// The default `K` heuristic's upper clamp.
pub const K_MAX: u32 = 16_384;

/// One code byte holds eight one-bit signs, rounded up per row.
#[must_use]
pub fn code_len_bytes(dimension: u32) -> u64 {
    u64::from(dimension).div_ceil(u64::from(BITS_PER_DIM) * 8)
}

/// Bytes per encoded row for pure-vector capacity estimates: packed coarse
/// signs, one refine code byte per dimension, three `f32` factors (bias,
/// multiplier, refine scale) and an 8-byte locator. This is the *base*
/// estimate — chunk headers, directories, dictionaries and alignment
/// overhead are added on top when forming chunks (design §9).
///
/// The dimension is nonzero because `D = 0` is rejected at planning time.
#[must_use]
pub fn row_base_bytes(dimension: u32) -> u64 {
    code_len_bytes(dimension) + refine_code_len_bytes(dimension) + 4 + 4 + 4 + 8
}

/// The smallest power of two `p` with `p >= 4*sqrt(n)`, computed exactly in
/// integer arithmetic: it equals `4*m` for the smallest power-of-two `m`
/// with `m*m >= n` (squaring both sides of `4*m >= 4*sqrt(n)`).
///
/// Float `sqrt` would flip the answer on the power-of-two boundary: for
/// `n = 2^20 + 1` the exact value is 8192, while `ceil(4*sqrt(n))` computed
/// in floats can round to exactly 4096 and stay one power of two low.
fn pow2_at_least_4sqrt(n: u64) -> u64 {
    debug_assert!(n >= 1);
    let mut m: u128 = 1;
    while m * m < u128::from(n) {
        m <<= 1;
    }
    4 * u64::try_from(m).expect("m <= 2^32 for n <= u64::MAX")
}

/// The largest power of two not exceeding `n`; `n` must be positive.
fn floor_pow2(n: u64) -> u64 {
    debug_assert!(n >= 1);
    1 << n.ilog2()
}

fn ceil_div(numerator: u64, denominator: u64) -> u64 {
    debug_assert!(denominator > 0);
    if numerator.is_multiple_of(denominator) {
        numerator / denominator
    } else {
        numerator / denominator + 1
    }
}

/// Inputs to [`IndexedPlan::plan`]. Every budget must be positive.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PlanInput {
    /// `N_plan`: the overflow-checked sum of planned data files' physical
    /// row counts. Zero input plans are valid but produce no index.
    pub n_plan: u64,
    /// Accepted sample rows from Stage 1 sampling. Zero proves nothing
    /// about indexed rows and cannot freeze `K` (no `log2(0)`).
    pub sample_accepted: u64,
    /// Nonzero vector dimension from the resolved schema/configuration.
    pub dimension: u32,
    /// `T_seg`, the segment byte target used to estimate `S`. A capacity
    /// estimate, never a hard limit on segment or reducer memory.
    pub segment_target_bytes: u64,
    /// `S_max`, the configured upper bound on logical partitions.
    pub max_segments: u32,
}

/// Why a planning result declines to index: empty *plan* input proves there
/// is nothing to index, while an empty *sample* only fails to prove
/// coverage — the caller may retry sampling under budget or publish an
/// explicit scan-only generation (design §5).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScanOnlyReason {
    /// `N_plan == 0`: no data files, no rows.
    EmptyPlanInput,
    /// `N_plan > 0` but zero accepted samples; `K` is undefinable.
    EmptySample,
}

/// The planning outcome for one generation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum GenerationPlan {
    /// Publish (or defer as) a scan-only generation: `segments = []`,
    /// `training = null`, `cluster_routing = null`. No centroids are
    /// fabricated.
    ScanOnly(ScanOnlyReason),
    /// Non-empty planning input with frozen `K`/`S`.
    Indexed(IndexedPlan),
}

/// Invalid planning inputs or arithmetic that cannot be represented.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum PlanningError {
    #[error("planning input has no rows; publish a scan-only generation")]
    EmptyPlanInput,
    #[error("no accepted sample rows; resample within budget or publish a scan-only generation")]
    EmptySample,
    #[error("vector dimension must be positive")]
    ZeroDimension,
    #[error("segment target bytes (T_seg) must be positive")]
    ZeroSegmentTarget,
    #[error("max_segments (S_max) must be positive")]
    ZeroMaxSegments,
    #[error("explicit num_clusters (K) must be positive")]
    ZeroExplicitClusters,
    #[error("explicit partitions must satisfy 1 <= S <= K, got K={k}, S={s}")]
    InvalidExplicitPartitions { k: u32, s: u32 },
    #[error("capacity arithmetic overflowed: {0}")]
    Overflow(&'static str),
}

/// A frozen non-empty parameter plan: the default heuristic `K`, the
/// estimated `S`, and the row sizes every later stage checks against.
///
/// The default heuristic keeps `K` a power of two. Readers of the eventual
/// TIDX files must not impose power-of-two on other *explicitly*
/// configured values — [`IndexedPlan::with_explicit_params`] accepts any
/// `1 <= S <= K` and records what was actually chosen.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IndexedPlan {
    /// The planning input this plan was computed from.
    pub n_plan: u64,
    pub dimension: u32,
    pub bits_per_dim: u8,
    pub code_len_bytes: u64,
    pub row_base_bytes: u64,
    /// Frozen global cluster count `K`.
    pub num_clusters: u32,
    /// Frozen logical partition count `S`, `1 <= S <= K`.
    pub num_segments: u32,
    /// The `T_seg` input, kept for the saved plan's audit trail.
    pub segment_target_bytes: u64,
}

impl IndexedPlan {
    /// Apply the default `K`/`S` heuristic (design §4.2):
    ///
    /// ```text
    /// K_recommended = clamp(next_power_of_two(ceil(4*sqrt(N_plan))), 256, 16384)
    /// K = min(K_recommended, floor_power_of_two(N_sample_accepted))
    /// S = clamp(ceil(N_plan*row_base/T_seg), 1, min(S_max, K))
    /// ```
    ///
    /// # Errors
    /// Returns the matching [`PlanningError`] for zero inputs, non-positive
    /// budgets, or a `N_plan * row_base` product that overflows `u64`.
    pub fn plan(input: PlanInput) -> Result<GenerationPlan, PlanningError> {
        if input.n_plan == 0 {
            return Ok(GenerationPlan::ScanOnly(ScanOnlyReason::EmptyPlanInput));
        }
        if input.sample_accepted == 0 {
            return Ok(GenerationPlan::ScanOnly(ScanOnlyReason::EmptySample));
        }
        Ok(GenerationPlan::Indexed(Self::with_explicit_params(
            input, None, None,
        )?))
    }

    /// Freeze an explicit `K`/`S` instead of the default heuristic. `K`
    /// does not have to be a power of two; routing arithmetic never
    /// assumes one. Passing `None` keeps the heuristic value for either
    /// parameter.
    ///
    /// # Errors
    /// Returns the matching [`PlanningError`] for invalid inputs or
    /// violated `1 <= S <= K`.
    pub fn with_explicit_params(
        input: PlanInput,
        explicit_k: Option<u32>,
        explicit_s: Option<u32>,
    ) -> Result<IndexedPlan, PlanningError> {
        if input.dimension == 0 {
            return Err(PlanningError::ZeroDimension);
        }
        if input.segment_target_bytes == 0 {
            return Err(PlanningError::ZeroSegmentTarget);
        }
        if input.max_segments == 0 {
            return Err(PlanningError::ZeroMaxSegments);
        }
        if input.n_plan == 0 {
            return Err(PlanningError::EmptyPlanInput);
        }
        if input.sample_accepted == 0 {
            return Err(PlanningError::EmptySample);
        }
        let code_len = code_len_bytes(input.dimension);
        let row_base = row_base_bytes(input.dimension);
        let recommended = clamp_k(pow2_at_least_4sqrt(input.n_plan));
        let sampled = floor_pow2(input.sample_accepted);
        let k = match explicit_k {
            Some(k) => k,
            // Both candidates are clamped to K_MAX, so the narrowing is safe.
            None => u32::try_from(recommended.min(sampled))
                .map_err(|_| PlanningError::Overflow("K out of u32"))?,
        };
        if k == 0 {
            return Err(PlanningError::ZeroExplicitClusters);
        }
        let s = match explicit_s {
            Some(s) => {
                if s == 0 || s > k {
                    return Err(PlanningError::InvalidExplicitPartitions { k, s });
                }
                s
            }
            None => estimate_s(
                input.n_plan,
                row_base,
                input.segment_target_bytes,
                k,
                input.max_segments,
            )?,
        };
        Ok(Self {
            n_plan: input.n_plan,
            dimension: input.dimension,
            bits_per_dim: BITS_PER_DIM,
            code_len_bytes: code_len,
            row_base_bytes: row_base,
            num_clusters: k,
            num_segments: s,
            segment_target_bytes: input.segment_target_bytes,
        })
    }

    /// The static routing this plan freezes (index build design §8.4).
    ///
    /// # Panics
    /// Never for a plan constructed by this module: `1 <= S <= K` holds
    /// by construction, and the underlying `new` cannot fail.
    ///
    /// # Errors
    /// The plan's own invariants make this infallible; the error type is
    /// kept for the fallible [`crate::routing::ClusterRouting::new`].
    #[must_use]
    pub fn cluster_routing(&self) -> crate::routing::ClusterRouting {
        // 1 <= S <= K holds by construction in both constructors.
        crate::routing::ClusterRouting::new(self.num_clusters, self.num_segments)
            .expect("plan invariants imply valid routing")
    }

    /// How many pure-vector base rows fit one chunk payload target. This is
    /// the planning approximation: actual chunk formation counts headers,
    /// sub-section directories, dictionaries, masks and all alignment
    /// overhead (design §9), so real chunks are smaller.
    ///
    /// # Errors
    /// A zero `P_target` cannot be a payload target.
    pub fn pure_vector_row_capacity(
        &self,
        chunk_payload_target_bytes: u64,
    ) -> Result<u64, PlanningError> {
        if chunk_payload_target_bytes == 0 {
            return Err(PlanningError::Overflow("zero chunk payload target"));
        }
        Ok(chunk_payload_target_bytes / self.row_base_bytes)
    }
}

fn clamp_k(value: u64) -> u64 {
    value.clamp(u64::from(K_MIN), u64::from(K_MAX))
}

fn estimate_s(
    n_plan: u64,
    row_base: u64,
    segment_target_bytes: u64,
    k: u32,
    max_segments: u32,
) -> Result<u32, PlanningError> {
    let total = n_plan
        .checked_mul(row_base)
        .ok_or(PlanningError::Overflow("N_plan * row_base_bytes"))?;
    let upper = u64::from(max_segments.min(k));
    let estimate = ceil_div(total, segment_target_bytes);
    // The clamp keeps the result within `upper <= u32::MAX`.
    let s = estimate.clamp(1, upper);
    u32::try_from(s).map_err(|_| PlanningError::Overflow("S out of u32"))
}

/// Sum data files' physical row counts into `N_plan`, rejecting wrap-around
/// instead of silently undercounting capacity.
///
/// # Errors
/// Overflow of the running sum.
pub fn sum_plan_rows(row_counts: impl IntoIterator<Item = u64>) -> Result<u64, PlanningError> {
    row_counts.into_iter().try_fold(0u64, |sum, count| {
        sum.checked_add(count)
            .ok_or(PlanningError::Overflow("N_plan accumulation"))
    })
}

/// Sum the post-acceptance audit counts into `N_indexed`: rows actually
/// encoded after deletes, NULL handling and whole-file fallbacks. Kept
/// separate from [`sum_plan_rows`] so planning estimates and audited
/// coverage cannot be substituted for one another.
///
/// # Errors
/// Overflow of the running sum.
pub fn sum_indexed_rows(row_counts: impl IntoIterator<Item = u64>) -> Result<u64, PlanningError> {
    sum_plan_rows(row_counts)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1024 * 1024;

    fn input(n_plan: u64, sample: u64, dimension: u32) -> PlanInput {
        PlanInput {
            n_plan,
            sample_accepted: sample,
            dimension,
            segment_target_bytes: 256 * MIB,
            max_segments: 4096,
        }
    }

    #[test]
    fn refine_layout_arithmetic_is_exact() {
        // SQ8: exactly one signed byte per dimension.
        assert_eq!(refine_code_len_bytes(1), 1);
        assert_eq!(refine_code_len_bytes(3), 3);
        assert_eq!(refine_code_len_bytes(128), 128);
        assert_eq!(refine_code_len_bytes(768), 768);
        assert_eq!(refine_code_len_bytes(960), 960);
    }

    #[test]
    fn pow2_boundary_is_exact() {
        // 4*sqrt(2^20) = 4096 exactly: stays 4096.
        assert_eq!(pow2_at_least_4sqrt(1 << 20), 4096);
        // 4*sqrt(2^20 + 1) = 4096.0019: ceil crosses to 8192.
        assert_eq!(pow2_at_least_4sqrt((1 << 20) + 1), 8192);
        assert_eq!(pow2_at_least_4sqrt(1), 4);
        assert_eq!(pow2_at_least_4sqrt(2), 8);
        assert_eq!(pow2_at_least_4sqrt(4), 8);
        assert_eq!(pow2_at_least_4sqrt(5), 16);
    }

    #[test]
    fn default_k_matches_the_design_table() {
        // 10M planned rows: 4*sqrt(N) ~ 12649 -> next pow2 16384.
        let GenerationPlan::Indexed(plan) =
            IndexedPlan::plan(input(10_000_000, 1_000_000, 768)).unwrap()
        else {
            panic!("expected indexed plan");
        };
        assert_eq!(plan.num_clusters, 16_384);
        assert_eq!(plan.num_segments, 33);
        assert_eq!(plan.code_len_bytes, 96);
        // 96 coarse bytes + 768 SQ8 refine bytes + three f32 factors + a
        // locator.
        assert_eq!(plan.row_base_bytes, 884);
    }

    #[test]
    fn segment_estimates_match_the_design_table() {
        // D = 384 -> 48 coarse + 384 refine + 20 = 452 base bytes
        // -> ceil(4.52 GB / 256 MiB) = 17.
        let s = |dimension| {
            let GenerationPlan::Indexed(plan) =
                IndexedPlan::plan(input(10_000_000, 1_000_000, dimension)).unwrap()
            else {
                panic!("expected indexed plan");
            };
            plan.num_segments
        };
        assert_eq!(s(384), 17);
        assert_eq!(s(768), 33);
        assert_eq!(s(1024), 44);
        assert_eq!(s(1536), 66);
    }

    #[test]
    fn sample_constraints_lower_k() {
        // floor_pow2(100) = 64: small samples may take K below K_MIN.
        let GenerationPlan::Indexed(plan) = IndexedPlan::plan(input(1_000, 100, 128)).unwrap()
        else {
            panic!("expected indexed plan");
        };
        assert_eq!(plan.num_clusters, 64);
        assert_eq!(plan.num_segments, 1);

        // floor_pow2(300) = 256, recommended clamps up to 256.
        let GenerationPlan::Indexed(plan) = IndexedPlan::plan(input(1_000, 300, 128)).unwrap()
        else {
            panic!("expected indexed plan");
        };
        assert_eq!(plan.num_clusters, 256);
    }

    #[test]
    fn s_max_caps_partitions() {
        let mut bounded = input(10_000_000, 1_000_000, 768);
        bounded.max_segments = 2;
        let GenerationPlan::Indexed(plan) = IndexedPlan::plan(bounded).unwrap() else {
            panic!("expected indexed plan");
        };
        assert_eq!(plan.num_segments, 2);
    }

    #[test]
    fn empty_inputs_are_scan_only() {
        assert_eq!(
            IndexedPlan::plan(input(0, 100, 768)).unwrap(),
            GenerationPlan::ScanOnly(ScanOnlyReason::EmptyPlanInput)
        );
        assert_eq!(
            IndexedPlan::plan(input(100, 0, 768)).unwrap(),
            GenerationPlan::ScanOnly(ScanOnlyReason::EmptySample)
        );
    }

    #[test]
    fn explicit_params_need_not_be_power_of_two() {
        let plan = IndexedPlan::with_explicit_params(input(1_000, 100, 128), Some(1_000), Some(3))
            .unwrap();
        assert_eq!(plan.num_clusters, 1_000);
        assert_eq!(plan.num_segments, 3);
        let routing = plan.cluster_routing();
        assert_eq!(routing.num_clusters(), 1_000);
        assert_eq!(routing.num_segments(), 3);
        // S <= K violation is rejected explicitly.
        assert_eq!(
            IndexedPlan::with_explicit_params(input(1_000, 100, 128), Some(2), Some(3))
                .unwrap_err(),
            PlanningError::InvalidExplicitPartitions { k: 2, s: 3 }
        );
    }

    #[test]
    fn invalid_budgets_are_rejected() {
        assert_eq!(
            IndexedPlan::with_explicit_params(input(100, 100, 0), None, None).unwrap_err(),
            PlanningError::ZeroDimension
        );
        let mut zero_target = input(100, 100, 8);
        zero_target.segment_target_bytes = 0;
        assert_eq!(
            IndexedPlan::with_explicit_params(zero_target, None, None).unwrap_err(),
            PlanningError::ZeroSegmentTarget
        );
        let mut zero_max = input(100, 100, 8);
        zero_max.max_segments = 0;
        assert_eq!(
            IndexedPlan::with_explicit_params(zero_max, None, None).unwrap_err(),
            PlanningError::ZeroMaxSegments
        );
    }

    #[test]
    fn multiplicative_overflow_is_reported() {
        let huge = input(u64::MAX, 1_000, 1024);
        assert_eq!(
            IndexedPlan::with_explicit_params(huge, Some(256), None).unwrap_err(),
            PlanningError::Overflow("N_plan * row_base_bytes")
        );
    }

    /// Both row sums share the checked accumulation: the planning estimate
    /// and the audited total must not wrap.
    #[test]
    fn plan_row_sums_check_overflow() {
        assert_eq!(
            sum_plan_rows([u64::MAX, 1]).unwrap_err(),
            PlanningError::Overflow("N_plan accumulation")
        );
        assert_eq!(
            sum_indexed_rows([u64::MAX, 1]).unwrap_err(),
            PlanningError::Overflow("N_plan accumulation")
        );
    }

    #[test]
    fn zero_chunk_payload_target_is_rejected() {
        let plan =
            IndexedPlan::with_explicit_params(input(100, 100, 768), Some(256), Some(1)).unwrap();
        assert_eq!(
            plan.pure_vector_row_capacity(0).unwrap_err(),
            PlanningError::Overflow("zero chunk payload target")
        );
    }
}
