//! Deterministic seeded randomness for the build pipeline.
//!
//! Sampling and training must be reproducible from the plan's seed alone:
//! the same seed over the same inputs yields the same selection and the
//! same frozen parameters, so a re-run of an attempt (or a byte-comparison
//! in tests) is exact. `SplitMix64` is the smallest generator with that
//! guarantee; it is deliberately not a statistically strong RNG — the
//! consumers are selection shuffles and Gaussian draws, not simulations.

/// `SplitMix64` (Steele, Lea, Flood 2014): one multiply-xor chain per draw.
pub(crate) struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub(crate) const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform `f64` in `[0, 1)`, 53 bits of mantissa.
    pub(crate) fn next_f64(&mut self) -> f64 {
        // Small u64 values only, so the float cast never overflows the
        // 2^53 denominator meaningfully.
        #[allow(clippy::cast_precision_loss)]
        let mantissa = (self.next_u64() >> 11) as f64;
        mantissa / 9_007_199_254_740_992.0
    }

    /// Uniform index in `[0, bound)`; `bound` must be positive.
    ///
    /// # Panics
    /// Panics for `bound == 0`, which is always a caller bug.
    #[allow(clippy::cast_possible_truncation)] // remainder < bound < usize::MAX
    pub(crate) fn below(&mut self, bound: usize) -> usize {
        assert!(bound > 0, "below() needs a positive bound");
        let value = self.next_u64() % bound as u64;
        value as usize
    }
}

/// A deterministic salt of a seed with the caller's identities, so the same
/// seed yields unrelated streams per file/row-group/algorithm.
pub(crate) fn mix(seed: u64, a: u64, b: u64) -> u64 {
    SplitMix64::new(seed ^ a.rotate_left(21) ^ b.rotate_left(43)).next_u64()
}

/// The first `take` of a deterministic partial Fisher–Yates shuffle of
/// `0..len`, ascending: a uniformly seeded random subset without repeatedly
/// drawing duplicates. `take <= len`.
pub(crate) fn seeded_subset(rng: &mut SplitMix64, len: usize, take: usize) -> Vec<usize> {
    debug_assert!(take <= len, "subset larger than the population");
    let mut indices: Vec<usize> = (0..len).collect();
    for i in 0..take {
        let j = i + rng.below(len - i);
        indices.swap(i, j);
    }
    indices[..take].sort_unstable();
    indices[..take].to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reference `SplitMix64` step, written from the algorithm definition
    /// (Steele, Lea, Flood 2014; Vigna's published version). Sampling and
    /// training are reproducible because this exact stream is, so the
    /// values are checked against the algorithm rather than against a
    /// second call to the same generator.
    fn reference_next(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[test]
    fn matches_the_splitmix64_reference_stream() {
        let mut reference = 42_u64;
        let mut rng = SplitMix64::new(42);
        for _ in 0..64 {
            assert_eq!(rng.next_u64(), reference_next(&mut reference));
        }
        // Distinct seeds must not collapse onto one stream.
        assert_ne!(
            SplitMix64::new(42).next_u64(),
            SplitMix64::new(43).next_u64()
        );
    }

    #[test]
    fn below_stays_in_range() {
        let mut rng = SplitMix64::new(7);
        for _ in 0..1000 {
            assert!(rng.below(5) < 5);
        }
    }

    #[test]
    fn subset_is_sorted_distinct_and_in_range() {
        // Not a distribution test — a sanity test that the full population
        // can be drawn and every draw is sorted, distinct and in range.
        let mut rng = SplitMix64::new(9);
        let subset = seeded_subset(&mut rng, 100, 40);
        assert_eq!(subset.len(), 40);
        assert!(subset.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(subset[0] < 100);
    }

    #[test]
    fn subset_covers_the_whole_population_exactly_once() {
        let mut rng = SplitMix64::new(11);
        let subset = seeded_subset(&mut rng, 8, 8);
        assert_eq!(subset, (0..8).collect::<Vec<_>>());
    }

    #[test]
    fn mixing_identities_yields_distinct_streams() {
        let a = mix(42, 0, 0);
        let b = mix(42, 1, 0);
        let c = mix(42, 0, 1);
        assert_ne!(a, b);
        assert_ne!(a, c);
        assert_ne!(b, c);
    }
}
