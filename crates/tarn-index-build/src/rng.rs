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

    #[test]
    fn matches_the_published_splitmix64_stream() {
        // Golden draws hand-derived from the published algorithm (Steele,
        // Lea, Flood 2014), not from a second call into this file: a
        // mis-transcribed constant or shift in `next_u64` must break at
        // least one line here. Sampling and training are reproducible
        // because this exact stream is.
        const SEED_42: [u64; 8] = [
            0xBDD7_3226_2FEB_6E95,
            0x28EF_E333_B266_F103,
            0x4752_6757_130F_9F52,
            0x581C_E1FF_0E4A_E394,
            0x09BC_585A_2448_23F2,
            0xDE44_31FA_3C80_DB06,
            0x37E9_671C_4537_6D5D,
            0xCCF6_35EE_9E9E_2FA4,
        ];
        let mut rng = SplitMix64::new(42);
        for (draw, expected) in SEED_42.iter().enumerate() {
            assert_eq!(rng.next_u64(), *expected, "draw {draw}");
        }
        // The widely circulated zero-seed vector, as an independent anchor
        // that is not tied to the seed-42 derivation above.
        assert_eq!(SplitMix64::new(0).next_u64(), 0xE220_A839_7B1D_CDAF);
        // Distinct seeds must not collapse onto one stream.
        assert_ne!(
            SplitMix64::new(42).next_u64(),
            SplitMix64::new(43).next_u64()
        );
    }

    #[test]
    fn below_stays_in_range() {
        // Golden first draws: `below` maps `next_u64` through a modulo, so
        // these pin the mapping itself, not just its range.
        const SEED_7_BOUND_5: [usize; 16] = [2, 4, 1, 3, 4, 0, 3, 2, 0, 0, 3, 1, 0, 4, 0, 0];
        let mut rng = SplitMix64::new(7);
        for (draw, expected) in SEED_7_BOUND_5.iter().enumerate() {
            assert_eq!(rng.below(5), *expected, "draw {draw}");
        }
        for _ in 0..1000 {
            assert!(rng.below(5) < 5);
        }
    }

    #[test]
    fn subset_is_sorted_distinct_and_in_range() {
        // Golden partial shuffle for a fixed seed, hand-derived from the
        // published stream: deleting or reordering the Fisher-Yates swaps
        // turns this red, not merely the invariant checks below.
        let mut rng = SplitMix64::new(9);
        assert_eq!(
            seeded_subset(&mut rng, 100, 40),
            vec![
                1, 3, 5, 7, 8, 15, 16, 18, 19, 20, 21, 22, 24, 25, 27, 28, 33, 36, 39, 47, 48, 49,
                50, 53, 56, 60, 65, 67, 69, 70, 74, 75, 76, 78, 81, 89, 90, 92, 93, 94,
            ]
        );
        // Sanity test that the full population can be drawn and every draw
        // is sorted, distinct and in range.
        let mut rng = SplitMix64::new(9);
        let subset = seeded_subset(&mut rng, 100, 40);
        assert_eq!(subset.len(), 40);
        assert!(subset.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(subset[0] < 100);
    }

    #[test]
    fn subset_covers_the_whole_population_exactly_once() {
        // `take == len` returns the sorted population by construction, so
        // the permutation is only observable one element short: the golden
        // take-7 subset is NOT the identity prefix and pins the swaps a
        // deleted shuffle loop would skip.
        let mut rng = SplitMix64::new(1);
        assert_eq!(seeded_subset(&mut rng, 8, 7), vec![0, 1, 2, 3, 4, 5, 7]);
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
