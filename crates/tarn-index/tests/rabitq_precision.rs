use tarn_index::plan::refine_code_len_bytes;
use tarn_index::rabitq::{Metric, RaBitQ, RabitqError};

fn assert_scaled(actual: f32, expected: f64) {
    let tolerance = expected.abs() * 4e-6 + 2.0 * f64::from(f32::from_bits(1));
    assert!(
        actual.is_finite() && (f64::from(actual) - expected).abs() <= tolerance,
        "actual {actual}, expected {expected}, tolerance {tolerance}"
    );
}

fn alternating(dimension: usize, scale: f32) -> Vec<f32> {
    (0..dimension)
        .map(|index| if index % 2 == 0 { scale } else { -scale })
        .collect()
}

#[test]
fn underflowed_f32_squares_do_not_turn_nonzero_codes_into_centroids() {
    for dimension in [1, 7, 8, 9, 15, 16, 17, 65] {
        let dimension_f64 = f64::from(u32::try_from(dimension).unwrap());
        for scale in [f32::from_bits(1), 1e-30, 1e-23] {
            assert_eq!(scale * scale, 0.0);
            let vector = alternating(dimension, scale);
            let query = alternating(dimension, 1.0);
            for metric in [Metric::SquaredL2, Metric::InnerProduct] {
                let quantizer = RaBitQ::new(metric, vec![0.0; dimension]).unwrap();
                let code = quantizer.encode(&vector).unwrap();
                assert!(code.factors()[1] > 0.0);
                // Equal absolute residuals make m = |x| * sqrt(d), even when
                // every f32 square underflows before a sum could be formed.
                assert_scaled(code.factors()[1], f64::from(scale) * dimension_f64.sqrt());
                for bit in 0..dimension {
                    assert_eq!(
                        code.sign_bits()[bit / 8] & (1 << (bit % 8)) != 0,
                        bit % 2 == 0
                    );
                }
                if metric == Metric::InnerProduct {
                    assert_scaled(
                        quantizer
                            .prepare_query(&query)
                            .unwrap()
                            .estimate(&code)
                            .unwrap(),
                        dimension_f64 * f64::from(scale),
                    );
                }
            }
        }
    }
}

#[test]
fn inner_product_norm_overflow_does_not_reject_representable_factors() {
    let scale = 1e20_f32;
    assert!((scale * scale).is_infinite());
    for dimension in [1, 7, 8, 9, 15, 16, 17, 65] {
        let dimension_f64 = f64::from(u32::try_from(dimension).unwrap());
        let quantizer = RaBitQ::new(Metric::InnerProduct, vec![0.0; dimension]).unwrap();
        let code = quantizer.encode(&alternating(dimension, scale)).unwrap();
        assert_eq!(code.factors()[0], 0.0);
        assert_scaled(code.factors()[1], f64::from(scale) * dimension_f64.sqrt());
        let query_scale = 1e-20_f32;
        assert_scaled(
            quantizer
                .prepare_query(&alternating(dimension, query_scale))
                .unwrap()
                .estimate(&code)
                .unwrap(),
            dimension_f64 * f64::from(scale) * f64::from(query_scale),
        );
    }
}

#[test]
fn codes_and_queries_with_different_numeric_ranges_share_the_same_context() {
    for dimension in [7, 8, 9, 15, 16, 17, 65] {
        let dimension_f64 = f64::from(u32::try_from(dimension).unwrap());
        let quantizer = RaBitQ::new(Metric::InnerProduct, vec![0.0; dimension]).unwrap();
        for vector_scale in [0.0, 1e-30, 0.25, 1e20] {
            let code = quantizer
                .encode(&alternating(dimension, vector_scale))
                .unwrap();
            for query_scale in [1e-30, -0.75, 1e20] {
                let query = quantizer
                    .prepare_query(&alternating(dimension, query_scale))
                    .unwrap();
                // For parallel vectors with equal absolute coordinates, the
                // RaBitQ estimator equals the ordinary inner product.
                let expected = dimension_f64 * f64::from(vector_scale) * f64::from(query_scale);
                let actual = query.estimate(&code);
                if expected.abs() > f64::from(f32::MAX) {
                    assert_eq!(actual, Err(RabitqError::NumericOverflow));
                } else {
                    assert_scaled(actual.unwrap(), expected);
                }
            }
        }
    }
}

#[test]
fn extreme_queries_are_prepared_before_the_score_range_is_known() {
    for dimension in [8, 9, 17] {
        let quantizer = RaBitQ::new(Metric::InnerProduct, vec![0.0; dimension]).unwrap();
        let zero = quantizer.encode(&vec![0.0; dimension]).unwrap();
        let nonzero = quantizer.encode(&vec![1.0; dimension]).unwrap();
        let query = quantizer.prepare_query(&vec![f32::MAX; dimension]).unwrap();
        assert_eq!(query.estimate(&zero), Ok(0.0));
        assert_eq!(query.estimate(&nonzero), Err(RabitqError::NumericOverflow));

        let quantizer = RaBitQ::new(Metric::SquaredL2, vec![f32::MAX; dimension]).unwrap();
        let zero = quantizer.encode(quantizer.centroid()).unwrap();
        // The residual itself is outside f32, although every input is finite.
        let query = quantizer
            .prepare_query(&vec![-f32::MAX; dimension])
            .unwrap();
        assert_eq!(query.estimate(&zero), Err(RabitqError::NumericOverflow));
    }
}

/// A deterministic `SplitMix64` stream in the quality harness's shape:
/// pseudo-random f32 coordinates in [-1, 1).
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

/// The SQ8 byte at `dim`, interpreted as i8 — independent of the
/// quantizer's own decoder.
fn sq8_value_at(codes: &[u8], dim: usize) -> i8 {
    i8::from_le_bytes([codes[dim]])
}

fn squared_distance(left: &[f32], right: &[f32]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(&a, &b)| {
            let delta = f64::from(a) - f64::from(b);
            delta * delta
        })
        .sum()
}

/// The refine plane's stored invariants and its statistical quality, over
/// deterministic pseudo-random rows and queries at an odd and an even
/// dimension:
///
/// 1. the code is exactly `refine_code_len_bytes(D)` = `D` bytes, and the
///    stored scale equals `max|u_d| / 127` recomputed from the residual;
/// 2. the refine estimate equals the exact squared distance to the row's
///    dequantized reconstruction `x̂ = c + s·q8`, recomputed independently
///    from the decoded bytes — the refine stage scores a real vector, not
///    an estimator value;
/// 3. over the same row/query pairs, the mean relative error of the refine
///    estimates against the exact squared distance stays strictly below
///    the 1-bit coarse estimates' mean — a regression below 1-bit quality
///    goes red.
#[test]
fn refine_codes_hold_the_scale_formula_and_beat_the_one_bit_estimates() {
    for dimension in [13usize, 64] {
        let mut random = Random(0x27d4_eb2f_1656_67c5);
        let centroid: Vec<_> = (0..dimension).map(|_| random.coordinate() * 0.25).collect();
        let rows = 256usize;
        let query_count = 16usize;
        let quantizer = RaBitQ::new(Metric::SquaredL2, centroid.clone()).unwrap();
        let mut vectors = Vec::with_capacity(rows);
        let mut codes = Vec::with_capacity(rows);
        for _ in 0..rows {
            let radius = 1.0 + 0.25 * random.coordinate();
            let vector: Vec<_> = centroid
                .iter()
                .map(|&center| center + radius * random.coordinate())
                .collect();
            codes.push(quantizer.encode(&vector).unwrap());
            vectors.push(vector);
        }

        // Per-row structural invariants and the scale formula, recomputed
        // from the residual.
        let mut reconstructions = Vec::with_capacity(rows);
        for (code, vector) in codes.iter().zip(&vectors) {
            assert_eq!(
                code.refine_code().len(),
                usize::try_from(refine_code_len_bytes(
                    u32::try_from(dimension).expect("dimension fits u32")
                ))
                .expect("refine length fits usize")
            );
            let scale = f64::from(code.refine_scale());
            let max_absolute = vector
                .iter()
                .zip(&centroid)
                .map(|(&value, &center)| (f64::from(value) - f64::from(center)).abs())
                .fold(0.0, f64::max);
            assert!(
                (scale - max_absolute / 127.0).abs() <= scale * 1e-6,
                "refine scale {} vs recomputed {}",
                code.refine_scale(),
                max_absolute / 127.0
            );
            // The reconstruction the refine stage scores, built
            // independently from the decoded bytes.
            let reconstruction: Vec<f64> = (0..dimension)
                .map(|dim| {
                    f64::from(centroid[dim])
                        + scale * f64::from(sq8_value_at(code.refine_code(), dim))
                })
                .collect();
            reconstructions.push(reconstruction);
        }

        // The statistical gate: same pairs, both scoring paths. The refine
        // estimate must also equal the exact distance to the
        // reconstruction it names.
        let mut coarse_errors = Vec::new();
        let mut refine_errors = Vec::new();
        for _ in 0..query_count {
            let neighbor = &vectors[usize::try_from(
                random.0 % u64::try_from(rows).expect("row count fits u64"),
            )
            .expect("row index fits usize")];
            let query: Vec<_> = centroid
                .iter()
                .zip(neighbor)
                .map(|(&center, &value)| {
                    center + 0.8 * (value - center) + 0.2 * random.coordinate()
                })
                .collect();
            let prepared = quantizer.prepare_query(&query).unwrap();
            for (index, (code, vector)) in codes.iter().zip(&vectors).enumerate() {
                let exact = squared_distance(&query, vector);
                if exact == 0.0 {
                    continue;
                }
                let [bias, multiplier] = code.factors();
                let coarse = f64::from(
                    prepared
                        .estimate_code(code.sign_bits(), bias, multiplier)
                        .unwrap(),
                );
                coarse_errors.push((coarse - exact).abs() / exact);
                let refine = f64::from(
                    prepared
                        .estimate_sq8_code(code.refine_code(), code.refine_scale())
                        .unwrap(),
                );
                refine_errors.push((refine - exact).abs() / exact);
                let to_reconstruction = squared_distance_f64(&query, &reconstructions[index]);
                assert!(
                    (refine - to_reconstruction).abs() <= to_reconstruction.abs() * 1e-5 + 1e-9,
                    "refine estimate {refine} vs the exact distance to its own \
                     reconstruction {to_reconstruction}"
                );
            }
        }
        let mean = |errors: &[f64]| {
            errors.iter().sum::<f64>()
                / f64::from(u32::try_from(errors.len()).expect("error count fits u32"))
        };
        let mean_coarse = mean(&coarse_errors);
        let mean_refine = mean(&refine_errors);
        assert!(
            mean_refine < mean_coarse,
            "dimension {dimension}: mean refine relative error {mean_refine} must stay \
             below the coarse mean {mean_coarse}"
        );
    }
}

/// [`squared_distance`] over f64 reconstructions.
fn squared_distance_f64(left: &[f32], right: &[f64]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(&a, &b)| {
            let delta = f64::from(a) - b;
            delta * delta
        })
        .sum()
}

#[test]
fn centroid_inner_product_retains_small_terms_between_cancelling_large_terms() {
    for dimension in [17, 33, 65] {
        let quantizer = RaBitQ::new(Metric::InnerProduct, vec![1.0; dimension]).unwrap();
        let code = quantizer.encode(quantizer.centroid()).unwrap();
        let mut query = vec![0.0; dimension];
        // All three terms share an accumulator in an eight-lane f32 kernel.
        // Their exact dot product is one; the first addition in f32 loses it.
        query[0] = 1e10;
        query[8] = 1.0;
        query[16] = -1e10;
        assert_eq!(
            quantizer.prepare_query(&query).unwrap().estimate(&code),
            Ok(1.0)
        );
        assert_eq!(
            quantizer
                .prepare_query(quantizer.centroid())
                .unwrap()
                .estimate(&code)
                .unwrap(),
            f32::from(u16::try_from(dimension).unwrap())
        );
    }
}

#[test]
fn rounding_at_the_f32_limit_does_not_reject_a_representable_factor_or_score() {
    let offsets = [
        -10, -10, -6, 9, 5, 1, -8, -2, 3, -9, 0, -5, 9, 8, -10, 9, 3, 1, 9, 0, 4, -9, 8, 2,
    ];
    let vector: Vec<_> = offsets
        .into_iter()
        .map(|offset| f32::from_bits(u32::try_from(0x5e51_05eb_i64 + offset).unwrap()))
        .collect();
    let norm_squared: f64 = vector.iter().map(|&value| f64::from(value).powi(2)).sum();
    // The exact sum is below MAX and rounds to it. Eight-lane f32 accumulation
    // instead reaches the overflow midpoint, which rounds to infinity.
    assert!(norm_squared > f64::from(f32::MAX) - 2.0_f64.powi(103));
    assert!(norm_squared < f64::from(f32::MAX));
    let quantizer = RaBitQ::new(Metric::SquaredL2, vec![0.0; vector.len()]).unwrap();
    assert_eq!(quantizer.encode(&vector).unwrap().factors()[0], f32::MAX);
    let zero = quantizer.encode(quantizer.centroid()).unwrap();
    assert_eq!(
        quantizer.prepare_query(&vector).unwrap().estimate(&zero),
        Ok(f32::MAX)
    );
}
