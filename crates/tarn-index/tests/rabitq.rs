use tarn_index::rabitq::{Metric, RaBitQ, RabitqError};

fn assert_near(actual: f32, expected: f64, tolerance: f64) {
    assert!(
        actual.is_finite() && (f64::from(actual) - expected).abs() <= tolerance,
        "actual {actual}, expected {expected}, tolerance {tolerance}"
    );
}

fn squared_norm(values: &[f64]) -> f64 {
    values.iter().map(|value| value * value).sum()
}

// The paper's normalized-vector estimator, independently of the stored
// Faiss factors: <q, r> ~= ||r|| * <q, code_unit> / <r_unit, code_unit>.
fn paper_estimate(metric: Metric, centroid: &[f32], vector: &[f32], query: &[f32]) -> f64 {
    let residual: Vec<_> = vector
        .iter()
        .zip(centroid)
        .map(|(&value, &center)| f64::from(value) - f64::from(center))
        .collect();
    let query_residual: Vec<_> = query
        .iter()
        .zip(centroid)
        .map(|(&value, &center)| f64::from(value) - f64::from(center))
        .collect();
    let norm_squared = squared_norm(&residual);
    let norm = norm_squared.sqrt();
    let dimension = f64::from(u32::try_from(vector.len()).unwrap());
    let dot_estimate = if norm > 0.0 {
        let code_unit: Vec<_> = residual
            .iter()
            .map(|&value| if value > 0.0 { 1.0 } else { -1.0 } / dimension.sqrt())
            .collect();
        let cosine: f64 = residual
            .iter()
            .zip(&code_unit)
            .map(|(&value, &code)| value / norm * code)
            .sum();
        let projection: f64 = query_residual
            .iter()
            .zip(&code_unit)
            .map(|(&value, &code)| value * code)
            .sum();
        norm * projection / cosine
    } else {
        0.0
    };
    match metric {
        Metric::SquaredL2 => {
            (squared_norm(&query_residual) + norm_squared - 2.0 * dot_estimate).max(0.0)
        }
        Metric::InnerProduct => {
            let center_terms: f64 = vector
                .iter()
                .zip(query)
                .zip(centroid)
                .map(|((&value, &query), &center)| {
                    let center = f64::from(center);
                    (f64::from(value) + f64::from(query) - center) * center
                })
                .sum();
            dot_estimate + center_terms
        }
    }
}

fn estimate(metric: Metric, centroid: Vec<f32>, vector: &[f32], query: &[f32]) -> f32 {
    let quantizer = RaBitQ::new(metric, centroid).unwrap();
    let code = quantizer.encode(vector).unwrap();
    quantizer
        .prepare_query(query)
        .unwrap()
        .estimate(&code)
        .unwrap()
}

#[test]
fn hand_calculated_residual_fixture_matches_both_metrics() {
    let centroid = vec![10.0, 20.0, 30.0];
    let vector = [11.0, 18.0, 33.0];
    let query = [14.0, 21.0, 28.0];
    for (metric, additive, distance) in [
        (Metric::SquaredL2, 14.0, 91.0 / 3.0),
        (Metric::InnerProduct, -1520.0, 4387.0 / 3.0),
    ] {
        let quantizer = RaBitQ::new(metric, centroid.clone()).unwrap();
        assert_eq!(quantizer.dimension(), 3);
        assert_eq!(quantizer.metric(), metric);
        assert_eq!(quantizer.centroid(), centroid);
        let code = quantizer.encode(&vector).unwrap();
        assert_eq!(code.sign_bits(), &[0b0000_0101]);
        let [factor, multiplier] = code.factors();
        assert_near(factor, additive, 0.0);
        assert_near(multiplier, 14.0 * 3.0_f64.sqrt() / 6.0, 1e-6);
        let prepared = quantizer.prepare_query(&query).unwrap();
        assert_near(prepared.estimate(&code).unwrap(), distance, 2e-4);
    }
}

#[test]
fn sign_bits_are_positive_only_lsb_first_with_zero_padding() {
    let quantizer = RaBitQ::new(Metric::SquaredL2, vec![0.0; 9]).unwrap();
    let code = quantizer
        .encode(&[1.0, -1.0, 0.0, -0.0, 2.0, -3.0, 4.0, -5.0, 6.0])
        .unwrap();
    assert_eq!(code.sign_bits(), &[0b0101_0001, 0b0000_0001]);

    for dimension in [1, 3, 7, 8, 9, 65] {
        let quantizer = RaBitQ::new(Metric::SquaredL2, vec![0.0; dimension]).unwrap();
        let code = quantizer.encode(&vec![1.0; dimension]).unwrap();
        assert_eq!(code.sign_bits().len(), dimension.div_ceil(8));
        assert_eq!(quantizer.code_size(), dimension.div_ceil(8) + 8);
        for bit in 0..code.sign_bits().len() * 8 {
            let is_set = code.sign_bits()[bit / 8] & (1 << (bit % 8)) != 0;
            assert_eq!(is_set, bit < dimension, "dimension {dimension}, bit {bit}");
        }
    }
}

#[test]
fn final_partial_byte_participates_in_distance_estimation() {
    let quantizer = RaBitQ::new(Metric::SquaredL2, vec![0.0; 9]).unwrap();
    let mut vector = vec![0.0; 9];
    vector[8] = 3.0;
    let code = quantizer.encode(&vector).unwrap();
    assert_eq!(code.sign_bits(), &[0, 1]);
    vector[8] = -3.0;
    let query = quantizer.prepare_query(&vector).unwrap();
    assert_near(query.estimate(&code).unwrap(), 36.0, 1e-5);
}

#[test]
fn zero_residual_and_query_at_centroid_have_defined_distances() {
    let centroid = vec![1.0, 2.0, 3.0];
    let query = [4.0, -3.0, 10.0];
    for (metric, zero_distance, centroid_distance) in [
        (Metric::SquaredL2, 83.0, 83.0),
        (Metric::InnerProduct, 28.0, 28.0),
    ] {
        let quantizer = RaBitQ::new(metric, centroid.clone()).unwrap();
        let zero = quantizer.encode(&centroid).unwrap();
        assert_eq!(zero.sign_bits(), &[0]);
        assert_near(zero.factors()[1], 0.0, 0.0);
        assert_near(
            quantizer
                .prepare_query(&query)
                .unwrap()
                .estimate(&zero)
                .unwrap(),
            zero_distance,
            1e-5,
        );
        assert_near(
            quantizer
                .prepare_query(&centroid)
                .unwrap()
                .estimate(&quantizer.encode(&query).unwrap())
                .unwrap(),
            centroid_distance,
            1e-5,
        );
    }
    assert_near(
        estimate(Metric::SquaredL2, vec![0.0; 3], &[0.0; 3], &[0.0; 3]),
        0.0,
        0.0,
    );
    assert_near(
        estimate(Metric::InnerProduct, vec![0.0; 3], &[0.0; 3], &[0.0; 3]),
        0.0,
        0.0,
    );
}

#[test]
fn tiny_nonzero_residual_is_not_replaced_by_an_epsilon_fallback() {
    let vector = [1e-10_f32, -2e-10_f32];
    let query = [2e-10_f32, -4e-10_f32];
    for metric in [Metric::SquaredL2, Metric::InnerProduct] {
        let quantizer = RaBitQ::new(metric, vec![0.0; 2]).unwrap();
        let code = quantizer.encode(&vector).unwrap();
        assert!(code.factors()[1] > 0.0);
        let expected = paper_estimate(metric, quantizer.centroid(), &vector, &query);
        assert_near(
            quantizer
                .prepare_query(&query)
                .unwrap()
                .estimate(&code)
                .unwrap(),
            expected,
            expected.abs() * 2e-6,
        );
    }
}

#[test]
fn centroid_inner_product_avoids_cancellation_from_rounded_factors() {
    for center in [12345.0, 1e10] {
        let quantizer = RaBitQ::new(Metric::InnerProduct, vec![center]).unwrap();
        let code = quantizer.encode(&[center]).unwrap();
        for value in [0.0, 1.0, -0.25] {
            let query = quantizer.prepare_query(&[value]).unwrap();
            assert_eq!(
                query.estimate(&code).unwrap().to_bits(),
                (center * value).to_bits()
            );
        }
    }
}

#[test]
fn collinear_queries_recover_exact_squared_l2() {
    let centroid = vec![3.0, -4.0, 5.0, -6.0, 7.0, -8.0, 9.0, -10.0, 11.0];
    let residual = [1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0, 9.0];
    let vector: Vec<_> = centroid.iter().zip(residual).map(|(&c, r)| c + r).collect();
    let quantizer = RaBitQ::new(Metric::SquaredL2, centroid.clone()).unwrap();
    let code = quantizer.encode(&vector).unwrap();
    let norm_squared: f64 = residual.iter().map(|&r| f64::from(r).powi(2)).sum();
    for multiple in [-3.0_f32, -0.5, 0.0, 0.25, 1.0, 2.0] {
        let query: Vec<_> = centroid
            .iter()
            .zip(residual)
            .map(|(&c, r)| c + multiple * r)
            .collect();
        let expected = (f64::from(multiple) - 1.0).powi(2) * norm_squared;
        assert_near(
            quantizer
                .prepare_query(&query)
                .unwrap()
                .estimate(&code)
                .unwrap(),
            expected,
            2e-6 * norm_squared * (1.0 + f64::from(multiple).powi(2)),
        );
    }
}

#[test]
fn l2_is_invariant_to_translation_and_scales_quadratically() {
    let centroid = [10.0, 20.0, 30.0];
    let vector = [11.0, 18.0, 33.0];
    let query = [14.0, 21.0, 28.0];
    let baseline = estimate(Metric::SquaredL2, centroid.to_vec(), &vector, &query);
    for scale in [-2.0_f32, 1.0, 3.0] {
        let transform = |values: &[f32]| -> Vec<f32> {
            values
                .iter()
                .zip([64.0, -128.0, 256.0])
                .map(|(&value, shift)| scale * value + shift)
                .collect()
        };
        assert_near(
            estimate(
                Metric::SquaredL2,
                transform(&centroid),
                &transform(&vector),
                &transform(&query),
            ),
            f64::from(baseline) * f64::from(scale).powi(2),
            1e-4,
        );
    }
}

#[test]
fn external_nonidentity_rotation_matches_the_paper_estimator() {
    // A 3-4-5 rotation mixes the first two coordinates. The caller applies
    // precisely the same rotation to the vector, centroid, and query.
    let rotate = |v: &[f32]| vec![0.6 * v[0] - 0.8 * v[1], 0.8 * v[0] + 0.6 * v[1], v[2]];
    let centroid = rotate(&[5.0, -5.0, 2.0]);
    let vector = rotate(&[6.0, -7.0, 5.0]);
    let query = rotate(&[9.0, -4.0, 0.0]);
    for metric in [Metric::SquaredL2, Metric::InnerProduct] {
        let expected = paper_estimate(metric, &centroid, &vector, &query);
        assert_near(
            estimate(metric, centroid.clone(), &vector, &query),
            expected,
            2e-5,
        );
    }
}

fn synthetic_values(dimension: usize, stride: usize, offset: usize) -> Vec<f32> {
    (0..dimension)
        .map(|index| f32::from(u16::try_from((index * stride + offset) % 37).unwrap()) / 4.0 - 4.0)
        .collect()
}

#[test]
fn deterministic_synthetic_inputs_match_an_independent_scalar_oracle() {
    // Exercise every tail length both before and after a complete SIMD block.
    for dimension in [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 63, 64, 65, 97, 767, 768,
    ] {
        for seed in 0..4 {
            let centroid = synthetic_values(dimension, 5, seed);
            let vector = synthetic_values(dimension, 17, seed * 11 + 1);
            let query = synthetic_values(dimension, 23, seed * 7 + 2);
            for metric in [Metric::SquaredL2, Metric::InnerProduct] {
                let expected = paper_estimate(metric, &centroid, &vector, &query);
                assert_near(
                    estimate(metric, centroid.clone(), &vector, &query),
                    expected,
                    2e-4 * f64::from(u32::try_from(dimension).unwrap()),
                );
            }
        }
    }
}

#[test]
fn inner_product_keeps_positive_and_negative_values_with_nonzero_center() {
    for (vector, query, expected) in [(3.0, 4.0, 12.0), (-3.0, 4.0, -12.0), (3.0, -4.0, -12.0)] {
        assert_near(
            estimate(Metric::InnerProduct, vec![5.0], &[vector], &[query]),
            expected,
            1e-5,
        );
    }
}

#[test]
fn negative_raw_l2_estimates_are_clamped_to_zero() {
    // r=[1,3] gives correction=10/4 and the sign projection of q=[2,2]
    // is 4, so the unclamped estimate is 10+8-2*(10/4)*4 = -2.
    assert_near(
        estimate(Metric::SquaredL2, vec![0.0; 2], &[1.0, 3.0], &[2.0, 2.0]),
        0.0,
        0.0,
    );
}

/// Non-finite inputs at every entry point and every block/tail position are
/// covered exhaustively by
/// `validation_reports_the_first_nonfinite_coordinate_in_full_blocks_and_tails`.
#[test]
fn empty_dimension_and_dimension_mismatches_are_rejected() {
    assert!(matches!(
        RaBitQ::new(Metric::SquaredL2, vec![]),
        Err(RabitqError::EmptyDimension)
    ));
    let quantizer = RaBitQ::new(Metric::SquaredL2, vec![0.0; 2]).unwrap();
    for actual in [0, 1, 3] {
        let input = vec![0.0; actual];
        assert!(matches!(
            quantizer.encode(&input),
            Err(RabitqError::DimensionMismatch { expected: 2, actual: found }) if found == actual
        ));
        assert!(matches!(
            quantizer.prepare_query(&input),
            Err(RabitqError::DimensionMismatch { expected: 2, actual: found }) if found == actual
        ));
    }
}

#[test]
fn validation_reports_the_first_nonfinite_coordinate_in_full_blocks_and_tails() {
    for dimension in [1, 7, 8, 9, 15, 16, 17, 31, 32, 33] {
        for metric in [Metric::SquaredL2, Metric::InnerProduct] {
            let quantizer = RaBitQ::new(metric, vec![0.0; dimension]).unwrap();
            for first_bad in 0..dimension {
                for nonfinite in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                    let mut input = vec![1.0; dimension];
                    input[first_bad] = nonfinite;
                    // A block predicate must still locate the first failure,
                    // rather than returning the last lane or the block start.
                    for later in input.iter_mut().skip(first_bad + 1).step_by(3) {
                        *later = f32::NAN;
                    }
                    let expected = RabitqError::NonFiniteInput { index: first_bad };
                    assert_eq!(RaBitQ::new(metric, input.clone()).unwrap_err(), expected);
                    assert_eq!(quantizer.encode(&input).unwrap_err(), expected);
                    assert_eq!(quantizer.prepare_query(&input).unwrap_err(), expected);
                }
            }
        }
    }
}

#[test]
fn mixed_magnitudes_preserve_factor_and_score_accuracy_across_blocks() {
    // These binary scales span forty exponent bits. Signed center terms can
    // cancel while norm terms cannot, exercising both kinds of reduction.
    let scales = [
        2.0_f32.powi(-20),
        1.0,
        2.0_f32.powi(20),
        2.0_f32.powi(-12),
        2.0_f32.powi(12),
        2.0_f32.powi(-4),
        2.0_f32.powi(4),
    ];
    for dimension in [7, 8, 9, 15, 16, 17, 63, 64, 65, 767, 768] {
        let fixture = |stride, offset| {
            synthetic_values(dimension, stride, offset)
                .into_iter()
                .enumerate()
                .map(|(i, value)| value * scales[i % scales.len()])
                .collect::<Vec<_>>()
        };
        let centroid = fixture(5, 1);
        let vector = fixture(17, 7);
        let query = fixture(23, 3);
        let residual: Vec<_> = vector
            .iter()
            .zip(&centroid)
            .map(|(&x, &c)| f64::from(x) - f64::from(c))
            .collect();
        let query_residual: Vec<_> = query
            .iter()
            .zip(&centroid)
            .map(|(&q, &c)| f64::from(q) - f64::from(c))
            .collect();
        let norm_squared = squared_norm(&residual);
        let vector_norm_squared = vector.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
        let query_norm_squared = query.iter().map(|&q| f64::from(q).powi(2)).sum::<f64>();
        let dimension_f64 = f64::from(u32::try_from(dimension).unwrap());
        let unit_norm = norm_squared.sqrt();
        let cosine: f64 = residual
            .iter()
            .map(|&r| r.abs() / unit_norm / dimension_f64.sqrt())
            .sum();
        let multiplier = unit_norm / cosine;
        let factor_tolerance = 8.0 * f64::from(f32::EPSILON) * (norm_squared + vector_norm_squared);
        let score_tolerance = 8.0
            * f64::from(f32::EPSILON)
            * (norm_squared
                + squared_norm(&query_residual)
                + vector_norm_squared
                + query_norm_squared);
        for metric in [Metric::SquaredL2, Metric::InnerProduct] {
            let quantizer = RaBitQ::new(metric, centroid.clone()).unwrap();
            let code = quantizer.encode(&vector).unwrap();
            let bias = match metric {
                Metric::SquaredL2 => norm_squared,
                Metric::InnerProduct => norm_squared - vector_norm_squared,
            };
            assert_near(code.factors()[0], bias, factor_tolerance);
            assert_near(
                code.factors()[1],
                multiplier,
                8.0 * f64::from(f32::EPSILON) * multiplier,
            );
            assert_near(
                quantizer
                    .prepare_query(&query)
                    .unwrap()
                    .estimate(&code)
                    .unwrap(),
                paper_estimate(metric, &centroid, &vector, &query),
                score_tolerance,
            );
        }
    }
}

#[test]
fn packed_signs_handle_large_centers_signed_zeros_and_finite_subtraction_overflow() {
    let center_block = [0.0, -0.0, 1e20, -1e20, f32::MAX, -f32::MAX, 1.0, -1.0];
    let vector_block = [
        -0.0,
        0.0,
        f32::from_bits(1e20_f32.to_bits() + 1),
        f32::from_bits((-1e20_f32).to_bits() - 1),
        f32::MAX,
        -f32::MAX,
        1.0 + f32::EPSILON,
        -1.0 - f32::EPSILON,
    ];
    for dimension in [7, 8, 9, 15, 16, 17, 65] {
        let centroid: Vec<_> = center_block.into_iter().cycle().take(dimension).collect();
        let mut vector: Vec<_> = vector_block.into_iter().cycle().take(dimension).collect();
        let quantizer = RaBitQ::new(Metric::SquaredL2, centroid.clone()).unwrap();
        let code = quantizer.encode(&vector).unwrap();
        for bit in 0..code.sign_bits().len() * 8 {
            let expected = bit < dimension && matches!(bit % 8, 2 | 3 | 6);
            assert_eq!(code.sign_bits()[bit / 8] & (1 << (bit % 8)) != 0, expected);
        }
        // Huge equal coordinates must subtract to zero, not contaminate the
        // residual norm. Querying the center returns the encoded norm itself.
        assert_eq!(
            quantizer
                .prepare_query(&centroid)
                .unwrap()
                .estimate(&code)
                .unwrap()
                .to_bits(),
            code.factors()[0].to_bits(),
        );
        vector[4] = -f32::MAX;
        assert_eq!(
            quantizer.encode(&vector).unwrap_err(),
            RabitqError::NumericOverflow
        );
        assert_eq!(
            quantizer.prepare_query(&vector).unwrap().estimate(&code),
            Err(RabitqError::NumericOverflow),
        );
    }
}

#[test]
fn unrepresentable_factors_and_distance_results_return_numeric_overflow() {
    let quantizer = RaBitQ::new(Metric::SquaredL2, vec![0.0]).unwrap();
    assert!(matches!(
        quantizer.encode(&[f32::MAX]),
        Err(RabitqError::NumericOverflow)
    ));
    let code = quantizer.encode(&[-1e19]).unwrap();
    let query = quantizer.prepare_query(&[1e19]).unwrap();
    assert!(matches!(
        query.estimate(&code),
        Err(RabitqError::NumericOverflow)
    ));

    let quantizer = RaBitQ::new(Metric::SquaredL2, vec![f32::MAX]).unwrap();
    assert!(matches!(
        quantizer.encode(&[-f32::MAX]),
        Err(RabitqError::NumericOverflow)
    ));
}

#[test]
fn contexts_cannot_be_mixed_and_clones_share_the_original_context() {
    let quantizer = RaBitQ::new(Metric::SquaredL2, vec![1.0, 2.0]).unwrap();
    let clone = quantizer.clone();
    let code = quantizer.encode(&[3.0, 5.0]).unwrap();
    let same_context_query = clone.prepare_query(&[2.0, 6.0]).unwrap();
    assert!(same_context_query.estimate(&code).is_ok());

    for other in [
        RaBitQ::new(Metric::SquaredL2, vec![1.0, 2.0]).unwrap(),
        RaBitQ::new(Metric::SquaredL2, vec![0.0, 0.0]).unwrap(),
        RaBitQ::new(Metric::InnerProduct, vec![1.0, 2.0]).unwrap(),
        RaBitQ::new(Metric::SquaredL2, vec![1.0]).unwrap(),
    ] {
        let query = other.prepare_query(other.centroid()).unwrap();
        assert!(matches!(
            query.estimate(&code),
            Err(RabitqError::ContextMismatch)
        ));
    }

    drop(quantizer);
    drop(clone);
    assert!(same_context_query.estimate(&code).is_ok());
}

/// The SQ8 byte at `dim`, interpreted as i8 — independent of the
/// quantizer's own decoder.
fn sq8_value_at(codes: &[u8], dim: usize) -> i8 {
    i8::from_le_bytes([codes[dim]])
}

/// The refine plane mirrors the coarse plane's conventions: the code is
/// exactly `refine_code_len_bytes(D)` = `D` bytes, every nonzero byte's sign
/// agrees with the coarse sign bit (set coarse bit ⟺ strictly positive
/// residual ⟺ positive byte), the scale is `max|u_d| / 127` with the
/// maximum-magnitude coordinate quantizing to exactly ±127, and every
/// reconstruction `s·q8` sits within half a quantization step of the
/// residual. A zero residual keeps the sentinel: zero scale over all-zero
/// code bytes.
#[test]
fn refine_codes_carry_the_coarse_signs_and_the_zero_sentinel() {
    use tarn_index::plan::refine_code_len_bytes;

    // A residual with positive, negative and exactly-zero coordinates, in
    // full blocks and tails alike. Every nonzero residual here is large
    // relative to the scale, so each quantizes to a nonzero byte.
    let centroid = vec![0.0; 9];
    let vector = [1.0, -2.0, 0.0, -0.0, 3.0, -4.0, 5.0, -6.0, 7.0];
    let quantizer = RaBitQ::new(Metric::SquaredL2, centroid).unwrap();
    let code = quantizer.encode(&vector).unwrap();
    assert_eq!(
        code.refine_code().len(),
        usize::try_from(refine_code_len_bytes(9)).expect("refine length fits usize")
    );
    let scale = f64::from(code.refine_scale());
    assert!((scale - 7.0 / 127.0).abs() < 1e-6, "scale {scale}");
    assert_eq!(sq8_value_at(code.refine_code(), 8), 127);
    let residuals = [1.0_f64, -2.0, 0.0, 0.0, 3.0, -4.0, 5.0, -6.0, 7.0];
    for (dim, &residual) in residuals.iter().enumerate() {
        let value = f64::from(sq8_value_at(code.refine_code(), dim));
        let coarse_set = code.sign_bits()[dim / 8] & (1 << (dim % 8)) != 0;
        assert_eq!(value > 0.0, coarse_set, "dim {dim}");
        let reconstruction = value * scale;
        assert!(
            (reconstruction - residual).abs() <= scale / 2.0 + scale * 1e-6,
            "dim {dim}: reconstruction {reconstruction}, residual {residual}"
        );
    }

    // Several dimensions and metrics: the byte length is exactly D, the
    // scale matches max|u|/127, and the sign agreement and half-step bound
    // hold everywhere.
    for dimension in [1, 3, 7, 8, 13, 16, 65] {
        let values: Vec<_> = (0..dimension)
            .map(|index| {
                if index % 3 == 2 {
                    0.0
                } else {
                    f32::from(u8::try_from(index % 5).expect("index % 5 fits u8")) - 1.5
                }
            })
            .collect();
        for metric in [Metric::SquaredL2, Metric::InnerProduct] {
            let quantizer = RaBitQ::new(metric, vec![0.0; dimension]).unwrap();
            let code = quantizer.encode(&values).unwrap();
            assert_eq!(
                code.refine_code().len(),
                usize::try_from(refine_code_len_bytes(
                    u32::try_from(dimension).expect("dimension fits u32")
                ))
                .expect("refine length fits usize"),
                "dimension {dimension}"
            );
            let scale = f64::from(code.refine_scale());
            let max_absolute = values
                .iter()
                .map(|&value| f64::from(value).abs())
                .fold(0.0, f64::max);
            assert!(
                (scale - max_absolute / 127.0).abs() <= scale * 1e-6,
                "dimension {dimension}: scale {scale}"
            );
            for (dim, &value) in values.iter().enumerate() {
                let byte = f64::from(sq8_value_at(code.refine_code(), dim));
                let coarse_set = code.sign_bits()[dim / 8] & (1 << (dim % 8)) != 0;
                assert_eq!(byte > 0.0, coarse_set, "dimension {dimension}, dim {dim}");
                let reconstruction = byte * scale;
                assert!(
                    (reconstruction - f64::from(value)).abs() <= scale / 2.0 + scale * 1e-6,
                    "dimension {dimension}, dim {dim}"
                );
            }
            assert!(code.refine_scale() > 0.0, "dimension {dimension}");
        }
    }

    // The zero residual: both sentinels hold — zero scale and all-zero
    // refine code bytes, for both metrics.
    for metric in [Metric::SquaredL2, Metric::InnerProduct] {
        let quantizer = RaBitQ::new(metric, vec![1.0, 2.0, 3.0]).unwrap();
        let zero = quantizer.encode(&[1.0, 2.0, 3.0]).unwrap();
        assert_eq!(zero.refine_scale(), 0.0);
        assert_eq!(zero.refine_code(), &[0; 3]);
    }
}
