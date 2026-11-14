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
