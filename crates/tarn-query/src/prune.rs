//! The bounds evaluator: one Kleene-logic evaluator over two granularities of
//! statistics (search design §5.1) — Iceberg manifest bounds at file level and
//! Parquet footer min/max at row-group level. Both arrive as the same JSON-
//! typed `FileStatistics` vocabulary, so the same evaluator serves both.
//!
//! A file (or row group) is pruned only on *certainly false*: bounds say which
//! value domain a file holds, and a comparison that cannot hold for any value
//! in that domain means no row passes. Unsound bounds can therefore never lose
//! rows; missing bounds degrade to "unknown" and prune nothing.
//!
//! Numeric decisions widen integral literals beyond f64's exact range into a
//! one-ulp interval, so a rounded widening can only under-prune, never
//! over-prune. String bounds compare as UTF-8 byte order (the order Rust
//! `str` and the JSON vocabulary share).

// Numeric decisions widen integer literals to f64 with a one-ulp interval;
// the widened comparison is the point of the interval construction.
#![allow(clippy::cast_precision_loss)]
// Point-domain checks (lower == upper) and the integer-widening test
// `int as f64 == exact` are exact-equality semantics on f64s that hold
// bit patterns derived from the same value, not near-equality.
#![allow(clippy::float_cmp)]

use crate::filter::{CompiledFilter, LiteralValue};
use tarn_core::data::FileStatistics;
use tarn_core::query::CompareOp;

/// The value domain of one field within a file or row group.
#[derive(Clone, Copy, Debug)]
pub struct Bounds<'a> {
    pub lower: Option<&'a serde_json::Value>,
    pub upper: Option<&'a serde_json::Value>,
}

/// A statistics source the evaluator reads bounds and null counts from. The
/// row count the statistics describe (file record count or row-group
/// `num_rows`) is passed to [`evaluate_bounds`] separately, since bounds
/// vocabularies do not carry it.
pub trait BoundSource {
    fn bounds(&self, field: &str) -> Bounds<'_>;
    fn null_count(&self, field: &str) -> Option<u64>;
}

impl BoundSource for FileStatistics {
    fn bounds(&self, field: &str) -> Bounds<'_> {
        Bounds {
            lower: self.lower_bounds.get(field),
            upper: self.upper_bounds.get(field),
        }
    }

    fn null_count(&self, field: &str) -> Option<u64> {
        self.null_counts.get(field).copied()
    }
}

/// Kleene three-valued verdict of a filter over a value domain.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TriBool {
    True,
    False,
    Unknown,
}

/// Evaluate whether a filter can possibly pass in a file/row group.
/// `False` prunes; `True` and `Unknown` both mean "scan it".
#[must_use]
pub fn evaluate_bounds(
    filter: &CompiledFilter,
    stats: &impl BoundSource,
    total: u64,
) -> TriBool {
    match filter {
        CompiledFilter::And(children) => {
            let mut verdict = TriBool::True;
            for child in children {
                match evaluate_bounds(child, stats, total) {
                    TriBool::False => return TriBool::False,
                    TriBool::Unknown => verdict = TriBool::Unknown,
                    TriBool::True => {}
                }
            }
            verdict
        }
        CompiledFilter::Or(children) => {
            let mut verdict = TriBool::False;
            for child in children {
                match evaluate_bounds(child, stats, total) {
                    TriBool::True => return TriBool::True,
                    TriBool::Unknown => verdict = TriBool::Unknown,
                    TriBool::False => {}
                }
            }
            verdict
        }
        CompiledFilter::Not(child) => match evaluate_bounds(child, stats, total) {
            TriBool::True => TriBool::False,
            TriBool::False => TriBool::True,
            TriBool::Unknown => TriBool::Unknown,
        },
        CompiledFilter::Comparison { field, op, literal } => {
            evaluate_comparison(stats, field, *op, literal, total)
        }
        CompiledFilter::InList { field, literals } => {
            if literals.is_empty() {
                return TriBool::False;
            }
            let all_outside = literals.iter().all(|literal| {
                evaluate_comparison(stats, field, CompareOp::Eq, literal, total) == TriBool::False
            });
            if all_outside {
                TriBool::False
            } else {
                TriBool::Unknown
            }
        }
    }
}

fn evaluate_comparison(
    stats: &impl BoundSource,
    field: &str,
    op: CompareOp,
    literal: &LiteralValue,
    total: u64,
) -> TriBool {
    // A column that is entirely null passes no comparison; neither does an
    // empty file or row group.
    if total == 0 || stats.null_count(field).is_some_and(|nulls| nulls >= total) {
        return TriBool::False;
    }

    let bounds = stats.bounds(field);
    match literal {
        LiteralValue::Str(literal) => evaluate_string(bounds, op, literal),
        LiteralValue::Bool(literal) => evaluate_bool(bounds, op, *literal),
        _ => evaluate_numeric(bounds, op, literal),
    }
}

/// Whether a decision is "certainly false" (`true`) or merely unknown.
fn certainly(condition: bool) -> TriBool {
    if condition {
        TriBool::False
    } else {
        TriBool::Unknown
    }
}

fn evaluate_numeric(bounds: Bounds<'_>, op: CompareOp, literal: &LiteralValue) -> TriBool {
    // The literal as a decision interval: a point for exactly representable
    // values, [next_down, next_up] for integers f64 must round.
    let (lit_lo, lit_hi) = literal_interval(literal);
    let lower = bounds.lower.and_then(serde_json::Value::as_f64);
    let upper = bounds.upper.and_then(serde_json::Value::as_f64);

    match op {
        CompareOp::Eq => certainly(
            lower.is_some_and(|lower| lit_hi < lower) || upper.is_some_and(|upper| lit_lo > upper),
        ),
        // All non-null values equal the literal only in a point domain that
        // contains it.
        CompareOp::Neq => certainly(matches!((lower, upper),
            (Some(lower), Some(upper)) if lower == upper && lit_lo <= lower && upper <= lit_hi)),
        // gt: no value passes when max <= literal; compare against the
        // interval's low edge to stay sound under widening.
        CompareOp::Gt => certainly(upper.is_some_and(|upper| upper <= lit_lo)),
        CompareOp::Gte => certainly(upper.is_some_and(|upper| upper < lit_lo)),
        CompareOp::Lt => certainly(lower.is_some_and(|lower| lower >= lit_hi)),
        CompareOp::Lte => certainly(lower.is_some_and(|lower| lower > lit_hi)),
        CompareOp::In => TriBool::Unknown,
    }
}

fn evaluate_string(bounds: Bounds<'_>, op: CompareOp, literal: &str) -> TriBool {
    let lower = bounds.lower.and_then(serde_json::Value::as_str);
    let upper = bounds.upper.and_then(serde_json::Value::as_str);
    match op {
        CompareOp::Eq => certainly(
            lower.is_some_and(|lower| literal < lower) || upper.is_some_and(|upper| literal > upper),
        ),
        CompareOp::Neq => certainly(matches!((lower, upper),
            (Some(lower), Some(upper)) if lower == upper && lower == literal)),
        CompareOp::Gt => certainly(upper.is_some_and(|upper| upper <= literal)),
        CompareOp::Gte => certainly(upper.is_some_and(|upper| upper < literal)),
        CompareOp::Lt => certainly(lower.is_some_and(|lower| lower >= literal)),
        CompareOp::Lte => certainly(lower.is_some_and(|lower| lower > literal)),
        CompareOp::In => TriBool::Unknown,
    }
}

/// Booleans have a two-point domain (false < true in bounds); only
/// eq-family decisions are possible.
fn evaluate_bool(bounds: Bounds<'_>, op: CompareOp, literal: bool) -> TriBool {
    let lower = bounds.lower.and_then(serde_json::Value::as_bool);
    let upper = bounds.upper.and_then(serde_json::Value::as_bool);
    match op {
        CompareOp::Eq => certainly(
            lower.is_some_and(|lower| !literal && lower)
                || upper.is_some_and(|upper| literal && !upper),
        ),
        CompareOp::Neq => certainly(
            matches!((lower, upper), (Some(lower), Some(upper)) if lower == upper && lower != literal),
        ),
        _ => TriBool::Unknown,
    }
}

/// The literal's numeric decision interval. Exactly representable literals
/// (floats, integers within f64's 2^53 exact range) are points; larger
/// integers widen by one ulp on each side.
fn literal_interval(literal: &LiteralValue) -> (f64, f64) {
    let Some(exact) = literal.as_f64() else {
        return (f64::NEG_INFINITY, f64::INFINITY);
    };
    let Some(int) = literal.as_i64() else {
        return (exact, exact);
    };
    if int as f64 == exact {
        return (exact, exact);
    }
    (
        f64::from_bits(exact.to_bits() - 1),
        f64::from_bits(exact.to_bits() + 1),
    )
}

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]

    use super::*;
    use serde_json::json;

    struct FileStats {
        stats: FileStatistics,
    }

    impl BoundSource for FileStats {
        fn bounds(&self, field: &str) -> Bounds<'_> {
            self.stats.bounds(field)
        }

        fn null_count(&self, field: &str) -> Option<u64> {
            self.stats.null_count(field)
        }
    }

    fn numeric_stats(
        lower: serde_json::Value,
        upper: serde_json::Value,
        _total: u64,
    ) -> FileStats {
        FileStats {
            stats: FileStatistics {
                lower_bounds: [("n".to_string(), lower)].into_iter().collect(),
                upper_bounds: [("n".to_string(), upper)].into_iter().collect(),
                null_counts: [].into_iter().collect(),
            },
        }
    }

    fn cmp(op: CompareOp, literal: LiteralValue) -> CompiledFilter {
        CompiledFilter::Comparison {
            field: "n".into(),
            op,
            literal,
        }
    }

    #[test]
    fn outside_domain_prunes() {
        let file = numeric_stats(json!(5), json!(9), 10);
        assert_eq!(
            evaluate_bounds(&cmp(CompareOp::Eq, LiteralValue::Int64(4)), &file, 10),
            TriBool::False
        );
        assert_eq!(
            evaluate_bounds(&cmp(CompareOp::Eq, LiteralValue::Int64(10)), &file, 10),
            TriBool::False
        );
        assert_eq!(
            evaluate_bounds(&cmp(CompareOp::Gt, LiteralValue::Int64(9)), &file, 10),
            TriBool::False
        );
        assert_eq!(
            evaluate_bounds(&cmp(CompareOp::Gte, LiteralValue::Int64(10)), &file, 10),
            TriBool::False
        );
        assert_eq!(
            evaluate_bounds(&cmp(CompareOp::Lt, LiteralValue::Int64(5)), &file, 10),
            TriBool::False
        );
        assert_eq!(
            evaluate_bounds(&cmp(CompareOp::Lte, LiteralValue::Int64(4)), &file, 10),
            TriBool::False
        );
        // Inside the domain: unknown, never certainly-true (bounds are not
        // proof of existence).
        assert_eq!(
            evaluate_bounds(&cmp(CompareOp::Eq, LiteralValue::Int64(6)), &file, 10),
            TriBool::Unknown
        );
    }

    #[test]
    fn missing_bounds_and_point_domains_behave() {
        let empty = FileStats {
            stats: FileStatistics::default(),
        };
        assert_eq!(
            evaluate_bounds(&cmp(CompareOp::Eq, LiteralValue::Int64(1)), &empty, 10),
            TriBool::Unknown
        );

        let point = numeric_stats(json!(7), json!(7), 10);
        assert_eq!(
            evaluate_bounds(&cmp(CompareOp::Neq, LiteralValue::Int64(7)), &point, 10),
            TriBool::False
        );
        assert_eq!(
            evaluate_bounds(&cmp(CompareOp::Neq, LiteralValue::Int64(8)), &point, 10),
            TriBool::Unknown
        );
    }

    #[test]
    fn all_null_columns_and_empty_files_prune_everything() {
        let file = FileStats {
            stats: FileStatistics {
                lower_bounds: [].into_iter().collect(),
                upper_bounds: [].into_iter().collect(),
                null_counts: [("n".to_string(), 10)].into_iter().collect(),
            },
        };
        assert_eq!(
            evaluate_bounds(&cmp(CompareOp::Eq, LiteralValue::Int64(1)), &file, 10),
            TriBool::False
        );
        assert_eq!(
            evaluate_bounds(&cmp(CompareOp::Lt, LiteralValue::Int64(1)), &file, 10),
            TriBool::False
        );

        let no_rows = numeric_stats(json!(5), json!(9), 0);
        assert_eq!(
            evaluate_bounds(&cmp(CompareOp::Eq, LiteralValue::Int64(5)), &no_rows, 0),
            TriBool::False
        );
    }

    #[test]
    fn string_bounds_compare_as_byte_order() {
        let file = FileStats {
            stats: FileStatistics {
                lower_bounds: [("s".to_string(), json!("apple"))].into_iter().collect(),
                upper_bounds: [("s".to_string(), json!("zebra"))].into_iter().collect(),
                null_counts: [].into_iter().collect(),
            },
        };
        let cmp_s = |op: CompareOp, literal: &str| CompiledFilter::Comparison {
            field: "s".into(),
            op,
            literal: LiteralValue::Str(literal.to_owned()),
        };
        assert_eq!(
            evaluate_bounds(&cmp_s(CompareOp::Eq, "aardvark"), &file, 10),
            TriBool::False
        );
        assert_eq!(
            evaluate_bounds(&cmp_s(CompareOp::Gt, "zebra"), &file, 10),
            TriBool::False
        );
        assert_eq!(
            evaluate_bounds(&cmp_s(CompareOp::Eq, "mango"), &file, 10),
            TriBool::Unknown
        );
    }

    #[test]
    fn kleene_composition_matches_the_design() {
        let file = numeric_stats(json!(5), json!(9), 10);
        let impossible = CompiledFilter::And(vec![
            cmp(CompareOp::Eq, LiteralValue::Int64(3)),
            cmp(CompareOp::Eq, LiteralValue::Int64(6)),
        ]);
        assert_eq!(evaluate_bounds(&impossible, &file, 10), TriBool::False);

        let not_impossible = CompiledFilter::Not(Box::new(cmp(
            CompareOp::Eq,
            LiteralValue::Int64(3),
        )));
        assert_eq!(evaluate_bounds(&not_impossible, &file, 10), TriBool::True);

        let maybe = CompiledFilter::Or(vec![
            cmp(CompareOp::Eq, LiteralValue::Int64(3)),
            cmp(CompareOp::Eq, LiteralValue::Int64(6)),
        ]);
        assert_eq!(evaluate_bounds(&maybe, &file, 10), TriBool::Unknown);
    }

    #[test]
    fn in_list_prunes_only_when_all_members_miss() {
        let file = numeric_stats(json!(5), json!(9), 10);
        let miss = CompiledFilter::InList {
            field: "n".into(),
            literals: vec![LiteralValue::Int64(1), LiteralValue::Int64(2)],
        };
        assert_eq!(evaluate_bounds(&miss, &file, 10), TriBool::False);

        let hit = CompiledFilter::InList {
            field: "n".into(),
            literals: vec![LiteralValue::Int64(1), LiteralValue::Int64(6)],
        };
        assert_eq!(evaluate_bounds(&hit, &file, 10), TriBool::Unknown);
    }
}
