//! One conservative bounds evaluator over Iceberg manifest statistics (file
//! level) and Parquet footer statistics (row-group level). A block is pruned
//! only when its statistics prove no row can satisfy the filter. The public
//! result is a physical scan decision, not a SQL truth value: callers never
//! interpret UNKNOWN or negate a pruning verdict.
//!
//! Numeric decisions treat integers whose `f64` view rounds as a one-ulp
//! interval — for literals and for bounds alike — so a rounded conversion can
//! only under-prune, never over-prune. String bounds compare as UTF-8 byte
//! order (the order Rust `str` and the JSON vocabulary share).

use crate::filter::{CompiledFilter, LiteralValue};
use tarn_core::data::FileStatistics;
use tarn_core::query::CompareOp;
use tarn_core::schema::{Field, FieldId};

/// The value domain of one field within a file or row group.
#[derive(Clone, Copy, Debug)]
pub struct Bounds<'a> {
    pub lower: Option<&'a serde_json::Value>,
    pub upper: Option<&'a serde_json::Value>,
}

/// A statistics source the evaluator reads bounds and null counts from,
/// keyed by the compared field's stable id. The row count the statistics
/// describe (file record count or row-group `num_rows`) is passed to
/// [`evaluate_bounds`] separately, since bounds vocabularies do not carry it.
pub trait BoundSource {
    fn bounds(&self, field: &FieldId) -> Bounds<'_>;
    fn null_count(&self, field: &FieldId) -> Option<u64>;
}

impl BoundSource for FileStatistics {
    fn bounds(&self, field: &FieldId) -> Bounds<'_> {
        Bounds {
            lower: self.lower_bounds.get(field),
            upper: self.upper_bounds.get(field),
        }
    }

    fn null_count(&self, field: &FieldId) -> Option<u64> {
        self.null_counts.get(field).copied()
    }
}

/// Whether execution must scan a file or row group.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PruneDecision {
    Prune,
    Scan,
}

#[must_use]
pub fn evaluate_bounds(
    filter: &CompiledFilter,
    fields: &[Field],
    stats: &impl BoundSource,
    total: u64,
) -> PruneDecision {
    if total == 0 {
        return PruneDecision::Prune;
    }
    if evaluate_possibility(filter, fields, stats, total).may_be_true {
        PruneDecision::Scan
    } else {
        PruneDecision::Prune
    }
}

/// Conservative possible SQL truth values over a value domain. NOT exchanges
/// true/false and preserves unknown. Only `may_be_true` controls scanning.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Possibility {
    may_be_true: bool,
    may_be_false: bool,
    may_be_unknown: bool,
}

impl Possibility {
    const UNKNOWN: Self = Self {
        may_be_true: true,
        may_be_false: true,
        may_be_unknown: true,
    };
    const TRUE: Self = Self {
        may_be_true: true,
        may_be_false: false,
        may_be_unknown: false,
    };
    const FALSE: Self = Self {
        may_be_true: false,
        may_be_false: true,
        may_be_unknown: false,
    };
    const ONLY_UNKNOWN: Self = Self {
        may_be_true: false,
        may_be_false: false,
        may_be_unknown: true,
    };
    const NOT_TRUE: Self = Self {
        may_be_true: false,
        may_be_false: true,
        may_be_unknown: true,
    };

    fn not(self) -> Self {
        Self {
            may_be_true: self.may_be_false,
            may_be_false: self.may_be_true,
            may_be_unknown: self.may_be_unknown,
        }
    }
}

fn evaluate_possibility(
    filter: &CompiledFilter,
    fields: &[Field],
    stats: &impl BoundSource,
    total: u64,
) -> Possibility {
    match filter {
        CompiledFilter::And(children) => {
            let mut result = Possibility::TRUE;
            for child in children {
                let child = evaluate_possibility(child, fields, stats, total);
                result = Possibility {
                    may_be_true: result.may_be_true && child.may_be_true,
                    may_be_false: result.may_be_false || child.may_be_false,
                    may_be_unknown: (result.may_be_true && child.may_be_unknown)
                        || (result.may_be_unknown && child.may_be_true)
                        || (result.may_be_unknown && child.may_be_unknown),
                };
            }
            result
        }
        CompiledFilter::Or(children) => {
            let mut result = Possibility::FALSE;
            for child in children {
                let child = evaluate_possibility(child, fields, stats, total);
                result = Possibility {
                    may_be_true: result.may_be_true || child.may_be_true,
                    may_be_false: result.may_be_false && child.may_be_false,
                    may_be_unknown: (result.may_be_false && child.may_be_unknown)
                        || (result.may_be_unknown && child.may_be_false)
                        || (result.may_be_unknown && child.may_be_unknown),
                };
            }
            result
        }
        CompiledFilter::Not(child) => evaluate_possibility(child, fields, stats, total).not(),
        CompiledFilter::Comparison { slot, op, literal } => {
            let Some(field) = field_for_slot(fields, *slot) else {
                return Possibility::UNKNOWN;
            };
            evaluate_comparison(stats, field, *op, literal, total)
        }
        CompiledFilter::NullCheck { slot, is_null } => {
            let Some(field) = field_for_slot(fields, *slot) else {
                return Possibility::UNKNOWN;
            };
            match stats.null_count(&field) {
                Some(nulls) if nulls == total => {
                    if *is_null {
                        Possibility::TRUE
                    } else {
                        Possibility::FALSE
                    }
                }
                Some(0) => {
                    if *is_null {
                        Possibility::FALSE
                    } else {
                        Possibility::TRUE
                    }
                }
                _ => Possibility::UNKNOWN,
            }
        }
        // The vector column's null check has no statistics to consult: the
        // footer's null count misses empty and partial lists, which decode
        // as unusable too, so no row group can be ruled in or out.
        CompiledFilter::VectorNullCheck { .. } => Possibility::UNKNOWN,
        CompiledFilter::InList { slot, literals } => {
            if literals.is_empty() {
                return Possibility::FALSE;
            }
            let Some(field) = field_for_slot(fields, *slot) else {
                return Possibility::UNKNOWN;
            };
            if stats.null_count(&field).is_some_and(|nulls| nulls == total) {
                return Possibility::ONLY_UNKNOWN;
            }
            if literals.iter().all(|literal| {
                evaluate_comparison(stats, field, CompareOp::Eq, literal, total)
                    == Possibility::NOT_TRUE
            }) {
                Possibility::FALSE
            } else {
                Possibility::UNKNOWN
            }
        }
    }
}

fn field_for_slot(fields: &[Field], slot: usize) -> Option<FieldId> {
    fields.get(slot).map(|field| field.id)
}

fn evaluate_comparison(
    stats: &impl BoundSource,
    field: FieldId,
    op: CompareOp,
    literal: &LiteralValue,
    total: u64,
) -> Possibility {
    if stats.null_count(&field).is_some_and(|nulls| nulls == total) {
        return Possibility::ONLY_UNKNOWN;
    }
    let bounds = stats.bounds(&field);
    let has_no_nulls = stats.null_count(&field) == Some(0);
    match literal {
        LiteralValue::Str(literal) => evaluate_string(bounds, op, literal, has_no_nulls),
        LiteralValue::Bool(literal) => evaluate_bool(bounds, op, *literal, has_no_nulls),
        _ => evaluate_numeric(bounds, op, literal, has_no_nulls),
    }
}

/// A comparison can only be proved impossible; otherwise preserve both
/// possibilities so negation remains conservative.
fn cannot_match(condition: bool) -> Possibility {
    if condition {
        Possibility::NOT_TRUE
    } else {
        Possibility::UNKNOWN
    }
}

// Point-domain tests (`lower == upper`) compare bounds that a writer derived
// from the same values, so exact equality is the intended semantics.
#[allow(clippy::float_cmp)]
fn evaluate_numeric(
    bounds: Bounds<'_>,
    op: CompareOp,
    literal: &LiteralValue,
    has_no_nulls: bool,
) -> Possibility {
    let (lit_lo, lit_hi) = literal_interval(literal);
    let lower = bounds.lower.and_then(bound_interval);
    let upper = bounds.upper.and_then(bound_interval);

    match op {
        CompareOp::Eq => cannot_match(
            lower.is_some_and(|(lower_lo, _)| lit_hi < lower_lo)
                || upper.is_some_and(|(_, upper_hi)| lit_lo > upper_hi),
        ),
        CompareOp::Neq => cannot_match(
            has_no_nulls
                && matches!((lower, upper),
            (Some((lower_lo, lower_hi)), Some((upper_lo, upper_hi)))
                if lit_lo == lit_hi
                    && lower_lo == lower_hi
                    && upper_lo == upper_hi
                    && lit_lo == lower_lo
                    && lower_lo == upper_lo),
        ),
        CompareOp::Gt => cannot_match(upper.is_some_and(|(_, upper_hi)| upper_hi <= lit_lo)),
        CompareOp::Gte => cannot_match(upper.is_some_and(|(_, upper_hi)| upper_hi < lit_lo)),
        CompareOp::Lt => cannot_match(lower.is_some_and(|(lower_lo, _)| lower_lo >= lit_hi)),
        CompareOp::Lte => cannot_match(lower.is_some_and(|(lower_lo, _)| lower_lo > lit_hi)),
        CompareOp::In | CompareOp::IsNull | CompareOp::IsNotNull => Possibility::UNKNOWN,
    }
}

fn evaluate_string(
    bounds: Bounds<'_>,
    op: CompareOp,
    literal: &str,
    has_no_nulls: bool,
) -> Possibility {
    let lower = bounds.lower.and_then(serde_json::Value::as_str);
    let upper = bounds.upper.and_then(serde_json::Value::as_str);
    match op {
        CompareOp::Eq => cannot_match(
            lower.is_some_and(|lower| literal < lower)
                || upper.is_some_and(|upper| literal > upper),
        ),
        CompareOp::Neq => cannot_match(
            has_no_nulls
                && matches!((lower, upper),
            (Some(lower), Some(upper)) if lower == upper && lower == literal),
        ),
        CompareOp::Gt => cannot_match(upper.is_some_and(|upper| upper <= literal)),
        CompareOp::Gte => cannot_match(upper.is_some_and(|upper| upper < literal)),
        CompareOp::Lt => cannot_match(lower.is_some_and(|lower| lower >= literal)),
        CompareOp::Lte => cannot_match(lower.is_some_and(|lower| lower > literal)),
        CompareOp::In | CompareOp::IsNull | CompareOp::IsNotNull => Possibility::UNKNOWN,
    }
}

fn evaluate_bool(
    bounds: Bounds<'_>,
    op: CompareOp,
    literal: bool,
    has_no_nulls: bool,
) -> Possibility {
    let lower = bounds.lower.and_then(serde_json::Value::as_bool);
    let upper = bounds.upper.and_then(serde_json::Value::as_bool);
    match op {
        CompareOp::Eq => cannot_match(
            lower.is_some_and(|lower| !literal && lower)
                || upper.is_some_and(|upper| literal && !upper),
        ),
        CompareOp::Neq => cannot_match(
            has_no_nulls
                && matches!((lower, upper), (Some(lower), Some(upper)) if lower == upper && lower == literal),
        ),
        _ => Possibility::UNKNOWN,
    }
}

/// The decision interval of an integer whose `f64` view is `exact`. An
/// integer is exactly representable when its magnitude has at most 53
/// significant bits; otherwise the interval widens by one ulp on each side.
fn integer_interval(exact: f64, magnitude: u64) -> (f64, f64) {
    let significant =
        magnitude == 0 || magnitude.leading_zeros() + magnitude.trailing_zeros() >= u64::BITS - 53;
    if significant {
        (exact, exact)
    } else {
        (exact.next_down(), exact.next_up())
    }
}

/// The decision interval of a numeric bound. Integer bounds beyond `f64`'s
/// exact range get the same one-ulp widening as literals, so two distinct
/// bounds that round to the same `f64` never form a false point domain.
fn bound_interval(value: &serde_json::Value) -> Option<(f64, f64)> {
    let exact = value.as_f64()?;
    if let Some(int) = value.as_i64() {
        return Some(integer_interval(exact, int.unsigned_abs()));
    }
    if let Some(uint) = value.as_u64() {
        return Some(integer_interval(exact, uint));
    }
    Some((exact, exact))
}

/// The literal's numeric decision interval: a point for floats and exactly
/// representable integers, `[next_down, next_up]` for integers `f64` rounds.
fn literal_interval(literal: &LiteralValue) -> (f64, f64) {
    let Some(exact) = literal.as_f64() else {
        return (f64::NEG_INFINITY, f64::INFINITY);
    };
    match literal.as_i64() {
        Some(int) => integer_interval(exact, int.unsigned_abs()),
        None => (exact, exact),
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]

    use super::*;
    use serde_json::json;
    use tarn_core::schema::DataType;

    struct FileStats {
        stats: FileStatistics,
    }

    impl BoundSource for FileStats {
        fn bounds(&self, field: &FieldId) -> Bounds<'_> {
            self.stats.bounds(field)
        }

        fn null_count(&self, field: &FieldId) -> Option<u64> {
            self.stats.null_count(field)
        }
    }

    fn field(id: i32) -> Field {
        Field {
            id: FieldId(id),
            name: format!("f{id}"),
            data_type: DataType::Int64,
            nullable: true,
        }
    }

    fn fields() -> Vec<Field> {
        vec![field(1), field(2)]
    }

    fn evaluate_bounds(
        filter: &CompiledFilter,
        stats: &impl BoundSource,
        total: u64,
    ) -> PruneDecision {
        super::evaluate_bounds(filter, &fields(), stats, total)
    }

    fn numeric_stats(lower: serde_json::Value, upper: serde_json::Value, _total: u64) -> FileStats {
        FileStats {
            stats: FileStatistics {
                lower_bounds: [(FieldId(1), lower)].into_iter().collect(),
                upper_bounds: [(FieldId(1), upper)].into_iter().collect(),
                null_counts: [(FieldId(1), 0)].into_iter().collect(),
            },
        }
    }

    fn cmp(op: CompareOp, literal: LiteralValue) -> CompiledFilter {
        CompiledFilter::Comparison {
            slot: 0,
            op,
            literal,
        }
    }

    #[test]
    fn outside_domain_prunes() {
        let file = numeric_stats(json!(5), json!(9), 10);
        assert_eq!(
            evaluate_bounds(&cmp(CompareOp::Eq, LiteralValue::Int64(4)), &file, 10),
            PruneDecision::Prune
        );
        assert_eq!(
            evaluate_bounds(&cmp(CompareOp::Eq, LiteralValue::Int64(10)), &file, 10),
            PruneDecision::Prune
        );
        assert_eq!(
            evaluate_bounds(&cmp(CompareOp::Gt, LiteralValue::Int64(9)), &file, 10),
            PruneDecision::Prune
        );
        assert_eq!(
            evaluate_bounds(&cmp(CompareOp::Gte, LiteralValue::Int64(10)), &file, 10),
            PruneDecision::Prune
        );
        assert_eq!(
            evaluate_bounds(&cmp(CompareOp::Lt, LiteralValue::Int64(5)), &file, 10),
            PruneDecision::Prune
        );
        assert_eq!(
            evaluate_bounds(&cmp(CompareOp::Lte, LiteralValue::Int64(4)), &file, 10),
            PruneDecision::Prune
        );
        // Inside the domain: unknown, never a proof of a matching row.
        assert_eq!(
            evaluate_bounds(&cmp(CompareOp::Eq, LiteralValue::Int64(6)), &file, 10),
            PruneDecision::Scan
        );
    }

    #[test]
    fn missing_bounds_and_point_domains_behave() {
        let empty = FileStats {
            stats: FileStatistics::default(),
        };
        assert_eq!(
            evaluate_bounds(&cmp(CompareOp::Eq, LiteralValue::Int64(1)), &empty, 10),
            PruneDecision::Scan
        );

        let point = numeric_stats(json!(7), json!(7), 10);
        assert_eq!(
            evaluate_bounds(&cmp(CompareOp::Neq, LiteralValue::Int64(7)), &point, 10),
            PruneDecision::Prune
        );
        assert_eq!(
            evaluate_bounds(&cmp(CompareOp::Neq, LiteralValue::Int64(8)), &point, 10),
            PruneDecision::Scan
        );
    }

    /// The bool branch of the comparison evaluator, which the numeric and
    /// string tests never reach.
    #[test]
    fn bool_bounds_evaluate_as_three_valued_logic() {
        // Domain [false, true]: every bool literal may match.
        let full = numeric_stats(json!(false), json!(true), 10);
        for literal in [LiteralValue::Bool(true), LiteralValue::Bool(false)] {
            assert_eq!(
                evaluate_bounds(&cmp(CompareOp::Eq, literal), &full, 10),
                PruneDecision::Scan
            );
        }

        // All-true domain [true, true]: false can never match an Eq, and
        // true can never match a Neq.
        let all_true = numeric_stats(json!(true), json!(true), 10);
        assert_eq!(
            evaluate_bounds(
                &cmp(CompareOp::Eq, LiteralValue::Bool(false)),
                &all_true,
                10
            ),
            PruneDecision::Prune
        );
        assert_eq!(
            evaluate_bounds(&cmp(CompareOp::Eq, LiteralValue::Bool(true)), &all_true, 10),
            PruneDecision::Scan
        );
        assert_eq!(
            evaluate_bounds(
                &cmp(CompareOp::Neq, LiteralValue::Bool(false)),
                &all_true,
                10
            ),
            PruneDecision::Scan
        );
        assert_eq!(
            evaluate_bounds(
                &cmp(CompareOp::Neq, LiteralValue::Bool(true)),
                &all_true,
                10
            ),
            PruneDecision::Prune
        );

        // All-false domain [false, false]: true can never match an Eq, and
        // false can never match a Neq.
        let all_false = numeric_stats(json!(false), json!(false), 10);
        assert_eq!(
            evaluate_bounds(
                &cmp(CompareOp::Eq, LiteralValue::Bool(true)),
                &all_false,
                10
            ),
            PruneDecision::Prune
        );
        assert_eq!(
            evaluate_bounds(
                &cmp(CompareOp::Neq, LiteralValue::Bool(false)),
                &all_false,
                10
            ),
            PruneDecision::Prune
        );
        assert_eq!(
            evaluate_bounds(
                &cmp(CompareOp::Neq, LiteralValue::Bool(true)),
                &all_false,
                10
            ),
            PruneDecision::Scan
        );

        // Numeric bounds are not bool bounds: a bool literal against them
        // stays UNKNOWN, never a proof of impossibility.
        let numeric = numeric_stats(json!(0), json!(1), 10);
        assert_eq!(
            evaluate_bounds(&cmp(CompareOp::Eq, LiteralValue::Bool(true)), &numeric, 10),
            PruneDecision::Scan
        );

        // A null among the rows keeps Neq from proving anything.
        let mut nulled = numeric_stats(json!(true), json!(true), 10);
        nulled.stats.null_counts.insert(FieldId(1), 1);
        assert_eq!(
            evaluate_bounds(&cmp(CompareOp::Neq, LiteralValue::Bool(true)), &nulled, 10),
            PruneDecision::Scan
        );
    }

    /// The all-null early return in the `InList` evaluator: every element
    /// comparison is UNKNOWN, so no row can satisfy the list and the row
    /// group is prunable. Without the early return the element loop would
    /// degrade to UNKNOWN and scan.
    #[test]
    fn an_in_list_over_all_null_rows_prunes() {
        let file = FileStats {
            stats: FileStatistics {
                lower_bounds: [].into_iter().collect(),
                upper_bounds: [].into_iter().collect(),
                null_counts: [(FieldId(1), 10)].into_iter().collect(),
            },
        };
        let list = CompiledFilter::InList {
            slot: 0,
            literals: vec![LiteralValue::Int64(5), LiteralValue::Int64(6)],
        };
        assert_eq!(evaluate_bounds(&list, &file, 10), PruneDecision::Prune);

        // Any real row keeps the list scannable, even with bounds absent.
        let file = FileStats {
            stats: FileStatistics::default(),
        };
        assert_eq!(evaluate_bounds(&list, &file, 10), PruneDecision::Scan);
    }

    /// Integer bounds above `i64::MAX` travel through the `as_u64` branch and
    /// widen by one ulp: the `f64` view of the bound 2^64 - 1 rounds to 2^64,
    /// and a point domain would let `!= 2^64` prune a file whose real bound
    /// (2^64 - 1) differs from the literal and could hold matching rows.
    #[test]
    fn u64_bounds_above_i64_max_widen_by_one_ulp() {
        // u64::MAX as a JSON u64: not representable as f64 (ulp there is
        // 4096), so the decision interval is (2^64 - 2048, 2^64 + 4096).
        let file = numeric_stats(
            json!(18_446_744_073_709_551_615_u64),
            json!(18_446_744_073_709_551_615_u64),
            10,
        );
        // The literal 2^64 is exactly representable: a point.
        assert_eq!(
            evaluate_bounds(
                &cmp(
                    CompareOp::Neq,
                    LiteralValue::Float64(1.844_674_407_370_955_2e19)
                ),
                &file,
                10
            ),
            PruneDecision::Scan
        );
    }

    #[test]
    fn all_null_comparisons_prune_even_beneath_not() {
        let file = FileStats {
            stats: FileStatistics {
                lower_bounds: [].into_iter().collect(),
                upper_bounds: [].into_iter().collect(),
                null_counts: [(FieldId(1), 10)].into_iter().collect(),
            },
        };
        assert_eq!(
            evaluate_bounds(&cmp(CompareOp::Eq, LiteralValue::Int64(1)), &file, 10),
            PruneDecision::Prune
        );
        assert_eq!(
            evaluate_bounds(&cmp(CompareOp::Lt, LiteralValue::Int64(1)), &file, 10),
            PruneDecision::Prune
        );

        let no_rows = numeric_stats(json!(5), json!(9), 0);
        assert_eq!(
            evaluate_bounds(&cmp(CompareOp::Eq, LiteralValue::Int64(5)), &no_rows, 0),
            PruneDecision::Prune
        );

        // SQL UNKNOWN never becomes TRUE under NOT: null rows still cannot
        // satisfy the filter, so this is safe to prune.
        let not = CompiledFilter::Not(Box::new(cmp(CompareOp::Eq, LiteralValue::Int64(1))));
        assert_eq!(evaluate_bounds(&not, &file, 10), PruneDecision::Prune);
    }

    #[test]
    fn null_checks_use_null_counts_without_needing_bounds() {
        let file = FileStats {
            stats: FileStatistics {
                lower_bounds: [].into_iter().collect(),
                upper_bounds: [].into_iter().collect(),
                null_counts: [(FieldId(1), 10)].into_iter().collect(),
            },
        };
        let null = CompiledFilter::NullCheck {
            slot: 0,
            is_null: true,
        };
        let not_null = CompiledFilter::NullCheck {
            slot: 0,
            is_null: false,
        };
        assert_eq!(evaluate_bounds(&null, &file, 10), PruneDecision::Scan);
        assert_eq!(evaluate_bounds(&not_null, &file, 10), PruneDecision::Prune);
        assert_eq!(
            evaluate_bounds(&CompiledFilter::Not(Box::new(null)), &file, 10),
            PruneDecision::Prune
        );

        let no_stats = FileStats {
            stats: FileStatistics::default(),
        };
        assert_eq!(
            evaluate_bounds(&not_null, &no_stats, 10),
            PruneDecision::Scan
        );
    }

    #[test]
    fn neq_requires_zero_nulls_to_prune_a_point_domain() {
        let mut file = numeric_stats(json!(7), json!(7), 10);
        let neq = cmp(CompareOp::Neq, LiteralValue::Int64(7));
        file.stats.null_counts.insert(FieldId(1), 1);
        assert_eq!(evaluate_bounds(&neq, &file, 10), PruneDecision::Scan);
        file.stats.null_counts.insert(FieldId(1), 0);
        assert_eq!(evaluate_bounds(&neq, &file, 10), PruneDecision::Prune);
    }

    #[test]
    fn string_bounds_compare_as_byte_order() {
        let file = FileStats {
            stats: FileStatistics {
                lower_bounds: [(FieldId(2), json!("apple"))].into_iter().collect(),
                upper_bounds: [(FieldId(2), json!("zebra"))].into_iter().collect(),
                null_counts: [].into_iter().collect(),
            },
        };
        let cmp_s = |op: CompareOp, literal: &str| CompiledFilter::Comparison {
            slot: 1,
            op,
            literal: LiteralValue::Str(literal.to_owned()),
        };
        assert_eq!(
            evaluate_bounds(&cmp_s(CompareOp::Eq, "aardvark"), &file, 10),
            PruneDecision::Prune
        );
        assert_eq!(
            evaluate_bounds(&cmp_s(CompareOp::Gt, "zebra"), &file, 10),
            PruneDecision::Prune
        );
        assert_eq!(
            evaluate_bounds(&cmp_s(CompareOp::Eq, "mango"), &file, 10),
            PruneDecision::Scan
        );
    }

    #[test]
    fn possibility_composition_stays_conservative() {
        let file = numeric_stats(json!(5), json!(9), 10);
        let impossible = CompiledFilter::And(vec![
            cmp(CompareOp::Eq, LiteralValue::Int64(3)),
            cmp(CompareOp::Eq, LiteralValue::Int64(6)),
        ]);
        assert_eq!(
            evaluate_bounds(&impossible, &file, 10),
            PruneDecision::Prune
        );

        let not_impossible =
            CompiledFilter::Not(Box::new(cmp(CompareOp::Eq, LiteralValue::Int64(3))));
        assert_eq!(
            evaluate_bounds(&not_impossible, &file, 10),
            PruneDecision::Scan
        );

        let maybe = CompiledFilter::Or(vec![
            cmp(CompareOp::Eq, LiteralValue::Int64(3)),
            cmp(CompareOp::Eq, LiteralValue::Int64(6)),
        ]);
        assert_eq!(evaluate_bounds(&maybe, &file, 10), PruneDecision::Scan);
    }

    #[test]
    fn in_list_prunes_only_when_all_members_miss() {
        let file = numeric_stats(json!(5), json!(9), 10);
        let miss = CompiledFilter::InList {
            slot: 0,
            literals: vec![LiteralValue::Int64(1), LiteralValue::Int64(2)],
        };
        assert_eq!(evaluate_bounds(&miss, &file, 10), PruneDecision::Prune);

        let hit = CompiledFilter::InList {
            slot: 0,
            literals: vec![LiteralValue::Int64(1), LiteralValue::Int64(6)],
        };
        assert_eq!(evaluate_bounds(&hit, &file, 10), PruneDecision::Scan);
    }

    #[test]
    fn pruning_resolves_slots_through_plan_fields() {
        let file = FileStats {
            stats: FileStatistics {
                lower_bounds: [(FieldId(20), json!(0)), (FieldId(10), json!(7))]
                    .into_iter()
                    .collect(),
                upper_bounds: [(FieldId(20), json!(100)), (FieldId(10), json!(7))]
                    .into_iter()
                    .collect(),
                null_counts: [(FieldId(20), 0), (FieldId(10), 0)].into_iter().collect(),
            },
        };
        // Slot order is the reverse of field-id order. Each predicate must use
        // the stable id in its own slot, not the slot number or sorted id order.
        let fields = [field(20), field(10)];
        let in_wide_domain = CompiledFilter::Comparison {
            slot: 0,
            op: CompareOp::Eq,
            literal: LiteralValue::Int64(50),
        };
        assert_eq!(
            super::evaluate_bounds(&in_wide_domain, &fields, &file, 10),
            PruneDecision::Scan
        );
        let outside_point_domain = CompiledFilter::Comparison {
            slot: 1,
            op: CompareOp::Eq,
            literal: LiteralValue::Int64(8),
        };
        assert_eq!(
            super::evaluate_bounds(&outside_point_domain, &fields, &file, 10),
            PruneDecision::Prune
        );

        let missing = cmp(CompareOp::Eq, LiteralValue::Int64(1));
        assert_eq!(
            super::evaluate_bounds(&missing, &[], &file, 10),
            PruneDecision::Scan
        );
        let empty = CompiledFilter::InList {
            slot: 99,
            literals: Vec::new(),
        };
        assert_eq!(
            super::evaluate_bounds(&empty, &[], &file, 10),
            PruneDecision::Prune
        );
    }

    /// `2^60` and `2^60 + 1` are distinct integers that both round to the
    /// same `f64`. Decisions over the rounded values must stay "unknown":
    /// `2^60 < 2^60 + 1` holds, and a point domain at `2^60` is not equal to
    /// the rounded `2^60 + 1`.
    #[test]
    fn large_integer_bounds_never_over_prune() {
        let point = numeric_stats(json!(1i64 << 60), json!(1i64 << 60), 10);
        assert_eq!(
            evaluate_bounds(
                &cmp(CompareOp::Lt, LiteralValue::Int64((1i64 << 60) + 1)),
                &point,
                10
            ),
            PruneDecision::Scan
        );
        assert_eq!(
            evaluate_bounds(
                &cmp(CompareOp::Neq, LiteralValue::Int64((1i64 << 60) + 1)),
                &point,
                10
            ),
            PruneDecision::Scan
        );

        // Two distinct bounds that round to the same f64 are not a point
        // domain, so `neq 2^60` can still match `2^60 + 1`.
        let wide = numeric_stats(json!(1i64 << 60), json!((1i64 << 60) + 1), 10);
        assert_eq!(
            evaluate_bounds(
                &cmp(CompareOp::Neq, LiteralValue::Int64(1i64 << 60)),
                &wide,
                10
            ),
            PruneDecision::Scan
        );

        // Exactly representable large integers keep their pruning power.
        assert_eq!(
            evaluate_bounds(
                &cmp(CompareOp::Neq, LiteralValue::Int64(1i64 << 60)),
                &point,
                10
            ),
            PruneDecision::Prune
        );
    }
}
