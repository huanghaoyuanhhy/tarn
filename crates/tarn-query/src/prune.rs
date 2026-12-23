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
    if evaluate_possibility_set(filter, fields, stats, total).may_be_true {
        PruneDecision::Scan
    } else {
        PruneDecision::Prune
    }
}

/// Powerset abstract domain over SQL three-valued truth values
/// `P({TRUE, FALSE, UNKNOWN})`, ordered by subset inclusion (`⊆`) with
/// `Self::UNKNOWN` as top (`⊤`).
///
/// Each element over-approximates the set of truth values a predicate can take
/// across the rows of a non-empty block: leaves map column interval/null
/// statistics into this domain, and `and`/`or`/`not` are the sound abstract
/// transformers lifting Kleene three-valued logic pointwise over non-empty
/// sets. Only `may_be_true` controls scanning: if `TRUE` is absent from the
/// set, no row can satisfy the filter and the block is safe to prune.
///
/// Reference: Patrick Cousot and Radhia Cousot, "Abstract Interpretation: A
/// Unified Lattice Model for Static Analysis of Programs by Construction or
/// Approximation of Fixpoints", POPL '77, pp. 238–252
/// (DOI: 10.1145/512950.512973).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct PossibilitySet {
    may_be_true: bool,
    may_be_false: bool,
    may_be_unknown: bool,
}

impl PossibilitySet {
    /// Top element (`⊤ = {TRUE, FALSE, UNKNOWN}`): any SQL truth value may
    /// occur in the block.
    const UNKNOWN: Self = Self {
        may_be_true: true,
        may_be_false: true,
        may_be_unknown: true,
    };
    /// Singleton `{TRUE}`: every row in the block evaluates to `TRUE`.
    const ALWAYS_TRUE: Self = Self {
        may_be_true: true,
        may_be_false: false,
        may_be_unknown: false,
    };
    /// Singleton `{FALSE}`: every row in the block evaluates to `FALSE`.
    const ALWAYS_FALSE: Self = Self {
        may_be_true: false,
        may_be_false: true,
        may_be_unknown: false,
    };
    /// Singleton `{UNKNOWN}`: every row in the block evaluates to `UNKNOWN`.
    const ONLY_UNKNOWN: Self = Self {
        may_be_true: false,
        may_be_false: false,
        may_be_unknown: true,
    };
    /// `{FALSE, UNKNOWN}`: no row in the block can evaluate to `TRUE`.
    const NOT_TRUE: Self = Self {
        may_be_true: false,
        may_be_false: true,
        may_be_unknown: true,
    };

    const fn and(self, other: Self) -> Self {
        Self {
            may_be_true: self.may_be_true && other.may_be_true,
            may_be_false: self.may_be_false || other.may_be_false,
            may_be_unknown: (self.may_be_true && other.may_be_unknown)
                || (self.may_be_unknown && other.may_be_true)
                || (self.may_be_unknown && other.may_be_unknown),
        }
    }

    const fn or(self, other: Self) -> Self {
        Self {
            may_be_true: self.may_be_true || other.may_be_true,
            may_be_false: self.may_be_false && other.may_be_false,
            may_be_unknown: (self.may_be_false && other.may_be_unknown)
                || (self.may_be_unknown && other.may_be_false)
                || (self.may_be_unknown && other.may_be_unknown),
        }
    }

    const fn not(self) -> Self {
        Self {
            may_be_true: self.may_be_false,
            may_be_false: self.may_be_true,
            may_be_unknown: self.may_be_unknown,
        }
    }
}

fn evaluate_possibility_set(
    filter: &CompiledFilter,
    fields: &[Field],
    stats: &impl BoundSource,
    total: u64,
) -> PossibilitySet {
    match filter {
        CompiledFilter::And(children) => children
            .iter()
            .fold(PossibilitySet::ALWAYS_TRUE, |result, child| {
                result.and(evaluate_possibility_set(child, fields, stats, total))
            }),
        CompiledFilter::Or(children) => children
            .iter()
            .fold(PossibilitySet::ALWAYS_FALSE, |result, child| {
                result.or(evaluate_possibility_set(child, fields, stats, total))
            }),
        CompiledFilter::Not(child) => evaluate_possibility_set(child, fields, stats, total).not(),
        CompiledFilter::Comparison { slot, op, literal } => {
            let Some(field) = field_for_slot(fields, *slot) else {
                return PossibilitySet::UNKNOWN;
            };
            evaluate_comparison(stats, field, *op, literal, total)
        }
        CompiledFilter::NullCheck { slot, is_null } => {
            let Some(field) = field_for_slot(fields, *slot) else {
                return PossibilitySet::UNKNOWN;
            };
            match stats.null_count(&field) {
                Some(nulls) if nulls == total => {
                    if *is_null {
                        PossibilitySet::ALWAYS_TRUE
                    } else {
                        PossibilitySet::ALWAYS_FALSE
                    }
                }
                Some(0) => {
                    if *is_null {
                        PossibilitySet::ALWAYS_FALSE
                    } else {
                        PossibilitySet::ALWAYS_TRUE
                    }
                }
                _ => PossibilitySet::UNKNOWN,
            }
        }
        // The vector column's null check has no statistics to consult: the
        // footer's null count misses empty and partial lists, which decode
        // as unusable too, so no row group can be ruled in or out.
        CompiledFilter::VectorNullCheck { .. } => PossibilitySet::UNKNOWN,
        CompiledFilter::InList { slot, literals } => {
            if literals.is_empty() {
                return PossibilitySet::ALWAYS_FALSE;
            }
            let Some(field) = field_for_slot(fields, *slot) else {
                return PossibilitySet::UNKNOWN;
            };
            if stats.null_count(&field).is_some_and(|nulls| nulls == total) {
                return PossibilitySet::ONLY_UNKNOWN;
            }
            if literals.iter().all(|literal| {
                evaluate_comparison(stats, field, CompareOp::Eq, literal, total)
                    == PossibilitySet::NOT_TRUE
            }) {
                PossibilitySet::ALWAYS_FALSE
            } else {
                PossibilitySet::UNKNOWN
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
) -> PossibilitySet {
    if stats.null_count(&field).is_some_and(|nulls| nulls == total) {
        return PossibilitySet::ONLY_UNKNOWN;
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
fn cannot_match(condition: bool) -> PossibilitySet {
    if condition {
        PossibilitySet::NOT_TRUE
    } else {
        PossibilitySet::UNKNOWN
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
) -> PossibilitySet {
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
        CompareOp::In | CompareOp::IsNull | CompareOp::IsNotNull => PossibilitySet::UNKNOWN,
    }
}

fn evaluate_string(
    bounds: Bounds<'_>,
    op: CompareOp,
    literal: &str,
    has_no_nulls: bool,
) -> PossibilitySet {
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
        CompareOp::In | CompareOp::IsNull | CompareOp::IsNotNull => PossibilitySet::UNKNOWN,
    }
}

fn evaluate_bool(
    bounds: Bounds<'_>,
    op: CompareOp,
    literal: bool,
    has_no_nulls: bool,
) -> PossibilitySet {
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
        _ => PossibilitySet::UNKNOWN,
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
    use serde_json::{Value, json};
    use tarn_core::schema::DataType;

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

    fn decide(filter: &CompiledFilter, stats: &FileStatistics) -> PruneDecision {
        evaluate_bounds(filter, &fields(), stats, 10)
    }

    fn bounds_stats(lower: Value, upper: Value, nulls: u64) -> FileStatistics {
        FileStatistics {
            lower_bounds: [(FieldId(1), lower)].into_iter().collect(),
            upper_bounds: [(FieldId(1), upper)].into_iter().collect(),
            null_counts: [(FieldId(1), nulls)].into_iter().collect(),
        }
    }

    fn all_null_stats(nulls: u64) -> FileStatistics {
        FileStatistics {
            null_counts: [(FieldId(1), nulls)].into_iter().collect(),
            ..FileStatistics::default()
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
    fn possibility_set_connectives_match_lifted_three_valued_logic() {
        const VALUES: [(u8, Option<bool>); 3] = [(1, Some(true)), (2, Some(false)), (4, None)];
        let from_bits = |bits: u8| PossibilitySet {
            may_be_true: bits & 1 != 0,
            may_be_false: bits & 2 != 0,
            may_be_unknown: bits & 4 != 0,
        };
        let to_bit = |value: Option<bool>| match value {
            Some(true) => 1_u8,
            Some(false) => 2,
            None => 4,
        };

        for a in 1_u8..=7 {
            let pa = from_bits(a);
            let not_bits = VALUES
                .into_iter()
                .filter(|(bit, _)| a & bit != 0)
                .fold(0_u8, |acc, (_, value)| acc | to_bit(value.map(|v| !v)));
            assert_eq!(pa.not(), from_bits(not_bits), "not({pa:?})");

            for b in 1_u8..=7 {
                let pb = from_bits(b);
                let (mut and_bits, mut or_bits) = (0_u8, 0_u8);
                for (ba, va) in VALUES {
                    for (bb, vb) in VALUES {
                        if a & ba != 0 && b & bb != 0 {
                            and_bits |= to_bit(match (va, vb) {
                                (Some(false), _) | (_, Some(false)) => Some(false),
                                (Some(true), Some(true)) => Some(true),
                                _ => None,
                            });
                            or_bits |= to_bit(match (va, vb) {
                                (Some(true), _) | (_, Some(true)) => Some(true),
                                (Some(false), Some(false)) => Some(false),
                                _ => None,
                            });
                        }
                    }
                }
                assert_eq!(pa.and(pb), from_bits(and_bits), "and({pa:?}, {pb:?})");
                assert_eq!(pa.or(pb), from_bits(or_bits), "or({pa:?}, {pb:?})");
            }
        }
    }

    #[test]
    fn numeric_bounds_and_point_domains() {
        let range = bounds_stats(json!(5), json!(9), 0);
        for (op, value, expected) in [
            (CompareOp::Eq, 4, PruneDecision::Prune),
            (CompareOp::Eq, 10, PruneDecision::Prune),
            (CompareOp::Gt, 9, PruneDecision::Prune),
            (CompareOp::Gte, 10, PruneDecision::Prune),
            (CompareOp::Lt, 5, PruneDecision::Prune),
            (CompareOp::Lte, 4, PruneDecision::Prune),
            (CompareOp::Eq, 6, PruneDecision::Scan),
            (CompareOp::In, 6, PruneDecision::Scan),
        ] {
            assert_eq!(
                decide(&cmp(op, LiteralValue::Int64(value)), &range),
                expected,
                "{op:?} {value}"
            );
        }

        // Empty block always prunes; missing bounds stay conservative.
        assert_eq!(
            evaluate_bounds(
                &cmp(CompareOp::Eq, LiteralValue::Int64(5)),
                &fields(),
                &range,
                0
            ),
            PruneDecision::Prune
        );
        assert_eq!(
            decide(
                &cmp(CompareOp::Eq, LiteralValue::Int64(1)),
                &FileStatistics::default()
            ),
            PruneDecision::Scan
        );

        // Point domain `[7, 7]` prunes `!= 7` only when null-free.
        let neq7 = cmp(CompareOp::Neq, LiteralValue::Int64(7));
        assert_eq!(
            decide(&neq7, &bounds_stats(json!(7), json!(7), 0)),
            PruneDecision::Prune
        );
        assert_eq!(
            decide(&neq7, &bounds_stats(json!(7), json!(7), 1)),
            PruneDecision::Scan
        );
        assert_eq!(
            decide(
                &cmp(CompareOp::Neq, LiteralValue::Int64(8)),
                &bounds_stats(json!(7), json!(7), 0)
            ),
            PruneDecision::Scan
        );
    }

    /// Integers beyond `f64`'s 53-bit exact range (both `i64` and `u64` above
    /// `i64::MAX`) widen by one ulp so rounded conversions never over-prune,
    /// while exactly representable large integers retain their pruning power.
    #[test]
    fn large_integer_bounds_widen_by_one_ulp() {
        let exact_big = 1_i64 << 60;
        let point = bounds_stats(json!(exact_big), json!(exact_big), 0);
        assert_eq!(
            decide(
                &cmp(CompareOp::Lt, LiteralValue::Int64(exact_big + 1)),
                &point
            ),
            PruneDecision::Scan
        );
        assert_eq!(
            decide(
                &cmp(CompareOp::Neq, LiteralValue::Int64(exact_big + 1)),
                &point
            ),
            PruneDecision::Scan
        );
        assert_eq!(
            decide(&cmp(CompareOp::Neq, LiteralValue::Int64(exact_big)), &point),
            PruneDecision::Prune
        );

        // Distinct bounds that round to the same f64 are not a point domain.
        let wide = bounds_stats(json!(exact_big), json!(exact_big + 1), 0);
        assert_eq!(
            decide(&cmp(CompareOp::Neq, LiteralValue::Int64(exact_big)), &wide),
            PruneDecision::Scan
        );

        // `u64::MAX` rounds up to `2^64` in f64; widening prevents `!= 2^64`
        // from pruning a block whose real values are `2^64 - 1`.
        let u64_point = bounds_stats(json!(u64::MAX), json!(u64::MAX), 0);
        assert_eq!(
            decide(
                &cmp(
                    CompareOp::Neq,
                    LiteralValue::Float64(1.844_674_407_370_955_2e19)
                ),
                &u64_point
            ),
            PruneDecision::Scan
        );
    }

    #[test]
    fn bool_bounds_evaluate_as_three_valued_logic() {
        let full = bounds_stats(json!(false), json!(true), 0);
        let all_true = bounds_stats(json!(true), json!(true), 0);
        let all_false = bounds_stats(json!(false), json!(false), 0);
        let numeric = bounds_stats(json!(0), json!(1), 0);
        let nulled = bounds_stats(json!(true), json!(true), 1);

        for (file, op, literal, expected) in [
            (&full, CompareOp::Eq, true, PruneDecision::Scan),
            (&full, CompareOp::Eq, false, PruneDecision::Scan),
            (&all_true, CompareOp::Eq, false, PruneDecision::Prune),
            (&all_true, CompareOp::Eq, true, PruneDecision::Scan),
            (&all_true, CompareOp::Neq, false, PruneDecision::Scan),
            (&all_true, CompareOp::Neq, true, PruneDecision::Prune),
            (&all_false, CompareOp::Eq, true, PruneDecision::Prune),
            (&all_false, CompareOp::Neq, false, PruneDecision::Prune),
            (&all_false, CompareOp::Neq, true, PruneDecision::Scan),
            (&numeric, CompareOp::Eq, true, PruneDecision::Scan),
            (&nulled, CompareOp::Neq, true, PruneDecision::Scan),
        ] {
            assert_eq!(
                decide(&cmp(op, LiteralValue::Bool(literal)), file),
                expected,
                "{op:?} {literal} on {file:?}"
            );
        }
    }

    #[test]
    fn string_bounds_compare_as_byte_order() {
        let file = FileStatistics {
            lower_bounds: [(FieldId(2), json!("apple"))].into_iter().collect(),
            upper_bounds: [(FieldId(2), json!("zebra"))].into_iter().collect(),
            null_counts: [(FieldId(2), 0)].into_iter().collect(),
        };
        let cmp_s = |op: CompareOp, literal: &str| CompiledFilter::Comparison {
            slot: 1,
            op,
            literal: LiteralValue::Str(literal.to_owned()),
        };
        assert_eq!(
            decide(&cmp_s(CompareOp::Eq, "aardvark"), &file),
            PruneDecision::Prune
        );
        assert_eq!(
            decide(&cmp_s(CompareOp::Gt, "zebra"), &file),
            PruneDecision::Prune
        );
        assert_eq!(
            decide(&cmp_s(CompareOp::Eq, "mango"), &file),
            PruneDecision::Scan
        );
    }

    #[test]
    fn null_checks_and_all_null_domains() {
        let all_null = all_null_stats(10);
        let no_nulls = all_null_stats(0);
        let is_null = CompiledFilter::NullCheck {
            slot: 0,
            is_null: true,
        };
        let not_null = CompiledFilter::NullCheck {
            slot: 0,
            is_null: false,
        };

        // All-null comparisons stay ONLY_UNKNOWN, so even NOT prunes.
        assert_eq!(
            decide(&cmp(CompareOp::Eq, LiteralValue::Int64(1)), &all_null),
            PruneDecision::Prune
        );
        assert_eq!(
            decide(&cmp(CompareOp::Lt, LiteralValue::Int64(1)), &all_null),
            PruneDecision::Prune
        );
        assert_eq!(
            decide(
                &CompiledFilter::Not(Box::new(cmp(CompareOp::Eq, LiteralValue::Int64(1)))),
                &all_null
            ),
            PruneDecision::Prune
        );

        // Null checks decide purely from null_counts without needing bounds.
        assert_eq!(decide(&is_null, &all_null), PruneDecision::Scan);
        assert_eq!(decide(&not_null, &all_null), PruneDecision::Prune);
        assert_eq!(
            decide(&CompiledFilter::Not(Box::new(is_null.clone())), &all_null),
            PruneDecision::Prune
        );

        assert_eq!(decide(&is_null, &no_nulls), PruneDecision::Prune);
        assert_eq!(decide(&not_null, &no_nulls), PruneDecision::Scan);
        assert_eq!(
            decide(&CompiledFilter::Not(Box::new(not_null.clone())), &no_nulls),
            PruneDecision::Prune
        );

        assert_eq!(
            decide(&not_null, &FileStatistics::default()),
            PruneDecision::Scan
        );

        // Vector null checks have no reliable statistics and never prune.
        let vec_null = CompiledFilter::VectorNullCheck { is_null: true };
        assert_eq!(decide(&vec_null, &all_null), PruneDecision::Scan);
        assert_eq!(
            decide(&CompiledFilter::Not(Box::new(vec_null)), &all_null),
            PruneDecision::Scan
        );
    }

    #[test]
    fn in_list_pruning() {
        let range = bounds_stats(json!(5), json!(9), 0);
        let list = |values: &[i64]| CompiledFilter::InList {
            slot: 0,
            literals: values.iter().copied().map(LiteralValue::Int64).collect(),
        };
        assert_eq!(decide(&list(&[]), &range), PruneDecision::Prune);
        assert_eq!(decide(&list(&[1, 2]), &range), PruneDecision::Prune);
        assert_eq!(decide(&list(&[1, 6]), &range), PruneDecision::Scan);

        // All-null block yields ONLY_UNKNOWN (prunes even under NOT); missing
        // stats stay scannable.
        let all_null = all_null_stats(10);
        assert_eq!(decide(&list(&[5, 6]), &all_null), PruneDecision::Prune);
        assert_eq!(
            decide(&CompiledFilter::Not(Box::new(list(&[5, 6]))), &all_null),
            PruneDecision::Prune
        );
        assert_eq!(
            decide(&list(&[5, 6]), &FileStatistics::default()),
            PruneDecision::Scan
        );
    }

    #[test]
    fn logical_composition_over_compiled_filters() {
        let range = bounds_stats(json!(5), json!(9), 0);
        let eq = |v| cmp(CompareOp::Eq, LiteralValue::Int64(v));

        assert_eq!(
            decide(&CompiledFilter::And(vec![eq(3), eq(6)]), &range),
            PruneDecision::Prune
        );
        assert_eq!(
            decide(&CompiledFilter::Not(Box::new(eq(3))), &range),
            PruneDecision::Scan
        );
        assert_eq!(
            decide(&CompiledFilter::Or(vec![eq(3), eq(6)]), &range),
            PruneDecision::Scan
        );
        assert_eq!(
            decide(&CompiledFilter::Or(vec![eq(3), eq(10)]), &range),
            PruneDecision::Prune
        );
        assert_eq!(
            decide(&CompiledFilter::And(vec![]), &range),
            PruneDecision::Scan
        );
        assert_eq!(
            decide(&CompiledFilter::Or(vec![]), &range),
            PruneDecision::Prune
        );
    }

    #[test]
    fn pruning_resolves_slots_through_plan_fields() {
        let file = FileStatistics {
            lower_bounds: [(FieldId(20), json!(0)), (FieldId(10), json!(7))]
                .into_iter()
                .collect(),
            upper_bounds: [(FieldId(20), json!(100)), (FieldId(10), json!(7))]
                .into_iter()
                .collect(),
            null_counts: [(FieldId(20), 0), (FieldId(10), 0)].into_iter().collect(),
        };
        // Slot order is reversed relative to field-id order.
        let plan_fields = [field(20), field(10)];
        let in_wide = CompiledFilter::Comparison {
            slot: 0,
            op: CompareOp::Eq,
            literal: LiteralValue::Int64(50),
        };
        let outside_point = CompiledFilter::Comparison {
            slot: 1,
            op: CompareOp::Eq,
            literal: LiteralValue::Int64(8),
        };
        assert_eq!(
            evaluate_bounds(&in_wide, &plan_fields, &file, 10),
            PruneDecision::Scan
        );
        assert_eq!(
            evaluate_bounds(&outside_point, &plan_fields, &file, 10),
            PruneDecision::Prune
        );

        // Missing slot degrades to UNKNOWN, except empty InList which is ALWAYS_FALSE.
        assert_eq!(
            evaluate_bounds(&cmp(CompareOp::Eq, LiteralValue::Int64(1)), &[], &file, 10),
            PruneDecision::Scan
        );
        let empty = CompiledFilter::InList {
            slot: 99,
            literals: Vec::new(),
        };
        assert_eq!(
            evaluate_bounds(&empty, &[], &file, 10),
            PruneDecision::Prune
        );
    }
}
