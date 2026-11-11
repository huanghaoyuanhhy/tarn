//! Filter compilation and row-level evaluation (search design §5, §2).
//!
//! The `Filter` AST is the whole grammar, so "compilation" is validation plus
//! literal coercion into the field's type — no expression engine. Evaluation
//! uses SQL three-valued logic: null comparisons are UNKNOWN, NOT preserves
//! UNKNOWN, and the final mask retains only TRUE rows.

use crate::batch::{LiteralRef, RowBatch, RowMask, ScalarColumn};
use tarn_core::query::CompareOp;

/// A coerced literal: the JSON value from the request cast to the compared
/// field's data type, so row evaluation never re-coerces.
#[derive(Clone, Debug, PartialEq)]
pub enum LiteralValue {
    Bool(bool),
    Int32(i32),
    Int64(i64),
    Float32(f32),
    Float64(f64),
    Str(String),
}

impl LiteralValue {
    /// Widen a numeric literal to `f64` for bound comparisons; `f32` widens
    /// exactly, integers beyond 2^53 are compared with a widened interval by
    /// the bounds evaluator.
    ///
    /// `i64 -> f64` rounds: that rounding is the reason `prune` widens
    /// inexact integers — literals and bounds alike — into a one-ulp interval,
    /// so the widened comparison can only under-prune. Row-level comparisons
    /// never take this path.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float32(value) => Some(f64::from(*value)),
            Self::Float64(value) => Some(*value),
            Self::Int32(value) => Some(f64::from(*value)),
            Self::Int64(value) => Some(*value as f64),
            _ => None,
        }
    }

    /// The exact integer view of an integral literal.
    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int32(value) => Some(i64::from(*value)),
            Self::Int64(value) => Some(*value),
            _ => None,
        }
    }
}

/// A filter compiled against the table schema: structure preserved, literals
/// coerced, and each compared field addressed by its plan-local scalar slot.
/// Stable field ids remain in `SearchPlan::filter_fields` for file resolution
/// and statistics pruning. `Clone` so the pump can share one plan across tasks.
#[derive(Clone, Debug)]
pub enum CompiledFilter {
    And(Vec<CompiledFilter>),
    Or(Vec<CompiledFilter>),
    Not(Box<CompiledFilter>),
    Comparison {
        slot: usize,
        op: CompareOp,
        literal: LiteralValue,
    },
    NullCheck {
        slot: usize,
        is_null: bool,
    },
    /// `in` over coerced elements; an empty list matches nothing.
    InList {
        slot: usize,
        literals: Vec<LiteralValue>,
    },
}

/// Evaluate a compiled filter: only TRUE rows survive. UNKNOWN and FALSE both
/// fail the predicate, but remain distinct while composing NOT/AND/OR.
#[must_use]
pub fn evaluate(filter: &CompiledFilter, batch: &RowBatch) -> RowMask {
    evaluate_truth(filter, batch).true_rows
}

struct TruthMask {
    true_rows: RowMask,
    unknown_rows: RowMask,
}

impl TruthMask {
    fn constant(row_count: usize, value: bool) -> Self {
        Self {
            true_rows: if value {
                RowMask::full(row_count)
            } else {
                RowMask::unset(row_count)
            },
            unknown_rows: RowMask::unset(row_count),
        }
    }

    fn and(self, right: &Self) -> Self {
        let false_rows = self
            .true_rows
            .not()
            .and(&self.unknown_rows.not())
            .or(&right.true_rows.not().and(&right.unknown_rows.not()));
        let true_rows = self.true_rows.and(&right.true_rows);
        let unknown_rows = false_rows.not().and(&true_rows.not());
        Self {
            true_rows,
            unknown_rows,
        }
    }

    fn or(self, right: &Self) -> Self {
        let false_rows = self
            .true_rows
            .not()
            .and(&self.unknown_rows.not())
            .and(&right.true_rows.not().and(&right.unknown_rows.not()));
        let true_rows = self.true_rows.or(&right.true_rows);
        let unknown_rows = false_rows.not().and(&true_rows.not());
        Self {
            true_rows,
            unknown_rows,
        }
    }

    fn not(self) -> Self {
        Self {
            true_rows: self.true_rows.not().and(&self.unknown_rows.not()),
            unknown_rows: self.unknown_rows,
        }
    }
}

fn evaluate_truth(filter: &CompiledFilter, batch: &RowBatch) -> TruthMask {
    let row_count = batch.rows.end.saturating_sub(batch.rows.start);
    let false_rows = || TruthMask::constant(row_count, false);
    let true_rows = || TruthMask::constant(row_count, true);
    match filter {
        CompiledFilter::And(children) => {
            let mut result = true_rows();
            for child in children {
                let right = evaluate_truth(child, batch);
                result = result.and(&right);
            }
            result
        }
        CompiledFilter::Or(children) => {
            let mut result = false_rows();
            for child in children {
                let right = evaluate_truth(child, batch);
                result = result.or(&right);
            }
            result
        }
        CompiledFilter::Not(child) => evaluate_truth(child, batch).not(),
        CompiledFilter::Comparison { slot, op, literal } => {
            let mut result = false_rows();
            if let Some(column) = batch.scalars.get(*slot) {
                for row in 0..row_count {
                    match compare(column, row, *op, literal) {
                        Some(true) => result.true_rows.set(row),
                        None => result.unknown_rows.set(row),
                        Some(false) => {}
                    }
                }
            } else {
                result.unknown_rows = RowMask::full(row_count);
            }
            result
        }
        CompiledFilter::NullCheck { slot, is_null } => {
            let mut result = false_rows();
            if let Some(column) = batch.scalars.get(*slot) {
                for row in 0..row_count {
                    if column.value(row).is_none() == *is_null {
                        result.true_rows.set(row);
                    }
                }
            } else {
                result.unknown_rows = RowMask::full(row_count);
            }
            result
        }
        CompiledFilter::InList { slot, literals } => {
            let mut result = false_rows();
            if let Some(column) = batch.scalars.get(*slot) {
                for row in 0..row_count {
                    let mut unknown = false;
                    let mut matched = false;
                    for literal in literals {
                        match compare(column, row, CompareOp::Eq, literal) {
                            Some(true) => {
                                matched = true;
                                break;
                            }
                            None => unknown = true,
                            Some(false) => {}
                        }
                    }
                    if matched {
                        result.true_rows.set(row);
                    } else if unknown {
                        result.unknown_rows.set(row);
                    }
                }
            } else {
                result.unknown_rows = RowMask::full(row_count);
            }
            result
        }
    }
}

/// One comparison for one row: null or incomparable values are UNKNOWN.
fn compare(
    column: &ScalarColumn,
    row: usize,
    op: CompareOp,
    literal: &LiteralValue,
) -> Option<bool> {
    let value = column.value(row)?;
    let ordering = compare_values(value, literal)?;
    match op {
        CompareOp::Eq => Some(ordering == std::cmp::Ordering::Equal),
        CompareOp::Neq => Some(ordering != std::cmp::Ordering::Equal),
        CompareOp::Gt => Some(ordering == std::cmp::Ordering::Greater),
        CompareOp::Gte => Some(ordering != std::cmp::Ordering::Less),
        CompareOp::Lt => Some(ordering == std::cmp::Ordering::Less),
        CompareOp::Lte => Some(ordering != std::cmp::Ordering::Greater),
        CompareOp::In | CompareOp::IsNull | CompareOp::IsNotNull => None,
    }
}

/// Order a row value against a coerced literal; `None` when the types are not
/// comparable (a plan-validated filter cannot produce this, so it evaluates
/// to false rather than failing the request). Numeric comparisons stay within
/// one family: an integer row against a float literal (or vice versa) means
/// the physical column and the schema drifted apart, not that the values
/// should be widened into each other.
fn compare_values(value: LiteralRef<'_>, literal: &LiteralValue) -> Option<std::cmp::Ordering> {
    match (value, literal) {
        (LiteralRef::Bool(a), LiteralValue::Bool(b)) => Some(a.cmp(b)),
        (LiteralRef::Str(a), LiteralValue::Str(b)) => Some(a.cmp(b.as_str())),
        (LiteralRef::Int(a), literal) => {
            let b = literal.as_i64()?;
            Some(a.cmp(&b))
        }
        (LiteralRef::Float(a), LiteralValue::Float32(b)) => a.partial_cmp(&f64::from(*b)),
        (LiteralRef::Float(a), LiteralValue::Float64(b)) => a.partial_cmp(b),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn int_batch(values: Vec<Option<i64>>) -> RowBatch {
        let rows = values.len();
        RowBatch {
            rows: 0..rows,
            vector: crate::batch::VectorColumn::default(),
            scalars: vec![ScalarColumn::Int64(values)],
        }
    }

    fn float_batch(values: Vec<Option<f64>>) -> RowBatch {
        let rows = values.len();
        RowBatch {
            rows: 0..rows,
            vector: crate::batch::VectorColumn::default(),
            scalars: vec![ScalarColumn::Float64(values)],
        }
    }

    fn cmp(slot: usize, op: CompareOp, literal: LiteralValue) -> CompiledFilter {
        CompiledFilter::Comparison { slot, op, literal }
    }

    #[test]
    fn comparisons_respect_nulls_and_ops() {
        let batch = int_batch(vec![Some(1), None, Some(3), Some(5)]);
        let gt = cmp(0, CompareOp::Gt, LiteralValue::Int64(2));
        let mask = evaluate(&gt, &batch);
        assert_eq!(mask.selection().0, vec![2, 3]);

        // Null never satisfies `neq` either.
        let neq = cmp(0, CompareOp::Neq, LiteralValue::Int64(3));
        assert_eq!(evaluate(&neq, &batch).selection().0, vec![0, 3]);
    }

    #[test]
    fn logical_operators_compose() {
        let batch = int_batch(vec![Some(1), Some(3), Some(5), None]);
        let gt = cmp(0, CompareOp::Gt, LiteralValue::Int64(2));
        let lt = cmp(0, CompareOp::Lt, LiteralValue::Int64(4));
        let both = CompiledFilter::And(vec![gt.clone(), lt.clone()]);
        assert_eq!(evaluate(&both, &batch).selection().0, vec![1]);

        let either = CompiledFilter::Or(vec![gt, lt]);
        assert_eq!(evaluate(&either, &batch).selection().0, vec![0, 1, 2]);

        let not = CompiledFilter::Not(Box::new(cmp(0, CompareOp::Eq, LiteralValue::Int64(1))));
        // Null comparisons are UNKNOWN; NOT preserves UNKNOWN, and WHERE
        // accepts only TRUE rows.
        assert_eq!(evaluate(&not, &batch).selection().0, vec![1, 2]);
    }

    #[test]
    fn in_list_matches_members_only() {
        let batch = int_batch(vec![Some(1), Some(2), Some(9), None]);
        let filter = CompiledFilter::InList {
            slot: 0,
            literals: vec![LiteralValue::Int64(1), LiteralValue::Int64(9)],
        };
        assert_eq!(evaluate(&filter, &batch).selection().0, vec![0, 2]);

        let empty = CompiledFilter::InList {
            slot: 0,
            literals: Vec::new(),
        };
        assert!(!evaluate(&empty, &batch).any());
    }

    #[test]
    fn sql_unknown_composes_correctly_and_null_checks_are_explicit() {
        let batch = int_batch(vec![Some(1), Some(3), None]);
        let unknown = cmp(0, CompareOp::Eq, LiteralValue::Int64(1));
        let false_filter = cmp(0, CompareOp::Eq, LiteralValue::Int64(9));
        let true_filter = cmp(0, CompareOp::Eq, LiteralValue::Int64(3));
        assert_eq!(
            evaluate(
                &CompiledFilter::And(vec![unknown.clone(), false_filter]),
                &batch
            )
            .selection()
            .0,
            Vec::<usize>::new()
        );
        assert_eq!(
            evaluate(&CompiledFilter::Or(vec![unknown, true_filter]), &batch)
                .selection()
                .0,
            vec![0, 1]
        );

        let null = CompiledFilter::NullCheck {
            slot: 0,
            is_null: true,
        };
        assert_eq!(evaluate(&null, &batch).selection().0, vec![2]);
        assert_eq!(
            evaluate(&CompiledFilter::Not(Box::new(null)), &batch)
                .selection()
                .0,
            vec![0, 1]
        );
    }

    #[test]
    fn missing_columns_and_short_columns_are_safe() {
        let mut batch = int_batch(vec![Some(1)]);
        for filter in [
            cmp(9, CompareOp::Eq, LiteralValue::Int64(1)),
            CompiledFilter::NullCheck {
                slot: 9,
                is_null: true,
            },
            CompiledFilter::InList {
                slot: 9,
                literals: vec![LiteralValue::Int64(1)],
            },
        ] {
            assert!(!evaluate(&filter, &batch).any());
        }

        batch.rows.end = 3;
        let present = cmp(0, CompareOp::Eq, LiteralValue::Int64(1));
        assert_eq!(evaluate(&present, &batch).selection().0, vec![0]);
        let null = CompiledFilter::NullCheck {
            slot: 0,
            is_null: true,
        };
        assert_eq!(evaluate(&null, &batch).selection().0, vec![1, 2]);
    }

    #[test]
    fn nonzero_slots_address_their_own_columns() {
        let mut batch = int_batch(vec![Some(9), Some(9), Some(9), Some(9)]);
        batch
            .scalars
            .push(ScalarColumn::Int64(vec![Some(1), Some(3), None, Some(2)]));

        let comparison = cmp(1, CompareOp::Lt, LiteralValue::Int64(2));
        assert_eq!(evaluate(&comparison, &batch).selection().0, vec![0]);
        let null = CompiledFilter::NullCheck {
            slot: 1,
            is_null: true,
        };
        assert_eq!(evaluate(&null, &batch).selection().0, vec![2]);
        let list = CompiledFilter::InList {
            slot: 1,
            literals: vec![LiteralValue::Int64(1), LiteralValue::Int64(2)],
        };
        assert_eq!(evaluate(&list, &batch).selection().0, vec![0, 3]);

        let both = CompiledFilter::And(vec![
            cmp(0, CompareOp::Eq, LiteralValue::Int64(9)),
            comparison,
        ]);
        assert_eq!(evaluate(&both, &batch).selection().0, vec![0]);
    }

    #[test]
    fn incomparable_types_never_pass() {
        // An Int64 row value against a float literal (schema and physical
        // dtype drifted apart): every operator, `neq` included, is false.
        let batch = int_batch(vec![Some(1), None]);
        let filter = cmp(0, CompareOp::Neq, LiteralValue::Float64(1.0));
        assert!(!evaluate(&filter, &batch).any());

        // The mirror image: a Float64 row value against an integer literal.
        let batch = float_batch(vec![Some(1.0), None]);
        let filter = cmp(0, CompareOp::Neq, LiteralValue::Int64(1));
        assert!(!evaluate(&filter, &batch).any());
    }
}
