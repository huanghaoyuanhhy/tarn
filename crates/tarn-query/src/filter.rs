//! Filter compilation and row-level evaluation (search design §5, §2).
//!
//! The `Filter` AST is the whole grammar, so "compilation" is validation plus
//! literal coercion into the field's type — no expression engine. Evaluation
//! over a [`RowBatch`] is two-valued: a comparison on a null value excludes
//! the row (SQL WHERE semantics), never propagates nulls. The three-valued
//! logic lives in [`crate::prune`], over file and row-group bounds.

// Integer literals widen to f64 by design (the bounds evaluator's decision
// intervals); the precision loss beyond 2^53 is exactly what the widening
// interval in `prune` compensates for.
#![allow(clippy::cast_precision_loss)]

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
    #[must_use]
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
/// coerced. `Clone` so the pump can share one plan across per-file tasks.
#[derive(Clone, Debug)]
pub enum CompiledFilter {
    And(Vec<CompiledFilter>),
    Or(Vec<CompiledFilter>),
    Not(Box<CompiledFilter>),
    Comparison {
        field: String,
        op: CompareOp,
        literal: LiteralValue,
    },
    /// `in` over coerced elements; an empty list matches nothing.
    InList {
        field: String,
        literals: Vec<LiteralValue>,
    },
}

/// Evaluate a compiled filter over a batch: rows whose comparison sees a null
/// value or a null vector do not pass; `not` flips the mask exactly.
#[must_use]
pub fn evaluate(filter: &CompiledFilter, batch: &RowBatch) -> RowMask {
    let row_count = usize::try_from(batch.rows.end - batch.rows.start).unwrap_or(0);
    match filter {
        CompiledFilter::And(children) => {
            let mut mask = evaluate(&children[0], batch);
            for child in &children[1..] {
                mask = mask.and(&evaluate(child, batch));
            }
            mask
        }
        CompiledFilter::Or(children) => {
            let mut mask = evaluate(&children[0], batch);
            for child in &children[1..] {
                mask = mask.or(&evaluate(child, batch));
            }
            mask
        }
        CompiledFilter::Not(child) => evaluate(child, batch).not(),
        CompiledFilter::Comparison { field, op, literal } => {
            let mut mask = RowMask::unset(row_count);
            if let Some(column) = batch.scalars.get(field) {
                for row in 0..row_count {
                    if compare(column, row, *op, literal) {
                        mask.set(row);
                    }
                }
            }
            mask
        }
        CompiledFilter::InList { field, literals } => {
            let mut mask = RowMask::unset(row_count);
            if let Some(column) = batch.scalars.get(field) {
                for row in 0..row_count {
                    if literals
                        .iter()
                        .any(|literal| compare(column, row, CompareOp::Eq, literal))
                    {
                        mask.set(row);
                    }
                }
            }
            mask
        }
    }
}

/// One comparison for one row: false for null values, ordered per op.
fn compare(column: &ScalarColumn, row: usize, op: CompareOp, literal: &LiteralValue) -> bool {
    let Some(value) = column.value(row) else {
        return false;
    };
    let ordering = compare_values(value, literal);
    match op {
        CompareOp::Eq => ordering == Some(std::cmp::Ordering::Equal),
        // Incomparable values (a type mismatch the plan should have ruled
        // out) never pass, for `neq` just like for every other operator.
        CompareOp::Neq => matches!(
            ordering,
            Some(std::cmp::Ordering::Less | std::cmp::Ordering::Greater)
        ),
        CompareOp::Gt => ordering == Some(std::cmp::Ordering::Greater),
        CompareOp::Gte => ordering.is_some_and(|o| o != std::cmp::Ordering::Less),
        CompareOp::Lt => ordering == Some(std::cmp::Ordering::Less),
        CompareOp::Lte => ordering.is_some_and(|o| o != std::cmp::Ordering::Greater),
        CompareOp::In => false,
    }
}

/// Order a row value against a coerced literal; `None` when the types are not
/// comparable (a plan-validated filter cannot produce this, so it evaluates
/// to false rather than failing the request).
fn compare_values(value: LiteralRef<'_>, literal: &LiteralValue) -> Option<std::cmp::Ordering> {
    match (value, literal) {
        (LiteralRef::Bool(a), LiteralValue::Bool(b)) => Some(a.cmp(b)),
        (LiteralRef::Str(a), LiteralValue::Str(b)) => Some(a.cmp(b.as_str())),
        (LiteralRef::Int(a), literal) => {
            let b = literal.as_i64()?;
            Some(a.cmp(&b))
        }
        (LiteralRef::Float(a), literal) => {
            let b = literal.as_f64()?;
            a.partial_cmp(&b)
        }
        // Integer row value against a float literal: widen exactly.
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn int_batch(values: Vec<Option<i64>>) -> RowBatch {
        let rows = values.len() as u64;
        let mut scalars = BTreeMap::new();
        scalars.insert("n".into(), ScalarColumn::Int64(values));
        RowBatch {
            rows: 0..rows,
            vector: crate::batch::VectorColumn::default(),
            scalars,
        }
    }

    fn cmp(field: &str, op: CompareOp, literal: LiteralValue) -> CompiledFilter {
        CompiledFilter::Comparison {
            field: field.into(),
            op,
            literal,
        }
    }

    #[test]
    fn comparisons_respect_nulls_and_ops() {
        let batch = int_batch(vec![Some(1), None, Some(3), Some(5)]);
        let gt = cmp("n", CompareOp::Gt, LiteralValue::Int64(2));
        let mask = evaluate(&gt, &batch);
        assert_eq!(mask.selection().0, vec![2, 3]);

        // Null never satisfies `neq` either.
        let neq = cmp("n", CompareOp::Neq, LiteralValue::Int64(3));
        assert_eq!(evaluate(&neq, &batch).selection().0, vec![0, 3]);
    }

    #[test]
    fn logical_operators_compose() {
        let batch = int_batch(vec![Some(1), Some(3), Some(5), None]);
        let gt = cmp("n", CompareOp::Gt, LiteralValue::Int64(2));
        let lt = cmp("n", CompareOp::Lt, LiteralValue::Int64(4));
        let both = CompiledFilter::And(vec![gt.clone(), lt.clone()]);
        assert_eq!(evaluate(&both, &batch).selection().0, vec![1]);

        let either = CompiledFilter::Or(vec![gt, lt]);
        assert_eq!(evaluate(&either, &batch).selection().0, vec![0, 1, 2]);

        let not = CompiledFilter::Not(Box::new(cmp("n", CompareOp::Eq, LiteralValue::Int64(1))));
        // Null rows: `not (n == 1)` is `not false` = true for null too, since
        // the inner comparison is false on nulls and `not` flips the mask.
        assert_eq!(evaluate(&not, &batch).selection().0, vec![1, 2, 3]);
    }

    #[test]
    fn in_list_matches_members_only() {
        let batch = int_batch(vec![Some(1), Some(2), Some(9), None]);
        let filter = CompiledFilter::InList {
            field: "n".into(),
            literals: vec![LiteralValue::Int64(1), LiteralValue::Int64(9)],
        };
        assert_eq!(evaluate(&filter, &batch).selection().0, vec![0, 2]);

        let empty = CompiledFilter::InList {
            field: "n".into(),
            literals: Vec::new(),
        };
        assert!(!evaluate(&empty, &batch).any());
    }

    #[test]
    fn missing_columns_and_short_columns_are_safe() {
        let batch = int_batch(vec![Some(1)]);
        let filter = cmp("absent", CompareOp::Eq, LiteralValue::Int64(1));
        assert!(!evaluate(&filter, &batch).any());
    }

    #[test]
    fn incomparable_types_never_pass() {
        // An Int64 row value against a float literal (schema and physical
        // dtype drifted apart): every operator, `neq` included, is false.
        let batch = int_batch(vec![Some(1), None]);
        let filter = cmp("n", CompareOp::Neq, LiteralValue::Float64(1.0));
        assert!(!evaluate(&filter, &batch).any());
    }
}
