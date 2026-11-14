//! Filter compilation and batch evaluation (search design §5, §2).
//!
//! The `Filter` AST is the whole grammar, so "compilation" is validation plus
//! literal coercion into the field's type — no expression engine. Evaluation
//! uses SQL three-valued logic: null comparisons are UNKNOWN, NOT preserves
//! UNKNOWN, and the final mask retains only TRUE rows.
//!
//! Evaluation keeps the compiled tree's shape and walks it per batch; the
//! leaves are typed kernels. Each leaf dispatches once on (column type,
//! literal type, operator) before any row is touched, compares raw typed
//! values in one pass per 64-value chunk, and packs the hits into the same
//! `u64` word layout as [`RowMask`](crate::batch::RowMask) — the analog of
//! `DuckDB`'s selection vectors. Validity composes word-wise afterwards, so
//! nulls never enter the comparison loop.

use crate::batch::{
    RowBatch, RowMask, ScalarColumn, StrColumn, TypedColumn, Validity, VectorColumn,
    clear_bit_range, set_bit_range,
};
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
    /// `is_null`/`is_not_null` over the scan plane's one list field, which
    /// rides the batch as the vector column instead of a scalar slot. Decode
    /// collapses null, empty and partial lists into unusable rows, so
    /// `is_null: true` matches unusable rows — there is no finer distinction
    /// to evaluate, and none of these leaves reads a scalar slot. A bare
    /// `is_null` selects rows no distance can rank, so the scorer yields no
    /// hits for them; the leaf earns its keep as `is_not_null` and inside
    /// compositions.
    VectorNullCheck {
        is_null: bool,
    },
    /// `in` over coerced elements; an empty list matches nothing.
    InList {
        slot: usize,
        literals: Vec<LiteralValue>,
    },
}

impl CompiledFilter {
    /// Whether any leaf reads the vector column's validity. Such a filter
    /// needs the vector fetched for the filter pass itself, not only after
    /// rows survive.
    #[must_use]
    pub fn needs_vector(&self) -> bool {
        match self {
            Self::And(children) | Self::Or(children) => children.iter().any(Self::needs_vector),
            Self::Not(child) => child.needs_vector(),
            Self::VectorNullCheck { .. } => true,
            Self::Comparison { .. } | Self::NullCheck { .. } | Self::InList { .. } => false,
        }
    }
}

/// Evaluate a compiled filter: only TRUE rows survive. UNKNOWN and FALSE both
/// fail the predicate, but remain distinct while composing NOT/AND/OR.
#[must_use]
pub fn evaluate(filter: &CompiledFilter, batch: &RowBatch) -> RowMask {
    evaluate_truth(filter, batch).true_rows
}

/// One subtree's SQL truth as a (TRUE, FALSE) pair — the UNKNOWN rows are
/// the complement of their union. Keeping FALSE instead of UNKNOWN makes the
/// composition pure set algebra on two masks, and NOT a swap: 3VL AND is
/// TRUE-intersect / FALSE-union, OR the mirror image, and NOT exchanges the
/// two while the UNKNOWN rows (`!true & !false`) stay exactly where they
/// were. Masks are `rows` wide with their padding bits unset.
struct TruthMask {
    true_rows: RowMask,
    false_rows: RowMask,
}

impl TruthMask {
    fn constant(row_count: usize, value: bool) -> Self {
        Self {
            true_rows: if value {
                RowMask::full(row_count)
            } else {
                RowMask::unset(row_count)
            },
            false_rows: if value {
                RowMask::unset(row_count)
            } else {
                RowMask::full(row_count)
            },
        }
    }

    /// No row evaluates: a missing slot or an incomparable type makes every
    /// row UNKNOWN (never TRUE, never FALSE).
    fn all_unknown(row_count: usize) -> Self {
        Self {
            true_rows: RowMask::unset(row_count),
            false_rows: RowMask::unset(row_count),
        }
    }

    /// 3VL AND: TRUE iff both TRUE, FALSE iff either FALSE, UNKNOWN otherwise.
    /// Both passes in place, no temporaries.
    fn and(mut self, right: &Self) -> Self {
        self.true_rows.and_in_place(&right.true_rows);
        self.false_rows.or_in_place(&right.false_rows);
        self
    }

    /// 3VL OR: TRUE iff either TRUE, FALSE iff both FALSE, UNKNOWN otherwise.
    fn or(mut self, right: &Self) -> Self {
        self.true_rows.or_in_place(&right.true_rows);
        self.false_rows.and_in_place(&right.false_rows);
        self
    }

    /// NOT: TRUE and FALSE swap, UNKNOWN stays UNKNOWN.
    fn not(mut self) -> Self {
        std::mem::swap(&mut self.true_rows, &mut self.false_rows);
        self
    }
}

fn evaluate_truth(filter: &CompiledFilter, batch: &RowBatch) -> TruthMask {
    let row_count = batch.rows.end.saturating_sub(batch.rows.start);
    match filter {
        CompiledFilter::And(children) => {
            let mut result = TruthMask::constant(row_count, true);
            for child in children {
                result = result.and(&evaluate_truth(child, batch));
            }
            result
        }
        CompiledFilter::Or(children) => {
            let mut result = TruthMask::constant(row_count, false);
            for child in children {
                result = result.or(&evaluate_truth(child, batch));
            }
            result
        }
        CompiledFilter::Not(child) => evaluate_truth(child, batch).not(),
        CompiledFilter::Comparison { slot, op, literal } => match batch.scalars.get(*slot) {
            Some(column) => comparison_truth(column, *op, literal, row_count),
            None => TruthMask::all_unknown(row_count),
        },
        CompiledFilter::NullCheck { slot, is_null } => match batch.scalars.get(*slot) {
            Some(column) => null_check_truth(column, *is_null, row_count),
            None => TruthMask::all_unknown(row_count),
        },
        CompiledFilter::VectorNullCheck { is_null } => {
            vector_null_check_truth(&batch.vector, *is_null, row_count)
        }
        CompiledFilter::InList { slot, literals } => match batch.scalars.get(*slot) {
            Some(column) => in_list_truth(column, literals, row_count),
            None => TruthMask::all_unknown(row_count),
        },
    }
}

/// One comparison leaf as a typed kernel. Column type, literal type and
/// operator dispatch once here, before any row loop; a physical column whose
/// type drifted outside the literal's family (integer against float, say) is
/// UNKNOWN everywhere, exactly like the single-value evaluator's refusal.
fn comparison_truth(
    column: &ScalarColumn,
    op: CompareOp,
    literal: &LiteralValue,
    rows: usize,
) -> TruthMask {
    // Plan-built comparisons never carry these operators (they compile to
    // NullCheck and InList leaves); a hand-built one evaluates to UNKNOWN,
    // matching the row-wise reference's `compare`.
    if matches!(op, CompareOp::In | CompareOp::IsNull | CompareOp::IsNotNull) {
        return TruthMask::all_unknown(rows);
    }
    // Rows past a short column's end read as null: the kernel runs over the
    // shared prefix, the tail is UNKNOWN.
    let n = column.len().min(rows);
    match (column, literal) {
        (ScalarColumn::Bool(c), LiteralValue::Bool(lit)) => ordered_truth(c, n, rows, *lit, op),
        // One numeric family per arm: integers compare exactly in i64, floats
        // in the wider of the two widths — never i64 truncated into f64, and
        // never a wider literal narrowed to fit the column.
        (ScalarColumn::Int32(c), LiteralValue::Int32(lit)) => ordered_truth(c, n, rows, *lit, op),
        (ScalarColumn::Int32(c), LiteralValue::Int64(lit)) => {
            widened_truth(c, n, rows, *lit, op, i64::from)
        }
        (ScalarColumn::Int64(c), LiteralValue::Int32(lit)) => {
            ordered_truth(c, n, rows, i64::from(*lit), op)
        }
        (ScalarColumn::Int64(c), LiteralValue::Int64(lit)) => ordered_truth(c, n, rows, *lit, op),
        (ScalarColumn::Float32(c), LiteralValue::Float32(lit)) => {
            float_truth(c, n, rows, *lit, op, f32::is_nan)
        }
        (ScalarColumn::Float32(c), LiteralValue::Float64(lit)) => {
            if lit.is_nan() {
                return TruthMask::all_unknown(rows);
            }
            let values = &c.values[..n];
            let nan = nan_words(values, f32::is_nan);
            let cmp = compare_words_with(values, *lit, op, f64::from);
            assemble_truth(cmp, Some(nan), &c.validity, n, rows)
        }
        (ScalarColumn::Float64(c), LiteralValue::Float32(lit)) => {
            float_truth(c, n, rows, f64::from(*lit), op, f64::is_nan)
        }
        (ScalarColumn::Float64(c), LiteralValue::Float64(lit)) => {
            float_truth(c, n, rows, *lit, op, f64::is_nan)
        }
        (ScalarColumn::String(c), LiteralValue::Str(lit)) => string_truth(c, n, rows, lit, op),
        // Type drift across families: incomparable, every row UNKNOWN.
        _ => TruthMask::all_unknown(rows),
    }
}

/// An integer/bool leaf: compare, then intersect with validity. No NaN mask —
/// these types have no incomparable values.
fn ordered_truth<T: Copy + PartialOrd>(
    column: &TypedColumn<T>,
    n: usize,
    rows: usize,
    literal: T,
    op: CompareOp,
) -> TruthMask {
    let cmp = compare_words(&column.values[..n], literal, op);
    assemble_truth(cmp, None, &column.validity, n, rows)
}

/// A leaf whose values widen into the literal's comparison domain (a physical
/// `INT32` column under a schema that declares int64, for instance). The
/// widening is exact, so results match the single-value evaluator's.
fn widened_truth<T, U>(
    column: &TypedColumn<T>,
    n: usize,
    rows: usize,
    literal: U,
    op: CompareOp,
    widen: impl Fn(T) -> U + Copy,
) -> TruthMask
where
    T: Copy,
    U: Copy + PartialOrd,
{
    let cmp = compare_words_with(&column.values[..n], literal, op, widen);
    assemble_truth(cmp, None, &column.validity, n, rows)
}

/// A float leaf: IEEE comparisons plus a NaN pass, because NaN compares to
/// nothing — including itself — and must surface as UNKNOWN (`neq` included),
/// never as FALSE and never as null.
fn float_truth<T: Copy + PartialOrd>(
    column: &TypedColumn<T>,
    n: usize,
    rows: usize,
    literal: T,
    op: CompareOp,
    is_nan: impl Fn(T) -> bool + Copy,
) -> TruthMask {
    if is_nan(literal) {
        // A NaN literal compares to nothing: the single-value evaluator's
        // `partial_cmp` is None for every row. The planner cannot coerce one
        // (JSON has no NaN), but a hand-built filter still evaluates to
        // all-UNKNOWN.
        return TruthMask::all_unknown(rows);
    }
    let values = &column.values[..n];
    let cmp = compare_words(values, literal, op);
    let nan = nan_words(values, is_nan);
    assemble_truth(cmp, Some(nan), &column.validity, n, rows)
}

fn string_truth(
    column: &StrColumn,
    n: usize,
    rows: usize,
    literal: &str,
    op: CompareOp,
) -> TruthMask {
    let cmp = string_compare_words(column, n, literal, op);
    assemble_truth(cmp, None, &column.validity, n, rows)
}

/// Combine a kernel's comparison words with validity and (floats only) the
/// NaN mask into SQL truth: TRUE where a valid non-NaN value compared
/// successfully, UNKNOWN where the value is null, out of range or NaN, FALSE
/// otherwise. FALSE is derived from the same passes (`valid & !NaN & !cmp`),
/// so the pair stays disjoint by construction.
fn assemble_truth(
    cmp: Vec<u64>,
    nan: Option<Vec<u64>>,
    validity: &Validity,
    n: usize,
    rows: usize,
) -> TruthMask {
    if matches!(validity, Validity::AllNull) {
        return TruthMask::all_unknown(rows);
    }
    let wide = rows.div_ceil(64);
    let mut cmp = cmp;
    cmp.resize(wide, 0);
    let nan = nan.map(|mut words| {
        words.resize(wide, 0);
        words
    });
    // Rows past the column's length are not valid; padding beyond `rows`
    // never matters (tails are masked below).
    let valid = match validity {
        Validity::Bits(words) => {
            let mut bits: Vec<u64> = words.iter().take(wide).copied().collect();
            bits.resize(wide, 0);
            Some(bits)
        }
        _ => None,
    };
    let mut true_words = cmp;
    match (&valid, &nan) {
        (None, None) => {}
        (None, Some(nan)) => {
            for (word, &nan) in true_words.iter_mut().zip(nan) {
                *word &= !nan;
            }
        }
        (Some(valid), None) => {
            for (word, &valid) in true_words.iter_mut().zip(valid) {
                *word &= valid;
            }
        }
        (Some(valid), Some(nan)) => {
            for ((word, &valid), &nan) in true_words.iter_mut().zip(valid).zip(nan) {
                *word &= valid & !nan;
            }
        }
    }
    // FALSE = valid & !NaN & !TRUE, fused per word.
    let mut false_words = vec![0_u64; wide];
    match (&valid, &nan) {
        (None, None) => {
            for (word, &true_word) in false_words.iter_mut().zip(&true_words) {
                *word = !true_word;
            }
        }
        (None, Some(nan)) => {
            for ((word, &true_word), &nan) in false_words.iter_mut().zip(&true_words).zip(nan) {
                *word = !true_word & !nan;
            }
        }
        (Some(valid), None) => {
            for ((word, &true_word), &valid) in false_words.iter_mut().zip(&true_words).zip(valid) {
                *word = !true_word & valid;
            }
        }
        (Some(valid), Some(nan)) => {
            for (((word, &true_word), &valid), &nan) in
                false_words.iter_mut().zip(&true_words).zip(valid).zip(nan)
            {
                *word = !true_word & valid & !nan;
            }
        }
    }
    if n < rows {
        // The short column's tail reads as null: its comparisons are UNKNOWN
        // — never TRUE (the kernel covered only `n` rows) and never FALSE.
        clear_bit_range(&mut false_words, n, rows);
    }
    TruthMask {
        true_rows: RowMask::from_words(true_words, rows),
        false_rows: RowMask::from_words(false_words, rows),
    }
}

/// `IS NULL` / `IS NOT NULL` read validity directly — no values are touched.
/// While the slot exists a null check never yields UNKNOWN; rows past a short
/// column read as null, exactly like the single-value accessor's `None`.
fn null_check_truth(column: &ScalarColumn, is_null: bool, rows: usize) -> TruthMask {
    let n = column.len().min(rows);
    let wide = rows.div_ceil(64);
    let mut true_words = match (column.validity(), is_null) {
        (Validity::AllValid, true) | (Validity::AllNull, false) => vec![0_u64; wide],
        (Validity::AllValid, false) | (Validity::AllNull, true) => vec![u64::MAX; wide],
        (Validity::Bits(words), true) => {
            let mut bits: Vec<u64> = words.iter().take(wide).map(|word| !word).collect();
            bits.resize(wide, u64::MAX);
            bits
        }
        (Validity::Bits(words), false) => {
            let mut bits: Vec<u64> = words.iter().take(wide).copied().collect();
            bits.resize(wide, 0);
            bits
        }
    };
    if n < rows {
        if is_null {
            set_bit_range(&mut true_words, n, rows);
        } else {
            clear_bit_range(&mut true_words, n, rows);
        }
    }
    // A null check never leaves a row UNKNOWN while the slot exists.
    let false_words: Vec<u64> = true_words.iter().map(|word| !word).collect();
    TruthMask {
        true_rows: RowMask::from_words(true_words, rows),
        false_rows: RowMask::from_words(false_words, rows),
    }
}

/// A list-field null check reads the vector column's validity — a list has
/// no scalar slot. Decode collapses null, empty and partial lists into
/// unusable rows, so `is_null` matches unusable rows and nothing finer. The
/// check never yields UNKNOWN; rows past a short column read as null,
/// exactly like the scalar kernel's tail.
fn vector_null_check_truth(vector: &VectorColumn, is_null: bool, rows: usize) -> TruthMask {
    let n = vector.row_count().min(rows);
    let wide = rows.div_ceil(64);
    let mut true_words = match (&vector.validity, is_null) {
        (Validity::AllValid, true) | (Validity::AllNull, false) => vec![0_u64; wide],
        (Validity::AllValid, false) | (Validity::AllNull, true) => vec![u64::MAX; wide],
        (Validity::Bits(words), true) => {
            let mut bits: Vec<u64> = words.iter().take(wide).map(|word| !word).collect();
            bits.resize(wide, u64::MAX);
            bits
        }
        (Validity::Bits(words), false) => {
            let mut bits: Vec<u64> = words.iter().take(wide).copied().collect();
            bits.resize(wide, 0);
            bits
        }
    };
    if n < rows {
        if is_null {
            set_bit_range(&mut true_words, n, rows);
        } else {
            clear_bit_range(&mut true_words, n, rows);
        }
    }
    let false_words: Vec<u64> = true_words.iter().map(|word| !word).collect();
    TruthMask {
        true_rows: RowMask::from_words(true_words, rows),
        false_rows: RowMask::from_words(false_words, rows),
    }
}

/// Short `IN` lists: a disjunction of equality leaves, one kernel pass per
/// literal — few comparisons beat building and probing a set.
fn per_literal_in_truth(
    column: &ScalarColumn,
    literals: &[LiteralValue],
    rows: usize,
) -> TruthMask {
    let mut result = TruthMask::constant(rows, false);
    for literal in literals {
        let eq = comparison_truth(column, CompareOp::Eq, literal, rows);
        // A match beats UNKNOWN: TRUE unions, FALSE intersects.
        result.true_rows.or_in_place(&eq.true_rows);
        result.false_rows.and_in_place(&eq.false_rows);
    }
    result
}

/// The list length past which one set probe per row beats one kernel pass per
/// literal.
const IN_SET_MIN: usize = 8;

/// Long `IN` lists search a sorted set built once per leaf (the disjunction
/// of equalities is plain membership for any comparable row), instead of one
/// kernel pass per literal. UNKNOWN still comes only from null and NaN rows:
/// a comparable row's membership test is total. Family drift or a NaN float
/// literal falls back to the reference's all-UNKNOWN.
fn in_list_truth(column: &ScalarColumn, literals: &[LiteralValue], rows: usize) -> TruthMask {
    if literals.len() <= IN_SET_MIN {
        return per_literal_in_truth(column, literals, rows);
    }
    match (column, &literals[0]) {
        (ScalarColumn::Int32(c), LiteralValue::Int32(_) | LiteralValue::Int64(_)) => {
            int_set_truth(c, n_of(c, rows), rows, literals, i64::from)
        }
        (ScalarColumn::Int64(c), LiteralValue::Int32(_) | LiteralValue::Int64(_)) => {
            int_set_truth(c, n_of(c, rows), rows, literals, |value| value)
        }
        (ScalarColumn::Float32(c), LiteralValue::Float32(_) | LiteralValue::Float64(_)) => {
            float_set_truth(c, n_of(c, rows), rows, literals, f64::from, f32::is_nan)
        }
        (ScalarColumn::Float64(c), LiteralValue::Float32(_) | LiteralValue::Float64(_)) => {
            float_set_truth(c, n_of(c, rows), rows, literals, |value| value, f64::is_nan)
        }
        (ScalarColumn::String(c), LiteralValue::Str(_)) => {
            string_set_truth(c, c.len().min(rows), rows, literals)
        }
        // Anything else (bool lists, family drift, mixed junk) takes the
        // per-literal union, which reaches the reference verdict literal by
        // literal.
        _ => per_literal_in_truth(column, literals, rows),
    }
}

/// The rows a leaf kernel covers: the column's length clipped to the batch.
fn n_of<T>(column: &TypedColumn<T>, rows: usize) -> usize {
    column.len().min(rows)
}

fn int_set_truth<T: Copy>(
    column: &TypedColumn<T>,
    n: usize,
    rows: usize,
    literals: &[LiteralValue],
    widen: impl Fn(T) -> i64,
) -> TruthMask {
    let Some(set) = int_set(literals) else {
        return TruthMask::all_unknown(rows);
    };
    let mut words = vec![0_u64; n.div_ceil(64)];
    for (row, &value) in column.values[..n].iter().enumerate() {
        if set.binary_search(&widen(value)).is_ok() {
            words[row >> 6] |= 1 << (row & 63);
        }
    }
    assemble_truth(words, None, &column.validity, n, rows)
}

/// The widened integer view of every literal, or `None` when one of them is
/// not an integer (family drift).
fn int_set(literals: &[LiteralValue]) -> Option<Vec<i64>> {
    let mut set = Vec::with_capacity(literals.len());
    for literal in literals {
        set.push(literal.as_i64()?);
    }
    set.sort_unstable();
    set.dedup();
    Some(set)
}

fn float_set_truth<T: Copy>(
    column: &TypedColumn<T>,
    n: usize,
    rows: usize,
    literals: &[LiteralValue],
    widen: impl Fn(T) -> f64,
    is_nan: impl Fn(T) -> bool + Copy,
) -> TruthMask {
    let mut set = Vec::with_capacity(literals.len());
    let mut nan_literal = false;
    for literal in literals {
        match literal {
            // A NaN literal compares to nothing — its own comparison is
            // UNKNOWN for every row, but the other literals still decide.
            LiteralValue::Float32(value) if value.is_nan() => nan_literal = true,
            LiteralValue::Float64(value) if value.is_nan() => nan_literal = true,
            LiteralValue::Float32(value) => set.push(f64::from(*value)),
            LiteralValue::Float64(value) => set.push(*value),
            _ => return TruthMask::all_unknown(rows),
        }
    }
    // ±0 compare equal under IEEE eq, but  separates them — the
    // set keys and the probes both normalize to +0.0.
    let key = |value: f64| if value == 0.0 { 0.0 } else { value };
    for value in &mut set {
        *value = key(*value);
    }
    set.sort_unstable_by(f64::total_cmp);
    set.dedup();
    let mut words = vec![0_u64; n.div_ceil(64)];
    for (row, &value) in column.values[..n].iter().enumerate() {
        if set
            .binary_search_by(|probe| probe.total_cmp(&key(widen(value))))
            .is_ok()
        {
            words[row >> 6] |= 1 << (row & 63);
        }
    }
    let nan = nan_words(&column.values[..n], is_nan);
    let mut result = assemble_truth(words, Some(nan), &column.validity, n, rows);
    if nan_literal {
        // With a NaN literal in the list, every non-matching row has at least
        // one UNKNOWN comparison: nothing is FALSE, only TRUE or UNKNOWN.
        // (UNKNOWN is the complement of TRUE | FALSE, so an empty FALSE mask
        // makes every non-TRUE row UNKNOWN.)
        result.false_rows = RowMask::unset(rows);
    }
    result
}

fn string_set_truth(
    column: &StrColumn,
    n: usize,
    rows: usize,
    literals: &[LiteralValue],
) -> TruthMask {
    let mut set: Vec<&[u8]> = Vec::with_capacity(literals.len());
    for literal in literals {
        match literal {
            LiteralValue::Str(value) => set.push(value.as_bytes()),
            _ => return TruthMask::all_unknown(rows),
        }
    }
    set.sort_unstable();
    set.dedup();
    let mut words = vec![0_u64; n.div_ceil(64)];
    let offsets = &column.offsets;
    let data = &column.data;
    for row in 0..n {
        let start = offsets[row] as usize;
        let end = offsets[row + 1] as usize;
        if set.binary_search(&&data[start..end]).is_ok() {
            words[row >> 6] |= 1 << (row & 63);
        }
    }
    assemble_truth(words, None, &column.validity, n, rows)
}

/// The comparison kernel (search design §4.4): the operator dispatch happens
/// per 64-value chunk — outside the row loop — then one fixed bit-gather per
/// chunk packs the hits. `widen` lifts values into the comparison domain when
/// the physical width drifted from the literal's.
fn compare_words_with<T, U>(
    values: &[T],
    literal: U,
    op: CompareOp,
    widen: impl Fn(T) -> U + Copy,
) -> Vec<u64>
where
    T: Copy,
    U: Copy + PartialOrd,
{
    let mut words = vec![0_u64; values.len().div_ceil(64)];
    let mut hits = [false; 64];
    let (chunks, remainder) = values.as_chunks::<64>();
    for (index, chunk) in chunks.iter().enumerate() {
        match op {
            CompareOp::Eq => fill_hits(&mut hits, chunk, |value| widen(value) == literal),
            CompareOp::Neq => fill_hits(&mut hits, chunk, |value| widen(value) != literal),
            CompareOp::Gt => fill_hits(&mut hits, chunk, |value| widen(value) > literal),
            CompareOp::Gte => fill_hits(&mut hits, chunk, |value| widen(value) >= literal),
            CompareOp::Lt => fill_hits(&mut hits, chunk, |value| widen(value) < literal),
            CompareOp::Lte => fill_hits(&mut hits, chunk, |value| widen(value) <= literal),
            CompareOp::In | CompareOp::IsNull | CompareOp::IsNotNull => hits.fill(false),
        }
        words[index] = pack_hits(&hits);
    }
    let mut word = 0_u64;
    for (bit, &value) in remainder.iter().enumerate() {
        let widened = widen(value);
        let hit = match op {
            CompareOp::Eq => widened == literal,
            CompareOp::Neq => widened != literal,
            CompareOp::Gt => widened > literal,
            CompareOp::Gte => widened >= literal,
            CompareOp::Lt => widened < literal,
            CompareOp::Lte => widened <= literal,
            _ => false,
        };
        word |= u64::from(hit) << bit;
    }
    if chunks.len() < words.len() {
        words[chunks.len()] = word;
    }
    words
}

fn compare_words<T: Copy + PartialOrd>(values: &[T], literal: T, op: CompareOp) -> Vec<u64> {
    compare_words_with(values, literal, op, |value| value)
}

/// The NaN mask for a float leaf: which rows hold a value that compares to
/// nothing.
fn nan_words<T: Copy>(values: &[T], is_nan: impl Fn(T) -> bool + Copy) -> Vec<u64> {
    let mut words = vec![0_u64; values.len().div_ceil(64)];
    let mut hits = [false; 64];
    let (chunks, remainder) = values.as_chunks::<64>();
    for (index, chunk) in chunks.iter().enumerate() {
        fill_hits(&mut hits, chunk, is_nan);
        words[index] = pack_hits(&hits);
    }
    let mut word = 0_u64;
    for (bit, &value) in remainder.iter().enumerate() {
        word |= u64::from(is_nan(value)) << bit;
    }
    if chunks.len() < words.len() {
        words[chunks.len()] = word;
    }
    words
}

/// The string kernel walks the arena's spans row by row (strings have no
/// fixed-width lanes to chunk) and compares raw bytes: `str`'s ordering is
/// bytewise, so `[u8]` comparisons are exactly the reference's `str`
/// comparisons without re-validating UTF-8 per row (the decode already
/// rejected bad bytes). Null spans read as `""` and validity masks them away
/// afterwards.
fn string_compare_words(column: &StrColumn, rows: usize, literal: &str, op: CompareOp) -> Vec<u64> {
    let lit = literal.as_bytes();
    let offsets = &column.offsets;
    let data = &column.data;
    let mut words = vec![0_u64; rows.div_ceil(64)];
    for row in 0..rows {
        let start = offsets[row] as usize;
        let end = offsets[row + 1] as usize;
        let bytes = &data[start..end];
        let hit = match op {
            CompareOp::Eq => bytes == lit,
            CompareOp::Neq => bytes != lit,
            CompareOp::Gt => bytes > lit,
            CompareOp::Gte => bytes >= lit,
            CompareOp::Lt => bytes < lit,
            CompareOp::Lte => bytes <= lit,
            _ => false,
        };
        words[row >> 6] |= u64::from(hit) << (row & 63);
    }
    words
}

#[inline]
fn fill_hits<T, P>(hits: &mut [bool; 64], chunk: &[T], pred: P)
where
    T: Copy,
    P: Fn(T) -> bool,
{
    for (hit, &value) in hits.iter_mut().zip(chunk) {
        *hit = pred(value);
    }
}

#[inline]
fn pack_hits(hits: &[bool; 64]) -> u64 {
    let mut word = 0_u64;
    for (bit, &hit) in hits.iter().enumerate() {
        word |= u64::from(hit) << bit;
    }
    word
}

/// The row-by-row evaluator that preceded the typed kernels, kept verbatim as
/// the differential oracle for the kernel tests: same three-valued logic, one
/// row at a time through the single-value accessors. Never compiled into
/// production builds.
#[cfg(test)]
#[doc(hidden)]
pub mod reference {
    use super::{CompiledFilter, LiteralValue};
    use crate::batch::{LiteralRef, RowBatch, RowMask, ScalarColumn};
    use tarn_core::query::CompareOp;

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
            CompiledFilter::VectorNullCheck { is_null } => {
                let mut result = false_rows();
                for row in 0..row_count {
                    if batch.vector.is_usable(row) != *is_null {
                        result.true_rows.set(row);
                    }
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

    /// Order a row value against a coerced literal; `None` when the types are
    /// not comparable (a plan-validated filter cannot produce this, so it
    /// evaluates to false rather than failing the request).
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::batch::VectorColumn;

    fn batch_of(columns: Vec<ScalarColumn>, rows: usize) -> RowBatch {
        RowBatch {
            rows: 0..rows,
            vector: VectorColumn::default(),
            scalars: columns,
        }
    }

    fn int_batch(values: Vec<Option<i64>>) -> RowBatch {
        let rows = values.len();
        batch_of(
            vec![ScalarColumn::Int64(TypedColumn::from_options(values))],
            rows,
        )
    }

    fn float_batch(values: Vec<Option<f64>>) -> RowBatch {
        let rows = values.len();
        batch_of(
            vec![ScalarColumn::Float64(TypedColumn::from_options(values))],
            rows,
        )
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
            .push(ScalarColumn::Int64(TypedColumn::from_options(vec![
                Some(1),
                Some(3),
                None,
                Some(2),
            ])));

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
    fn vector_null_checks_read_the_vector_column() {
        let mut batch = batch_of(Vec::new(), 4);
        batch.vector = VectorColumn {
            offsets: vec![0, 2, 2, 2, 4],
            values: vec![1.0, 2.0, 3.0, 4.0],
            validity: Validity::Bits(vec![0b1001]),
        };
        let is_null = CompiledFilter::VectorNullCheck { is_null: true };
        assert_eq!(evaluate(&is_null, &batch).selection().0, vec![1, 2]);
        let not_null = CompiledFilter::VectorNullCheck { is_null: false };
        assert_eq!(evaluate(&not_null, &batch).selection().0, vec![0, 3]);

        // NOT flips the check: unusable rows satisfy NOT(is_not_null).
        let flipped =
            CompiledFilter::Not(Box::new(CompiledFilter::VectorNullCheck { is_null: false }));
        assert_eq!(evaluate(&flipped, &batch).selection().0, vec![1, 2]);

        // A uniformly usable column answers without consulting bits; rows
        // past a short column read as unusable (null).
        let mut batch = batch_of(Vec::new(), 4);
        batch.vector = VectorColumn {
            offsets: vec![0, 1, 2, 3],
            values: vec![1.0, 2.0, 3.0],
            validity: Validity::AllValid,
        };
        assert_eq!(
            evaluate(&CompiledFilter::VectorNullCheck { is_null: false }, &batch)
                .selection()
                .0,
            vec![0, 1, 2]
        );
        assert_eq!(
            evaluate(&CompiledFilter::VectorNullCheck { is_null: true }, &batch)
                .selection()
                .0,
            vec![3]
        );

        // needs_vector marks exactly the filters that read the column.
        assert!(CompiledFilter::VectorNullCheck { is_null: true }.needs_vector());
        assert!(!cmp(0, CompareOp::Eq, LiteralValue::Int64(1)).needs_vector());
        assert!(
            !CompiledFilter::NullCheck {
                slot: 0,
                is_null: true
            }
            .needs_vector()
        );
        assert!(
            CompiledFilter::And(vec![
                cmp(0, CompareOp::Eq, LiteralValue::Int64(1)),
                CompiledFilter::VectorNullCheck { is_null: false },
            ])
            .needs_vector()
        );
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

    #[test]
    fn same_family_width_drift_still_compares() {
        // Schema says int64, the physical column decoded as INT32: the
        // values widen exactly, so the comparison still lands.
        let batch = batch_of(
            vec![ScalarColumn::Int32(TypedColumn::from_options(vec![
                Some(-3),
                Some(7),
                None,
            ]))],
            3,
        );
        let drift = cmp(0, CompareOp::Eq, LiteralValue::Int64(-3));
        assert_eq!(evaluate(&drift, &batch).selection().0, vec![0]);
        let drift = cmp(0, CompareOp::Lt, LiteralValue::Int64(7));
        assert_eq!(evaluate(&drift, &batch).selection().0, vec![0]);

        // Schema says float64, the physical column decoded as FLOAT: values
        // widen into the literal's f64 domain.
        let batch = batch_of(
            vec![ScalarColumn::Float32(TypedColumn::from_options(vec![
                Some(0.5_f32),
                None,
            ]))],
            2,
        );
        let drift = cmp(0, CompareOp::Gte, LiteralValue::Float64(0.25));
        assert_eq!(evaluate(&drift, &batch).selection().0, vec![0]);
    }

    #[test]
    fn integers_never_compare_through_floats() {
        // 2^53 + 1 is exact in i64 and would collide with 2^53 in f64: the
        // kernel compares in the integer domain, so the two stay distinct.
        let big = (1_i64 << 53) + 1;
        let batch = int_batch(vec![Some(1_i64 << 53), Some(big)]);
        let filter = cmp(0, CompareOp::Eq, LiteralValue::Int64(big));
        assert_eq!(evaluate(&filter, &batch).selection().0, vec![1]);
    }

    #[test]
    fn nan_rows_stay_unknown_under_every_operator() {
        let batch = float_batch(vec![Some(f64::NAN), Some(1.0), None, Some(0.5)]);
        for op in [
            CompareOp::Eq,
            CompareOp::Neq,
            CompareOp::Lt,
            CompareOp::Lte,
            CompareOp::Gt,
            CompareOp::Gte,
        ] {
            let mask = evaluate(&cmp(0, op, LiteralValue::Float64(1.0)), &batch);
            assert!(!mask.is_set(0), "{op:?}: NaN must not satisfy");
            assert!(!mask.is_set(2), "{op:?}: null must not satisfy");
        }
        // NaN is a value, not null — null checks see it.
        let not_null = evaluate(
            &CompiledFilter::NullCheck {
                slot: 0,
                is_null: false,
            },
            &batch,
        );
        assert_eq!(not_null.selection().0, vec![0, 1, 3]);
        // And NOT excludes the matched row too, while the NaN row's UNKNOWN
        // stays UNKNOWN (never TRUE): not(eq(1.0)) keeps only 0.5.
        let not_eq = evaluate(
            &CompiledFilter::Not(Box::new(cmp(0, CompareOp::Eq, LiteralValue::Float64(1.0)))),
            &batch,
        );
        assert_eq!(not_eq.selection().0, vec![3]);
    }

    #[test]
    fn signed_zero_and_infinity_keep_ieee_ordering() {
        let batch = float_batch(vec![Some(-0.0), Some(0.0), Some(1.0)]);
        // ±0 are equal under eq and never strictly ordered.
        assert_eq!(
            evaluate(&cmp(0, CompareOp::Eq, LiteralValue::Float64(0.0)), &batch)
                .selection()
                .0,
            vec![0, 1]
        );
        assert!(!evaluate(&cmp(0, CompareOp::Lt, LiteralValue::Float64(0.0)), &batch).any());

        let batch = float_batch(vec![
            Some(f64::INFINITY),
            Some(f64::NEG_INFINITY),
            Some(0.0),
        ]);
        assert_eq!(
            evaluate(&cmp(0, CompareOp::Gt, LiteralValue::Float64(0.0)), &batch)
                .selection()
                .0,
            vec![0]
        );
        assert_eq!(
            evaluate(&cmp(0, CompareOp::Lte, LiteralValue::Float64(0.0)), &batch)
                .selection()
                .0,
            vec![1, 2]
        );
    }

    #[test]
    fn string_columns_compare_bytes_and_keep_null_distinct() {
        let batch = batch_of(
            vec![ScalarColumn::String(StrColumn::from_options(vec![
                Some(String::new()),
                Some("a".into()),
                None,
                Some("ünicode✓".into()),
            ]))],
            4,
        );
        // The empty string satisfies `eq ""`; null does not.
        assert_eq!(
            evaluate(
                &cmp(0, CompareOp::Eq, LiteralValue::Str(String::new())),
                &batch
            )
            .selection()
            .0,
            vec![0]
        );
        // "" < "a" in byte order; `neq ""` skips the null row (UNKNOWN).
        assert_eq!(
            evaluate(
                &cmp(0, CompareOp::Lt, LiteralValue::Str("a".into())),
                &batch
            )
            .selection()
            .0,
            vec![0]
        );
        assert_eq!(
            evaluate(
                &cmp(0, CompareOp::Neq, LiteralValue::Str(String::new())),
                &batch
            )
            .selection()
            .0,
            vec![1, 3]
        );
        let null = CompiledFilter::NullCheck {
            slot: 0,
            is_null: true,
        };
        assert_eq!(evaluate(&null, &batch).selection().0, vec![2]);
        let list = CompiledFilter::InList {
            slot: 0,
            literals: vec![
                LiteralValue::Str(String::new()),
                LiteralValue::Str("ünicode✓".into()),
            ],
        };
        assert_eq!(evaluate(&list, &batch).selection().0, vec![0, 3]);
    }

    #[test]
    fn bool_columns_order_false_before_true() {
        let batch = batch_of(
            vec![ScalarColumn::Bool(TypedColumn::from_options(vec![
                Some(false),
                Some(true),
                None,
            ]))],
            3,
        );
        assert_eq!(
            evaluate(&cmp(0, CompareOp::Eq, LiteralValue::Bool(true)), &batch)
                .selection()
                .0,
            vec![1]
        );
        // bool Ord: false < true.
        assert_eq!(
            evaluate(&cmp(0, CompareOp::Lt, LiteralValue::Bool(true)), &batch)
                .selection()
                .0,
            vec![0]
        );
        assert_eq!(
            evaluate(
                &CompiledFilter::NullCheck {
                    slot: 0,
                    is_null: true
                },
                &batch
            )
            .selection()
            .0,
            vec![2]
        );
    }

    #[test]
    fn hand_built_noncompare_operators_stay_unknown() {
        // A `Comparison` leaf carrying `in`/`is_null` cannot come out of the
        // planner; the reference evaluated it to UNKNOWN and so does the
        // kernel path.
        let batch = int_batch(vec![Some(1), None]);
        for op in [CompareOp::In, CompareOp::IsNull, CompareOp::IsNotNull] {
            let filter = cmp(0, op, LiteralValue::Int64(1));
            let mask = evaluate(&filter, &batch);
            assert!(!mask.any(), "{op:?} must not satisfy any row");
            // The bare `!any()` above cannot tell UNKNOWN from all-FALSE.
            // Negation distinguishes them: NOT UNKNOWN is still UNKNOWN
            // (no row passes), while NOT all-FALSE would satisfy every
            // row. The wrapper pins the UNKNOWN branch itself.
            let negated = evaluate(&CompiledFilter::Not(Box::new(filter)), &batch);
            assert!(!negated.any(), "NOT {op:?} must stay UNKNOWN, not go TRUE");
        }
    }

    // ---- differential testing against the row-wise reference ----

    /// A tiny deterministic LCG so the differential test needs no rand dep.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            self.0 >> 11
        }

        fn below(&mut self, bound: usize) -> usize {
            #[allow(clippy::cast_possible_truncation)]
            {
                (self.next() % bound.max(1) as u64) as usize
            }
        }
    }

    #[derive(Clone, Copy)]
    enum Kind {
        Bool,
        Int32,
        Int64,
        Float32,
        Float64,
        Str,
    }

    const KINDS: [Kind; 6] = [
        Kind::Bool,
        Kind::Int32,
        Kind::Int64,
        Kind::Float32,
        Kind::Float64,
        Kind::Str,
    ];

    const INT32_GRID: [i32; 7] = [i32::MIN, i32::MAX, -1, 0, 1, 7, -42];
    const INT64_GRID: [i64; 8] = [
        i64::MIN,
        i64::MAX,
        1 << 53,
        (1 << 53) + 1,
        -1,
        0,
        1,
        987_654_321,
    ];
    const F32_GRID: [f32; 8] = [
        0.0,
        -0.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1.5,
        -2.5,
        f32::MIN,
    ];
    const F64_GRID: [f64; 8] = [
        0.0,
        -0.0,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        1.5,
        -2.5,
        f64::MIN_POSITIVE,
    ];
    const STR_GRID: [&str; 7] = ["", "a", "ab", "abc", "ünicode✓", "Zebra", "zebra"];

    fn grid_pick<T>(rng: &mut Rng, grid: &[T]) -> T
    where
        T: Copy,
    {
        grid[rng.below(grid.len())]
    }

    /// Roughly one row in ten is null.
    fn null_or<T>(rng: &mut Rng, value: impl FnOnce(&mut Rng) -> T) -> Option<T> {
        if rng.below(10) == 0 {
            None
        } else {
            Some(value(rng))
        }
    }

    fn random_column(rng: &mut Rng, kind: Kind, rows: usize) -> ScalarColumn {
        match kind {
            Kind::Bool => ScalarColumn::Bool(TypedColumn::from_options(
                (0..rows)
                    .map(|_| null_or(rng, |rng| rng.below(2) == 0))
                    .collect(),
            )),
            Kind::Int32 => ScalarColumn::Int32(TypedColumn::from_options(
                (0..rows)
                    .map(|_| null_or(rng, |rng| grid_pick(rng, &INT32_GRID)))
                    .collect(),
            )),
            Kind::Int64 => ScalarColumn::Int64(TypedColumn::from_options(
                (0..rows)
                    .map(|_| null_or(rng, |rng| grid_pick(rng, &INT64_GRID)))
                    .collect(),
            )),
            Kind::Float32 => ScalarColumn::Float32(TypedColumn::from_options(
                (0..rows)
                    .map(|_| null_or(rng, |rng| grid_pick(rng, &F32_GRID)))
                    .collect(),
            )),
            Kind::Float64 => ScalarColumn::Float64(TypedColumn::from_options(
                (0..rows)
                    .map(|_| null_or(rng, |rng| grid_pick(rng, &F64_GRID)))
                    .collect(),
            )),
            Kind::Str => ScalarColumn::String(StrColumn::from_options(
                (0..rows)
                    .map(|_| null_or(rng, |rng| grid_pick(rng, &STR_GRID).to_owned()))
                    .collect(),
            )),
        }
    }

    /// A literal of `kind`'s family; `same_width` picks between the family's
    /// two widths (int32/int64, float32/float64) to exercise the widening
    /// paths. Literals never carry NaN: the planner's JSON coercion cannot
    /// produce one.
    fn random_literal(rng: &mut Rng, kind: Kind, same_width: bool) -> LiteralValue {
        match kind {
            Kind::Bool => LiteralValue::Bool(rng.below(2) == 0),
            Kind::Int32 => {
                if same_width {
                    LiteralValue::Int32(grid_pick(rng, &INT32_GRID))
                } else {
                    LiteralValue::Int64(i64::from(grid_pick(rng, &INT32_GRID)))
                }
            }
            Kind::Int64 => {
                if same_width {
                    LiteralValue::Int64(grid_pick(rng, &INT64_GRID))
                } else {
                    LiteralValue::Int32(grid_pick(rng, &INT32_GRID))
                }
            }
            Kind::Float32 => {
                if same_width {
                    LiteralValue::Float32(grid_pick(rng, &F32_GRID))
                } else {
                    LiteralValue::Float64(f64::from(grid_pick(rng, &F32_GRID)))
                }
            }
            Kind::Float64 => {
                if same_width {
                    LiteralValue::Float64(grid_pick(rng, &F64_GRID))
                } else {
                    LiteralValue::Float32(grid_pick(rng, &F32_GRID))
                }
            }
            Kind::Str => LiteralValue::Str(grid_pick(rng, &STR_GRID).to_owned()),
        }
    }

    /// A literal from a different family (the schema-drift shape: integer
    /// column against a float literal), which must evaluate all-UNKNOWN.
    fn cross_family_literal(rng: &mut Rng, kind: Kind) -> LiteralValue {
        match kind {
            Kind::Int32 | Kind::Int64 => match rng.below(3) {
                0 => LiteralValue::Float64(0.5),
                1 => LiteralValue::Str("x".into()),
                _ => LiteralValue::Bool(true),
            },
            Kind::Float32 | Kind::Float64 => match rng.below(2) {
                0 => LiteralValue::Int64(1),
                _ => LiteralValue::Str("x".into()),
            },
            Kind::Bool => LiteralValue::Int64(1),
            Kind::Str => match rng.below(3) {
                0 => LiteralValue::Int64(1),
                1 => LiteralValue::Float64(0.5),
                _ => LiteralValue::Bool(true),
            },
        }
    }

    /// A vector column with random per-row usability; usable rows carry one
    /// element, unusable ones none — only validity matters to null checks.
    /// Sometimes short, to exercise the null tail past a short column.
    fn random_vector(rng: &mut Rng, rows: usize) -> VectorColumn {
        let mut offsets = Vec::with_capacity(rows + 1);
        let mut values = Vec::new();
        let mut flags = Vec::with_capacity(rows);
        offsets.push(0);
        for _ in 0..rows {
            let usable = rng.below(4) != 0;
            if usable {
                values.push(1.0);
            }
            flags.push(usable);
            offsets.push(values.len());
        }
        VectorColumn {
            offsets,
            values,
            validity: Validity::from_flags(flags.into_iter()),
        }
    }

    fn random_leaf(rng: &mut Rng, kinds: [Kind; 2]) -> CompiledFilter {
        let slot = rng.below(3); // 2 names a slot no column fills.
        match rng.below(6) {
            0 => CompiledFilter::NullCheck {
                slot,
                is_null: rng.below(2) == 0,
            },
            1 => {
                let same_width = rng.below(2) == 0;
                // Counts straddle the set threshold (8): short lists take the
                // per-literal passes, longer ones the sorted-set probe.
                let count = [0, 1, 2, 5, 8, 9, 20, 40][rng.below(8)];
                let literals = (0..count)
                    .map(|_| match kinds.get(slot).copied() {
                        Some(kind) => random_literal(rng, kind, same_width),
                        // A missing slot's list never evaluates.
                        None => LiteralValue::Int64(1),
                    })
                    .collect();
                CompiledFilter::InList { slot, literals }
            }
            2..=3 => {
                let (op, literal) = match kinds.get(slot).copied() {
                    Some(kind) => {
                        let same_width = rng.below(3) != 0;
                        let literal = match rng.below(6) {
                            0 => cross_family_literal(rng, kind),
                            _ => random_literal(rng, kind, same_width),
                        };
                        (random_op(rng), literal)
                    }
                    None => (random_op(rng), LiteralValue::Int64(1)),
                };
                CompiledFilter::Comparison { slot, op, literal }
            }
            // The vector column's null check: usability is binary, so this
            // leaf never yields UNKNOWN.
            4 => CompiledFilter::VectorNullCheck {
                is_null: rng.below(2) == 0,
            },
            // A hand-built `Comparison` with a null-check operator (the
            // planner never makes one): UNKNOWN everywhere.
            _ => CompiledFilter::Comparison {
                slot,
                op: [CompareOp::In, CompareOp::IsNull, CompareOp::IsNotNull][rng.below(3)],
                literal: LiteralValue::Int64(1),
            },
        }
    }

    fn random_op(rng: &mut Rng) -> CompareOp {
        match rng.below(6) {
            0 => CompareOp::Eq,
            1 => CompareOp::Neq,
            2 => CompareOp::Lt,
            3 => CompareOp::Lte,
            4 => CompareOp::Gt,
            _ => CompareOp::Gte,
        }
    }

    fn random_filter(rng: &mut Rng, depth: usize, kinds: [Kind; 2]) -> CompiledFilter {
        if depth == 0 || rng.below(3) == 0 {
            return random_leaf(rng, kinds);
        }
        match rng.below(3) {
            0 => {
                let mut children = vec![random_filter(rng, depth - 1, kinds)];
                if rng.below(2) == 0 {
                    children.push(random_filter(rng, depth - 1, kinds));
                }
                children.push(random_filter(rng, depth - 1, kinds));
                CompiledFilter::And(children)
            }
            1 => {
                let mut children = vec![random_filter(rng, depth - 1, kinds)];
                if rng.below(2) == 0 {
                    children.push(random_filter(rng, depth - 1, kinds));
                }
                children.push(random_filter(rng, depth - 1, kinds));
                CompiledFilter::Or(children)
            }
            _ => CompiledFilter::Not(Box::new(random_filter(rng, depth - 1, kinds))),
        }
    }

    /// Two scalar slots of random types; the second is sometimes shorter or
    /// empty, exercising the short-column tail and the empty-column paths.
    /// The vector column is sometimes absent, short or random, for the same
    /// coverage on the vector null check.
    fn random_batch(rng: &mut Rng, rows: usize) -> RowBatch {
        let kinds = [KINDS[rng.below(6)], KINDS[rng.below(6)]];
        let mut scalars = vec![random_column(rng, kinds[0], rows)];
        match rng.below(6) {
            0 => scalars.push(random_column(rng, kinds[1], rows / 2)),
            1 => scalars.push(random_column(rng, kinds[1], 0)),
            _ => scalars.push(random_column(rng, kinds[1], rows)),
        }
        let vector = match rng.below(4) {
            0 => VectorColumn::default(),
            1 => random_vector(rng, rows / 2),
            _ => random_vector(rng, rows),
        };
        RowBatch {
            rows: 0..rows,
            vector,
            scalars,
        }
    }

    #[test]
    fn typed_kernels_match_the_row_wise_reference() {
        let mut rng = Rng(0x5EED_1234);
        let mut cases = 0usize;
        for &rows in &[0usize, 1, 2, 3, 63, 64, 65, 127, 128, 1000] {
            for _ in 0..24 {
                let batch = random_batch(&mut rng, rows);
                let kinds = [
                    column_kind(&batch.scalars[0]),
                    column_kind(&batch.scalars[1]),
                ];
                for depth in 0..=2 {
                    let filter = random_filter(&mut rng, depth, kinds);
                    let fast = evaluate(&filter, &batch);
                    let slow = reference::evaluate(&filter, &batch);
                    assert_eq!(
                        fast.selection().0,
                        slow.selection().0,
                        "kernel mismatch at {rows} rows, filter {filter:?}, batch {:?}",
                        batch_summary(&batch)
                    );
                    cases += 1;
                }
            }
        }
        assert!(cases > 500, "differential coverage collapsed: {cases}");
    }

    fn column_kind(column: &ScalarColumn) -> Kind {
        match column {
            ScalarColumn::Bool(_) => Kind::Bool,
            ScalarColumn::Int32(_) => Kind::Int32,
            ScalarColumn::Int64(_) => Kind::Int64,
            ScalarColumn::Float32(_) => Kind::Float32,
            ScalarColumn::Float64(_) => Kind::Float64,
            ScalarColumn::String(_) => Kind::Str,
        }
    }

    /// A compact batch fingerprint for failure messages (row count, null
    /// counts, first few values) — full debug dumps are unreadable at 1000
    /// rows.
    fn batch_summary(batch: &RowBatch) -> Vec<String> {
        batch
            .scalars
            .iter()
            .map(|column| {
                let nulls = (0..column.len())
                    .filter(|row| column.value(*row).is_none())
                    .count();
                let head = (0..column.len().min(6))
                    .map(|row| format!("{:?}", column.value(row)))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("len={} nulls={nulls} head=[{head}]", column.len())
            })
            .collect()
    }
}
