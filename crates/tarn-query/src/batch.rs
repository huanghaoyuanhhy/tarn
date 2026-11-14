//! The `RowBatch` vocabulary — Tarn's analog of `DuckDB`'s `DataChunk`. A
//! batch is one row-group slice: the vector column as flat `f32` values with
//! per-row offsets and validity, plus the scalar filter columns as typed
//! buffers. Filter evaluation composes a row mask (a `u64` bitset, the analog
//! of `DuckDB`'s selection vectors) and compacts it to a [`Selection`] that
//! drives gathering rows' vector slices for the distance kernel.
//!
//! Scalar columns store one typed values buffer plus separate validity
//! (search design §4.4): the filter's hot path compares raw values without
//! per-row `Option` unwrapping, and null slots are safely initialized to the
//! element default so every slot stays readable. Strings live in one UTF-8
//! arena addressed by offsets — no per-row `String` allocation — where a null
//! slot is a zero-length span (`validity` is what separates null from `""`).
//!
//! Batches are memory-bounded, so every row index and element offset in this
//! vocabulary is a `usize`; only storage- and protocol-level row counts are
//! wider, and they are converted where a batch is built.

use std::collections::BTreeMap;
use std::ops::Range;

use tarn_core::schema::{Field, FieldId};

/// A decoded batch of rows: a row-group slice with the columns the scan needs.
#[derive(Debug, Default)]
pub struct RowBatch {
    /// File-local row ids covered by the batch.
    pub rows: Range<usize>,
    /// The vector column; empty (zero rows) when the scan asked for scalars
    /// only. Rows with an invalid vector are excluded from scoring.
    pub vector: VectorColumn,
    /// The scalar filter columns named by the plan. Slot `n` corresponds to
    /// `ScanColumns.scalars[n]`; stable field ids stay at the file boundary.
    pub scalars: Vec<ScalarColumn>,
}

/// The vector column of a batch: flat values plus row boundaries. `offsets`
/// has `row_count + 1` entries (prefix sums); `validity` marks one bit per
/// row — unset for null or unusable vectors, which never reach the kernel.
#[derive(Debug, Default)]
pub struct VectorColumn {
    pub offsets: Vec<usize>,
    pub values: Vec<f32>,
    pub validity: Validity,
}

impl VectorColumn {
    /// The usable dimension of the first valid vector, if any.
    #[must_use]
    pub fn first_valid_dimension(&self) -> Option<usize> {
        let row =
            match &self.validity {
                Validity::AllValid if self.row_count() > 0 => Some(0),
                Validity::AllValid | Validity::AllNull => None,
                Validity::Bits(words) => words
                    .iter()
                    .enumerate()
                    .find(|&(_, &word)| word != 0)
                    .map(|(index, &word)| {
                        index * 64 + usize::try_from(word.trailing_zeros()).unwrap_or(64)
                    }),
            }?;
        let start = *self.offsets.get(row)?;
        let end = *self.offsets.get(row + 1)?;
        Some(end - start)
    }

    /// Whether the row's vector is usable: present and complete. Null, empty
    /// and partial lists all decode to unusable, so this is the finest
    /// distinction the column carries.
    #[must_use]
    pub fn is_usable(&self, row: usize) -> bool {
        self.validity.is_valid(row, self.row_count())
    }

    /// The vector slice for a row; empty when the row is out of range.
    #[must_use]
    pub fn slice(&self, row: usize) -> &[f32] {
        let Some(&start) = self.offsets.get(row) else {
            return &[];
        };
        let Some(&end) = self.offsets.get(row + 1) else {
            return &[];
        };
        self.values.get(start..end).unwrap_or(&[])
    }

    #[must_use]
    pub fn row_count(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }
}

/// Which rows of a column hold values. `Bits` words follow the [`RowMask`]
/// layout: bit `n` of word `n / 64` covers row `n`, set means valid, and
/// padding bits beyond the row count stay unset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Validity {
    /// Every row `0..len` holds a value (the common required-column case).
    AllValid,
    /// No row holds a value (a nullable field the file predates).
    AllNull,
    /// One bit per row, set where the row holds a value.
    Bits(Vec<u64>),
}

impl Default for Validity {
    /// A column with no known values reads as holding nothing.
    fn default() -> Self {
        Self::AllNull
    }
}

impl Validity {
    /// Whether `row` holds a value; rows at or past `len` never do, which is
    /// how a short column's tail reads as null.
    #[must_use]
    pub fn is_valid(&self, row: usize, len: usize) -> bool {
        if row >= len {
            return false;
        }
        match self {
            Self::AllValid => true,
            Self::AllNull => false,
            Self::Bits(words) => words
                .get(row / 64)
                .is_some_and(|word| word & (1 << (row % 64)) != 0),
        }
    }

    /// Build from one flag per row, collapsing to the cheap variants.
    #[must_use]
    pub fn from_flags(valid: impl ExactSizeIterator<Item = bool>) -> Self {
        let flags: Vec<bool> = valid.collect();
        let nulls = flags.iter().filter(|valid| !**valid).count();
        match nulls {
            0 => Self::AllValid,
            n if n == flags.len() => Self::AllNull,
            _ => Self::Bits(pack_bits(flags.into_iter())),
        }
    }

    /// The rows `[start, start + len)` re-anchored to row 0, collapsing to the
    /// cheap variants when the slice is uniformly valid or null. Non-64-aligned
    /// starts shift the bit layout. Rows past the source words read as null.
    #[must_use]
    pub fn slice(&self, start: usize, len: usize) -> Self {
        let Self::Bits(words) = self else {
            // AllValid/AllNull stay uniform under any slice.
            return self.clone();
        };
        let word_start = start / 64;
        let offset = u32::try_from(start % 64).unwrap_or(0);
        let mut sliced = vec![0_u64; len.div_ceil(64)];
        for (index, word) in sliced.iter_mut().enumerate() {
            // Output bit b covers source row start + index*64 + b, split
            // across the two source words that straddle the unaligned start.
            let low = words
                .get(word_start + index)
                .copied()
                .unwrap_or(0)
                .wrapping_shr(offset);
            let high = if offset == 0 {
                0
            } else {
                words
                    .get(word_start + index + 1)
                    .copied()
                    .unwrap_or(0)
                    .wrapping_shl(64 - offset)
            };
            *word = low | high;
        }
        mask_tail(&mut sliced, len);
        // Collapse when the slice happens to be uniform.
        let set_bits: u64 = sliced.iter().map(|word| u64::from(word.count_ones())).sum();
        match set_bits {
            0 => Self::AllNull,
            n if usize::try_from(n).is_ok_and(|n| n == len) => Self::AllValid,
            _ => Self::Bits(sliced),
        }
    }
}

/// One scalar column as a typed values buffer with separate validity. Null
/// slots hold the element default — safe to read, never meaningful: validity
/// is the only null signal. `values` always has one entry per row.
#[derive(Debug)]
pub struct TypedColumn<T> {
    pub values: Vec<T>,
    pub validity: Validity,
}

impl<T> TypedColumn<T> {
    /// The number of rows in the column.
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

impl<T: Copy + Default> TypedColumn<T> {
    /// Build from one optional value per row (the test-fixture shape).
    #[must_use]
    pub fn from_options(values: Vec<Option<T>>) -> Self {
        let nulls = values.iter().filter(|value| value.is_none()).count();
        let validity = match nulls {
            0 => Validity::AllValid,
            n if n == values.len() => Validity::AllNull,
            _ => Validity::Bits(pack_bits(values.iter().map(Option::is_some))),
        };
        Self {
            values: values.into_iter().map(Option::unwrap_or_default).collect(),
            validity,
        }
    }

    /// The row's value; `None` for null and out-of-range rows.
    #[must_use]
    pub fn value(&self, row: usize) -> Option<T> {
        self.validity
            .is_valid(row, self.len())
            .then(|| self.values[row])
    }
}

/// One string column: all rows' UTF-8 bytes in one arena, `len + 1` offsets
/// marking each row's span (`offsets[i]..offsets[i + 1]`), and validity.
/// Invariants: `offsets` is non-decreasing with `offsets[0] == 0` and
/// `offsets[len] == data.len()` (so the arena never exceeds `u32::MAX` bytes),
/// every span decodes as UTF-8, and a null row's span is empty — validity
/// distinguishes null from the empty string.
#[derive(Debug)]
pub struct StrColumn {
    pub offsets: Vec<u32>,
    pub data: Vec<u8>,
    pub validity: Validity,
}

impl StrColumn {
    /// Build from one optional string per row (the test-fixture shape),
    /// appending every value's bytes to the arena.
    ///
    /// # Panics
    /// Panics when the concatenated strings exceed the `u32` offset range —
    /// a batch is memory-bounded, so real columns never approach it.
    #[must_use]
    pub fn from_options(values: Vec<Option<String>>) -> Self {
        let validity = Validity::from_flags(values.iter().map(Option::is_some));
        let mut data = Vec::new();
        let mut offsets = Vec::with_capacity(values.len() + 1);
        offsets.push(0_u32);
        for value in values {
            if let Some(value) = value {
                data.extend_from_slice(value.as_bytes());
            }
            offsets.push(u32::try_from(data.len()).expect("string arena fits u32 offsets"));
        }
        Self {
            offsets,
            data,
            validity,
        }
    }

    /// The number of rows in the column.
    #[must_use]
    pub fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The row's string; `None` for null and out-of-range rows. A valid empty
    /// string is `Some("")`.
    ///
    /// # Panics
    /// Panics when the arena is not valid UTF-8 — the decode path rejects
    /// non-UTF-8 bytes, and this type's constructors cannot produce them, so
    /// a panic here means the layout invariant was broken.
    #[must_use]
    pub fn str_at(&self, row: usize) -> Option<&str> {
        if !self.validity.is_valid(row, self.len()) {
            return None;
        }
        let start = usize::try_from(*self.offsets.get(row)?).ok()?;
        let end = usize::try_from(*self.offsets.get(row + 1)?).ok()?;
        let bytes = self.data.get(start..end)?;
        Some(std::str::from_utf8(bytes).expect("string column data is valid UTF-8"))
    }
}

/// One scalar column as a typed array with explicit nullability.
#[derive(Debug)]
pub enum ScalarColumn {
    Bool(TypedColumn<bool>),
    Int32(TypedColumn<i32>),
    Int64(TypedColumn<i64>),
    Float32(TypedColumn<f32>),
    Float64(TypedColumn<f64>),
    String(StrColumn),
}

impl ScalarColumn {
    /// The number of rows in the column.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Bool(column) => column.len(),
            Self::Int32(column) => column.len(),
            Self::Int64(column) => column.len(),
            Self::Float32(column) => column.len(),
            Self::Float64(column) => column.len(),
            Self::String(column) => column.len(),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The column's validity.
    #[must_use]
    pub fn validity(&self) -> &Validity {
        match self {
            Self::Bool(column) => &column.validity,
            Self::Int32(column) => &column.validity,
            Self::Int64(column) => &column.validity,
            Self::Float32(column) => &column.validity,
            Self::Float64(column) => &column.validity,
            Self::String(column) => &column.validity,
        }
    }

    /// The value of a row, projected onto the filter vocabulary; `None` for
    /// null and out-of-range rows.
    #[must_use]
    pub fn value(&self, row: usize) -> Option<LiteralRef<'_>> {
        match self {
            Self::Bool(column) => column.value(row).map(LiteralRef::Bool),
            Self::Int32(column) => column.value(row).map(|v| LiteralRef::Int(i64::from(v))),
            Self::Int64(column) => column.value(row).map(LiteralRef::Int),
            Self::Float32(column) => column.value(row).map(|v| LiteralRef::Float(f64::from(v))),
            Self::Float64(column) => column.value(row).map(LiteralRef::Float),
            Self::String(column) => column.str_at(row).map(LiteralRef::Str),
        }
    }
}

/// A borrowed scalar value in the comparison vocabulary (filter design).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LiteralRef<'a> {
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(&'a str),
}

/// The scalar columns a scan should fetch: the filter fields named by the
/// plan, plus whether the vector field is wanted in the same pass. Each entry
/// is the field's full identity — stable id, current name (error messages),
/// type and nullability (the null-fill a file that predates the field must
/// serve). The pump fetches scalars first, evaluates the filter, and asks for
/// the vector only when some row survived (search design §6,
/// "filter-then-fetch ordering").
#[derive(Debug, Default)]
pub struct ScanColumns {
    pub vector: bool,
    pub scalars: Vec<Field>,
}

/// The projection pass's output: the requested fields' values for exactly the
/// requested rows. `rows` mirrors the call's row list (sorted, deduped); each
/// field's value vector is aligned with it; null cells are `Value::Null`.
/// Columns are keyed by field id; the executor maps ids back to the current
/// names when it builds the response.
#[derive(Debug, Default)]
pub struct ProjectionBatch {
    pub rows: Vec<usize>,
    pub columns: BTreeMap<FieldId, Vec<serde_json::Value>>,
}

/// The rerank pass's typed vector fetch (search design §14.5): the requested
/// rows' original vectors, one per row in the call's sorted, deduped order.
/// `column` is aligned with `rows` — its row `i` spans
/// `offsets[i]..offsets[i + 1]` — and a null, empty or partial vector reads
/// as unusable through the column's validity, the same row semantics the
/// scan path applies to whole batches.
#[derive(Debug, Default)]
pub struct VectorRows {
    /// The requested rows, sorted and deduped, file-local absolute.
    pub rows: Vec<usize>,
    pub column: VectorColumn,
}

impl ProjectionBatch {
    /// The value of one row's field; `None` when the row was not fetched.
    #[must_use]
    pub fn lookup(&self, row: usize, field: &FieldId) -> Option<serde_json::Value> {
        let index = self.rows.binary_search(&row).ok()?;
        self.columns.get(field)?.get(index).cloned()
    }
}

/// A compacted row mask: the batch-local row indices that survived the filter.
#[derive(Debug, Default)]
pub struct Selection(pub Vec<usize>);

/// A per-batch row mask as a `u64` bitset. Padding bits beyond `rows` stay
/// unset in every mask this module produces.
#[derive(Debug)]
pub struct RowMask {
    words: Vec<u64>,
    rows: usize,
}

impl RowMask {
    /// A mask of `rows` rows, all unset.
    #[must_use]
    pub fn unset(rows: usize) -> Self {
        Self {
            words: vec![0; words_for(rows)],
            rows,
        }
    }

    /// Wrap precomputed words (e.g. a kernel's packed output). The words grow
    /// to the mask's width and their tail bits beyond `rows` are cleared.
    #[must_use]
    pub fn from_words(mut words: Vec<u64>, rows: usize) -> Self {
        words.resize(words_for(rows), 0);
        mask_tail(&mut words, rows);
        Self { words, rows }
    }

    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Test-only view of the raw words (in-place composition is asserted
    /// bit-for-bit against the allocating ops).
    #[cfg(test)]
    fn words(&self) -> &[u64] {
        &self.words
    }

    #[must_use]
    pub fn is_set(&self, row: usize) -> bool {
        self.words
            .get(row / 64)
            .is_some_and(|word| word & (1 << (row % 64)) != 0)
    }

    pub fn set(&mut self, row: usize) {
        if let Some(word) = self.words.get_mut(row / 64) {
            *word |= 1 << (row % 64);
        }
    }

    /// Clears one row's bit — a position-deleted row, for instance.
    pub fn clear_row(&mut self, row: usize) {
        if let Some(word) = self.words.get_mut(row / 64) {
            *word &= !(1 << (row % 64));
        }
    }

    /// A mask of `rows` rows, all set.
    #[must_use]
    pub fn full(rows: usize) -> Self {
        Self::unset(rows).not()
    }

    /// Whether any row survived.
    #[must_use]
    pub fn any(&self) -> bool {
        self.words.iter().any(|word| *word != 0)
    }

    /// Conjunction against another mask of the same width, in place.
    pub fn and_in_place(&mut self, other: &RowMask) {
        for (word, &other) in self.words.iter_mut().zip(&other.words) {
            *word &= other;
        }
    }

    /// Disjunction against another mask of the same width, in place.
    pub fn or_in_place(&mut self, other: &RowMask) {
        for (word, &other) in self.words.iter_mut().zip(&other.words) {
            *word |= other;
        }
    }

    /// Clears every bit the other mask sets (`self &= !other`), fused into one
    /// pass — how an UNKNOWN mask drops rows that turned TRUE.
    pub fn and_not_in_place(&mut self, other: &RowMask) {
        for (word, &other) in self.words.iter_mut().zip(&other.words) {
            *word &= !other;
        }
    }

    /// Conjunction against another mask of the same width.
    #[must_use]
    pub fn and(&self, other: &RowMask) -> RowMask {
        Self {
            words: self
                .words
                .iter()
                .zip(&other.words)
                .map(|(a, b)| a & b)
                .collect(),
            rows: self.rows,
        }
    }

    /// Disjunction against another mask of the same width.
    #[must_use]
    pub fn or(&self, other: &RowMask) -> RowMask {
        Self {
            words: self
                .words
                .iter()
                .zip(&other.words)
                .map(|(a, b)| a | b)
                .collect(),
            rows: self.rows,
        }
    }

    /// Logical negation (bits beyond `rows` stay unset).
    #[must_use]
    pub fn not(&self) -> RowMask {
        let mut words = self.words.clone();
        for word in &mut words {
            *word = !*word;
        }
        mask_tail(&mut words, self.rows);
        Self {
            words,
            rows: self.rows,
        }
    }

    /// The surviving row indices, ascending.
    #[must_use]
    pub fn selection(&self) -> Selection {
        let mut rows = Vec::new();
        for (index, word) in self.words.iter().enumerate() {
            if *word == 0 {
                continue;
            }
            let base = index * 64;
            let mut word = *word;
            while word != 0 {
                let bit = word.trailing_zeros() as usize;
                rows.push(base + bit);
                word &= word - 1;
            }
        }
        rows.truncate(self.rows);
        Selection(rows)
    }

    /// Test helper: a copy of this mask (masks are otherwise consumed by the
    /// evaluator, so there is no production `Clone`).
    #[cfg(test)]
    fn clone_mask(&self) -> Self {
        Self {
            words: self.words.clone(),
            rows: self.rows,
        }
    }
}

/// One `u64` of set bits per 64 rows, tail bits beyond the row count unset.
#[must_use]
pub fn pack_bits(valid: impl ExactSizeIterator<Item = bool>) -> Vec<u64> {
    let len = valid.len();
    let mut words = vec![0_u64; len.div_ceil(64)];
    for (row, valid) in valid.enumerate() {
        if valid {
            words[row / 64] |= 1 << (row % 64);
        }
    }
    words
}

/// Clear a mask's padding bits beyond `rows` (set bits there would leak into
/// `not` and `any`).
pub(crate) fn mask_tail(words: &mut [u64], rows: usize) {
    let used = rows % 64;
    if used != 0
        && let Some(last) = words.last_mut()
    {
        *last &= (1 << used) - 1;
    }
}

/// Set the bits of rows `[from, to)` — the out-of-range tail of a short
/// column, which reads as null.
pub(crate) fn set_bit_range(words: &mut [u64], from: usize, to: usize) {
    for row in from..to {
        if let Some(word) = words.get_mut(row / 64) {
            *word |= 1 << (row % 64);
        }
    }
}

/// Clear the bits of rows `[from, to)`.
pub(crate) fn clear_bit_range(words: &mut [u64], from: usize, to: usize) {
    for row in from..to {
        if let Some(word) = words.get_mut(row / 64) {
            *word &= !(1 << (row % 64));
        }
    }
}

fn words_for(rows: usize) -> usize {
    rows.div_ceil(64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masks_compose_and_compact() {
        let mut a = RowMask::unset(130);
        a.set(0);
        a.set(64);
        let mut b = RowMask::unset(130);
        b.set(0);
        b.set(100);

        let and = a.and(&b);
        assert!(and.is_set(0));
        assert!(!and.is_set(64));
        assert_eq!(and.selection().0, vec![0]);

        let or = a.or(&b);
        assert_eq!(or.selection().0, vec![0, 64, 100]);

        let not = or.not();
        assert!(!not.is_set(0));
        assert!(not.is_set(1));
        assert!(not.is_set(129));
        // Padding bits beyond 130 stay unset.
        assert_eq!(not.selection().0.len(), 127);
    }

    #[test]
    fn in_place_mask_ops_match_the_allocating_ones() {
        let mut a = RowMask::unset(130);
        a.set(0);
        a.set(64);
        a.set(129);
        let mut b = RowMask::unset(130);
        b.set(64);
        b.set(100);
        b.set(129);

        let mut and = a.clone_mask();
        and.and_in_place(&b);
        assert_eq!(and.words(), a.and(&b).words());
        assert_eq!(and.selection().0, vec![64, 129]);

        let mut or = a.clone_mask();
        or.or_in_place(&b);
        assert_eq!(or.words(), a.or(&b).words());
        assert_eq!(or.selection().0, vec![0, 64, 100, 129]);

        let mut difference = a.clone_mask();
        difference.and_not_in_place(&b);
        assert_eq!(difference.words(), a.and(&b.not()).words());
        assert_eq!(difference.selection().0, vec![0]);
    }

    #[test]
    fn from_words_pads_and_masks_the_tail() {
        // 130 rows: the third word covers rows 128..144, so bits 130.. must
        // not survive the wrap.
        let mask = RowMask::from_words(vec![u64::MAX, u64::MAX, u64::MAX], 130);
        assert!(mask.is_set(129));
        assert_eq!(mask.selection().0.len(), 130);
        assert_eq!(mask.words(), vec![u64::MAX, u64::MAX, 0b11]);
    }

    #[test]
    fn empty_masks_have_no_selection() {
        let mask = RowMask::unset(10);
        assert!(!mask.any());
        assert_eq!(mask.selection().0, [] as [usize; 0]);
    }

    #[test]
    fn vector_column_slices_respect_offsets_and_validity() {
        let vector = VectorColumn {
            offsets: vec![0, 2, 2, 5],
            values: vec![1.0, 2.0, 3.0, 4.0, 5.0],
            validity: Validity::Bits(vec![0b101]),
        };
        assert_eq!(vector.slice(0), &[1.0, 2.0]);
        assert_eq!(vector.slice(1), &[] as &[f32]);
        assert_eq!(vector.slice(2), &[3.0, 4.0, 5.0]);
        assert_eq!(vector.first_valid_dimension(), Some(2));
        assert!(vector.is_usable(0));
        assert!(!vector.is_usable(1));
        assert!(!vector.is_usable(3), "out of range reads as unusable");

        let uniform = VectorColumn {
            offsets: vec![0, 2, 4],
            values: vec![1.0, 2.0, 3.0, 4.0],
            validity: Validity::AllValid,
        };
        assert_eq!(uniform.first_valid_dimension(), Some(2));
        let empty = VectorColumn::default();
        assert_eq!(empty.first_valid_dimension(), None);
        assert_eq!(empty.row_count(), 0);
    }

    #[test]
    fn typed_columns_distinguish_null_from_default() {
        let column = TypedColumn::from_options(vec![Some(7_i64), None, Some(0), None]);
        assert_eq!(column.len(), 4);
        assert_eq!(column.value(0), Some(7));
        assert_eq!(column.value(1), None);
        // A default-valued slot with a set validity bit reads as the value.
        assert_eq!(column.value(2), Some(0));
        assert_eq!(column.value(3), None);
        assert_eq!(column.value(4), None, "out of range");
        assert_eq!(column.validity, Validity::Bits(vec![0b0101]));

        let full = TypedColumn::from_options(vec![Some(1_i32), Some(2)]);
        assert_eq!(full.validity, Validity::AllValid);
        let empty = TypedColumn::<i64>::from_options(vec![None, None]);
        assert_eq!(empty.validity, Validity::AllNull);
        assert_eq!(empty.values, vec![0, 0], "null slots stay initialized");
    }

    #[test]
    fn string_columns_separate_empty_from_null() {
        let column = StrColumn::from_options(vec![
            Some("apple".into()),
            Some(String::new()),
            None,
            Some("ünicode✓".into()),
        ]);
        assert_eq!(column.len(), 4);
        assert_eq!(column.str_at(0), Some("apple"));
        assert_eq!(column.str_at(1), Some(""), "empty string, not null");
        assert_eq!(column.str_at(2), None, "null");
        assert_eq!(column.str_at(3), Some("ünicode✓"));
        assert_eq!(column.str_at(4), None, "out of range");
        // One offset per row plus the end anchor; the null and the empty
        // string share a zero-length span, validity tells them apart.
        // "ünicode✓" is 11 bytes in UTF-8.
        assert_eq!(column.offsets, vec![0, 5, 5, 5, 16]);
        assert_eq!(column.data.len(), 16);
        assert_eq!(column.validity, Validity::Bits(vec![0b1011]));

        let uniform = StrColumn::from_options(vec![Some("a".into()), Some("b".into())]);
        assert_eq!(uniform.validity, Validity::AllValid);
    }

    #[test]
    fn validity_slices_handle_unaligned_starts_and_collapse() {
        // Valid rows: 0, 32..36, 64, 65.
        let validity = Validity::Bits(vec![0x0000_000F_0000_0001, 0b11]);
        assert_eq!(validity.slice(0, 70), validity);

        // Start mid-word: source rows 33..37 → 33, 34, 35 valid, 36 not.
        assert_eq!(validity.slice(33, 4), Validity::Bits(vec![0b0111]));
        // A fully valid slice collapses.
        assert_eq!(validity.slice(32, 4), Validity::AllValid);
        // A fully null slice collapses.
        assert_eq!(validity.slice(4, 10), Validity::AllNull);
        // Slices past the words read as null.
        assert_eq!(validity.slice(128, 3), Validity::AllNull);

        assert_eq!(Validity::AllValid.slice(3, 5), Validity::AllValid);
        assert_eq!(Validity::AllNull.slice(3, 5), Validity::AllNull);
    }

    #[test]
    fn scalar_column_value_projects_into_the_filter_vocabulary() {
        let int32 = ScalarColumn::Int32(TypedColumn::from_options(vec![Some(-3), None]));
        assert_eq!(int32.value(0), Some(LiteralRef::Int(-3)));
        assert_eq!(int32.value(1), None);

        let float32 = ScalarColumn::Float32(TypedColumn::from_options(vec![Some(0.5_f32), None]));
        assert_eq!(float32.value(0), Some(LiteralRef::Float(0.5)));

        let string = ScalarColumn::String(StrColumn::from_options(vec![Some("a".into())]));
        assert_eq!(string.value(0), Some(LiteralRef::Str("a")));
        assert_eq!(string.len(), 1);
        assert!(!string.is_empty());
        assert_eq!(int32.validity(), &Validity::Bits(vec![0b01]));
    }
}
