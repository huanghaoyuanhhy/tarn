//! The `RowBatch` vocabulary — Tarn's analog of `DuckDB`'s `DataChunk`. A
//! batch is one row-group slice: the vector column as flat `f32` values with
//! per-row offsets and validity, plus the scalar filter columns as typed
//! arrays. Filter evaluation composes a row mask (a `u64` bitset, the analog
//! of `DuckDB`'s selection vectors) and compacts it to a [`Selection`] that
//! drives gathering rows' vector slices for the distance kernel.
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
/// has `row_count + 1` entries (prefix sums); `validity` has one entry per
/// row — `false` for null or unusable vectors, which never reach the kernel.
#[derive(Debug, Default)]
pub struct VectorColumn {
    pub offsets: Vec<usize>,
    pub values: Vec<f32>,
    pub validity: Vec<bool>,
}

impl VectorColumn {
    /// The usable dimension of the first valid vector, if any.
    #[must_use]
    pub fn first_valid_dimension(&self) -> Option<usize> {
        self.validity
            .iter()
            .position(|valid| *valid)
            .map(|row| self.offsets[row + 1] - self.offsets[row])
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
        self.validity.len()
    }
}

/// One scalar column as a typed array with explicit nullability.
#[derive(Debug)]
pub enum ScalarColumn {
    Bool(Vec<Option<bool>>),
    Int32(Vec<Option<i32>>),
    Int64(Vec<Option<i64>>),
    Float32(Vec<Option<f32>>),
    Float64(Vec<Option<f64>>),
    String(Vec<Option<String>>),
}

impl ScalarColumn {
    /// The number of rows in the column.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Bool(values) => values.len(),
            Self::Int32(values) => values.len(),
            Self::Int64(values) => values.len(),
            Self::Float32(values) => values.len(),
            Self::Float64(values) => values.len(),
            Self::String(values) => values.len(),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The value of a row, projected onto the filter vocabulary; `None` for
    /// out-of-range rows.
    #[must_use]
    pub fn value(&self, row: usize) -> Option<LiteralRef<'_>> {
        match self {
            Self::Bool(values) => values.get(row).copied().flatten().map(LiteralRef::Bool),
            Self::Int32(values) => values
                .get(row)
                .copied()
                .flatten()
                .map(|v| LiteralRef::Int(i64::from(v))),
            Self::Int64(values) => values.get(row).copied().flatten().map(LiteralRef::Int),
            Self::Float32(values) => values
                .get(row)
                .copied()
                .flatten()
                .map(|v| LiteralRef::Float(f64::from(v))),
            Self::Float64(values) => values.get(row).copied().flatten().map(LiteralRef::Float),
            Self::String(values) => values
                .get(row)
                .and_then(Option::as_deref)
                .map(LiteralRef::Str),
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

/// A per-batch row mask as a `u64` bitset.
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

    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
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
        // Clear the padding bits of the last word.
        if let Some(last) = words.last_mut() {
            let used = self.rows % 64;
            if used != 0 {
                *last &= (1 << used) - 1;
            }
        }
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
            validity: vec![true, false, true],
        };
        assert_eq!(vector.slice(0), &[1.0, 2.0]);
        assert_eq!(vector.slice(1), &[] as &[f32]);
        assert_eq!(vector.slice(2), &[3.0, 4.0, 5.0]);
        assert_eq!(vector.first_valid_dimension(), Some(2));
    }
}
