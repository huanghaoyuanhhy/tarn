//! Dense LSB-first bitsets: the native representation of the TIDX scalar
//! index's postings and NULL/NaN masks (TIDX design §4.5, §7.4).
//!
//! The stored codec is `PLAIN_DENSE_LSB`: a bitmap for `row_count` rows
//! occupies exactly `ceil(row_count / 8)` bytes, bit `row % 8` of byte
//! `row / 8` marks the row, and the unused high bits of the last byte are
//! zero. Empty masks keep their full length; a zero-length bitmap is
//! invalid. This module is the format primitive and the cost model used by
//! the feasibility experiment; the scalar index itself is *not* built by
//! the first release (index build design §15, phase 4).

/// Whether `code`'s last byte carries any bit beyond `used` — the tail of
/// the LSB-first sign-bit layout, which every stored code must keep clear.
/// `used == 0` (a whole number of bytes) accepts any last byte.
pub(crate) fn code_tail_bits_set(code: &[u8], used: u64) -> bool {
    if used == 0 {
        return false;
    }
    let Some(&last) = code.last() else {
        return false;
    };
    let keep = (1u16 << used) - 1;
    (u16::from(last) & !keep) != 0
}

/// Bytes one dense bitmap occupies for `row_count` rows.
#[must_use]
pub fn dense_bitmap_bytes(row_count: u64) -> u64 {
    row_count.div_ceil(8)
}

/// The dense-scalar payload cost for one chunk with `row_count` rows and
/// `stored_terms_per_field` giving each field's stored term count `t_f`:
/// every field costs `(t_f + 2) * ceil(row_count / 8)` bytes for the term
/// postings plus the always-present NULL and NaN masks. High-cardinality
/// fields are *not* bounded by the row count — 8192 rows with one distinct
/// value per row already need 8 MiB of postings (TIDX design §1.5).
///
/// # Errors
/// Overflow while accumulating the per-field cost.
pub fn scalar_bitmap_bytes(
    row_count: u64,
    stored_terms_per_field: impl IntoIterator<Item = u64>,
) -> Result<u64, BitsetError> {
    let per_bitmap = dense_bitmap_bytes(row_count);
    stored_terms_per_field
        .into_iter()
        .try_fold(0u64, |total, terms| {
            total
                .checked_add(
                    terms
                        .checked_add(2)
                        .ok_or(BitsetError::Overflow)?
                        .checked_mul(per_bitmap)
                        .ok_or(BitsetError::Overflow)?,
                )
                .ok_or(BitsetError::Overflow)
        })
}

/// A dense bitset with the format's trailing-zero invariant.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DenseBitset {
    row_count: u64,
    bytes: Vec<u8>,
}

impl DenseBitset {
    /// A zero-filled bitmap for `row_count` rows.
    ///
    /// # Panics
    /// Never directly; a row count whose bitmap cannot be addressed
    /// aborts in the allocator, which no producer can reach through the
    /// format's resource limits.
    #[must_use]
    pub fn new(row_count: u64) -> Self {
        Self {
            // Bitmap lengths come from validated row counts bounded by
            // the chunk format's u32 row_count.
            #[allow(clippy::cast_possible_truncation)]
            bytes: vec![0; dense_bitmap_bytes(row_count) as usize],
            row_count,
        }
    }

    /// Adopt already-encoded bytes.
    ///
    /// # Errors
    /// [`BitsetError::LengthMismatch`] when the byte length is not exactly
    /// `ceil(row_count / 8)`, [`BitsetError::TailBitsSet`] when the last
    /// byte carries bits beyond `row_count`.
    pub fn from_bytes(row_count: u64, bytes: Vec<u8>) -> Result<Self, BitsetError> {
        let expected = dense_bitmap_bytes(row_count);
        if bytes.len() as u64 != expected {
            return Err(BitsetError::LengthMismatch {
                expected,
                actual: bytes.len() as u64,
            });
        }
        let used = row_count % 8;
        if code_tail_bits_set(&bytes, used) {
            return Err(BitsetError::TailBitsSet);
        }
        Ok(Self { row_count, bytes })
    }

    /// The fixed byte length this bitmap occupies on disk.
    #[must_use]
    pub fn stored_len(&self) -> u64 {
        dense_bitmap_bytes(self.row_count)
    }

    /// The row domain the bitmap covers.
    #[must_use]
    pub const fn row_count(&self) -> u64 {
        self.row_count
    }

    /// Mark one row.
    ///
    /// # Panics
    /// Panics when `row >= row_count`, which is a producer bug.
    pub fn set(&mut self, row: u64) {
        assert!(row < self.row_count, "row {row} out of range");
        self.bytes[(row / 8) as usize] |= 1 << (row % 8);
    }

    /// Clear one row.
    ///
    /// # Panics
    /// Panics when `row >= row_count`.
    pub fn clear(&mut self, row: u64) {
        assert!(row < self.row_count, "row {row} out of range");
        self.bytes[(row / 8) as usize] &= !(1 << (row % 8));
    }

    /// Whether the row is marked.
    ///
    /// # Panics
    /// Panics when `row >= row_count`.
    #[must_use]
    pub fn get(&self, row: u64) -> bool {
        assert!(row < self.row_count, "row {row} out of range");
        self.bytes[(row / 8) as usize] & (1 << (row % 8)) != 0
    }

    /// The stored bytes, including the zeroed tail.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// How many rows are marked.
    #[must_use]
    pub fn population(&self) -> u64 {
        self.bytes
            .iter()
            .map(|&byte| u64::from(byte.count_ones()))
            .sum()
    }
}

/// Bitmap length or encoding violations.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum BitsetError {
    #[error("bitmap length {actual} does not match the required {expected} bytes")]
    LengthMismatch { expected: u64, actual: u64 },
    #[error("bitmap's last byte carries bits beyond the row count")]
    TailBitsSet,
    #[error("bitmap accounting overflowed")]
    Overflow,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_lengths_follow_the_row_count() {
        assert_eq!(dense_bitmap_bytes(0), 0);
        assert_eq!(dense_bitmap_bytes(1), 1);
        assert_eq!(dense_bitmap_bytes(8), 1);
        assert_eq!(dense_bitmap_bytes(9), 2);
    }

    #[test]
    fn lsb_first_bit_order() {
        let mut bits = DenseBitset::new(10);
        bits.set(0);
        bits.set(7);
        bits.set(8);
        bits.set(9);
        assert_eq!(bits.as_bytes(), &[0b1000_0001, 0b0000_0011]);
        assert_eq!(bits.population(), 4);
        assert!(bits.get(7));
        assert!(!bits.get(6));
        bits.clear(8);
        assert!(!bits.get(8));
        assert_eq!(bits.population(), 3);
    }

    #[test]
    fn tail_bits_must_stay_clear() {
        let bits = DenseBitset::from_bytes(7, vec![0b1111_0000]).unwrap_err();
        assert_eq!(bits, BitsetError::TailBitsSet);
        assert!(DenseBitset::from_bytes(7, vec![0b0000_1111]).is_ok());
        assert_eq!(
            DenseBitset::from_bytes(7, vec![0, 0]).unwrap_err(),
            BitsetError::LengthMismatch {
                expected: 1,
                actual: 2
            }
        );
    }

    #[test]
    fn empty_masks_keep_their_fixed_length() {
        // A stored empty mask for a chunk of 8 rows still occupies one byte.
        let bits = DenseBitset::new(8);
        assert_eq!(bits.stored_len(), 1);
        assert_eq!(bits.population(), 0);
    }

    #[test]
    fn scalar_bitmap_costs_grow_with_terms() {
        // One field with 3 stored terms: (3 + 2) masks of 1024 bytes.
        assert_eq!(scalar_bitmap_bytes(8192, [3]).unwrap(), 5 * 1024);
        // The design's high-cardinality example: 8192 distinct values.
        assert_eq!(scalar_bitmap_bytes(8192, [8192]).unwrap(), 8194 * 1024);
        // Two high-cardinality fields already exceed 16 MiB of bitmaps.
        assert!(scalar_bitmap_bytes(8192, [8192, 8192]).unwrap() > 16 * 1024 * 1024);
        // Overflow is reported, not wrapped.
        assert_eq!(
            scalar_bitmap_bytes(8192, [u64::MAX]).unwrap_err(),
            BitsetError::Overflow
        );
    }
}
