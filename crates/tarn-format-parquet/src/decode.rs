//! Column-chunk decoding: fetched bytes → typed values → `ScalarColumn`,
//! `VectorColumn` and JSON projection values.
//!
//! Chunks are decoded through a `ChunkReader` that translates file-absolute
//! offsets into the fetched byte range, so the `parquet` crate's typed column
//! readers work on a single chunk without the whole file. Dictionary/RLE
//! encodings and page decompression are the typed readers' job.
//!
//! `list<float32>` walks the standard 3-level LIST structure from def/rep
//! levels (search design §4.3): every `rep == 0` starts a row, including null
//! and empty-list markers. Entries below the max definition level make the
//! row's vector unusable (excluded from scoring). The decoder rejects invalid
//! level combinations, unterminated rows and unconsumed values rather than
//! synthesizing missing rows. Legacy 2-level lists are rejected.

use std::sync::Arc;

use bytes::{Buf, Bytes};
use parquet::basic::{Encoding, Type as PhysicalType};
use parquet::column::page::{Page, PageReader};
use parquet::data_type::{ByteArray, DataType};
use parquet::decoding::{Decoder, DictDecoder, PlainDecoder, get_decoder};
use parquet::file::metadata::{ColumnChunkMetaData, ParquetOffsetIndex, RowGroupMetaData};
use parquet::file::page_index::offset_index::{OffsetIndexMetaData, PageLocation};
use parquet::file::reader::{ChunkReader, Length};
use parquet::file::serialized_reader::SerializedPageReader;
use parquet::schema::types::ColumnDescPtr;
use parquet::util::bit_util::num_required_bits;
use serde_json::Value;
use tarn_core::schema::{DataType as DomainDataType, Field};
use tarn_query::batch::{ScalarColumn, StrColumn, TypedColumn, Validity, VectorColumn};
use tarn_query::error::ScanError;

use crate::{ColumnIndex, ParquetFileScanner, row_count};

/// A fetched column chunk masquerading as a whole file: file-absolute reads
/// translate into the chunk's local bytes, so `SerializedPageReader` works on
/// exactly the bytes the pump paid for.
struct ChunkBytes {
    data: Bytes,
    file_offset: u64,
}

impl Length for ChunkBytes {
    fn len(&self) -> u64 {
        u64::try_from(self.data.len()).unwrap_or(u64::MAX)
    }
}

impl ChunkReader for ChunkBytes {
    type T = bytes::buf::Reader<Bytes>;

    fn get_read(&self, start: u64) -> parquet::errors::Result<Self::T> {
        let local = self.local(start, "get_read")?;
        Ok(self.data.slice(local..).reader())
    }

    fn get_bytes(&self, start: u64, length: usize) -> parquet::errors::Result<Bytes> {
        let local = self.local(start, "get_bytes")?;
        let end = local
            .checked_add(length)
            .ok_or_else(|| parquet::errors::ParquetError::EOF("chunk read overflow".into()))?;
        if end > self.data.len() {
            return Err(parquet::errors::ParquetError::EOF(format!(
                "chunk read [{local}, {end}) exceeds fetched bytes {}",
                self.data.len()
            )));
        }
        Ok(self.data.slice(local..end))
    }
}

impl ChunkBytes {
    fn local(&self, start: u64, op: &str) -> parquet::errors::Result<usize> {
        start
            .checked_sub(self.file_offset)
            .and_then(|offset| usize::try_from(offset).ok())
            .filter(|offset| *offset <= self.data.len())
            .ok_or_else(|| {
                parquet::errors::ParquetError::EOF(format!(
                    "{op} offset {start} outside fetched chunk at {}",
                    self.file_offset
                ))
            })
    }
}

struct DecodedChunk<T: DataType> {
    defs: Vec<i16>,
    reps: Vec<i16>,
    values: Vec<T::T>,
}

impl<T: DataType> Default for DecodedChunk<T> {
    fn default() -> Self {
        Self {
            defs: Vec::new(),
            reps: Vec::new(),
            values: Vec::new(),
        }
    }
}

impl<T: DataType> DecodedChunk<T> {
    /// Empty the three buffers but keep their allocations: one scanner
    /// decodes row group after row group with the same scratch, and a decode
    /// that failed must not leak entries into the next one.
    fn clear(&mut self) {
        self.defs.clear();
        self.reps.clear();
        self.values.clear();
    }

    /// Reserve the chunk's declared counts before its first page. Page
    /// decoding appends through `resize`, which without a reservation grows
    /// geometrically: every growth copies the levels and values decoded so
    /// far. The fallible form keeps an out-of-budget declaration (or an
    /// allocator refusal) a scan error instead of an abort.
    fn try_reserve_exact(
        &mut self,
        levels: usize,
        values: usize,
    ) -> Result<(), std::collections::TryReserveError> {
        self.defs.try_reserve_exact(levels)?;
        self.reps.try_reserve_exact(levels)?;
        self.values.try_reserve_exact(values)?;
        Ok(())
    }
}

/// Scratch owned by one file scanner. Levels stay here between row groups;
/// vector buffers travel with each batch and return after scoring completes.
#[derive(Default)]
pub(super) struct VectorDecodeBuffers {
    decoded: DecodedChunk<parquet::data_type::FloatType>,
    offsets: Vec<usize>,
    words: Vec<u64>,
}

impl VectorDecodeBuffers {
    pub(super) fn recycle(&mut self, mut vector: VectorColumn) {
        vector.values.clear();
        self.decoded.values = vector.values;
        self.offsets = vector.offsets;
        if let Validity::Bits(words) = vector.validity {
            self.words = words;
        }
    }
}

fn read_vlq(data: &[u8], cursor: &mut usize) -> Option<u64> {
    let mut value = 0_u64;
    let mut shift = 0_u32;
    for _ in 0..10 {
        let byte = *data.get(*cursor)?;
        *cursor += 1;
        value |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Some(value);
        }
        shift += 7;
    }
    None
}

/// A level stream's counts, extracted while decoding so callers never re-walk
/// the levels: `at_max` is the entries at the maximum level (the page's
/// physical values) and `zeros` the zero entries (V2's row starts).
#[derive(Clone, Copy)]
struct LevelCounts {
    at_max: usize,
    zeros: usize,
}

/// Decode one level stream, validating run structure, per-value bounds and
/// the page's declared count in the same pass that fills `levels`. The
/// upstream decoder cannot fuse these: `RleDecoder` walks runs without count
/// or bound checks, which forced a separate byte-level validation pass and a
/// post-decode bounds sweep over every level.
fn decode_levels(
    encoding: Encoding,
    bytes: &[u8],
    count: usize,
    max_level: i16,
    levels: &mut Vec<i16>,
) -> parquet::errors::Result<LevelCounts> {
    let width = num_required_bits(u64::try_from(max_level)?);
    let start = levels.len();
    let end = start
        .checked_add(count)
        .ok_or_else(|| parquet::errors::ParquetError::General("level count overflow".into()))?;
    levels.resize(end, 0);
    let slice = &mut levels[start..end];
    match encoding {
        Encoding::RLE => decode_rle_runs(bytes, count, width, max_level, slice),
        #[allow(deprecated)]
        Encoding::BIT_PACKED => decode_bit_packed_levels(bytes, count, width, max_level, slice),
        _ => Err(parquet::errors::ParquetError::General(format!(
            "invalid level encoding {encoding}"
        ))),
    }
}

/// The hybrid RLE level encoding: a sequence of runs, each either one value
/// repeated (header even) or eight-value bit-packed groups (header odd). Run
/// arithmetic keeps the strict rules the standalone validator enforced: RLE
/// runs may not overshoot the declared count, bit-packed padding may
/// overshoot by fewer than eight values only as the final run, and the
/// stream must cover the declaration.
fn decode_rle_runs(
    bytes: &[u8],
    count: usize,
    width: u8,
    max_level: i16,
    out: &mut [i16],
) -> parquet::errors::Result<LevelCounts> {
    let mut cursor = 0usize;
    let mut declared = 0usize;
    let mut counts = LevelCounts {
        at_max: 0,
        zeros: 0,
    };
    let max = u64::try_from(max_level)?;
    let value_width = usize::from(width).div_ceil(8);
    while cursor < bytes.len() {
        let Some(header) = read_vlq(bytes, &mut cursor) else {
            return Err(parquet::errors::ParquetError::General(
                "truncated level run header".into(),
            ));
        };
        if header == 0 {
            break;
        }
        if header & 1 == 0 {
            let run = usize::try_from(header >> 1)?;
            let end = cursor
                .checked_add(value_width)
                .filter(|end| *end <= bytes.len())
                .ok_or_else(|| {
                    parquet::errors::ParquetError::General("truncated RLE level run".into())
                })?;
            let mut value = 0_u64;
            for (index, &byte) in bytes[cursor..end].iter().enumerate() {
                value |= u64::from(byte) << (8 * index);
            }
            cursor = end;
            if value > max {
                return Err(parquet::errors::ParquetError::General(format!(
                    "level {value} exceeds maximum {max_level}"
                )));
            }
            if declared.saturating_add(run) > count {
                return Err(parquet::errors::ParquetError::General(
                    "RLE level run exceeds the page declaration".into(),
                ));
            }
            let value = i16::try_from(value).expect("level below max fits i16");
            out[declared..declared + run].fill(value);
            if value == max_level {
                counts.at_max += run;
            }
            if value == 0 {
                counts.zeros += run;
            }
            declared += run;
        } else {
            let groups = usize::try_from(header >> 1)?;
            if groups == 0 {
                return Err(parquet::errors::ParquetError::General(
                    "empty bit-packed level run".into(),
                ));
            }
            let values = groups.checked_mul(8).ok_or_else(|| {
                parquet::errors::ParquetError::General("level run count overflow".into())
            })?;
            let run_bytes = groups.checked_mul(usize::from(width)).ok_or_else(|| {
                parquet::errors::ParquetError::General("level run length overflow".into())
            })?;
            let end = cursor
                .checked_add(run_bytes)
                .filter(|end| *end <= bytes.len())
                .ok_or_else(|| {
                    parquet::errors::ParquetError::General("truncated bit-packed level run".into())
                })?;
            let total = declared.saturating_add(values);
            if total > count {
                // A final bit-packed group is padded to eight values. There
                // can be no later run after such padding, and the padding
                // bits are unspecified — never written, never checked.
                if total > count.saturating_add(7) || end != bytes.len() {
                    return Err(parquet::errors::ParquetError::General(
                        "bit-packed level run exceeds the page declaration".into(),
                    ));
                }
            }
            let writable = values.min(count - declared);
            decode_bit_packed_values(
                bytes,
                cursor,
                writable,
                width,
                max_level,
                &mut out[declared..],
                &mut counts,
            )?;
            cursor = end;
            declared += values;
        }
    }
    if declared < count || declared > count.saturating_add(7) {
        return Err(parquet::errors::ParquetError::General(format!(
            "level runs contain {declared} values, page declares {count}"
        )));
    }
    Ok(counts)
}

/// One LSB-first bit-packed value of `width` bits starting at bit `bit` past
/// `base`. The run's bytes are bounds-checked before this runs, so the
/// value's bits stay in range; the load zero-pads past the slice end and the
/// mask drops the padding. The mask bounds the value to `width` ≤ 15 bits,
/// far inside `i16`. Only the `width > 8` fallback of
/// [`decode_bit_packed_values`] uses this — common widths decode a whole
/// group per load.
#[allow(clippy::cast_possible_truncation)]
fn unpack_bits(bytes: &[u8], base: usize, bit: usize, width: u8) -> i16 {
    let mut buf = [0_u8; 8];
    let at = base + bit / 8;
    let take = (bytes.len() - at).min(8);
    buf[..take].copy_from_slice(&bytes[at..at + take]);
    let mask = (1_u64 << width) - 1;
    let shift = u32::try_from(bit % 8).expect("bit offset fits u32");
    ((u64::from_le_bytes(buf) >> shift) & mask) as i16
}

/// Up to eight bytes as a little-endian word, clamped at the slice end so a
/// final partial group zero-pads; only masked-off padding bits read there.
fn load_le(bytes: &[u8], at: usize, take: usize) -> u64 {
    let mut buf = [0_u8; 8];
    buf[..take.min(bytes.len() - at)].copy_from_slice(&bytes[at..at + take.min(bytes.len() - at)]);
    u64::from_le_bytes(buf)
}

/// Decode `writable` LSB-first bit-packed values starting at byte `at` of
/// `bytes`, writing to `out` from its front: one load per eight-value group
/// for the widths a level stream can carry (`width ≤ 8`, where each group
/// occupies exactly `width` bytes and starts byte-aligned), per-value
/// unpacking past that. Every value's bound is checked and the at-max and
/// zero counts accumulate into `counts`.
#[allow(clippy::cast_possible_truncation)] // masked values fit i16; slot shifts fit u32
fn decode_bit_packed_values(
    bytes: &[u8],
    at: usize,
    writable: usize,
    width: u8,
    max_level: i16,
    out: &mut [i16],
    counts: &mut LevelCounts,
) -> parquet::errors::Result<()> {
    let group_width = usize::from(width);
    if width <= 8 {
        let mask = (1_u64 << width) - 1;
        let shift = u32::from(width);
        let mut word = 0_u64;
        for (index, slot) in out.iter_mut().take(writable).enumerate() {
            let offset = index % 8;
            if offset == 0 {
                word = load_le(bytes, at + (index / 8) * group_width, group_width);
            }
            let value = ((word >> (offset as u32 * shift)) & mask) as i16;
            if value > max_level {
                return Err(parquet::errors::ParquetError::General(format!(
                    "level {value} exceeds maximum {max_level}"
                )));
            }
            *slot = value;
            counts.at_max += usize::from(value == max_level);
            counts.zeros += usize::from(value == 0);
        }
    } else {
        let mut bit = 0usize;
        for slot in out.iter_mut().take(writable) {
            let value = unpack_bits(bytes, at, bit, width);
            if value > max_level {
                return Err(parquet::errors::ParquetError::General(format!(
                    "level {value} exceeds maximum {max_level}"
                )));
            }
            *slot = value;
            counts.at_max += usize::from(value == max_level);
            counts.zeros += usize::from(value == 0);
            bit += usize::from(width);
        }
    }
    Ok(())
}

/// The deprecated whole-stream bit-packed level encoding: raw LSB-first
/// values back to back, sized exactly by the declared count.
fn decode_bit_packed_levels(
    bytes: &[u8],
    count: usize,
    width: u8,
    max_level: i16,
    out: &mut [i16],
) -> parquet::errors::Result<LevelCounts> {
    let expected = count
        .checked_mul(usize::from(width))
        .ok_or_else(|| parquet::errors::ParquetError::General("level byte length overflow".into()))?
        .div_ceil(8);
    if bytes.len() != expected {
        return Err(parquet::errors::ParquetError::General(format!(
            "bit-packed levels occupy {} bytes, expected {expected}",
            bytes.len()
        )));
    }
    let mut counts = LevelCounts {
        at_max: 0,
        zeros: 0,
    };
    decode_bit_packed_values(bytes, 0, count, width, max_level, out, &mut counts)?;
    Ok(counts)
}

/// Locate the three buffers in a V1 page without interpreting the values.
fn v1_buffers(
    buf: &Bytes,
    rep_encoding: Encoding,
    def_encoding: Encoding,
    descr: &ColumnDescPtr,
    count: usize,
) -> parquet::errors::Result<(Bytes, Bytes, Bytes)> {
    let mut offset = 0usize;
    let mut rep = Bytes::new();
    let mut def = Bytes::new();
    for (max, encoding, output) in [
        (descr.max_rep_level(), rep_encoding, &mut rep),
        (descr.max_def_level(), def_encoding, &mut def),
    ] {
        if max == 0 {
            continue;
        }
        let size = match encoding {
            Encoding::RLE => {
                let end = offset
                    .checked_add(4)
                    .filter(|end| *end <= buf.len())
                    .ok_or_else(|| {
                        parquet::errors::ParquetError::General("missing level length".into())
                    })?;
                let len =
                    u32::from_le_bytes(buf[offset..end].try_into().expect("four-byte length"));
                offset = end;
                usize::try_from(len)?
            }
            #[allow(deprecated)]
            Encoding::BIT_PACKED => count
                .saturating_mul(usize::from(num_required_bits(u64::try_from(max)?)))
                .div_ceil(8),
            _ => {
                return Err(parquet::errors::ParquetError::General(
                    "invalid level encoding".into(),
                ));
            }
        };
        let end = offset
            .checked_add(size)
            .filter(|end| *end <= buf.len())
            .ok_or_else(|| {
                parquet::errors::ParquetError::General("level bytes truncated".into())
            })?;
        *output = buf.slice(offset..end);
        offset = end;
    }
    Ok((rep, def, buf.slice(offset..)))
}

fn decode_values<T: DataType>(
    descr: &ColumnDescPtr,
    dictionary: Option<&(Bytes, usize)>,
    encoding: Encoding,
    data: &Bytes,
    expected: usize,
    values: &mut Vec<T::T>,
) -> parquet::errors::Result<()> {
    let mut decoder: Box<dyn Decoder<T>> = if matches!(
        encoding,
        Encoding::PLAIN_DICTIONARY | Encoding::RLE_DICTIONARY
    ) {
        let (bytes, count) = dictionary.ok_or_else(|| {
            parquet::errors::ParquetError::General("dictionary page missing".into())
        })?;
        let mut plain = PlainDecoder::<T>::new(descr.type_length());
        plain.set_data(bytes.clone(), *count)?;
        let mut decoder = DictDecoder::<T>::new();
        decoder.set_dict(Box::new(plain))?;
        Box::new(decoder)
    } else {
        get_decoder::<T>(descr.clone(), encoding)?
    };
    decoder.set_data(data.clone(), expected)?;
    let start = values.len();
    let end = start
        .checked_add(expected)
        .ok_or_else(|| parquet::errors::ParquetError::General("value count overflow".into()))?;
    values.resize(end, T::T::default());
    let read = decoder.get(&mut values[start..])?;
    if read != expected {
        return Err(parquet::errors::ParquetError::General(format!(
            "decoded {read} of {expected} values"
        )));
    }
    // Plain numeric/fixed-width values have an exact byte count. For byte
    // arrays, walk each length-prefixed value; `values_left` is a capacity,
    // not a cursor in the upstream plain decoder.
    if encoding == Encoding::PLAIN {
        let consumed = match descr.physical_type() {
            PhysicalType::BYTE_ARRAY => {
                let mut cursor = 0usize;
                for _ in 0..expected {
                    let Some(raw) = data.get(cursor..cursor.saturating_add(4)) else {
                        return Err(parquet::errors::ParquetError::General(
                            "truncated byte array length".into(),
                        ));
                    };
                    let len = usize::try_from(u32::from_le_bytes(
                        raw.try_into().expect("four-byte byte array length"),
                    ))?;
                    cursor = cursor
                        .checked_add(4)
                        .and_then(|offset| offset.checked_add(len))
                        .ok_or_else(|| {
                            parquet::errors::ParquetError::General(
                                "byte array length overflow".into(),
                            )
                        })?;
                }
                cursor
            }
            PhysicalType::FIXED_LEN_BYTE_ARRAY => expected
                .checked_mul(usize::try_from(descr.type_length())?)
                .ok_or_else(|| {
                    parquet::errors::ParquetError::General(
                        "fixed byte array length overflow".into(),
                    )
                })?,
            PhysicalType::BOOLEAN => expected.div_ceil(8),
            _ => expected.checked_mul(T::get_type_size()).ok_or_else(|| {
                parquet::errors::ParquetError::General("plain value length overflow".into())
            })?,
        };
        if consumed != data.len() {
            return Err(parquet::errors::ParquetError::General(format!(
                "plain values consume {consumed} of {} bytes",
                data.len()
            )));
        }
    }
    Ok(())
}

fn decode_page_levels<T: DataType>(
    descr: &ColumnDescPtr,
    count: usize,
    rep_encoding: Encoding,
    def_encoding: Encoding,
    rep: &Bytes,
    def: &Bytes,
    decoded: &mut DecodedChunk<T>,
) -> parquet::errors::Result<(std::ops::Range<usize>, LevelCounts, LevelCounts)> {
    let start = decoded.defs.len();
    let end = start
        .checked_add(count)
        .ok_or_else(|| parquet::errors::ParquetError::General("level count overflow".into()))?;
    let def_counts = if descr.max_def_level() > 0 {
        decode_levels(
            def_encoding,
            def,
            count,
            descr.max_def_level(),
            &mut decoded.defs,
        )?
    } else {
        // A required column has no definition stream: every entry holds a
        // value at the (zero) maximum, and every entry is a row start.
        decoded.defs.resize(end, 0);
        LevelCounts {
            at_max: count,
            zeros: count,
        }
    };
    let rep_counts = if descr.max_rep_level() > 0 {
        decode_levels(
            rep_encoding,
            rep,
            count,
            descr.max_rep_level(),
            &mut decoded.reps,
        )?
    } else {
        decoded.reps.resize(end, 0);
        LevelCounts {
            at_max: 0,
            zeros: count,
        }
    };
    Ok((start..end, def_counts, rep_counts))
}

struct V1Page {
    buf: Bytes,
    num_values: u32,
    encoding: Encoding,
    def_encoding: Encoding,
    rep_encoding: Encoding,
}

struct V2Page {
    buf: Bytes,
    num_values: u32,
    encoding: Encoding,
    num_nulls: u32,
    num_rows: u32,
    def_len: u32,
    rep_len: u32,
}

fn decode_v1<T: DataType>(
    descr: &ColumnDescPtr,
    dictionary: Option<&(Bytes, usize)>,
    page: V1Page,
    decoded: &mut DecodedChunk<T>,
) -> parquet::errors::Result<()> {
    let V1Page {
        buf,
        num_values,
        encoding,
        def_encoding,
        rep_encoding,
    } = page;
    let count = usize::try_from(num_values)?;
    let (rep, def, data) = v1_buffers(&buf, rep_encoding, def_encoding, descr, count)?;
    let (_range, def_counts, _rep_counts) = decode_page_levels(
        descr,
        count,
        rep_encoding,
        def_encoding,
        &rep,
        &def,
        decoded,
    )?;
    decode_values::<T>(
        descr,
        dictionary,
        encoding,
        &data,
        def_counts.at_max,
        &mut decoded.values,
    )
}

fn decode_v2<T: DataType>(
    descr: &ColumnDescPtr,
    dictionary: Option<&(Bytes, usize)>,
    page: V2Page,
    decoded: &mut DecodedChunk<T>,
) -> parquet::errors::Result<()> {
    let V2Page {
        buf,
        num_values,
        encoding,
        num_nulls,
        num_rows,
        def_len,
        rep_len,
    } = page;
    let count = usize::try_from(num_values)?;
    let rep_len = usize::try_from(rep_len)?;
    let def_len = usize::try_from(def_len)?;
    let value_start = rep_len
        .checked_add(def_len)
        .filter(|end| *end <= buf.len())
        .ok_or_else(|| {
            parquet::errors::ParquetError::General("level lengths exceed its page".into())
        })?;
    let (range, def_counts, rep_counts) = decode_page_levels(
        descr,
        count,
        Encoding::RLE,
        Encoding::RLE,
        &buf.slice(..rep_len),
        &buf.slice(rep_len..value_start),
        decoded,
    )?;
    let page_rows = usize::try_from(num_rows)?;
    // V2 pages start at record boundaries. A continuation here would shift
    // the row count without declaring a new row.
    if rep_counts.zeros != page_rows || decoded.reps[range].first().is_some_and(|rep| *rep != 0) {
        return Err(parquet::errors::ParquetError::General(format!(
            "V2 page has {} row starts, header declares {page_rows}",
            rep_counts.zeros
        )));
    }
    decode_values::<T>(
        descr,
        dictionary,
        encoding,
        &buf.slice(value_start..),
        def_counts.at_max,
        &mut decoded.values,
    )?;
    if usize::try_from(num_nulls)? != count.saturating_sub(def_counts.at_max) {
        return Err(parquet::errors::ParquetError::General(
            "V2 page null count does not match definition levels".into(),
        ));
    }
    Ok(())
}

fn decode_dictionary<T: DataType>(
    descr: &ColumnDescPtr,
    dictionary: &mut Option<(Bytes, usize)>,
    buf: Bytes,
    num_values: u32,
) -> parquet::errors::Result<()> {
    let count = usize::try_from(num_values)?;
    let mut plain = PlainDecoder::<T>::new(descr.type_length());
    plain.set_data(buf.clone(), count)?;
    let mut values = vec![T::T::default(); count];
    plain.get(&mut values)?;
    if plain.values_left() != 0 {
        return Err(parquet::errors::ParquetError::General(format!(
            "dictionary has {} trailing values",
            plain.values_left()
        )));
    }
    if dictionary.replace((buf, count)).is_some() {
        return Err(parquet::errors::ParquetError::General(
            "multiple dictionary pages".into(),
        ));
    }
    Ok(())
}

/// Which pages of a chunk `read_records` decodes: every page (the whole-chunk
/// contract) or the span the offset index selected for a row subset.
pub(super) enum Pages {
    All,
    Span {
        /// Page locations handed to the page reader: the full list when the
        /// chunk carries a dictionary page (the reader synthesizes it from
        /// the gap between the chunk start and the first data page), else
        /// exactly the selected pages.
        locations: Vec<PageLocation>,
        /// Whether the reader will yield a dictionary page first.
        dictionary: bool,
        /// Data pages ahead of the first selected one, dropped without
        /// reading their bytes (they may still sit inside the fetched
        /// window).
        skip: usize,
        /// Data pages to decode.
        take: usize,
    },
}

/// Consume the pages a dictionary-carrying chunk places ahead of the
/// selected span: decode the synthesized dictionary page, then drop the data
/// pages before the first selected one without reading their bytes.
fn consume_span_prefix<T: DataType>(
    pages: &mut SerializedPageReader<ChunkBytes>,
    dictionary: &mut Option<(Bytes, usize)>,
    descr: &ColumnDescPtr,
    name: &str,
    skip: usize,
) -> parquet::errors::Result<()> {
    match pages.get_next_page()? {
        Some(Page::DictionaryPage {
            buf, num_values, ..
        }) => decode_dictionary::<T>(descr, dictionary, buf, num_values)?,
        _ => {
            return Err(parquet::errors::ParquetError::General(format!(
                "column `{name}` offset index window expects a dictionary page"
            )));
        }
    }
    for _ in 0..skip {
        pages.skip_next_page()?;
    }
    Ok(())
}

/// Reserve the chunk's declared level and value counts before its first page.
/// `num_values` bounds both buffers: every page contributes one level per
/// declared value, and a physical value needs a level at `max_def`. A span's
/// synthetic meta carries the span's rows instead of the chunk's total, so
/// late projection reserves only what it will decode.
fn reserve_declared<T: DataType>(
    key: &str,
    name: &str,
    declared_values: i64,
    decoded: &mut DecodedChunk<T>,
) -> Result<(), ScanError> {
    let levels = usize::try_from(declared_values).map_err(|_| ScanError::Corrupt {
        key: key.to_owned(),
        detail: format!("column `{name}` has a negative level count"),
    })?;
    decoded
        .try_reserve_exact(levels, levels)
        .map_err(|err| ScanError::Corrupt {
            key: key.to_owned(),
            detail: format!(
                "column `{name}` declares {levels} levels that cannot be buffered: {err}"
            ),
        })
}

/// Decode the selected pages before aligning rows. `read_records` may stop at
/// a footer row boundary and leave the rest of a malformed page unread;
/// walking pages directly ensures every declared level and physical value is
/// checked — for a page span, that contract holds over the span's declared
/// count.
#[allow(
    clippy::too_many_arguments,
    // Every parameter carries one decode concern; grouping them would only
    // relocate the count.
)]
fn read_records<T: DataType>(
    key: &str,
    name: &str,
    chunk: Bytes,
    chunk_offset: u64,
    meta: &ColumnChunkMetaData,
    num_rows: usize,
    selection: Pages,
    decoded: &mut DecodedChunk<T>,
) -> Result<(), ScanError> {
    // Retain capacities while making every decode independent of the previous
    // row group's values, including after a failed decode.
    decoded.clear();
    let corrupt = |detail: String| ScanError::Corrupt {
        key: key.to_owned(),
        detail,
    };
    reserve_declared(key, name, meta.num_values(), decoded)?;
    let (locations, span) = match selection {
        Pages::All => (None, None),
        Pages::Span {
            locations,
            dictionary,
            skip,
            take,
        } => (Some(locations), Some((dictionary, skip, take))),
    };
    let reader = Arc::new(ChunkBytes {
        data: chunk,
        file_offset: chunk_offset,
    });
    let descr = meta.column_descr_ptr();
    let mut pages = SerializedPageReader::new(reader, meta, num_rows, locations)
        .map_err(|err| corrupt(format!("page reader: {err}")))?;
    let mut dictionary = None;
    if let Some((true, skip, _)) = span {
        // The window starts at the chunk start, so the reader synthesizes
        // the real dictionary page ahead of the selected data pages: decode
        // it, then drop the data pages ahead of the first selected one
        // without reading their bytes.
        consume_span_prefix::<T>(&mut pages, &mut dictionary, &descr, name, skip)
            .map_err(|err| corrupt(format!("column `{name}` page span: {err}")))?;
    }
    let mut remaining = span.map(|(_, _, take)| take);
    while remaining.is_none_or(|left| left > 0) {
        let Some(page) = pages
            .get_next_page()
            .map_err(|err| corrupt(format!("column `{name}` page decode: {err}")))?
        else {
            break;
        };
        if let Some(left) = remaining.as_mut() {
            *left -= 1;
        }
        match page {
            Page::DictionaryPage {
                buf, num_values, ..
            } => decode_dictionary::<T>(&descr, &mut dictionary, buf, num_values),
            Page::DataPage {
                buf,
                num_values,
                encoding,
                def_level_encoding,
                rep_level_encoding,
                ..
            } => decode_v1::<T>(
                &descr,
                dictionary.as_ref(),
                V1Page {
                    buf,
                    num_values,
                    encoding,
                    def_encoding: def_level_encoding,
                    rep_encoding: rep_level_encoding,
                },
                decoded,
            ),
            Page::DataPageV2 {
                buf,
                num_values,
                encoding,
                num_nulls,
                num_rows,
                def_levels_byte_len,
                rep_levels_byte_len,
                ..
            } => decode_v2::<T>(
                &descr,
                dictionary.as_ref(),
                V2Page {
                    buf,
                    num_values,
                    encoding,
                    num_nulls,
                    num_rows,
                    def_len: def_levels_byte_len,
                    rep_len: rep_levels_byte_len,
                },
                decoded,
            ),
        }
        .map_err(|err| corrupt(format!("column `{name}` decode: {err}")))?;
    }
    validate_level_count(
        key,
        name,
        &descr,
        decoded.reps.len(),
        meta.num_values(),
        num_rows,
    )
}

/// The decoded levels must match the declared count exactly: the whole
/// chunk's footer value count, or — for an offset-index span — the page
/// span's rows. Required columns (no repetition levels) carry exactly one
/// level per row.
fn validate_level_count(
    key: &str,
    name: &str,
    descr: &ColumnDescPtr,
    decoded_levels: usize,
    declared_values: i64,
    num_rows: usize,
) -> Result<(), ScanError> {
    let declared = usize::try_from(declared_values).map_err(|_| ScanError::Corrupt {
        key: key.to_owned(),
        detail: format!("column `{name}` has a negative level count"),
    })?;
    if decoded_levels != declared {
        return Err(ScanError::Corrupt {
            key: key.to_owned(),
            detail: format!(
                "column `{name}` has {decoded_levels} levels, footer declares {declared}"
            ),
        });
    }
    if descr.max_rep_level() == 0 && decoded_levels != num_rows {
        return Err(ScanError::Corrupt {
            key: key.to_owned(),
            detail: format!("column `{name}` has {decoded_levels} rows, expected {num_rows}"),
        });
    }
    Ok(())
}

/// Align a decoded values buffer with rows: rows at the max definition level
/// consume values in order; null rows consume nothing and take the element
/// default (safe to read, never meaningful — validity is the null signal).
/// Required columns (no def levels) move the decoded buffer wholesale; a
/// nullable column without nulls does too; with nulls the buffer is reused in
/// place by walking rows from the end, where each row's value sits at or
/// before its final position, so later rows have already moved out of the way.
fn align_typed<T: Copy + Default>(
    key: &str,
    name: &str,
    defs: Option<&[i16]>,
    max_def: i16,
    mut values: Vec<T>,
    num_rows: usize,
) -> Result<TypedColumn<T>, ScanError> {
    let corrupt = |detail: String| ScanError::Corrupt {
        key: key.to_owned(),
        detail,
    };
    let Some(defs) = defs else {
        if values.len() != num_rows {
            return Err(corrupt(format!(
                "column `{name}` has {} values, expected {num_rows}",
                values.len()
            )));
        }
        return Ok(TypedColumn {
            values,
            validity: Validity::AllValid,
        });
    };
    if defs.len() != num_rows {
        return Err(corrupt(format!(
            "column `{name}` has {} definition levels, expected {num_rows}",
            defs.len()
        )));
    }
    // Validate every level up front and count the values the rows must
    // consume, so a level or value count mismatch fails before any buffer
    // surgery.
    let mut non_null = 0usize;
    for def in defs {
        match *def {
            def if def == max_def => non_null += 1,
            def if (0..max_def).contains(&def) => {}
            def => {
                return Err(corrupt(format!(
                    "column `{name}` has definition level {def}, expected 0..={max_def}"
                )));
            }
        }
    }
    if non_null != values.len() {
        return Err(corrupt(format!(
            "column `{name}` consumed {non_null} of {} values",
            values.len()
        )));
    }
    if non_null == 0 {
        return Ok(TypedColumn {
            values: vec![T::default(); num_rows],
            validity: Validity::AllNull,
        });
    }
    if non_null == num_rows {
        return Ok(TypedColumn {
            values,
            validity: Validity::AllValid,
        });
    }
    values.resize(num_rows, T::default());
    let mut words = vec![0_u64; num_rows.div_ceil(64)];
    let mut cursor = non_null;
    for (row, def) in defs.iter().enumerate().rev() {
        if *def == max_def {
            cursor -= 1;
            values[row] = values[cursor];
            words[row / 64] |= 1 << (row % 64);
        } else {
            values[row] = T::default();
        }
    }
    debug_assert_eq!(cursor, 0);
    Ok(TypedColumn {
        values,
        validity: Validity::Bits(words),
    })
}

/// Append one decoded string value to the arena after validating its UTF-8.
fn append_string(
    data: &mut Vec<u8>,
    value: &ByteArray,
    key: &str,
    name: &str,
) -> Result<(), ScanError> {
    let text = std::str::from_utf8(value.data()).map_err(|err| ScanError::Corrupt {
        key: key.to_owned(),
        detail: format!("column `{name}` is not UTF-8: {err}"),
    })?;
    data.extend_from_slice(text.as_bytes());
    Ok(())
}

/// The arena's running length as an offsets entry; a column chunk whose
/// strings exceed the `u32` offset range cannot be addressed.
fn string_offset(data: &[u8], key: &str, name: &str) -> Result<u32, ScanError> {
    u32::try_from(data.len()).map_err(|_| ScanError::Corrupt {
        key: key.to_owned(),
        detail: format!("column `{name}` string data exceeds the u32 offset range"),
    })
}

/// Align a decoded `BYTE_ARRAY` chunk into the string arena layout: one
/// forward walk validates UTF-8 per value (the file fails on the first bad
/// one), appends the bytes to the arena, and records each row's span; null
/// rows record an empty span and stay unset in the validity.
fn align_string(
    key: &str,
    name: &str,
    defs: Option<&[i16]>,
    max_def: i16,
    values: &[ByteArray],
    num_rows: usize,
) -> Result<StrColumn, ScanError> {
    let corrupt = |detail: String| ScanError::Corrupt {
        key: key.to_owned(),
        detail,
    };
    let mut data = Vec::new();
    let mut offsets = Vec::with_capacity(num_rows + 1);
    offsets.push(0_u32);
    let Some(defs) = defs else {
        if values.len() != num_rows {
            return Err(corrupt(format!(
                "column `{name}` has {} values, expected {num_rows}",
                values.len()
            )));
        }
        for value in values {
            append_string(&mut data, value, key, name)?;
            offsets.push(string_offset(&data, key, name)?);
        }
        return Ok(StrColumn {
            offsets,
            data,
            validity: Validity::AllValid,
        });
    };
    if defs.len() != num_rows {
        return Err(corrupt(format!(
            "column `{name}` has {} definition levels, expected {num_rows}",
            defs.len()
        )));
    }
    let mut words = vec![0_u64; num_rows.div_ceil(64)];
    let mut nulls = 0usize;
    let mut cursor = 0usize;
    for (row, def) in defs.iter().enumerate() {
        match *def {
            def if def == max_def => {
                let value = values
                    .get(cursor)
                    .ok_or_else(|| corrupt(format!("column `{name}` values exhausted")))?;
                cursor += 1;
                append_string(&mut data, value, key, name)?;
                words[row / 64] |= 1 << (row % 64);
            }
            def if (0..max_def).contains(&def) => nulls += 1,
            def => {
                return Err(corrupt(format!(
                    "column `{name}` has definition level {def}, expected 0..={max_def}"
                )));
            }
        }
        offsets.push(string_offset(&data, key, name)?);
    }
    if cursor != values.len() {
        return Err(corrupt(format!(
            "column `{name}` consumed {cursor} of {} values",
            values.len()
        )));
    }
    let validity = match nulls {
        0 => Validity::AllValid,
        n if n == num_rows => Validity::AllNull,
        _ => Validity::Bits(words),
    };
    Ok(StrColumn {
        offsets,
        data,
        validity,
    })
}

fn find_named_scalar_column<'a>(
    key: &str,
    row_group: &'a RowGroupMetaData,
    name: &str,
) -> Result<&'a ColumnChunkMetaData, ScanError> {
    row_group
        .columns()
        .iter()
        .find(|column| column.column_descr().path().parts() == [name])
        .ok_or_else(|| ScanError::Corrupt {
            key: key.to_owned(),
            detail: format!("column `{name}` not found in the row group"),
        })
}

async fn fetch_chunk(
    scanner: &ParquetFileScanner,
    column: &ColumnChunkMetaData,
) -> Result<(Bytes, u64), ScanError> {
    let (start, len) = column.byte_range();
    let chunk = scanner.read_chunk(start, len).await?;
    Ok((chunk, start))
}

/// Files without embedded field ids cannot be projected by identity: a
/// rename or a same-named re-add would silently bind the wrong column, so
/// the read contract refuses them instead of falling back to names.
fn require_field_ids(key: &str, index: &ColumnIndex) -> Result<(), ScanError> {
    if index.id_tagged {
        return Ok(());
    }
    Err(ScanError::Unsupported {
        key: key.to_owned(),
        detail: "file carries no embedded field ids; Tarn projects columns by field id (the Iceberg projection rule), so only files written with them are supported".into(),
    })
}

/// All-null rows for a field a file predates; the variant follows the
/// field's declared type. All-null columns evaluate identically under the
/// filter's three-valued logic, but the declared type keeps the vocabulary
/// typed. Null slots hold the element default — readable, never meaningful.
fn null_scalar_column(
    key: &str,
    field: &Field,
    num_rows: usize,
) -> Result<ScalarColumn, ScanError> {
    Ok(match &field.data_type {
        DomainDataType::Boolean => ScalarColumn::Bool(TypedColumn {
            values: vec![false; num_rows],
            validity: Validity::AllNull,
        }),
        DomainDataType::Int32 => ScalarColumn::Int32(TypedColumn {
            values: vec![0; num_rows],
            validity: Validity::AllNull,
        }),
        DomainDataType::Int64 => ScalarColumn::Int64(TypedColumn {
            values: vec![0; num_rows],
            validity: Validity::AllNull,
        }),
        DomainDataType::Float32 => ScalarColumn::Float32(TypedColumn {
            values: vec![0.0; num_rows],
            validity: Validity::AllNull,
        }),
        DomainDataType::Float64 => ScalarColumn::Float64(TypedColumn {
            values: vec![0.0; num_rows],
            validity: Validity::AllNull,
        }),
        DomainDataType::String => ScalarColumn::String(StrColumn {
            offsets: vec![0; num_rows + 1],
            data: Vec::new(),
            validity: Validity::AllNull,
        }),
        // The plan never sends a list field to the scalar path.
        DomainDataType::List { .. } | DomainDataType::FixedSizeList { .. } => {
            return Err(ScanError::Unsupported {
                key: key.to_owned(),
                detail: format!(
                    "field `{}` is a list field; the scalar path cannot serve it",
                    field.name
                ),
            });
        }
    })
}

/// All-unusable rows for a vector field a file predates: with no vector
/// present, no row can score.
fn null_vector_column(num_rows: usize, buffers: &mut VectorDecodeBuffers) -> VectorColumn {
    buffers.decoded.values.clear();
    buffers.offsets.clear();
    buffers.offsets.resize(num_rows + 1, 0);
    VectorColumn {
        offsets: std::mem::take(&mut buffers.offsets),
        values: std::mem::take(&mut buffers.decoded.values),
        validity: Validity::AllNull,
    }
}

/// Decode one fetched chunk into a row-aligned typed column, nulls preserved.
/// Only the fixed-width physical types take this path (`Copy` values); the
/// `BYTE_ARRAY` variant builds its arena through [`align_string`].
fn decode_typed<T: parquet::data_type::DataType>(
    key: &str,
    name: &str,
    chunk: Bytes,
    chunk_offset: u64,
    column: &ColumnChunkMetaData,
    num_rows: usize,
    selection: Pages,
) -> Result<TypedColumn<T::T>, ScanError>
where
    T::T: Copy,
{
    let mut decoded = DecodedChunk::<T>::default();
    read_records(
        key,
        name,
        chunk,
        chunk_offset,
        column,
        num_rows,
        selection,
        &mut decoded,
    )?;
    let max_def = column.column_descr().max_def_level();
    let DecodedChunk {
        defs,
        reps: _,
        values,
    } = decoded;
    align_typed(
        key,
        name,
        (max_def > 0).then_some(defs.as_slice()),
        max_def,
        values,
        num_rows,
    )
}

/// Decode one requested field's scalar column, resolving it against the file
/// by stable field id (the footer's embedded ids). A field the file predates
/// is served as all-null rows when it is nullable; a required field the file
/// lacks cannot be served — added-required columns with defaults are not
/// supported — and fails the scan.
pub(super) async fn decode_scalar_column(
    scanner: &ParquetFileScanner,
    row_group: &RowGroupMetaData,
    index: &ColumnIndex,
    field: &Field,
) -> Result<ScalarColumn, ScanError> {
    let key = &scanner.key;
    let num_rows = row_count(key, row_group.num_rows())?;
    let ordinal = resolve_scalar_column(key, index, field)?;
    let column = ordinal.and_then(|ordinal| row_group.columns().get(ordinal));
    let Some(column) = column else {
        if field.nullable {
            return null_scalar_column(key, field, num_rows);
        }
        return Err(ScanError::Unsupported {
            key: key.clone(),
            detail: format!(
                "required field `{}` ({}) is absent from this file; rows written before the field was added cannot serve it",
                field.name, field.id
            ),
        });
    };
    decode_typed_column(scanner, row_group, column, field.name.as_str()).await
}

/// The field's column ordinal in the file's column list, or `None` when the
/// file predates the field (the caller decides between the null fill and the
/// required-field refusal).
fn resolve_scalar_column(
    key: &str,
    index: &ColumnIndex,
    field: &Field,
) -> Result<Option<usize>, ScanError> {
    require_field_ids(key, index)?;
    Ok(index.scalars.get(&field.id).copied())
}

/// Late-projection decode of one field's scalar column over a row subset:
/// the offset index narrows the fetch to the pages covering the rows when
/// the file carries one; absent indexes fall back to the whole chunk.
/// Returns the decoded column with its group-local span (first row, length)
/// so the caller anchors the requested rows inside it.
pub(super) async fn decode_scalar_column_rows(
    scanner: &ParquetFileScanner,
    row_group_index: usize,
    row_group: &RowGroupMetaData,
    index: &ColumnIndex,
    field: &Field,
    offsets: Option<&ParquetOffsetIndex>,
    rows: &[usize],
) -> Result<(ScalarColumn, usize, usize), ScanError> {
    let key = &scanner.key;
    let num_rows = row_count(key, row_group.num_rows())?;
    let resolved = resolve_scalar_column(key, index, field)?.and_then(|ordinal| {
        row_group
            .columns()
            .get(ordinal)
            .map(|column| (ordinal, column))
    });
    let Some((ordinal, column)) = resolved else {
        if field.nullable {
            return Ok((null_scalar_column(key, field, num_rows)?, 0, num_rows));
        }
        return Err(ScanError::Unsupported {
            key: key.clone(),
            detail: format!(
                "required field `{}` ({}) is absent from this file; rows written before the field was added cannot serve it",
                field.name, field.id
            ),
        });
    };
    let Some(offset_index) = offsets else {
        let column = decode_typed_column(scanner, row_group, column, field.name.as_str()).await?;
        return Ok((column, 0, num_rows));
    };
    let offset = offset_index
        .get(row_group_index)
        .and_then(|columns| columns.get(ordinal))
        .ok_or_else(|| ScanError::Corrupt {
            key: key.clone(),
            detail: format!("offset index lacks column {ordinal} of row group {row_group_index}"),
        })?;
    decode_scalar_span(
        scanner,
        row_group,
        column,
        offset,
        field.name.as_str(),
        rows,
    )
    .await
}

/// Decode one scalar column over the rows the offset index selected: fetch
/// only the byte window covering those pages, decode only them, and return
/// the column over its group-local span plus the span's first row. The
/// window starts at the chunk start when a dictionary page exists — its
/// bytes precede every data page — otherwise at the first selected page.
async fn decode_scalar_span(
    scanner: &ParquetFileScanner,
    row_group: &RowGroupMetaData,
    column: &ColumnChunkMetaData,
    offset: &OffsetIndexMetaData,
    name: &str,
    rows: &[usize],
) -> Result<(ScalarColumn, usize, usize), ScanError> {
    let key = &scanner.key;
    let corrupt = |detail: String| ScanError::Corrupt {
        key: key.to_owned(),
        detail,
    };
    let num_rows = row_count(key, row_group.num_rows())?;
    let locations = offset.page_locations();
    let pages = crate::page_index::pages_covering(key, locations, rows)?;
    let (window, has_dictionary) =
        crate::page_index::fetch_window(key, column, locations, pages.clone())?;
    let (first_row, span_rows) =
        crate::page_index::span_rows(key, locations, pages.clone(), num_rows)?;
    let chunk = scanner
        .read_chunk(window.start, window.end - window.start)
        .await?;
    // The page reader resolves pages by their file-absolute offsets and
    // synthesizes the dictionary page from the gap before the first data
    // page. The synthetic chunk meta re-anchors `byte_range()` onto the
    // fetched window so both behaviors see exactly the bytes fetched above,
    // and the value count becomes the span's rows, keeping `read_records`'s
    // level validation over the subset (top-level scalars carry one level
    // per row).
    let count =
        |value: u64| i64::try_from(value).map_err(|_| corrupt("page window overflows i64".into()));
    let span_count =
        |rows: usize| i64::try_from(rows).map_err(|_| corrupt("page span overflows i64".into()));
    let synthetic = column
        .clone()
        .into_builder()
        .set_data_page_offset(count(window.start)?)
        .set_dictionary_page_offset(column.dictionary_page_offset())
        .set_total_compressed_size(count(window.end - window.start)?)
        .set_num_values(span_count(span_rows)?)
        .build()
        .map_err(|err| corrupt(format!("page window meta: {err}")))?;
    let selection = Pages::Span {
        // With a dictionary the reader must see the full location list — the
        // synthesis keys off the first data page — and drops the pages ahead
        // of the span itself. Without one the window starts at the first
        // selected page, so the reader hands exactly those.
        locations: if has_dictionary {
            locations.clone()
        } else {
            locations[pages.clone()].to_vec()
        },
        dictionary: has_dictionary,
        skip: if has_dictionary { pages.start } else { 0 },
        take: pages.end - pages.start,
    };
    let decoded = decode_chunk(
        key,
        name,
        chunk,
        window.start,
        &synthetic,
        span_rows,
        selection,
    )?;
    Ok((decoded, first_row, span_rows))
}

/// Decode a named scalar column; only position-delete files take this path,
/// because their two-column schema is pinned by the Iceberg spec and carries
/// no table evolution.
pub(super) async fn decode_named_scalar_column(
    scanner: &ParquetFileScanner,
    row_group: &RowGroupMetaData,
    name: &str,
) -> Result<ScalarColumn, ScanError> {
    let column = find_named_scalar_column(&scanner.key, row_group, name)?;
    decode_typed_column(scanner, row_group, column, name).await
}

/// Dispatch on the physical type the footer declares. String fields
/// (`BYTE_ARRAY` under the Iceberg string mapping) reject non-UTF-8 bytes as
/// corrupt and decode straight into the string arena — no per-row `String`.
async fn decode_typed_column(
    scanner: &ParquetFileScanner,
    row_group: &RowGroupMetaData,
    column: &ColumnChunkMetaData,
    name: &str,
) -> Result<ScalarColumn, ScanError> {
    let key = &scanner.key;
    let (chunk, chunk_offset) = fetch_chunk(scanner, column).await?;
    let num_rows = row_count(key, row_group.num_rows())?;
    decode_chunk(key, name, chunk, chunk_offset, column, num_rows, Pages::All)
}

/// Decode already-fetched chunk bytes into a row-aligned column: the
/// physical-type dispatch shared by whole-chunk scans and offset-index page
/// spans. The declared row count is the caller's span, and the selection
/// says which pages of the chunk the bytes hold.
fn decode_chunk(
    key: &str,
    name: &str,
    chunk: Bytes,
    chunk_offset: u64,
    column: &ColumnChunkMetaData,
    num_rows: usize,
    selection: Pages,
) -> Result<ScalarColumn, ScanError> {
    match column.column_type() {
        PhysicalType::BOOLEAN => Ok(ScalarColumn::Bool(decode_typed::<
            parquet::data_type::BoolType,
        >(
            key,
            name,
            chunk,
            chunk_offset,
            column,
            num_rows,
            selection,
        )?)),
        PhysicalType::INT32 => Ok(ScalarColumn::Int32(decode_typed::<
            parquet::data_type::Int32Type,
        >(
            key,
            name,
            chunk,
            chunk_offset,
            column,
            num_rows,
            selection,
        )?)),
        PhysicalType::INT64 => Ok(ScalarColumn::Int64(decode_typed::<
            parquet::data_type::Int64Type,
        >(
            key,
            name,
            chunk,
            chunk_offset,
            column,
            num_rows,
            selection,
        )?)),
        PhysicalType::FLOAT => Ok(ScalarColumn::Float32(decode_typed::<
            parquet::data_type::FloatType,
        >(
            key,
            name,
            chunk,
            chunk_offset,
            column,
            num_rows,
            selection,
        )?)),
        PhysicalType::DOUBLE => Ok(ScalarColumn::Float64(decode_typed::<
            parquet::data_type::DoubleType,
        >(
            key,
            name,
            chunk,
            chunk_offset,
            column,
            num_rows,
            selection,
        )?)),
        PhysicalType::BYTE_ARRAY => {
            let mut decoded = DecodedChunk::<parquet::data_type::ByteArrayType>::default();
            read_records(
                key,
                name,
                chunk,
                chunk_offset,
                column,
                num_rows,
                selection,
                &mut decoded,
            )?;
            let max_def = column.column_descr().max_def_level();
            let DecodedChunk {
                defs,
                reps: _,
                values,
            } = decoded;
            let aligned = align_string(
                key,
                name,
                (max_def > 0).then_some(defs.as_slice()),
                max_def,
                &values,
                num_rows,
            )?;
            Ok(ScalarColumn::String(aligned))
        }
        PhysicalType::INT96 | PhysicalType::FIXED_LEN_BYTE_ARRAY => Err(ScanError::Unsupported {
            key: key.to_owned(),
            detail: format!(
                "column `{name}` physical type {:?} has no scalar mapping",
                column.column_type()
            ),
        }),
    }
}

/// Reconstruct rows' vectors from the 3-level LIST def/rep structure,
/// resolving the vector field against the file by stable field id. A field
/// the file predates serves all-unusable rows — no vector can score, which
/// is exactly those rows' truth; a required field the file lacks fails the
/// scan.
pub(super) async fn decode_vector_column(
    scanner: &ParquetFileScanner,
    row_group: &RowGroupMetaData,
    index: &ColumnIndex,
    vector: &Field,
    buffers: &mut VectorDecodeBuffers,
) -> Result<VectorColumn, ScanError> {
    let key = &scanner.key;
    require_field_ids(key, index)?;
    let num_rows = row_count(key, row_group.num_rows())?;
    let Some(leaf) = index.lists.get(&vector.id) else {
        if vector.nullable {
            return Ok(null_vector_column(num_rows, buffers));
        }
        return Err(ScanError::Unsupported {
            key: key.clone(),
            detail: format!(
                "required field `{}` ({}) is absent from this file; rows written before the field was added cannot serve it",
                vector.name, vector.id
            ),
        });
    };
    // The physical name may differ from the schema's current name: files
    // written before a rename still serve the field by its id.
    let name = leaf.name.as_str();
    if row_group
        .columns()
        .iter()
        .any(|column| column.column_descr().path().parts() == [name, "element"])
    {
        return Err(ScanError::Unsupported {
            key: key.clone(),
            detail: format!(
                "column `{name}` uses a legacy 2-level list layout; only the standard 3-level LIST is supported"
            ),
        });
    }
    let Some(column) = row_group.columns().get(leaf.element) else {
        return Err(ScanError::Corrupt {
            key: key.clone(),
            detail: format!(
                "vector column `{name}` leaf {} outside the row group",
                leaf.element
            ),
        });
    };
    let descr = column.column_descr_ptr();
    if descr.max_rep_level() != 1 {
        return Err(ScanError::Unsupported {
            key: key.clone(),
            detail: format!(
                "vector column `{name}` has repetition level {}, expected a 3-level LIST",
                descr.max_rep_level()
            ),
        });
    }
    if column.column_type() != PhysicalType::FLOAT {
        return Err(ScanError::Unsupported {
            key: key.clone(),
            detail: format!(
                "vector column `{name}` element type {:?} is not float32",
                column.column_type()
            ),
        });
    }

    let (chunk, chunk_offset) = fetch_chunk(scanner, column).await?;
    read_records(
        key,
        name,
        chunk,
        chunk_offset,
        column,
        num_rows,
        Pages::All,
        &mut buffers.decoded,
    )?;
    let max_def = descr.max_def_level();
    let corrupt = |detail: String| ScanError::Corrupt {
        key: key.clone(),
        detail,
    };
    reconstruct_vectors(buffers, max_def, num_rows)
        .map_err(|detail| corrupt(format!("vector column `{name}` {detail}")))
}

fn reconstruct_vectors(
    buffers: &mut VectorDecodeBuffers,
    max_def: i16,
    num_rows: usize,
) -> Result<VectorColumn, String> {
    let DecodedChunk { defs, reps, values } = &buffers.decoded;
    let offsets = &mut buffers.offsets;
    if defs.len() != reps.len() {
        return Err(format!(
            "has {} definition levels but {} repetition levels",
            defs.len(),
            reps.len()
        ));
    }
    if defs.is_empty() {
        return if num_rows == 0 && values.is_empty() {
            Ok(null_vector_column(0, buffers))
        } else {
            Err(format!("has no levels for {num_rows} rows"))
        };
    }
    // Fast path: uniform rows — every element present at max_def and a row
    // start every `dim` entries. Two counting scans replace the per-element
    // state machine; counting reductions vectorize where the early-exit
    // walk cannot, and the walk below is skipped entirely for the common
    // no-null shape. The checks only run when levels and values line up,
    // so batches with any null or empty list never pay for them.
    if num_rows > 0 && values.len() == defs.len() && values.len() % num_rows == 0 {
        let dim = values.len() / num_rows;
        let def_mismatches = defs.iter().filter(|&&def| def != max_def).count();
        let rep_mismatches = reps
            .chunks_exact(dim)
            .map(|chunk| {
                usize::from(chunk[0] != 0) + chunk[1..].iter().filter(|&&rep| rep != 1).count()
            })
            .sum::<usize>();
        if def_mismatches == 0 && rep_mismatches == 0 {
            offsets.clear();
            offsets.reserve(num_rows + 1);
            offsets.extend((0..=num_rows).map(|row| row * dim));
            buffers.words.clear();
            return Ok(VectorColumn {
                offsets: std::mem::take(offsets),
                values: std::mem::take(&mut buffers.decoded.values),
                validity: Validity::AllValid,
            });
        }
    }
    let words = &mut buffers.words;
    offsets.clear();
    offsets.reserve(num_rows + 1);
    words.clear();
    words.resize(num_rows.div_ceil(64), 0);
    offsets.push(0);
    let cursor = walk_vector_rows(defs, reps, values.len(), max_def, num_rows, offsets, words)?;

    if offsets.len() != num_rows + 1 {
        return Err(format!(
            "has {} rows, expected {num_rows}",
            offsets.len() - 1
        ));
    }
    if cursor != values.len() {
        return Err(format!("consumed {cursor} of {} values", values.len()));
    }

    // Uniform validity collapses to the variant the scoring loop can skip
    // outright; padding bits stay unset, so the popcount is exact.
    let set = words
        .iter()
        .map(|word| u64::from(word.count_ones()))
        .sum::<u64>();
    let validity = if set == num_rows as u64 {
        words.clear();
        Validity::AllValid
    } else if set == 0 {
        words.clear();
        Validity::AllNull
    } else {
        Validity::Bits(std::mem::take(words))
    };

    Ok(VectorColumn {
        offsets: std::mem::take(offsets),
        values: std::mem::take(&mut buffers.decoded.values),
        validity,
    })
}

/// Record one finished row's validity bit. Rows beyond the declared count
/// belong to a corrupt chunk the tail check rejects, so their bits are
/// dropped rather than indexed out of bounds.
fn mark_row(words: &mut [u64], row: usize, num_rows: usize, valid: bool) {
    if valid && row < num_rows {
        words[row / 64] |= 1 << (row % 64);
    }
}

/// The per-element walk behind [`reconstruct_vectors`]' slow path: row
/// boundaries come from `rep == 0` entries, usability from def levels, and
/// every structural violation is rejected as it is met rather than
/// synthesized around. Returns the consumed value count, which the caller
/// checks against the decoded buffer.
fn walk_vector_rows(
    defs: &[i16],
    reps: &[i16],
    values_len: usize,
    max_def: i16,
    num_rows: usize,
    offsets: &mut Vec<usize>,
    words: &mut [u64],
) -> Result<usize, String> {
    let mut cursor = 0usize;
    let mut row_all_values = true;
    let mut row_has_values = false;

    for (index, (&def, &rep)) in defs.iter().zip(reps).enumerate() {
        if !(0..=1).contains(&rep) {
            return Err(format!("has repetition level {rep} at level {index}"));
        }
        if index == 0 && rep == 1 && def < max_def {
            return Err(format!(
                "starts an empty or null row with a continuation level {def}"
            ));
        }
        if rep == 1 && def == 0 {
            return Err(format!("continues a null list at level {index}"));
        }
        if def < 0 || def > max_def {
            return Err(format!("has definition level {def} at level {index}"));
        }
        if index > 0 && rep == 0 {
            let row = offsets.len() - 1;
            offsets.push(cursor);
            mark_row(words, row, num_rows, row_has_values && row_all_values);
            row_all_values = true;
            row_has_values = false;
        }
        if def == max_def {
            if cursor >= values_len {
                return Err(format!("values exhausted at level {index}"));
            }
            cursor += 1;
            row_has_values = true;
        } else {
            row_all_values = false;
        }
    }
    let row = offsets.len() - 1;
    offsets.push(cursor);
    mark_row(words, row, num_rows, row_has_values && row_all_values);
    Ok(cursor)
}

/// Slice a group-local decoded column to the requested file-local row range:
/// drop the rows before `local_start` and keep `rows.len()` rows. A slice
/// covering the whole column moves it through untouched (whole-group filter
/// passes and position-delete reads pay no copy).
pub(super) fn slice_scalar(
    column: ScalarColumn,
    local_start: usize,
    rows: &std::ops::Range<usize>,
) -> ScalarColumn {
    let len = (rows.end - rows.start).min(column.len().saturating_sub(local_start));
    if local_start == 0 && len == column.len() {
        return column;
    }
    match column {
        ScalarColumn::Bool(values) => ScalarColumn::Bool(slice_typed(values, local_start, len)),
        ScalarColumn::Int32(values) => ScalarColumn::Int32(slice_typed(values, local_start, len)),
        ScalarColumn::Int64(values) => ScalarColumn::Int64(slice_typed(values, local_start, len)),
        ScalarColumn::Float32(values) => {
            ScalarColumn::Float32(slice_typed(values, local_start, len))
        }
        ScalarColumn::Float64(values) => {
            ScalarColumn::Float64(slice_typed(values, local_start, len))
        }
        ScalarColumn::String(values) => ScalarColumn::String(slice_str(values, local_start, len)),
    }
}

/// Slice one typed column in place: the decoded values buffer is consumed and
/// trimmed with `drain`/`truncate`, so a partial slice reuses its allocation
/// instead of copying into a fresh `Vec`.
fn slice_typed<T: Copy + Default>(
    mut column: TypedColumn<T>,
    start: usize,
    len: usize,
) -> TypedColumn<T> {
    let validity = column.validity.slice(start, len);
    column.values.drain(..start);
    column.values.truncate(len);
    TypedColumn {
        values: column.values,
        validity,
    }
}

/// Re-anchor a string column's rows in place: the arena shifts down so the
/// first sliced row starts at byte 0, offsets re-anchor with it, and the
/// validity re-anchors bit by bit (non-64-aligned starts included).
fn slice_str(mut column: StrColumn, start: usize, len: usize) -> StrColumn {
    let base = usize::try_from(column.offsets[start]).unwrap_or(0);
    let end = usize::try_from(column.offsets[start + len]).unwrap_or(0);
    let validity = column.validity.slice(start, len);
    column.data.drain(..base);
    column.data.truncate(end - base);
    let anchor = column.offsets[start];
    column.offsets.drain(..start);
    column.offsets.truncate(len + 1);
    for offset in &mut column.offsets {
        *offset -= anchor;
    }
    StrColumn {
        offsets: column.offsets,
        data: column.data,
        validity,
    }
}

/// Re-anchor a group-local vector column to the requested file-local range:
/// offsets shift so the first requested row starts at 0.
pub(super) fn slice_vector(
    mut vector: VectorColumn,
    local_start: usize,
    rows: &std::ops::Range<usize>,
) -> VectorColumn {
    let len = rows.end - rows.start;
    if local_start == 0 && vector.row_count() == len {
        return vector;
    }
    let base = vector.offsets.get(local_start).copied().unwrap_or(0);
    let end = vector
        .offsets
        .get(local_start + len)
        .copied()
        .unwrap_or(vector.values.len());
    let values = vector.values.get(base..end).unwrap_or(&[]).to_vec();
    let offsets = (local_start..=local_start + len)
        .map(|index| vector.offsets.get(index).copied().unwrap_or(end) - base)
        .collect();
    let validity = vector.validity.slice(local_start, len);
    vector.values = values;
    vector.offsets = offsets;
    vector.validity = validity;
    vector
}

/// One decoded scalar cell as a JSON value (late projection); `Value::Null`
/// for null cells and out-of-range rows. Floats that JSON cannot represent
/// (NaN, infinity) render as `Value::Null`, as before.
pub(super) fn scalar_json_at(column: &ScalarColumn, index: usize) -> serde_json::Value {
    let value = match column {
        ScalarColumn::Bool(cells) => cells.value(index).map(Value::Bool),
        ScalarColumn::Int32(cells) => cells.value(index).map(|v| serde_json::json!(v)),
        ScalarColumn::Int64(cells) => cells.value(index).map(|v| serde_json::json!(v)),
        ScalarColumn::Float32(cells) => cells
            .value(index)
            .and_then(|v| serde_json::Number::from_f64(f64::from(v)))
            .map(Value::Number),
        ScalarColumn::Float64(cells) => cells
            .value(index)
            .and_then(serde_json::Number::from_f64)
            .map(Value::Number),
        ScalarColumn::String(cells) => cells
            .str_at(index)
            .map(|value| Value::String(value.to_owned())),
    };
    value.unwrap_or(Value::Null)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::{FixtureVector, ParquetFixture};
    use parquet::file::reader::FileReader;
    use parquet::file::serialized_reader::SerializedFileReader;
    use parquet::schema::parser::parse_message_type;
    use parquet::schema::types::SchemaDescriptor;

    #[test]
    fn reconstruction_moves_values_and_preserves_null_row_boundaries() {
        let mut buffers = VectorDecodeBuffers::default();
        buffers.decoded.defs = vec![3, 3, 0, 1, 3, 2, 3];
        buffers.decoded.reps = vec![0, 1, 0, 0, 0, 1, 1];
        buffers.decoded.values = vec![1.0, 2.0, 3.0, 4.0];
        let pointer = buffers.decoded.values.as_ptr();
        let capacity = buffers.decoded.values.capacity();

        let vector = reconstruct_vectors(&mut buffers, 3, 4).unwrap();
        assert_eq!(vector.values.as_ptr(), pointer);
        assert_eq!(vector.values.capacity(), capacity);
        assert_eq!(vector.values, [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(vector.offsets, [0, 2, 2, 2, 4]);
        assert_eq!(vector.validity, Validity::Bits(vec![0b0001]));
        assert_eq!(buffers.decoded.values.capacity(), 0);
    }

    #[test]
    fn uniform_rows_take_the_fast_path() {
        let mut buffers = VectorDecodeBuffers::default();
        // 3 rows of dim 2, every element present: no per-row validity to
        // store, offsets derived from the row count alone.
        buffers.decoded.defs = vec![2; 6];
        buffers.decoded.reps = vec![0, 1, 0, 1, 0, 1];
        buffers.decoded.values = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let pointer = buffers.decoded.values.as_ptr();

        let vector = reconstruct_vectors(&mut buffers, 2, 3).unwrap();
        assert_eq!(vector.validity, Validity::AllValid);
        assert_eq!(vector.offsets, [0, 2, 4, 6]);
        assert_eq!(vector.values.as_ptr(), pointer);

        // A ragged row shape falls back to the walk, which must reach the
        // same answer through its per-element checks.
        buffers.decoded.defs = vec![2, 2, 2, 2];
        buffers.decoded.reps = vec![0, 1, 1, 0];
        buffers.decoded.values = vec![1.0, 2.0, 3.0, 4.0];

        let vector = reconstruct_vectors(&mut buffers, 2, 2).unwrap();
        assert_eq!(vector.validity, Validity::AllValid);
        assert_eq!(vector.offsets, [0, 3, 4]);
    }

    #[test]
    fn row_groups_reuse_buffers_without_retaining_previous_values() {
        let mut rows = vec![Some(vec![Some(1.0), Some(2.0)]); 64];
        rows[5] = None;
        rows.extend([None, Some(Vec::new())]);
        rows.extend(vec![Some(vec![Some(3.0); 3]); 32]);
        let bytes = Bytes::from(
            ParquetFixture {
                vector: Some(FixtureVector {
                    id: 1,
                    name: "embedding".into(),
                    rows,
                }),
                row_groups: vec![64, 2, 32],
                ..ParquetFixture::default()
            }
            .write(),
        );
        let reader = SerializedFileReader::new(bytes.clone()).unwrap();
        let mut buffers = VectorDecodeBuffers::default();
        buffers.decoded.defs.reserve(128);
        buffers.decoded.reps.reserve(128);
        buffers.decoded.values.reserve(128);
        buffers.offsets.reserve(65);
        buffers.words.reserve(1);
        let defs_pointer = buffers.decoded.defs.as_ptr();
        let reps_pointer = buffers.decoded.reps.as_ptr();
        let values_pointer = buffers.decoded.values.as_ptr();
        let offsets_pointer = buffers.offsets.as_ptr();
        let words_pointer = buffers.words.as_ptr();
        for (group, (rows, values)) in [(64, 126), (2, 0), (32, 96)].into_iter().enumerate() {
            let column = reader.metadata().row_group(group).column(0);
            let (start, len) = column.byte_range();
            let range = usize::try_from(start).unwrap()..usize::try_from(start + len).unwrap();
            read_records(
                "test",
                "embedding",
                bytes.slice(range),
                start,
                column,
                rows,
                Pages::All,
                &mut buffers.decoded,
            )
            .unwrap();
            assert_eq!(buffers.decoded.defs.as_ptr(), defs_pointer);
            assert_eq!(buffers.decoded.reps.as_ptr(), reps_pointer);
            assert_eq!(buffers.decoded.values.len(), values);
            let vector =
                reconstruct_vectors(&mut buffers, column.column_descr().max_def_level(), rows)
                    .unwrap();
            assert_eq!(vector.values.as_ptr(), values_pointer);
            assert_eq!(vector.offsets.as_ptr(), offsets_pointer);
            assert_eq!(vector.offsets.len(), rows + 1);
            match group {
                0 => {
                    let Validity::Bits(words) = &vector.validity else {
                        panic!("mixed-validity rows must stay a bitmap");
                    };
                    assert_eq!(words.as_ptr(), words_pointer);
                    assert_eq!(vector.slice(63), [1.0, 2.0]);
                }
                1 => {
                    assert_eq!(vector.offsets, [0, 0, 0]);
                    assert_eq!(vector.validity, Validity::AllNull);
                }
                _ => {
                    assert_eq!(vector.validity, Validity::AllValid);
                    assert_eq!(vector.slice(31), [3.0, 3.0, 3.0]);
                }
            }
            buffers.recycle(vector);
        }
    }

    #[test]
    fn page_append_validates_only_the_current_page() {
        let schema = SchemaDescriptor::new(Arc::new(
            parse_message_type("message test { REQUIRED FLOAT value; }").unwrap(),
        ));
        let descr = schema.column(0);
        let mut decoded = DecodedChunk::<parquet::data_type::FloatType>::default();
        for value in [1.0_f32, 2.0] {
            decode_v2(
                &descr,
                None,
                V2Page {
                    buf: Bytes::copy_from_slice(&value.to_le_bytes()),
                    num_values: 1,
                    encoding: Encoding::PLAIN,
                    num_nulls: 0,
                    num_rows: 1,
                    def_len: 0,
                    rep_len: 0,
                },
                &mut decoded,
            )
            .unwrap();
        }
        assert_eq!(decoded.values, [1.0, 2.0]);
        assert_eq!(decoded.defs, [0, 0]);
        assert_eq!(decoded.reps, [0, 0]);

        // A page cannot borrow a physical value from the accumulated buffer.
        let result = decode_v1(
            &descr,
            None,
            V1Page {
                buf: Bytes::new(),
                num_values: 1,
                encoding: Encoding::PLAIN,
                def_encoding: Encoding::RLE,
                rep_encoding: Encoding::RLE,
            },
            &mut decoded,
        );
        assert!(result.is_err());
    }

    #[test]
    fn v2_list_page_checks_leading_record_boundary() {
        use parquet::encodings::rle::RleEncoder;

        let schema = SchemaDescriptor::new(Arc::new(
            parse_message_type(
                "message test { REQUIRED GROUP embedding (LIST) { REPEATED GROUP list { REQUIRED FLOAT element; } } }",
            )
            .unwrap(),
        ));
        let descr = schema.column(0);
        let encode_levels = |levels: &[i16]| -> Vec<u8> {
            let mut enc = RleEncoder::new(1, 32);
            for &level in levels {
                enc.put(u64::try_from(level).unwrap());
            }
            enc.consume()
        };

        // Valid 1-row, 2-element list page: reps = [0, 1], defs = [1, 1].
        let rep = encode_levels(&[0, 1]);
        let def = encode_levels(&[1, 1]);
        let mut buf = Vec::new();
        buf.extend_from_slice(&rep);
        buf.extend_from_slice(&def);
        buf.extend_from_slice(&1.0_f32.to_le_bytes());
        buf.extend_from_slice(&2.0_f32.to_le_bytes());
        let mut decoded = DecodedChunk::<parquet::data_type::FloatType>::default();
        decode_v2(
            &descr,
            None,
            V2Page {
                buf: Bytes::from(buf),
                num_values: 2,
                encoding: Encoding::PLAIN,
                num_nulls: 0,
                num_rows: 1,
                def_len: u32::try_from(def.len()).unwrap(),
                rep_len: u32::try_from(rep.len()).unwrap(),
            },
            &mut decoded,
        )
        .unwrap();
        assert_eq!(decoded.values, [1.0, 2.0]);
        assert_eq!(decoded.reps, [0, 1]);

        // Continuation page starting mid-record (reps = [1, 0]) must be rejected.
        let bad_rep = encode_levels(&[1, 0]);
        let mut bad_buf = Vec::new();
        bad_buf.extend_from_slice(&bad_rep);
        bad_buf.extend_from_slice(&def);
        bad_buf.extend_from_slice(&3.0_f32.to_le_bytes());
        bad_buf.extend_from_slice(&4.0_f32.to_le_bytes());
        let err = decode_v2(
            &descr,
            None,
            V2Page {
                buf: Bytes::from(bad_buf),
                num_values: 2,
                encoding: Encoding::PLAIN,
                num_nulls: 0,
                num_rows: 1,
                def_len: u32::try_from(def.len()).unwrap(),
                rep_len: u32::try_from(bad_rep.len()).unwrap(),
            },
            &mut decoded,
        )
        .unwrap_err();
        assert!(err.to_string().contains("row starts"), "{err}");
    }
}
