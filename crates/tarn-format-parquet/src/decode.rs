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
use parquet::encodings::rle::RleDecoder;
use parquet::file::metadata::{ColumnChunkMetaData, RowGroupMetaData};
use parquet::file::reader::{ChunkReader, Length};
use parquet::file::serialized_reader::SerializedPageReader;
use parquet::schema::types::ColumnDescPtr;
use parquet::util::bit_util::{BitReader, num_required_bits};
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

/// Scratch owned by one file scanner. Levels stay here between row groups;
/// vector buffers travel with each batch and return after scoring completes.
#[derive(Default)]
pub(super) struct VectorDecodeBuffers {
    decoded: DecodedChunk<parquet::data_type::FloatType>,
    offsets: Vec<usize>,
    validity: Vec<bool>,
}

impl VectorDecodeBuffers {
    pub(super) fn recycle(&mut self, mut vector: VectorColumn) {
        vector.values.clear();
        vector.offsets.clear();
        vector.validity.clear();
        self.decoded.values = vector.values;
        self.offsets = vector.offsets;
        self.validity = vector.validity;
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

/// Validate the RLE runs themselves, rather than reading one level beyond the
/// declaration: the final bit-packed group can contain legal padding.
fn validate_level_runs(bytes: &[u8], count: usize, width: u8) -> parquet::errors::Result<()> {
    let mut cursor = 0usize;
    let mut decoded = 0usize;
    while cursor < bytes.len() {
        let Some(header) = read_vlq(bytes, &mut cursor) else {
            return Err(parquet::errors::ParquetError::General(
                "truncated level run header".into(),
            ));
        };
        if header == 0 {
            break;
        }
        let run = if header & 1 == 0 {
            let values = usize::try_from(header >> 1)?;
            let width = usize::from(width).div_ceil(8);
            cursor = cursor
                .checked_add(width)
                .filter(|end| *end <= bytes.len())
                .ok_or_else(|| {
                    parquet::errors::ParquetError::General("truncated RLE level run".into())
                })?;
            if decoded.saturating_add(values) > count {
                return Err(parquet::errors::ParquetError::General(
                    "RLE level run exceeds the page declaration".into(),
                ));
            }
            values
        } else {
            let groups = usize::try_from(header >> 1)?;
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
            let total = decoded.saturating_add(values);
            if total > count {
                // A final bit-packed group is padded to eight values. There
                // can be no later run after such padding.
                if total > count.saturating_add(7) || end != bytes.len() {
                    return Err(parquet::errors::ParquetError::General(
                        "bit-packed level run exceeds the page declaration".into(),
                    ));
                }
                // Padding bits are unspecified and need not be zero.
            }
            cursor = end;
            values
        };
        decoded = decoded
            .checked_add(run)
            .ok_or_else(|| parquet::errors::ParquetError::General("level count overflow".into()))?;
    }
    if decoded < count || decoded > count.saturating_add(7) {
        return Err(parquet::errors::ParquetError::General(format!(
            "level runs contain {decoded} values, page declares {count}"
        )));
    }
    Ok(())
}

fn decode_levels(
    encoding: Encoding,
    bytes: Bytes,
    count: usize,
    max_level: i16,
    levels: &mut Vec<i16>,
) -> parquet::errors::Result<()> {
    let width = num_required_bits(u64::try_from(max_level)?);
    match encoding {
        Encoding::RLE => validate_level_runs(&bytes, count, width)?,
        #[allow(deprecated)]
        Encoding::BIT_PACKED => {
            let expected = count
                .checked_mul(usize::from(width))
                .ok_or_else(|| {
                    parquet::errors::ParquetError::General("level byte length overflow".into())
                })?
                .div_ceil(8);
            if bytes.len() != expected {
                return Err(parquet::errors::ParquetError::General(format!(
                    "bit-packed levels occupy {} bytes, expected {expected}",
                    bytes.len()
                )));
            }
        }
        _ => {
            return Err(parquet::errors::ParquetError::General(format!(
                "invalid level encoding {encoding}"
            )));
        }
    }
    let start = levels.len();
    let end = start
        .checked_add(count)
        .ok_or_else(|| parquet::errors::ParquetError::General("level count overflow".into()))?;
    levels.resize(end, 0);
    let read = match encoding {
        Encoding::RLE => {
            let mut decoder = RleDecoder::new(width);
            decoder.set_data(bytes)?;
            decoder.get_batch(&mut levels[start..])?
        }
        #[allow(deprecated)]
        Encoding::BIT_PACKED => {
            let mut reader = BitReader::new(bytes);
            reader.get_batch(&mut levels[start..], usize::from(width))
        }
        _ => unreachable!("level encoding validated above"),
    };
    if read != count {
        return Err(parquet::errors::ParquetError::General(format!(
            "decoded {read} of {count} levels"
        )));
    }
    if let Some(level) = levels[start..]
        .iter()
        .find(|level| **level < 0 || **level > max_level)
    {
        return Err(parquet::errors::ParquetError::General(format!(
            "level {level} exceeds maximum {max_level}"
        )));
    }
    Ok(())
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
    rep: Bytes,
    def: Bytes,
    decoded: &mut DecodedChunk<T>,
) -> parquet::errors::Result<std::ops::Range<usize>> {
    let start = decoded.defs.len();
    let end = start
        .checked_add(count)
        .ok_or_else(|| parquet::errors::ParquetError::General("level count overflow".into()))?;
    if descr.max_def_level() > 0 {
        decode_levels(
            def_encoding,
            def,
            count,
            descr.max_def_level(),
            &mut decoded.defs,
        )?;
    } else {
        decoded.defs.resize(end, 0);
    }
    if descr.max_rep_level() > 0 {
        decode_levels(
            rep_encoding,
            rep,
            count,
            descr.max_rep_level(),
            &mut decoded.reps,
        )?;
    } else {
        decoded.reps.resize(end, 0);
    }
    Ok(start..end)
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
    let range = decode_page_levels(descr, count, rep_encoding, def_encoding, rep, def, decoded)?;
    let expected = decoded.defs[range]
        .iter()
        .filter(|level| **level == descr.max_def_level())
        .count();
    decode_values::<T>(
        descr,
        dictionary,
        encoding,
        &data,
        expected,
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
    let range = decode_page_levels(
        descr,
        count,
        Encoding::RLE,
        Encoding::RLE,
        buf.slice(..rep_len),
        buf.slice(rep_len..value_start),
        decoded,
    )?;
    let page_rows = usize::try_from(num_rows)?;
    let reps = &decoded.reps[range.clone()];
    let starts = reps.iter().filter(|rep| **rep == 0).count();
    // V2 pages start at record boundaries. A continuation here would shift
    // the row count without declaring a new row.
    if starts != page_rows || reps.last().is_some_and(|rep| *rep != 0) {
        return Err(parquet::errors::ParquetError::General(format!(
            "V2 page has {starts} row starts, header declares {page_rows}"
        )));
    }
    let expected = decoded.defs[range]
        .iter()
        .filter(|level| **level == descr.max_def_level())
        .count();
    decode_values::<T>(
        descr,
        dictionary,
        encoding,
        &buf.slice(value_start..),
        expected,
        &mut decoded.values,
    )?;
    if usize::try_from(num_nulls)? != count.saturating_sub(expected) {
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

/// Decode all pages before aligning rows. `read_records` may stop at a footer
/// row boundary and leave the rest of a malformed page unread; walking pages
/// directly ensures every declared level and physical value is checked.
fn read_records<T: DataType>(
    key: &str,
    name: &str,
    chunk: Bytes,
    chunk_offset: u64,
    meta: &ColumnChunkMetaData,
    num_rows: usize,
    decoded: &mut DecodedChunk<T>,
) -> Result<(), ScanError> {
    // Retain capacities while making every decode independent of the previous
    // row group's values, including after a failed decode.
    decoded.defs.clear();
    decoded.reps.clear();
    decoded.values.clear();
    let corrupt = |detail: String| ScanError::Corrupt {
        key: key.to_owned(),
        detail,
    };
    let reader = Arc::new(ChunkBytes {
        data: chunk,
        file_offset: chunk_offset,
    });
    let descr = meta.column_descr_ptr();
    let mut pages = SerializedPageReader::new(reader, meta, num_rows, None)
        .map_err(|err| corrupt(format!("page reader: {err}")))?;
    let mut dictionary = None;
    while let Some(page) = pages
        .get_next_page()
        .map_err(|err| corrupt(format!("column `{name}` page decode: {err}")))?
    {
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
    let expected = usize::try_from(meta.num_values())
        .map_err(|_| corrupt(format!("column `{name}` has a negative level count")))?;
    if decoded.reps.len() != expected {
        return Err(corrupt(format!(
            "column `{name}` has {} levels, footer declares {expected}",
            decoded.reps.len()
        )));
    }
    if descr.max_rep_level() == 0 && decoded.reps.len() != num_rows {
        return Err(corrupt(format!(
            "column `{name}` has {} rows, expected {num_rows}",
            decoded.reps.len()
        )));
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
    buffers.validity.clear();
    buffers.validity.resize(num_rows, false);
    VectorColumn {
        offsets: std::mem::take(&mut buffers.offsets),
        values: std::mem::take(&mut buffers.decoded.values),
        validity: std::mem::take(&mut buffers.validity),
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
    require_field_ids(key, index)?;
    let num_rows = row_count(key, row_group.num_rows())?;
    let column = index
        .scalars
        .get(&field.id)
        .and_then(|ordinal| row_group.columns().get(*ordinal));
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
            key: key.clone(),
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
    let validity = &mut buffers.validity;
    offsets.clear();
    validity.clear();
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
    offsets.reserve(num_rows + 1);
    validity.reserve(num_rows);
    let mut cursor = 0usize;
    let mut row_all_values = true;
    let mut row_has_values = false;
    offsets.push(0);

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
            offsets.push(cursor);
            validity.push(row_has_values && row_all_values);
            row_all_values = true;
            row_has_values = false;
        }
        if def == max_def {
            if cursor >= values.len() {
                return Err(format!("values exhausted at level {index}"));
            }
            cursor += 1;
            row_has_values = true;
        } else {
            row_all_values = false;
        }
    }
    offsets.push(cursor);
    validity.push(row_has_values && row_all_values);

    if validity.len() != num_rows {
        return Err(format!("has {} rows, expected {num_rows}", validity.len()));
    }
    if cursor != values.len() {
        return Err(format!("consumed {cursor} of {} values", values.len()));
    }

    Ok(VectorColumn {
        offsets: std::mem::take(offsets),
        values: std::mem::take(&mut buffers.decoded.values),
        validity: std::mem::take(validity),
    })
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
    if local_start == 0 && vector.validity.len() == len {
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
    let validity = vector
        .validity
        .get(local_start..local_start + len)
        .unwrap_or(&[])
        .to_vec();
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
        assert_eq!(vector.validity, [true, false, false, false]);
        assert_eq!(buffers.decoded.values.capacity(), 0);
    }

    #[test]
    fn row_groups_reuse_buffers_without_retaining_previous_values() {
        let mut rows = vec![Some(vec![Some(1.0), Some(2.0)]); 64];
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
        buffers.validity.reserve(64);
        let defs_pointer = buffers.decoded.defs.as_ptr();
        let reps_pointer = buffers.decoded.reps.as_ptr();
        let values_pointer = buffers.decoded.values.as_ptr();
        let offsets_pointer = buffers.offsets.as_ptr();
        let validity_pointer = buffers.validity.as_ptr();
        for (group, (rows, values)) in [(64, 128), (2, 0), (32, 96)].into_iter().enumerate() {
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
            assert_eq!(vector.validity.as_ptr(), validity_pointer);
            assert_eq!(vector.offsets.len(), rows + 1);
            assert_eq!(vector.validity.len(), rows);
            match group {
                0 => assert_eq!(vector.slice(63), [1.0, 2.0]),
                1 => {
                    assert_eq!(vector.offsets, [0, 0, 0]);
                    assert_eq!(vector.validity, [false, false]);
                }
                _ => assert_eq!(vector.slice(31), [3.0, 3.0, 3.0]),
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
}
