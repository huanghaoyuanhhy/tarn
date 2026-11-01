//! Column-chunk decoding: fetched bytes → typed values → `ScalarColumn`,
//! `VectorColumn` and JSON projection values.
//!
//! Chunks are decoded through a `ChunkReader` that translates file-absolute
//! offsets into the fetched byte range, so the `parquet` crate's typed column
//! readers work on a single chunk without the whole file. Dictionary/RLE
//! encodings and page decompression are the typed readers' job.
//!
//! `list<float32>` walks the standard 3-level LIST structure from def/rep
//! levels (search design §4.3): `rep == 0` starts a row, entries below the
//! max definition level mark null lists, empty-list markers and null
//! elements — any of which makes the row's vector unusable (excluded from
//! scoring). Legacy 2-level lists are rejected. One documented ambiguity: an
//! empty list with a *required* element shares its definition level with
//! value entries; no Iceberg vector writer emits empty vectors, and the
//! fixtures never exercise it.


// Parquet metadata counts are i64 and file offsets u64; memory indexing is
// usize. Values come from footers this crate just parsed and are bounded by
// the object size, so the crossings cannot truncate in practice.
#![allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]

use std::sync::Arc;

use bytes::{Buf, Bytes};use parquet::basic::Type as PhysicalType;
use parquet::file::metadata::{ColumnChunkMetaData, RowGroupMetaData};
use parquet::file::reader::{ChunkReader, Length};
use parquet::file::serialized_reader::SerializedPageReader;
use serde_json::Value;
use tarn_query::batch::{ScalarColumn, VectorColumn};
use tarn_query::error::ScanError;

use crate::ParquetFileScanner;

/// A fetched column chunk masquerading as a whole file: file-absolute reads
/// translate into the chunk's local bytes, so `SerializedPageReader` works on
/// exactly the bytes the pump paid for.
struct ChunkBytes {
    data: Bytes,
    file_offset: u64,
}

impl Length for ChunkBytes {
    fn len(&self) -> u64 {
        self.data.len() as u64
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
        let end = local.checked_add(length).ok_or_else(|| {
            parquet::errors::ParquetError::EOF("chunk read overflow".into())
        })?;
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

/// One column chunk's decoded levels and values.
type DecodedLevels<T> = (Option<Vec<i16>>, Option<Vec<i16>>, Vec<<T as parquet::data_type::DataType>::T>);

/// Decode one column chunk's def/rep levels and typed values in a single
/// `read_records` pass (`num_values` bounds the record count, so one call
/// always drains the chunk).
fn read_records<T: parquet::data_type::DataType>(
    key: &str,
    chunk: Bytes,
    chunk_offset: u64,
    meta: &ColumnChunkMetaData,
    num_rows: u64,
) -> Result<DecodedLevels<T>, ScanError> {
    let corrupt = |detail: String| ScanError::Corrupt {
        key: key.to_owned(),
        detail,
    };
    let reader = Arc::new(ChunkBytes {
        data: chunk,
        file_offset: chunk_offset,
    });
    let page_reader = SerializedPageReader::new(reader, meta, num_rows as usize, None)
        .map_err(|err| corrupt(format!("page reader: {err}")))?;
    let descr = meta.column_descr_ptr();
    let mut column =
        parquet::column::reader::ColumnReaderImpl::<T>::new(descr, Box::new(page_reader));
    let mut def_levels = (meta.column_descr().max_def_level() > 0).then(Vec::new);
    let mut rep_levels = (meta.column_descr().max_rep_level() > 0).then(Vec::new);
    let mut values = Vec::new();
    let max_records = meta.num_values().max(0) as usize;
    column
        .read_records(
            max_records,
            def_levels.as_mut(),
            rep_levels.as_mut(),
            &mut values,
        )
        .map_err(|err| corrupt(format!("column decode: {err}")))?;
    Ok((def_levels, rep_levels, values))
}

/// Align a decoded values buffer with rows: rows at the max definition level
/// consume values in order; null rows consume nothing. Required columns (no
/// def levels) hold one value per row.
fn align_rows<T: Clone>(
    defs: Option<&Vec<i16>>,
    max_def: i16,
    values: &[T],
    num_rows: usize,
) -> Vec<Option<T>> {
    let mut cursor = 0usize;
    let mut rows = Vec::with_capacity(num_rows);
    match defs {
        None => {
            for row in 0..num_rows {
                rows.push(values.get(row).cloned());
            }
        }
        Some(defs) => {
            for row in 0..num_rows {
                if defs.get(row).is_some_and(|def| *def == max_def) {
                    rows.push(values.get(cursor).cloned());
                    cursor += 1;
                } else {
                    rows.push(None);
                }
            }
        }
    }
    rows
}

fn find_scalar_column<'a>(
    key: &str,
    row_group: &'a RowGroupMetaData,
    name: &str,
) -> Result<(usize, &'a ColumnChunkMetaData), ScanError> {
    row_group
        .columns()
        .iter()
        .enumerate()
        .find(|(_, column)| column.column_descr().path().parts() == [name])
        .ok_or_else(|| ScanError::Corrupt {
            key: key.to_owned(),
            detail: format!("column `{name}` not found in the row group"),
        })
}

fn find_vector_leaf<'a>(
    key: &str,
    row_group: &'a RowGroupMetaData,
    name: &str,
) -> Result<&'a ColumnChunkMetaData, ScanError> {
    fn parts_of(column: &ColumnChunkMetaData) -> &[String] {
        column.column_descr().path().parts()
    }
    if row_group
        .columns()
        .iter()
        .any(|column| parts_of(column) == [name, "element"])
    {
        return Err(ScanError::Unsupported {
            key: key.to_owned(),
            detail: format!(
                "column `{name}` uses a legacy 2-level list layout; only the standard 3-level LIST is supported"
            ),
        });
    }
    row_group
        .columns()
        .iter()
        .find(|column| parts_of(column) == [name, "list", "element"])
        .ok_or_else(|| ScanError::Corrupt {
            key: key.to_owned(),
            detail: format!("vector column `{name}` not found in the row group"),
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

/// Decode a scalar filter column into a typed array, dispatching on the
/// physical type the footer declares. String fields (`BYTE_ARRAY` under the
/// Iceberg string mapping) reject non-UTF-8 bytes as corrupt.
pub(super) async fn decode_scalar_column(
    scanner: &ParquetFileScanner,
    row_group: &RowGroupMetaData,
    name: &str,
) -> Result<ScalarColumn, ScanError> {
    let key = &scanner.key;
    let (_, column) = find_scalar_column(key, row_group, name)?;
    let (chunk, chunk_offset) = fetch_chunk(scanner, column).await?;
    let num_rows = row_group.num_rows() as usize;
    let max_def = column.column_descr().max_def_level();

    match column.column_type() {
        PhysicalType::BOOLEAN => {
            let (defs, _, values) =
                read_records::<parquet::data_type::BoolType>(key, chunk, chunk_offset, column, num_rows as u64)?;
            Ok(ScalarColumn::Bool(align_rows(
                defs.as_ref(),
                max_def,
                &values,
                num_rows,
            )))
        }
        PhysicalType::INT32 => {
            let (defs, _, values) =
                read_records::<parquet::data_type::Int32Type>(key, chunk, chunk_offset, column, num_rows as u64)?;
            Ok(ScalarColumn::Int32(align_rows(
                defs.as_ref(),
                max_def,
                &values,
                num_rows,
            )))
        }
        PhysicalType::INT64 => {
            let (defs, _, values) =
                read_records::<parquet::data_type::Int64Type>(key, chunk, chunk_offset, column, num_rows as u64)?;
            Ok(ScalarColumn::Int64(align_rows(
                defs.as_ref(),
                max_def,
                &values,
                num_rows,
            )))
        }
        PhysicalType::FLOAT => {
            let (defs, _, values) =
                read_records::<parquet::data_type::FloatType>(key, chunk, chunk_offset, column, num_rows as u64)?;
            Ok(ScalarColumn::Float32(align_rows(
                defs.as_ref(),
                max_def,
                &values,
                num_rows,
            )))
        }
        PhysicalType::DOUBLE => {
            let (defs, _, values) =
                read_records::<parquet::data_type::DoubleType>(key, chunk, chunk_offset, column, num_rows as u64)?;
            Ok(ScalarColumn::Float64(align_rows(
                defs.as_ref(),
                max_def,
                &values,
                num_rows,
            )))
        }
        PhysicalType::BYTE_ARRAY => {
            let (defs, _, values) =
                read_records::<parquet::data_type::ByteArrayType>(
                    key,
                    chunk,
                    chunk_offset,
                    column,
                    num_rows as u64,
                )?;
            let aligned = align_rows(defs.as_ref(), max_def, &values, num_rows);
            let mut rows = Vec::with_capacity(num_rows);
            for cell in aligned {
                rows.push(match cell {
                    Some(bytes) => Some(
                        std::str::from_utf8(bytes.data())
                            .map_err(|err| ScanError::Corrupt {
                                key: key.clone(),
                                detail: format!("column `{name}` is not UTF-8: {err}"),
                            })?
                            .to_owned(),
                    ),
                    None => None,
                });
            }
            Ok(ScalarColumn::String(rows))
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

/// Reconstruct rows' vectors from the 3-level LIST def/rep structure.
pub(super) async fn decode_vector_column(
    scanner: &ParquetFileScanner,
    row_group: &RowGroupMetaData,
    name: &str,
) -> Result<VectorColumn, ScanError> {
    let key = &scanner.key;
    let column = find_vector_leaf(key, row_group, name)?;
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
    let num_rows = row_group.num_rows() as usize;
    let (defs, reps, values) =
        read_records::<parquet::data_type::FloatType>(key, chunk, chunk_offset, column, num_rows as u64)?;
    let max_def = descr.max_def_level();
    let corrupt = |detail: String| ScanError::Corrupt {
        key: key.clone(),
        detail,
    };
    let Some(defs) = defs else {
        return Err(corrupt(format!(
            "vector column `{name}` has no definition levels"
        )));
    };
    let Some(reps) = reps else {
        return Err(corrupt(format!(
            "vector column `{name}` has no repetition levels"
        )));
    };

    let mut offsets = Vec::with_capacity(num_rows + 1);
    let mut validity = Vec::with_capacity(num_rows);
    let mut flat: Vec<f32> = Vec::new();
    let mut cursor = 0usize;
    let mut row = 0usize;
    // State of the row being accumulated: any entry below max_def (null
    // list, empty-list marker, null element) makes the row unusable.
    let mut row_has_entry = false;
    let mut row_all_values = true;

    // offsets is the prefix-sum array: index 0 is row 0's start; each flush
    // records the current row's end.
    offsets.push(0);

    for (def, rep) in defs.iter().zip(&reps) {
        if *rep == 0 {
            if row_has_entry {
                offsets.push(flat.len() as u64);
                validity.push(row_has_entry && row_all_values);
                row += 1;
                if row > num_rows {
                    return Err(corrupt(format!(
                        "vector column `{name}` holds more rows than the row group"
                    )));
                }
                row_all_values = true;
            }
            row_has_entry = true;
        }
        if *def == max_def {
            let value = values
                .get(cursor)
                .copied()
                .ok_or_else(|| corrupt(format!("vector column `{name}` values exhausted")))?;
            cursor += 1;
            flat.push(value);
        } else {
            row_all_values = false;
        }
    }
    if row_has_entry {
        offsets.push(flat.len() as u64);
        validity.push(row_all_values);
        row += 1;
    }
    // Rows the column stream never mentions (null or empty vectors from a
    // writer that omits markers) decode as unusable.
    while row < num_rows {
        offsets.push(flat.len() as u64);
        validity.push(false);
        row += 1;
    }

    Ok(VectorColumn {
        offsets,
        values: flat,
        validity,
    })
}

/// Slice a group-local decoded column to the requested file-local row range:
/// drop the rows before `local_start` and keep `rows.len()` rows.
pub(super) fn slice_scalar(
    column: ScalarColumn,
    local_start: u64,
    rows: &std::ops::Range<u64>,
) -> ScalarColumn {
    let start = local_start as usize;
    let len = (rows.end - rows.start) as usize;
    match column {
        ScalarColumn::Bool(values) => ScalarColumn::Bool(slice_vec(values, start, len)),
        ScalarColumn::Int32(values) => ScalarColumn::Int32(slice_vec(values, start, len)),
        ScalarColumn::Int64(values) => ScalarColumn::Int64(slice_vec(values, start, len)),
        ScalarColumn::Float32(values) => ScalarColumn::Float32(slice_vec(values, start, len)),
        ScalarColumn::Float64(values) => ScalarColumn::Float64(slice_vec(values, start, len)),
        ScalarColumn::String(values) => ScalarColumn::String(slice_vec(values, start, len)),
    }
}

fn slice_vec<T>(values: Vec<T>, start: usize, len: usize) -> Vec<T> {
    values.into_iter().skip(start).take(len).collect()
}

/// Re-anchor a group-local vector column to the requested file-local range:
/// offsets shift so the first requested row starts at 0.
pub(super) fn slice_vector(
    mut vector: VectorColumn,
    local_start: u64,
    rows: &std::ops::Range<u64>,
) -> VectorColumn {
    let start = local_start as usize;
    let len = (rows.end - rows.start) as usize;
    if start == 0 && vector.validity.len() == len {
        return vector;
    }
    let base = vector.offsets.get(start).copied().unwrap_or(0);
    let end = vector
        .offsets
        .get(start + len)
        .copied()
        .unwrap_or(vector.values.len() as u64);
    let values = vector
        .values
        .get(base as usize..end as usize)
        .unwrap_or(&[])
        .to_vec();
    let offsets = (start..=start + len)
        .map(|index| vector.offsets.get(index).copied().unwrap_or(end) - base)
        .collect();
    let validity = vector
        .validity
        .get(start..start + len)
        .unwrap_or(&[])
        .to_vec();
    vector.values = values;
    vector.offsets = offsets;
    vector.validity = validity;
    vector
}

/// One decoded scalar cell as a JSON value (late projection); `Value::Null`
/// for null cells and out-of-range rows.
pub(super) fn scalar_json_at(column: &ScalarColumn, index: usize) -> serde_json::Value {
    let value = match column {
        ScalarColumn::Bool(cells) => cells.get(index).copied().flatten().map(Value::Bool),
        ScalarColumn::Int32(cells) => cells
            .get(index)
            .copied()
            .flatten()
            .map(|v| serde_json::json!(v)),
        ScalarColumn::Int64(cells) => cells
            .get(index)
            .copied()
            .flatten()
            .map(|v| serde_json::json!(v)),
        ScalarColumn::Float32(cells) => cells
            .get(index)
            .copied()
            .flatten()
            .and_then(|v| serde_json::Number::from_f64(f64::from(v)))
            .map(Value::Number),
        ScalarColumn::Float64(cells) => cells
            .get(index)
            .copied()
            .flatten()
            .and_then(serde_json::Number::from_f64)
            .map(Value::Number),
        ScalarColumn::String(cells) => cells.get(index).cloned().flatten().map(Value::String),
    };
    value.unwrap_or(Value::Null)
}
