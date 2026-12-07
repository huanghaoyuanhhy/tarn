//! Raw column-chunk fixtures exercise structural validation that a standard
//! Parquet writer would prevent: inconsistent levels, records and values.

use std::io::Write;
use std::sync::Arc;

use parquet::basic::{Compression, Encoding, LogicalType, Repetition, Type as PhysicalType};
use parquet::column::page::{CompressedPage, Page, PageWriter};
use parquet::file::metadata::{
    ColumnChunkMetaData, FileMetaData, ParquetMetaData, ParquetMetaDataWriter, RowGroupMetaData,
};
use parquet::file::writer::{SerializedPageWriter, TrackedWrite};
use parquet::schema::types::{SchemaDescriptor, Type};
use tarn_core::source::SourceSpec;
use tarn_format_parquet::ParquetScannerFactory;
use tarn_query::batch::Validity;
use tarn_query::error::ScanError;
use tarn_query::scan::{ByteLimiter, FileScanner, FileScannerFactory};
use tarn_storage::opendal::ObjectStore;

struct RawColumn {
    field: Type,
    defs: Vec<i16>,
    reps: Vec<i16>,
    values: Vec<u8>,
    declared_levels: Option<usize>,
}

fn raw_vector(defs: Vec<i16>, reps: Vec<i16>, values: &[f32]) -> RawColumn {
    raw_vector_with_repetition(defs, reps, values, Repetition::OPTIONAL)
}

fn raw_vector_with_repetition(
    defs: Vec<i16>,
    reps: Vec<i16>,
    values: &[f32],
    element_repetition: Repetition,
) -> RawColumn {
    let element = Type::primitive_type_builder("element", PhysicalType::FLOAT)
        .with_repetition(element_repetition)
        .build()
        .unwrap();
    let list = Type::group_type_builder("list")
        .with_repetition(Repetition::REPEATED)
        .with_fields(vec![Arc::new(element)])
        .build()
        .unwrap();
    let field = Type::group_type_builder("embedding")
        .with_repetition(Repetition::OPTIONAL)
        .with_logical_type(Some(LogicalType::List))
        .with_id(Some(3))
        .with_fields(vec![Arc::new(list)])
        .build()
        .unwrap();
    let declared_levels = Some(defs.len());
    RawColumn {
        field,
        defs,
        reps,
        values: values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
        declared_levels,
    }
}

fn raw_scalar(defs: Vec<i16>, values: &[i64]) -> RawColumn {
    raw_scalar_typed(defs, values, Some(1))
}

fn raw_scalar_without_id(defs: Vec<i16>, values: &[i64]) -> RawColumn {
    raw_scalar_typed(defs, values, None)
}

fn raw_scalar_typed(defs: Vec<i16>, values: &[i64], id: Option<i32>) -> RawColumn {
    RawColumn {
        field: Type::primitive_type_builder("id", PhysicalType::INT64)
            .with_repetition(if defs.is_empty() {
                Repetition::REQUIRED
            } else {
                Repetition::OPTIONAL
            })
            .with_id(id)
            .build()
            .unwrap(),
        defs,
        reps: Vec::new(),
        values: values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
        declared_levels: None,
    }
}

fn rle_levels(levels: &[i16], max_level: i16) -> Vec<u8> {
    let width = (0_u8..8)
        .find(|width| (1_i16 << width) > max_level)
        .expect("test level width");
    let mut encoded = Vec::new();
    let mut runs = Vec::new();
    for group in levels.chunk_by(|a, b| a == b) {
        runs.push((group.len(), &group[0]));
    }
    for (count, level) in runs {
        // RLE run header is the run length shifted left by one; level values
        // occupy a fixed-width little-endian payload.
        let header = count.checked_mul(2).expect("test run header");
        for byte in header.to_le_bytes() {
            if byte & 0x80 == 0 {
                encoded.push(byte);
                break;
            }
            encoded.push(byte & 0x7f);
        }
        let bytes = usize::from(width).div_ceil(8);
        let raw = u64::try_from(*level).expect("level test input");
        encoded.extend(&raw.to_le_bytes()[..bytes]);
    }
    let mut bytes = u32::try_from(encoded.len())
        .expect("level byte length")
        .to_le_bytes()
        .to_vec();
    bytes.extend(encoded);
    bytes
}

fn write_raw_file(columns: Vec<RawColumn>, rows: usize) -> Vec<u8> {
    let fields: Vec<_> = columns
        .iter()
        .map(|column| Arc::new(column.field.clone()))
        .collect();
    let schema = Arc::new(
        Type::group_type_builder("schema")
            .with_fields(fields)
            .build()
            .unwrap(),
    );
    let descr = Arc::new(SchemaDescriptor::new(schema));
    let mut out = b"PAR1".to_vec();
    let mut metadata_columns = Vec::new();

    for (index, column) in columns.into_iter().enumerate() {
        let column_descr = descr.column(index);
        let mut body = Vec::new();
        if !column.reps.is_empty() {
            body.extend(rle_levels(&column.reps, column_descr.max_rep_level()));
        }
        if !column.defs.is_empty() {
            body.extend(rle_levels(&column.defs, column_descr.max_def_level()));
        }
        body.extend(column.values.clone());
        let levels = column
            .declared_levels
            .unwrap_or_else(|| column.defs.len().max(column.reps.len()));
        let page = CompressedPage::new(
            Page::DataPage {
                buf: body.clone().into(),
                num_values: u32::try_from(levels).expect("test levels"),
                encoding: Encoding::PLAIN,
                def_level_encoding: Encoding::RLE,
                rep_level_encoding: Encoding::RLE,
                statistics: None,
            },
            body.len(),
        );
        let mut sink = TrackedWrite::new(Vec::new());
        let mut writer = SerializedPageWriter::new(&mut sink);
        let spec = writer.write_page(page).unwrap();
        writer.close().unwrap();
        sink.flush().unwrap();
        let chunk = sink.into_inner().unwrap();
        let offset = i64::try_from(out.len()).expect("chunk offset");
        out.extend(chunk);
        let size = i64::try_from(spec.bytes_written).expect("chunk size");
        let metadata = ColumnChunkMetaData::builder(column_descr)
            .set_compression(Compression::UNCOMPRESSED)
            .set_encodings(vec![Encoding::PLAIN, Encoding::RLE])
            .set_file_path("raw.parquet".into())
            .set_num_values(i64::try_from(levels).expect("level metadata"))
            .set_total_compressed_size(size)
            .set_total_uncompressed_size(size)
            .set_data_page_offset(offset)
            .build()
            .unwrap();
        metadata_columns.push(metadata);
    }

    let row_group = RowGroupMetaData::builder(Arc::clone(&descr))
        .set_num_rows(i64::try_from(rows).expect("test row count"))
        .set_column_metadata(metadata_columns)
        .build()
        .unwrap();
    let file = FileMetaData::new(
        1,
        i64::try_from(rows).expect("test row count"),
        Some("raw decoder tests".into()),
        None,
        descr,
        None,
    );
    ParquetMetaDataWriter::new(&mut out, &ParquetMetaData::new(file, vec![row_group]))
        .finish()
        .unwrap();
    out
}

async fn scan_raw(
    column: RawColumn,
    rows: usize,
) -> Result<tarn_query::batch::RowBatch, ScanError> {
    let vector = column.field.name() == "embedding";
    let bytes = write_raw_file(vec![column], rows);
    let file_size_in_bytes = u64::try_from(bytes.len()).unwrap();
    let store = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();
    store.create_new("raw.parquet", bytes).await.unwrap();
    let factory = ParquetScannerFactory::new(
        store,
        ByteLimiter::new(1024 * 1024),
        tarn_core::schema::Field {
            id: tarn_core::schema::FieldId(3),
            name: "embedding".into(),
            data_type: tarn_core::schema::DataType::List {
                element: Box::new(tarn_core::schema::DataType::Float32),
            },
            nullable: true,
        },
    );
    let mut scanner = factory
        .open(&tarn_core::data::DataFileInfo {
            path: "raw.parquet".into(),
            uri: "raw.parquet".into(),
            file_size_in_bytes,
            record_count: u64::try_from(rows).unwrap(),
            sequence_number: 0,
            statistics: tarn_core::data::FileStatistics::default(),
        })
        .unwrap();
    scanner
        .scan_batch(
            0,
            0..rows,
            &tarn_query::batch::ScanColumns {
                vector,
                scalars: if vector {
                    vec![]
                } else {
                    vec![tarn_core::schema::Field {
                        id: tarn_core::schema::FieldId(1),
                        name: "id".into(),
                        data_type: tarn_core::schema::DataType::Int64,
                        nullable: true,
                    }]
                },
            },
        )
        .await
}

#[tokio::test]
async fn list_rejects_invalid_boundaries_and_value_counts() {
    // Each case pins the rejection message its shape actually produces, so
    // a validation regression cannot pass by failing somewhere else. The
    // details were read off a running decoder, then hand-verified against
    // the walk: a `(def, rep)` pair of (0, 1) after a null row is the
    // "continues a null list" branch, a `(2, 1)` at level 0 the
    // "continuation at stream start" branch, and so on. The former
    // "continuation after null list" case was removed: its shape
    // (`[0,3,3,3]/[0,1,1,0]`) walks to two rows and dies in the same
    // row-count check as "extra row", adding no branch of its own.
    let cases: Vec<(&str, RawColumn, &str)> = vec![
        (
            "continuation at stream start",
            raw_vector(vec![2, 3], vec![1, 1], &[1.0]),
            "starts an empty or null row with a continuation",
        ),
        (
            "null list with a continuation",
            raw_vector(vec![0, 0], vec![0, 1], &[]),
            "continues a null list at level",
        ),
        (
            "missing value",
            raw_vector(vec![3, 3], vec![0, 0], &[1.0]),
            "Not enough bytes to decode",
        ),
        (
            "unconsumed value",
            raw_vector(vec![2], vec![0], &[42.0]),
            "plain values consume 0 of 4 bytes",
        ),
        (
            "extra row",
            raw_vector(vec![3, 3, 3], vec![0, 1, 0], &[1.0, 2.0, 3.0]),
            "has 2 rows, expected 1",
        ),
        (
            "definition above maximum",
            raw_vector(vec![3, 4], vec![0, 0], &[1.0, 2.0]),
            "level 4 exceeds maximum 3",
        ),
        (
            "repetition above maximum",
            raw_vector(vec![2, 3], vec![0, 2], &[1.0]),
            "level 2 exceeds maximum 1",
        ),
    ];
    for (case, column, expected) in cases {
        let result = scan_raw(column, 1).await;
        let Err(err) = result else {
            panic!("{case}: unexpectedly accepted");
        };
        assert!(
            err.to_string().contains(expected),
            "{case}: expected `{expected}` in: {err}"
        );
    }

    // Three rows of two values each leave one value unconsumed: the plain
    // decoder walks 8 of the 12 value bytes.
    let err = scan_raw(
        raw_vector(vec![3, 0, 3], vec![0, 0, 0], &[1.0, 2.0, 3.0]),
        3,
    )
    .await
    .unwrap_err();
    assert!(
        err.to_string()
            .contains("plain values consume 8 of 12 bytes"),
        "{err}"
    );
}

#[tokio::test]
async fn list_preserves_null_and_empty_rows_without_values() {
    let batch = scan_raw(raw_vector(vec![0, 3, 2, 0], vec![0, 0, 0, 0], &[7.0]), 4)
        .await
        .unwrap();
    assert_eq!(batch.vector.offsets, vec![0, 0, 1, 1, 1]);
    assert_eq!(batch.vector.validity, Validity::Bits(vec![0b0010]));
    assert_eq!(batch.vector.slice(1), &[7.0]);
}

#[tokio::test]
async fn null_element_continuation_preserves_the_row_boundary() {
    for marker in [0, 2] {
        let batch = scan_raw(raw_vector(vec![marker, 2], vec![0, 1], &[]), 1)
            .await
            .unwrap();
        assert_eq!(batch.vector.offsets, vec![0, 0]);
        assert_eq!(batch.vector.validity, Validity::AllNull);
    }
}

#[tokio::test]
async fn required_element_empty_list_does_not_consume_a_value() {
    let batch = scan_raw(
        raw_vector_with_repetition(
            vec![1, 2, 2],
            vec![0, 0, 1],
            &[4.0, 5.0],
            Repetition::REQUIRED,
        ),
        2,
    )
    .await
    .unwrap_or_else(|err| panic!("required-element layout: {err}"));
    assert_eq!(batch.vector.validity, Validity::Bits(vec![0b10]));
    assert_eq!(batch.vector.slice(0), &[] as &[f32]);
    assert_eq!(batch.vector.slice(1), &[4.0, 5.0]);
}

#[tokio::test]
async fn scalar_rejects_truncated_and_unconsumed_values() {
    // Three shapes, three distinct rejections: two declared levels but one
    // value (EOF mid-walk), zero declared levels with an unconsumed value,
    // and a row boundary that leaves the second value unread.
    let cases = [
        (raw_scalar(vec![1, 1], &[42]), "Not enough bytes to decode"),
        (
            raw_scalar(Vec::new(), &[42]),
            "plain values consume 0 of 8 bytes",
        ),
        (
            raw_scalar(vec![0, 1], &[9, 10]),
            "plain values consume 8 of 16 bytes",
        ),
    ];
    for (column, expected) in cases {
        let result = scan_raw(column, 2).await;
        let Err(err) = result else {
            panic!("truncated scalar unexpectedly accepted");
        };
        assert!(
            err.to_string().contains(expected),
            "expected `{expected}` in: {err}"
        );
    }
}

#[tokio::test]
async fn scalar_rejects_level_count_mismatch_with_metadata() {
    let mut column = raw_scalar(vec![1, 1], &[42, 43]);
    column.declared_levels = Some(1);
    let err = scan_raw(column, 2).await.unwrap_err();
    assert!(
        err.to_string()
            .contains("RLE level run exceeds the page declaration"),
        "{err}"
    );
}

#[tokio::test]
async fn files_without_embedded_field_ids_are_refused() {
    // The read contract projects by stable field id; a file whose schema
    // carries no ids must fail the scan rather than fall back to name
    // matching, which schema evolution invalidates.
    let err = scan_raw(raw_scalar_without_id(Vec::new(), &[1, 2]), 2)
        .await
        .unwrap_err();
    assert!(matches!(err, ScanError::Unsupported { .. }), "{err}");
    assert!(
        err.to_string().contains("carries no embedded field ids"),
        "{err}"
    );
}
