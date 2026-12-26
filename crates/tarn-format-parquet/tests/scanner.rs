//! Scanner tests against real Parquet bytes written by the `parquet` crate
//! (search design §12 fixtures): footer layout, scalar decoding across
//! dictionary and plain encodings, 3-level list decoding with nulls, the
//! footer statistics the pruning evaluator consumes, and the field-id
//! projection rules the read contract fixes (null-fill for absent nullable
//! fields, refusal of id-less files).

use std::sync::Arc;

use parquet::file::properties::EnabledStatistics;
use tarn_core::query::CompareOp;
use tarn_core::schema::{DataType, Field, FieldId};
use tarn_core::source::SourceSpec;
use tarn_format_parquet::fixtures::{FixtureColumn, FixtureVector, ParquetFixture, ScalarValues};
use tarn_format_parquet::{ParquetMetaCache, ParquetScannerFactory};
use tarn_query::batch::{ScalarColumn, Validity};
use tarn_query::error::ScanError;
use tarn_query::filter::{CompiledFilter, LiteralValue, evaluate};
use tarn_query::prune::{PruneDecision, evaluate_bounds};
use tarn_query::scan::{ByteLimiter, FileScanner, FileScannerFactory};
use tarn_storage::opendal::{ObjectStore, ReadMeter};

fn ram_store() -> ObjectStore {
    ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap()
}

/// The schema's field identities: ids 1 (id), 2 (label), 3 (embedding), the
/// ids the fixtures embed.
fn id_field() -> Field {
    Field {
        id: FieldId(1),
        name: "id".into(),
        data_type: DataType::Int64,
        nullable: true,
    }
}

fn label_field() -> Field {
    Field {
        id: FieldId(2),
        name: "label".into(),
        data_type: DataType::String,
        nullable: true,
    }
}

fn embedding_field() -> Field {
    Field {
        id: FieldId(3),
        name: "embedding".into(),
        data_type: DataType::List {
            element: Box::new(DataType::Float32),
        },
        nullable: true,
    }
}

async fn seed_fixture(store: &ObjectStore, key: &str, fixture: &ParquetFixture) -> u64 {
    let bytes = fixture.write();
    let size = u64::try_from(bytes.len()).expect("fixture size");
    store.create_new(key, bytes).await.unwrap();
    size
}

fn file_info(key: &str, size: u64, records: u64) -> tarn_core::data::DataFileInfo {
    tarn_core::data::DataFileInfo {
        path: key.to_owned(),
        uri: key.to_owned(),
        file_size_in_bytes: size,
        record_count: records,
        sequence_number: 0,
        statistics: tarn_core::data::FileStatistics::default(),
    }
}

fn id_column() -> FixtureColumn {
    FixtureColumn {
        id: 1,
        name: "id".into(),
        values: ScalarValues::Int64(vec![Some(5), Some(6), Some(7), None, Some(9)]),
        nullable: true,
    }
}

fn label_column() -> FixtureColumn {
    FixtureColumn {
        id: 2,
        name: "label".into(),
        values: ScalarValues::String(vec![
            Some("apple".into()),
            Some("zebra".into()),
            None,
            Some("mango".into()),
            None,
        ]),
        nullable: true,
    }
}

fn embedding() -> FixtureVector {
    FixtureVector {
        id: 3,
        name: "embedding".into(),
        rows: vec![
            Some(vec![Some(1.0), Some(0.0)]),
            None,         // null vector
            Some(vec![]), // empty vector
            Some(vec![Some(0.5), Some(-0.5)]),
            Some(vec![]),
        ],
    }
}

fn fixture(row_groups: Vec<usize>) -> ParquetFixture {
    ParquetFixture {
        columns: vec![id_column(), label_column()],
        vector: Some(embedding()),
        row_groups,
        ..ParquetFixture::default()
    }
}

async fn scan_all_batch(
    scanner: &mut <ParquetScannerFactory as FileScannerFactory>::Scanner,
    row_group: usize,
    num_rows: usize,
) -> tarn_query::batch::RowBatch {
    scanner
        .scan_batch(
            row_group,
            0..num_rows,
            &tarn_query::batch::ScanColumns {
                vector: true,
                scalars: vec![id_field(), label_field()],
            },
        )
        .await
        .unwrap()
}

fn int_values(column: &ScalarColumn) -> Vec<Option<i64>> {
    match column {
        ScalarColumn::Int64(values) => (0..values.len()).map(|row| values.value(row)).collect(),
        other => panic!("expected int column, got {other:?}"),
    }
}

fn str_values(column: &ScalarColumn) -> Vec<Option<String>> {
    match column {
        ScalarColumn::String(values) => (0..values.len())
            .map(|row| values.str_at(row).map(str::to_owned))
            .collect(),
        other => panic!("expected string column, got {other:?}"),
    }
}

#[tokio::test]
async fn footer_layout_and_statistics_decode() {
    let store = ram_store();
    let fixture = fixture(vec![3, 2]);
    let size = seed_fixture(&store, "table/data/part-a.parquet", &fixture).await;

    let factory =
        ParquetScannerFactory::new(store, ByteLimiter::new(1024 * 1024), embedding_field());
    let mut scanner = factory
        .open(&file_info("table/data/part-a.parquet", size, 5))
        .unwrap();

    let layout = scanner.metadata().await.unwrap();
    assert_eq!(layout.row_groups.len(), 2);
    assert_eq!(layout.row_groups[0].num_rows, 3);
    assert_eq!(layout.row_groups[1].num_rows, 2);

    // Footer statistics feed the bounds evaluator, keyed by field id: id
    // bounds [5, 7] in the first group (its null sits in the second group),
    // label has one null.
    let stats = &layout.row_groups[0].statistics;
    assert_eq!(
        stats.lower_bounds.get(&FieldId(1)),
        Some(&serde_json::json!(5))
    );
    assert_eq!(
        stats.upper_bounds.get(&FieldId(1)),
        Some(&serde_json::json!(7))
    );
    assert_eq!(stats.null_counts.get(&FieldId(1)), Some(&0));
    assert_eq!(stats.null_counts.get(&FieldId(2)), Some(&1));
    // The second group carries the null id and bounds [9, 9].
    let second = &layout.row_groups[1].statistics;
    assert_eq!(
        second.lower_bounds.get(&FieldId(1)),
        Some(&serde_json::json!(9))
    );
    assert_eq!(
        second.upper_bounds.get(&FieldId(1)),
        Some(&serde_json::json!(9))
    );
    assert_eq!(second.null_counts.get(&FieldId(1)), Some(&1));
}

#[tokio::test]
async fn truncated_string_bounds_never_prune_matching_values() {
    let prefix = "a".repeat(128);
    let lower = format!("{prefix}b");
    let upper = format!("{prefix}c");
    let store = ram_store();
    let fixture = ParquetFixture {
        columns: vec![FixtureColumn {
            id: 2,
            name: "label".into(),
            values: ScalarValues::String(vec![Some(lower.clone()), Some(upper.clone())]),
            nullable: false,
        }],
        row_groups: vec![2],
        statistics_truncate_length: Some(128),
        ..ParquetFixture::default()
    };
    let size = seed_fixture(&store, "part.parquet", &fixture).await;
    let factory =
        ParquetScannerFactory::new(store, ByteLimiter::new(1024 * 1024), embedding_field());
    let mut scanner = factory.open(&file_info("part.parquet", size, 2)).unwrap();
    let layout = scanner.metadata().await.unwrap();
    let stats = &layout.row_groups[0].statistics;

    // The writer truncated both 129-byte values to the same 128-byte prefix.
    assert!(!stats.lower_bounds.contains_key(&FieldId(2)));
    assert!(!stats.upper_bounds.contains_key(&FieldId(2)));
    for (op, literal) in [
        (CompareOp::Eq, upper.as_str()),
        (CompareOp::Gt, prefix.as_str()),
        (CompareOp::Gte, prefix.as_str()),
        (CompareOp::Eq, lower.as_str()),
        (CompareOp::Lt, prefix.as_str()),
        (CompareOp::Lte, prefix.as_str()),
    ] {
        let filter = CompiledFilter::Comparison {
            slot: 0,
            op,
            literal: LiteralValue::Str(literal.to_owned()),
        };
        assert_eq!(
            evaluate_bounds(&filter, &[label_field()], stats, 2),
            PruneDecision::Scan,
            "{op:?} {literal:?}"
        );
    }
}

#[tokio::test]
async fn scan_batch_decodes_scalars_vectors_and_nulls() {
    let store = ram_store();
    let fixture = fixture(vec![5]);
    let size = seed_fixture(&store, "table/data/part-a.parquet", &fixture).await;
    let factory =
        ParquetScannerFactory::new(store, ByteLimiter::new(1024 * 1024), embedding_field());
    let mut scanner = factory
        .open(&file_info("table/data/part-a.parquet", size, 5))
        .unwrap();

    let batch = scan_all_batch(&mut scanner, 0, 5).await;
    assert_eq!(batch.rows, 0..5);
    assert_eq!(
        int_values(batch.scalars.first().unwrap()),
        vec![Some(5), Some(6), Some(7), None, Some(9)]
    );
    assert_eq!(
        str_values(batch.scalars.get(1).unwrap()),
        vec![
            Some("apple".into()),
            Some("zebra".into()),
            None,
            Some("mango".into()),
            None
        ]
    );

    // Vectors: row 0 usable, row 1 null, row 2 empty, row 3 usable.
    assert_eq!(batch.vector.validity, Validity::Bits(vec![0b01001]));
    assert_eq!(batch.vector.slice(0), &[1.0, 0.0]);
    assert_eq!(batch.vector.slice(3), &[0.5, -0.5]);
}

#[tokio::test]
async fn list_null_checks_evaluate_the_decoded_vector_validity() {
    let store = ram_store();
    let fixture = fixture(vec![5]);
    let size = seed_fixture(&store, "table/data/part-c.parquet", &fixture).await;
    let factory =
        ParquetScannerFactory::new(store, ByteLimiter::new(1024 * 1024), embedding_field());
    let mut scanner = factory
        .open(&file_info("table/data/part-c.parquet", size, 5))
        .unwrap();

    // The pump's filter pass when the filter reads the vector's validity:
    // the column rides the batch instead of a scalar slot (search design §6).
    let batch = scanner
        .scan_batch(
            0,
            0..5,
            &tarn_query::batch::ScanColumns {
                vector: true,
                scalars: vec![],
            },
        )
        .await
        .unwrap();

    // Null, empty and partial lists all decode to unusable rows — the
    // finest distinction a null check on a list can serve.
    let is_null = CompiledFilter::VectorNullCheck { is_null: true };
    assert_eq!(evaluate(&is_null, &batch).selection().0, vec![1, 2, 4]);
    let not_null = CompiledFilter::VectorNullCheck { is_null: false };
    assert_eq!(evaluate(&not_null, &batch).selection().0, vec![0, 3]);
}

/// The rerank pass's typed vector fetch: rows come back sorted and deduped,
/// every vector aligns with its row id, and null/empty rows keep their slot
/// with an unusable validity bit — never a shifted or dropped entry.
#[tokio::test]
async fn fetch_vectors_aligns_rows_with_vectors_and_validity() {
    let store = ram_store();
    let fixture = fixture(vec![5]);
    let size = seed_fixture(&store, "table/data/part-v.parquet", &fixture).await;
    let factory =
        ParquetScannerFactory::new(store, ByteLimiter::new(1024 * 1024), embedding_field());
    let mut scanner = factory
        .open(&file_info("table/data/part-v.parquet", size, 5))
        .unwrap();

    // Unsorted input with a duplicate: the response is sorted, deduped, and
    // aligned row-for-row.
    let fetched = scanner.fetch_vectors(0, &[3, 1, 3, 0]).await.unwrap();
    assert_eq!(fetched.rows, vec![0, 1, 3]);
    assert_eq!(fetched.column.row_count(), 3);
    assert_eq!(fetched.column.slice(0), &[1.0, 0.0]);
    assert_eq!(fetched.column.slice(2), &[0.5, -0.5]);
    // Row 1 is a null vector: unusable, but present in its slot.
    assert!(fetched.column.is_usable(0));
    assert!(!fetched.column.is_usable(1));
    assert!(fetched.column.is_usable(2));

    // The empty call stays empty rather than erroring.
    let empty = scanner.fetch_vectors(0, &[]).await.unwrap();
    assert_eq!(empty.rows, Vec::<usize>::new());
    assert_eq!(empty.column.row_count(), 0);

    // A row outside the row group is an explicit corruption error, not a
    // silently missing entry.
    let err = scanner.fetch_vectors(0, &[99]).await.unwrap_err();
    assert!(matches!(err, ScanError::Corrupt { .. }), "{err}");
}

#[tokio::test]
async fn scalar_slots_follow_scan_request_order() {
    let store = ram_store();
    let fixture = fixture(vec![5]);
    let size = seed_fixture(&store, "part.parquet", &fixture).await;
    let factory =
        ParquetScannerFactory::new(store, ByteLimiter::new(1024 * 1024), embedding_field());
    let mut scanner = factory.open(&file_info("part.parquet", size, 5)).unwrap();
    let batch = scanner
        .scan_batch(
            0,
            0..5,
            &tarn_query::batch::ScanColumns {
                vector: false,
                scalars: vec![label_field(), id_field()],
            },
        )
        .await
        .unwrap();

    // Request order is the slot contract, not sorted field-id order.
    assert_eq!(
        str_values(batch.scalars.first().unwrap()),
        vec![
            Some("apple".into()),
            Some("zebra".into()),
            None,
            Some("mango".into()),
            None
        ]
    );
    assert_eq!(
        int_values(batch.scalars.get(1).unwrap()),
        vec![Some(5), Some(6), Some(7), None, Some(9)]
    );
}

#[tokio::test]
async fn plain_and_dictionary_encodings_decode_identically() {
    for dictionary in [true, false] {
        let store = ram_store();
        let mut fixture = fixture(vec![5]);
        fixture.dictionary = dictionary;
        let size = seed_fixture(&store, "part.parquet", &fixture).await;
        let factory =
            ParquetScannerFactory::new(store, ByteLimiter::new(1024 * 1024), embedding_field());
        let mut scanner = factory.open(&file_info("part.parquet", size, 5)).unwrap();
        let batch = scan_all_batch(&mut scanner, 0, 5).await;
        assert_eq!(
            int_values(batch.scalars.first().unwrap()),
            vec![Some(5), Some(6), Some(7), None, Some(9)],
            "dictionary: {dictionary}"
        );
    }
}

#[tokio::test]
async fn writer_v2_pages_decode() {
    let store = ram_store();
    let mut fixture = fixture(vec![2, 3]);
    fixture.writer_version = Some(parquet::file::properties::WriterVersion::PARQUET_2_0);
    let size = seed_fixture(&store, "part.parquet", &fixture).await;
    let factory =
        ParquetScannerFactory::new(store, ByteLimiter::new(1024 * 1024), embedding_field());
    let mut scanner = factory.open(&file_info("part.parquet", size, 5)).unwrap();

    let first = scanner
        .scan_batch(
            0,
            0..2,
            &tarn_query::batch::ScanColumns {
                vector: true,
                scalars: vec![id_field(), label_field()],
            },
        )
        .await
        .unwrap();
    assert_eq!(first.rows, 0..2);
    assert_eq!(first.vector.validity, Validity::Bits(vec![0b01]));

    // The second group's rows are file-local ids 2..5.
    let second = scanner
        .scan_batch(
            1,
            2..5,
            &tarn_query::batch::ScanColumns {
                vector: true,
                scalars: vec![],
            },
        )
        .await
        .unwrap();
    assert_eq!(second.rows, 2..5);
    assert_eq!(second.vector.validity, Validity::Bits(vec![0b010]));
    assert_eq!(second.vector.slice(1), &[0.5, -0.5]);
}

#[tokio::test]
async fn scalar_only_scan_skips_the_vector_column() {
    let store = ram_store();
    let fixture = fixture(vec![5]);
    let size = seed_fixture(&store, "part.parquet", &fixture).await;
    let factory =
        ParquetScannerFactory::new(store, ByteLimiter::new(1024 * 1024), embedding_field());
    let mut scanner = factory.open(&file_info("part.parquet", size, 5)).unwrap();
    let batch = scanner
        .scan_batch(
            0,
            0..5,
            &tarn_query::batch::ScanColumns {
                vector: false,
                scalars: vec![id_field()],
            },
        )
        .await
        .unwrap();
    assert_eq!(batch.vector.row_count(), 0, "no vector rows decoded");
    assert_eq!(batch.scalars.len(), 1);
}

#[tokio::test]
async fn recycled_vectors_reuse_capacity_without_retaining_previous_rows() {
    for dictionary in [false, true] {
        let mut rows = vec![Some(vec![Some(1.0), Some(2.0), Some(3.0), Some(4.0)]); 6];
        rows.extend([
            None,
            Some(vec![]),
            Some(vec![Some(8.0), None, Some(-8.0)]),
            Some(vec![Some(3.0), Some(4.0)]),
        ]);
        rows.extend(vec![
            Some(vec![
                Some(20.0),
                Some(21.0),
                Some(22.0),
                Some(23.0)
            ]);
            8
        ]);
        let fixture = ParquetFixture {
            vector: Some(FixtureVector {
                id: 3,
                name: "embedding".into(),
                rows,
            }),
            row_groups: vec![6, 4, 8],
            dictionary,
            ..ParquetFixture::default()
        };
        let store = ram_store();
        let size = seed_fixture(&store, "reuse.parquet", &fixture).await;
        let factory =
            ParquetScannerFactory::new(store, ByteLimiter::new(1024 * 1024), embedding_field());
        let mut scanner = factory.open(&file_info("reuse.parquet", size, 18)).unwrap();
        let columns = tarn_query::batch::ScanColumns {
            vector: true,
            scalars: vec![],
        };

        let first = scanner.scan_batch(0, 0..6, &columns).await.unwrap();
        let allocations = (first.vector.values.as_ptr(), first.vector.offsets.as_ptr());
        let capacities = (
            first.vector.values.capacity(),
            first.vector.offsets.capacity(),
        );
        scanner.recycle_batch(first);

        // Fewer rows and values must reuse the allocation while clearing the
        // old values, row boundaries and validity bits. Null elements retain
        // their physical values but make the whole row unusable.
        let second = scanner.scan_batch(1, 6..10, &columns).await.unwrap();
        assert_eq!(second.vector.values, vec![8.0, -8.0, 3.0, 4.0]);
        assert_eq!(second.vector.offsets, vec![0, 0, 0, 2, 4]);
        assert_eq!(second.vector.validity, Validity::Bits(vec![0b1000]));
        assert_eq!(
            (
                second.vector.values.as_ptr(),
                second.vector.offsets.as_ptr(),
            ),
            allocations,
            "dictionary: {dictionary}"
        );
        assert_eq!(
            (
                second.vector.values.capacity(),
                second.vector.offsets.capacity(),
            ),
            capacities
        );
        scanner.recycle_batch(second);

        // A subsequent larger group must grow cleanly and reset the invalid
        // flags from the smaller group, with no stale prefix or trailing rows.
        let third = scanner.scan_batch(2, 10..18, &columns).await.unwrap();
        assert_eq!(third.vector.values, [20.0, 21.0, 22.0, 23.0].repeat(8));
        assert_eq!(
            third.vector.offsets,
            (0..=8).map(|row| row * 4).collect::<Vec<_>>()
        );
        assert_eq!(third.vector.validity, Validity::AllValid);
    }
}

#[tokio::test]
async fn unrecycled_batches_keep_their_owned_vectors_across_later_reads() {
    let store = ram_store();
    let fixture = fixture(vec![2, 3]);
    let size = seed_fixture(&store, "owned.parquet", &fixture).await;
    let factory =
        ParquetScannerFactory::new(store, ByteLimiter::new(1024 * 1024), embedding_field());
    let mut scanner = factory.open(&file_info("owned.parquet", size, 5)).unwrap();
    let columns = tarn_query::batch::ScanColumns {
        vector: true,
        scalars: vec![],
    };

    let first = scanner.scan_batch(0, 0..2, &columns).await.unwrap();
    let second = scanner.scan_batch(1, 2..5, &columns).await.unwrap();
    assert_eq!(second.vector.values, vec![0.5, -0.5]);
    scanner.recycle_batch(second);
    scanner.finish_scan();

    // Releasing the scanner's scratch buffers must not affect a batch whose
    // ownership was never returned, nor prevent another read on this scanner.
    let again = scanner.scan_batch(1, 2..5, &columns).await.unwrap();
    assert_eq!(again.vector.values, vec![0.5, -0.5]);
    assert_eq!(again.vector.offsets, vec![0, 0, 2, 2]);
    assert_eq!(again.vector.validity, Validity::Bits(vec![0b010]));
    assert_eq!(first.vector.values, vec![1.0, 0.0]);
    assert_eq!(first.vector.offsets, vec![0, 2, 2]);
    assert_eq!(first.vector.validity, Validity::Bits(vec![0b01]));
}

#[tokio::test]
async fn recycled_partial_vector_slice_does_not_shift_the_next_full_group() {
    let store = ram_store();
    let fixture = fixture(vec![5]);
    let size = seed_fixture(&store, "slice.parquet", &fixture).await;
    let factory =
        ParquetScannerFactory::new(store, ByteLimiter::new(1024 * 1024), embedding_field());
    let mut scanner = factory.open(&file_info("slice.parquet", size, 5)).unwrap();
    let columns = tarn_query::batch::ScanColumns {
        vector: true,
        scalars: vec![],
    };

    let slice = scanner.scan_batch(0, 2..5, &columns).await.unwrap();
    assert_eq!(slice.vector.values, vec![0.5, -0.5]);
    assert_eq!(slice.vector.offsets, vec![0, 0, 2, 2]);
    scanner.recycle_batch(slice);

    let full = scanner.scan_batch(0, 0..5, &columns).await.unwrap();
    assert_eq!(full.rows, 0..5);
    assert_eq!(full.vector.values, vec![1.0, 0.0, 0.5, -0.5]);
    assert_eq!(full.vector.offsets, vec![0, 2, 2, 2, 4, 4]);
    assert_eq!(full.vector.validity, Validity::Bits(vec![0b01001]));
}

#[tokio::test]
async fn fetch_rows_projects_requested_columns() {
    let store = ram_store();
    let fixture = fixture(vec![5]);
    let size = seed_fixture(&store, "part.parquet", &fixture).await;
    let factory =
        ParquetScannerFactory::new(store, ByteLimiter::new(1024 * 1024), embedding_field());
    let mut scanner = factory.open(&file_info("part.parquet", size, 5)).unwrap();
    let batch = scanner
        .fetch_rows(0, &[3, 0, 4], &[label_field(), id_field()])
        .await
        .unwrap();
    // Rows come back sorted ascending, values aligned with them.
    assert_eq!(batch.rows, vec![0, 3, 4]);
    let label = batch.columns.get(&FieldId(2)).unwrap();
    assert_eq!(label[0], serde_json::json!("apple"));
    assert_eq!(label[1], serde_json::json!("mango"));
    assert_eq!(label[2], serde_json::Value::Null);
    let id = batch.columns.get(&FieldId(1)).unwrap();
    assert_eq!(id[0], serde_json::json!(5));
    // Row 3's id is null in the fixture.
    assert_eq!(id[1], serde_json::Value::Null);
    assert_eq!(id[2], serde_json::json!(9));
}

#[tokio::test]
async fn absent_fields_follow_the_null_fill_rules() {
    let store = ram_store();
    let fixture = fixture(vec![5]);
    let size = seed_fixture(&store, "part.parquet", &fixture).await;
    let factory = ParquetScannerFactory::new(
        store.clone(),
        ByteLimiter::new(1024 * 1024),
        embedding_field(),
    );
    let mut scanner = factory.open(&file_info("part.parquet", size, 5)).unwrap();

    // A field the file predates (id 9) is served as all-null rows when it is
    // nullable — the column was added after this file was written.
    let added_later = |nullable| Field {
        id: FieldId(9),
        name: "added_later".into(),
        data_type: DataType::Int64,
        nullable,
    };
    let batch = scanner
        .scan_batch(
            0,
            0..5,
            &tarn_query::batch::ScanColumns {
                vector: false,
                scalars: vec![added_later(true), id_field()],
            },
        )
        .await
        .unwrap();
    assert_eq!(int_values(batch.scalars.first().unwrap()), vec![None; 5]);
    // The null-filled column still occupies its slot without shifting the
    // physically present column that follows it.
    assert_eq!(
        int_values(batch.scalars.get(1).unwrap()),
        vec![Some(5), Some(6), Some(7), None, Some(9)]
    );

    // A required field the file predates cannot be served: added-required
    // columns with defaults are not supported, so the scan fails.
    let missing = scanner
        .scan_batch(
            0,
            0..5,
            &tarn_query::batch::ScanColumns {
                vector: false,
                scalars: vec![added_later(false)],
            },
        )
        .await
        .unwrap_err();
    assert!(
        matches!(missing, ScanError::Unsupported { .. }),
        "{missing}"
    );

    // A file whose trailing bytes are not a Parquet footer is corrupt.
    store
        .create_new("junk.parquet", b"not a parquet file at all".as_slice())
        .await
        .unwrap();
    let mut junk = factory.open(&file_info("junk.parquet", 26, 1)).unwrap();
    let err = junk.metadata().await.unwrap_err();
    assert!(matches!(err, ScanError::Corrupt { .. }), "{err}");
}

#[tokio::test]
async fn renames_resolve_by_id_and_readd_names_do_not_leak() {
    let store = ram_store();
    // v1 writes `year` (id 2) and `flag` (id 3); v2 renames the id-2 column
    // to `yr` and re-adds the name `flag` under a fresh id 9. The id contract
    // binds each file's values to the right field in both generations.
    let old = ParquetFixture {
        columns: vec![
            FixtureColumn {
                id: 1,
                name: "id".into(),
                values: ScalarValues::Int64(vec![Some(1), Some(2)]),
                nullable: false,
            },
            FixtureColumn {
                id: 2,
                name: "year".into(),
                values: ScalarValues::Int64(vec![Some(2023), Some(2024)]),
                nullable: true,
            },
            FixtureColumn {
                id: 3,
                name: "flag".into(),
                values: ScalarValues::String(vec![Some("old".into()), Some("old".into())]),
                nullable: true,
            },
        ],
        row_groups: vec![2],
        ..ParquetFixture::default()
    };
    let new = ParquetFixture {
        columns: vec![
            FixtureColumn {
                id: 1,
                name: "id".into(),
                values: ScalarValues::Int64(vec![Some(3), Some(4)]),
                nullable: false,
            },
            FixtureColumn {
                id: 2,
                name: "yr".into(),
                values: ScalarValues::Int64(vec![Some(2025), Some(2026)]),
                nullable: true,
            },
            FixtureColumn {
                id: 9,
                name: "flag".into(),
                values: ScalarValues::String(vec![Some("new".into()), Some("new".into())]),
                nullable: true,
            },
        ],
        row_groups: vec![2],
        ..ParquetFixture::default()
    };
    let old_size = seed_fixture(&store, "v1.parquet", &old).await;
    let new_size = seed_fixture(&store, "v2.parquet", &new).await;
    let factory =
        ParquetScannerFactory::new(store, ByteLimiter::new(1024 * 1024), embedding_field());
    // The current schema speaks v2 names; the ids do the binding.
    let year = Field {
        id: FieldId(2),
        name: "yr".into(),
        data_type: DataType::Int64,
        nullable: true,
    };
    let flag = Field {
        id: FieldId(9),
        name: "flag".into(),
        data_type: DataType::String,
        nullable: true,
    };
    let columns = tarn_query::batch::ScanColumns {
        vector: false,
        scalars: vec![year, flag],
    };

    let mut old_file = factory.open(&file_info("v1.parquet", old_size, 2)).unwrap();
    let batch = old_file.scan_batch(0, 0..2, &columns).await.unwrap();
    // The renamed column still serves id 2 under its old physical name.
    assert_eq!(
        int_values(batch.scalars.first().unwrap()),
        vec![Some(2023), Some(2024)]
    );
    // The old file's `flag` (id 3) must not leak into the new field id 9.
    assert_eq!(str_values(batch.scalars.get(1).unwrap()), vec![None, None]);

    let mut new_file = factory.open(&file_info("v2.parquet", new_size, 2)).unwrap();
    let batch = new_file.scan_batch(0, 0..2, &columns).await.unwrap();
    assert_eq!(
        int_values(batch.scalars.first().unwrap()),
        vec![Some(2025), Some(2026)]
    );
    assert_eq!(
        str_values(batch.scalars.get(1).unwrap()),
        vec![Some("new".into()), Some("new".into())]
    );
}

#[tokio::test]
async fn vector_fields_added_later_serve_unusable_rows() {
    let store = ram_store();
    let fixture = ParquetFixture {
        columns: vec![id_column(), label_column()],
        vector: None,
        row_groups: vec![2],
        ..ParquetFixture::default()
    };
    let size = seed_fixture(&store, "old.parquet", &fixture).await;
    let factory =
        ParquetScannerFactory::new(store, ByteLimiter::new(1024 * 1024), embedding_field());
    let mut scanner = factory.open(&file_info("old.parquet", size, 2)).unwrap();
    let batch = scanner
        .scan_batch(
            0,
            0..2,
            &tarn_query::batch::ScanColumns {
                vector: true,
                scalars: vec![],
            },
        )
        .await
        .unwrap();
    // A file predating the vector field carries no vectors: every row is
    // unusable and none can score.
    assert_eq!(batch.vector.validity, Validity::AllNull);
    assert_eq!(batch.vector.slice(0), &[] as &[f32]);
}

/// Scrambled row values for the large-fixture projection test: distinct per
/// row, so a wrong page-to-row mapping cannot collide into a passing assert.
fn scrambled(row: usize) -> serde_json::Value {
    let value =
        (u64::try_from(row).expect("row fits u64")).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 1;
    serde_json::json!(i64::try_from(value).expect("value fits i64"))
}

#[tokio::test]
async fn page_fetched_projection_matches_the_whole_chunk() {
    // The same data written with and without the writer's offset index: the
    // index only narrows what is fetched, never what the rows contain, so
    // both paths must serve the same hand-derived values (dictionary-encoded
    // strings, nulls, and row-group boundary rows included).
    for with_index in [true, false] {
        let store = ram_store();
        let fixture = ParquetFixture {
            columns: vec![id_column(), label_column()],
            row_groups: vec![3, 2],
            offset_index_disabled: !with_index,
            statistics: (!with_index).then_some(EnabledStatistics::Chunk),
            ..ParquetFixture::default()
        };
        let key = if with_index {
            "indexed.parquet"
        } else {
            "plain.parquet"
        };
        let size = seed_fixture(&store, key, &fixture).await;
        let factory =
            ParquetScannerFactory::new(store, ByteLimiter::new(1024 * 1024), embedding_field());
        let mut scanner = factory.open(&file_info(key, size, 5)).unwrap();
        for (group, requested) in [(0usize, vec![2usize, 0, 1]), (1usize, vec![4usize, 3])] {
            let batch = scanner
                .fetch_rows(group, &requested, &[label_field(), id_field()])
                .await
                .unwrap();
            let label = batch.columns.get(&FieldId(2)).expect("label column");
            let id = batch.columns.get(&FieldId(1)).expect("id column");
            if group == 0 {
                assert_eq!(batch.rows, vec![0, 1, 2], "key {key}");
                assert_eq!(
                    label,
                    &[
                        serde_json::json!("apple"),
                        serde_json::json!("zebra"),
                        serde_json::Value::Null,
                    ],
                    "key {key}"
                );
                assert_eq!(
                    id,
                    &[
                        serde_json::json!(5),
                        serde_json::json!(6),
                        serde_json::json!(7),
                    ],
                    "key {key}"
                );
            } else {
                assert_eq!(batch.rows, vec![3, 4], "key {key}");
                assert_eq!(
                    label,
                    &[serde_json::json!("mango"), serde_json::Value::Null],
                    "key {key}"
                );
                assert_eq!(
                    id,
                    &[serde_json::Value::Null, serde_json::json!(9)],
                    "key {key}"
                );
            }
        }
    }
}

#[tokio::test]
async fn page_fetch_limits_the_read_to_the_covered_pages() {
    // 200k incompressible i64 rows: the chunk spans ~1.6 MB across two 1 MiB
    // pages, so a clustered three-row projection must pay for one page plus
    // the footer probe and the offset index — not the whole chunk.
    let count = 200_000usize;
    let values: Vec<Option<i64>> = (0..count)
        .map(|row| {
            let value = (u64::try_from(row).expect("row fits u64"))
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                >> 1;
            Some(i64::try_from(value).expect("value fits i64"))
        })
        .collect();
    let fixture = ParquetFixture {
        columns: vec![FixtureColumn {
            id: 1,
            name: "id".into(),
            values: ScalarValues::Int64(values),
            nullable: false,
        }],
        row_groups: vec![count],
        ..ParquetFixture::default()
    };
    let bytes = fixture.write();
    let size = u64::try_from(bytes.len()).expect("fixture size");
    let store = ram_store();
    store.create_new("big.parquet", bytes).await.unwrap();

    let meter = Arc::new(ReadMeter::default());
    let factory = ParquetScannerFactory::new(
        store.with_meter(meter.clone()),
        ByteLimiter::new(64 * 1024 * 1024),
        embedding_field(),
    );
    let mut scanner = factory
        .open(&file_info(
            "big.parquet",
            size,
            u64::try_from(count).expect("rows fit u64"),
        ))
        .unwrap();
    let batch = scanner
        .fetch_rows(0, &[60_007, 60_000, 60_003], &[id_field()])
        .await
        .unwrap();
    assert_eq!(batch.rows, vec![60_000, 60_003, 60_007]);
    let id = batch.columns.get(&FieldId(1)).expect("id column");
    assert_eq!(
        id,
        &[scrambled(60_000), scrambled(60_003), scrambled(60_007)]
    );
    let reads = meter.snapshot();
    assert_eq!(reads.object_gets, 0);
    assert_eq!(
        reads.range_gets, 3,
        "footer probe + offset index + one page window"
    );
    assert!(
        reads.bytes_read < 1_200_000,
        "clustered projection read {} bytes, expected one page window",
        reads.bytes_read
    );
}

#[tokio::test]
async fn projection_without_an_offset_index_falls_back_to_the_chunk() {
    let store = ram_store();
    let fixture = ParquetFixture {
        columns: vec![id_column(), label_column()],
        row_groups: vec![5],
        offset_index_disabled: true,
        statistics: Some(EnabledStatistics::Chunk),
        ..ParquetFixture::default()
    };
    let size = seed_fixture(&store, "plain.parquet", &fixture).await;
    let meter = Arc::new(ReadMeter::default());
    let factory = ParquetScannerFactory::new(
        store.with_meter(meter.clone()),
        ByteLimiter::new(1024 * 1024),
        embedding_field(),
    );
    let mut scanner = factory.open(&file_info("plain.parquet", size, 5)).unwrap();
    let batch = scanner.fetch_rows(0, &[4, 0], &[id_field()]).await.unwrap();
    assert_eq!(batch.rows, vec![0, 4]);
    assert_eq!(
        batch.columns.get(&FieldId(1)).expect("id column"),
        &[serde_json::json!(5), serde_json::json!(9)]
    );
    let reads = meter.snapshot();
    assert_eq!(reads.range_gets, 2, "footer probe + one whole-column chunk");
}

#[tokio::test]
async fn meta_cache_reuses_footers_and_offset_indexes_across_scanners() {
    let store = ram_store();
    let indexed_fixture = fixture(vec![3, 2]);
    let indexed_size = seed_fixture(&store, "indexed.parquet", &indexed_fixture).await;
    let plain_fixture = ParquetFixture {
        columns: vec![id_column(), label_column()],
        row_groups: vec![5],
        offset_index_disabled: true,
        statistics: Some(EnabledStatistics::Chunk),
        ..ParquetFixture::default()
    };
    let plain_size = seed_fixture(&store, "plain.parquet", &plain_fixture).await;

    let meta_cache = ParquetMetaCache::new();

    // First pass populates both footer and offset-index entries.
    let cold_meter = Arc::new(ReadMeter::default());
    let cold_factory = ParquetScannerFactory::with_meta_cache(
        store.with_meter(Arc::clone(&cold_meter)),
        ByteLimiter::new(1024 * 1024),
        embedding_field(),
        meta_cache.clone(),
    );
    let mut scanner = cold_factory
        .open(&file_info("indexed.parquet", indexed_size, 5))
        .unwrap();
    let cold_layout = scanner.metadata().await.unwrap();
    let cold_batch = scanner.fetch_rows(0, &[0, 2], &[id_field()]).await.unwrap();
    assert_eq!(
        cold_meter.snapshot().range_gets,
        3,
        "cold indexed read fetches footer + offset index + data page"
    );

    // Second factory sharing the same cache serves metadata with zero store
    // reads and projection with only the data page window.
    let warm_meter = Arc::new(ReadMeter::default());
    let warm_factory = ParquetScannerFactory::with_meta_cache(
        store.with_meter(Arc::clone(&warm_meter)),
        ByteLimiter::new(1024 * 1024),
        embedding_field(),
        meta_cache.clone(),
    );
    let mut warm_scanner = warm_factory
        .open(&file_info("indexed.parquet", indexed_size, 5))
        .unwrap();
    let warm_layout = warm_scanner.metadata().await.unwrap();
    assert_eq!(warm_layout.row_groups.len(), cold_layout.row_groups.len());
    assert_eq!(
        warm_meter.snapshot().range_gets,
        0,
        "warm metadata call must not touch the store"
    );
    let warm_batch = warm_scanner
        .fetch_rows(0, &[0, 2], &[id_field()])
        .await
        .unwrap();
    assert_eq!(warm_batch.rows, cold_batch.rows);
    assert_eq!(warm_batch.columns, cold_batch.columns);
    assert_eq!(
        warm_meter.snapshot().range_gets,
        1,
        "warm projection reads only the data page window"
    );

    // Absence of an offset index is an immutable property of the file and is
    // cached alongside the footer.
    let mut plain_cold = cold_factory
        .open(&file_info("plain.parquet", plain_size, 5))
        .unwrap();
    plain_cold
        .fetch_rows(0, &[0, 4], &[id_field()])
        .await
        .unwrap();

    let plain_meter = Arc::new(ReadMeter::default());
    let plain_factory = ParquetScannerFactory::with_meta_cache(
        store.with_meter(Arc::clone(&plain_meter)),
        ByteLimiter::new(1024 * 1024),
        embedding_field(),
        meta_cache,
    );
    let mut plain_warm = plain_factory
        .open(&file_info("plain.parquet", plain_size, 5))
        .unwrap();
    let batch = plain_warm
        .fetch_rows(0, &[0, 4], &[id_field()])
        .await
        .unwrap();
    assert_eq!(
        batch.columns.get(&FieldId(1)).expect("id column"),
        &[serde_json::json!(5), serde_json::json!(9)]
    );
    assert_eq!(
        plain_meter.snapshot().range_gets,
        1,
        "warm plain projection reads only the column chunk"
    );
}

#[tokio::test]
async fn meta_cache_isolates_identical_keys_across_distinct_stores() {
    let store_a = ram_store();
    let store_b = ram_store();
    let size_a = seed_fixture(&store_a, "part.parquet", &fixture(vec![5])).await;
    let size_b = seed_fixture(&store_b, "part.parquet", &fixture(vec![2, 3])).await;

    let meta_cache = ParquetMetaCache::new();
    let factory_a = ParquetScannerFactory::with_meta_cache(
        store_a,
        ByteLimiter::new(1024 * 1024),
        embedding_field(),
        meta_cache.clone(),
    );
    let factory_b = ParquetScannerFactory::with_meta_cache(
        store_b,
        ByteLimiter::new(1024 * 1024),
        embedding_field(),
        meta_cache,
    );

    let layout_a = factory_a
        .open(&file_info("part.parquet", size_a, 5))
        .unwrap()
        .metadata()
        .await
        .unwrap();
    let layout_b = factory_b
        .open(&file_info("part.parquet", size_b, 5))
        .unwrap()
        .metadata()
        .await
        .unwrap();
    assert_eq!(layout_a.row_groups.len(), 1);
    assert_eq!(layout_b.row_groups.len(), 2);
}

#[tokio::test]
async fn meta_cache_never_caches_missing_files() {
    let store = ram_store();
    let meta_cache = ParquetMetaCache::new();
    let factory = ParquetScannerFactory::with_meta_cache(
        store.clone(),
        ByteLimiter::new(1024 * 1024),
        embedding_field(),
        meta_cache.clone(),
    );
    let err = factory
        .open(&file_info("late.parquet", 128, 5))
        .unwrap()
        .metadata()
        .await
        .unwrap_err();
    assert!(matches!(err, ScanError::Store { .. }), "{err}");

    let size = seed_fixture(&store, "late.parquet", &fixture(vec![5])).await;
    let factory = ParquetScannerFactory::with_meta_cache(
        store,
        ByteLimiter::new(1024 * 1024),
        embedding_field(),
        meta_cache,
    );
    let layout = factory
        .open(&file_info("late.parquet", size, 5))
        .unwrap()
        .metadata()
        .await
        .unwrap();
    assert_eq!(layout.row_groups.len(), 1);
}
