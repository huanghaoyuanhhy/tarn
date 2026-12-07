//! End-to-end tests for the Iceberg snapshot reader over the `ram` object
//! store. The fixture table is generated in-process by the `test-fixtures`
//! feature with the `iceberg` crate's own manifest writers.

use tarn_core::schema::DataType;
use tarn_core::source::{Credentials, S3ProviderConfig, SourceSpec};
use tarn_format_iceberg::fixtures::{DeleteShape, sample_table, sample_table_with_deletes};
use tarn_format_iceberg::{IcebergReader, PathResolver, ReaderError};
use tarn_storage::opendal::ObjectStore;

const TABLE_ROOT: &str = "table";

fn ram_reader(store: ObjectStore) -> IcebergReader {
    let resolver = PathResolver::from_source_spec(&SourceSpec::Ram).expect("ram resolver");
    IcebergReader::new(store, resolver)
}

fn s3_resolver(bucket: &str) -> PathResolver {
    PathResolver::from_source_spec(&SourceSpec::S3(S3ProviderConfig {
        bucket: bucket.into(),
        base_path: String::new(),
        region: None,
        endpoint: None,
        force_path_style: false,
        cred: Credentials::Anonymous,
    }))
    .expect("s3 resolver")
}

#[tokio::test]
async fn reads_current_snapshot_with_schema_and_statistics() {
    let store = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();
    sample_table().await.seed(&store).await;

    let snapshot = ram_reader(store)
        .current_snapshot(TABLE_ROOT)
        .await
        .expect("snapshot reads");

    assert_eq!(snapshot.snapshot_id, Some(1));
    assert_eq!(snapshot.total_data_files(), 1);
    assert_eq!(snapshot.total_records(), 3);

    assert_eq!(
        snapshot.schema.fields,
        [
            tarn_core::schema::Field {
                id: tarn_core::schema::FieldId(1),
                name: "id".into(),
                data_type: DataType::Int64,
                nullable: false,
            },
            tarn_core::schema::Field {
                id: tarn_core::schema::FieldId(2),
                name: "label".into(),
                data_type: DataType::String,
                nullable: true,
            },
            tarn_core::schema::Field {
                id: tarn_core::schema::FieldId(3),
                name: "embedding".into(),
                data_type: DataType::List {
                    element: Box::new(DataType::Float32),
                },
                nullable: true,
            },
        ]
    );

    let file = &snapshot.data_files[0];
    assert_eq!(file.path, "table/data/part-a.parquet");
    assert_eq!(file.file_size_in_bytes, 1024);
    assert_eq!(file.record_count, 3);
    assert_eq!(
        file.statistics
            .lower_bounds
            .get(&tarn_core::schema::FieldId(1)),
        Some(&serde_json::json!(5)),
        "id lower bound normalizes to a JSON number"
    );
    assert_eq!(
        file.statistics
            .upper_bounds
            .get(&tarn_core::schema::FieldId(2)),
        Some(&serde_json::json!("zebra"))
    );
    assert_eq!(
        file.statistics
            .null_counts
            .get(&tarn_core::schema::FieldId(2)),
        Some(&1)
    );
}

#[tokio::test]
async fn rejects_tables_outside_the_source() {
    let store = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();
    let mut sample = sample_table().await;
    // Point the manifest list at a bucket the Source does not own. The
    // resolver carries the S3 Source identity while the ram store backs it.
    sample.metadata["snapshots"][0]["manifest-list"] =
        serde_json::json!("s3://other-bucket/table/metadata/snap-1.avro");
    sample.seed(&store).await;

    let reader = IcebergReader::new(store, s3_resolver("fixture-bucket"));
    let error = reader
        .current_snapshot(TABLE_ROOT)
        .await
        .expect_err("foreign bucket is corrupt");
    assert!(matches!(error, ReaderError::Corrupt(_)), "{error}");
    assert!(
        error.to_string().contains("other-bucket"),
        "the corruption message names the foreign bucket: {error}"
    );
}

#[tokio::test]
async fn reports_missing_references_and_tables() {
    let store = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();
    // Metadata present but the manifest list was never written.
    let sample = sample_table().await;
    let (key, metadata) = sample
        .objects_with_metadata()
        .pop()
        .expect("metadata is the last object");
    store.create_new(&key, metadata).await.unwrap();
    let error = ram_reader(store.clone())
        .current_snapshot(TABLE_ROOT)
        .await
        .expect_err("missing manifest list");
    assert!(matches!(error, ReaderError::ObjectNotFound(_)), "{error}");

    let error = ram_reader(store)
        .current_snapshot("nowhere")
        .await
        .expect_err("no metadata at all");
    assert!(matches!(error, ReaderError::TableNotFound(_)), "{error}");
}

/// Version discovery must pick the highest `v{N}` document, refuse a
/// same-version tie, and fall back to the hint file only when listing
/// finds nothing. Each case makes its choice observable: the two version
/// documents carry different snapshot ids over the same manifest list, so
/// the returned state names the exact document and snapshot that was read.
#[tokio::test]
async fn discovers_metadata_versions_and_hint_files() {
    // v1 and v2 differ only in their snapshot id; both reference the same
    // seeded manifest list, so success with snapshot id 777 and a
    // v2.metadata.json location proves v2 was chosen.
    let sample = sample_table().await;
    let store = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();
    // Seed the fixture's manifest list and manifest objects; the metadata
    // document is replaced below by two custom versions.
    for (key, bytes) in &sample.objects {
        store.create_new(key, bytes.clone()).await.unwrap();
    }
    let v1 = sample.metadata.clone();
    let mut v2 = sample.metadata.clone();
    v2["current-snapshot-id"] = serde_json::json!(777);
    v2["snapshots"][0]["snapshot-id"] = serde_json::json!(777);
    store
        .create_new(
            "table/metadata/v1.metadata.json",
            serde_json::to_vec(&v1).unwrap(),
        )
        .await
        .unwrap();
    store
        .create_new(
            "table/metadata/v2.metadata.json",
            serde_json::to_vec(&v2).unwrap(),
        )
        .await
        .unwrap();

    let snapshot = ram_reader(store)
        .current_snapshot(TABLE_ROOT)
        .await
        .expect("the highest version wins");
    assert_eq!(snapshot.snapshot_id, Some(777));
    assert_eq!(
        snapshot.metadata_location,
        "table/metadata/v2.metadata.json"
    );
    assert_eq!(snapshot.total_data_files(), 1);
}

/// Two metadata files claiming the same version are ambiguous: discovery
/// refuses rather than picking one arbitrarily.
#[tokio::test]
async fn an_equal_version_tie_is_refused() {
    let store = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();
    let metadata =
        tarn_storage::Bytes::from(serde_json::to_vec(&sample_table().await.metadata).unwrap());
    // Catalog-backed commits write `v{N}-{uuid}.metadata.json`; two with
    // the same N have no defined winner.
    store
        .create_new(
            "table/metadata/v1-0e41fd35-14ca-45be-9d3f-4ff237c3191e.metadata.json",
            metadata.clone(),
        )
        .await
        .unwrap();
    store
        .create_new(
            "table/metadata/v1-5bd6b9b2-1a14-4a5e-8c6b-58ba54ba1d33.metadata.json",
            metadata,
        )
        .await
        .unwrap();
    let error = ram_reader(store)
        .current_snapshot(TABLE_ROOT)
        .await
        .expect_err("same-version documents are ambiguous");
    assert!(matches!(error, ReaderError::Corrupt(_)), "{error}");
    assert!(
        error.to_string().contains("ambiguous metadata version 1"),
        "{error}"
    );
}

/// With no `v{N}` file for listing to find, discovery reads the hint file
/// and derives the `v{N}.metadata.json` key from it.
#[tokio::test]
async fn the_hint_file_is_only_a_fallback() {
    let store = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();
    // Hint names v2; nothing else is in the store, so the fallback branch
    // runs and the missing v2 document is what the error names.
    store
        .create_new("table/metadata/version-hint.text", b"2".as_slice())
        .await
        .unwrap();
    let error = ram_reader(store)
        .current_snapshot(TABLE_ROOT)
        .await
        .expect_err("the hint names v2, which does not exist");
    assert!(matches!(error, ReaderError::TableNotFound(_)), "{error}");
    assert_eq!(
        error.to_string(),
        "no Iceberg table metadata found under `table/metadata/v2.metadata.json`"
    );

    // A hint the reader cannot parse is corruption, not a missing table.
    let store = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();
    store
        .create_new("table/metadata/version-hint.text", b"latest".as_slice())
        .await
        .unwrap();
    let error = ram_reader(store)
        .current_snapshot(TABLE_ROOT)
        .await
        .expect_err("unparseable hint");
    assert!(matches!(error, ReaderError::Corrupt(_)), "{error}");
    assert!(
        error
            .to_string()
            .contains("unparseable `version-hint.text`"),
        "{error}"
    );
}

#[tokio::test]
async fn reads_empty_tables_without_snapshots() {
    let store = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();
    let mut sample = sample_table().await;
    sample.metadata["snapshots"] = serde_json::json!([]);
    sample
        .metadata
        .as_object_mut()
        .unwrap()
        .remove("current-snapshot-id");
    sample.seed(&store).await;

    let snapshot = ram_reader(store)
        .current_snapshot(TABLE_ROOT)
        .await
        .expect("empty table reads");
    assert_eq!(snapshot.snapshot_id, None);
    assert_eq!(snapshot.total_data_files(), 0);
    assert_eq!(snapshot.total_records(), 0);
    assert_eq!(snapshot.schema.fields.len(), 3);
}

#[tokio::test]
async fn surfaces_position_delete_files() {
    let store = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();
    sample_table_with_deletes(DeleteShape::AlivePositionDeletes)
        .await
        .seed(&store)
        .await;

    let snapshot = ram_reader(store)
        .current_snapshot(TABLE_ROOT)
        .await
        .expect("position deletes are surfaced, not refused");
    assert_eq!(snapshot.total_data_files(), 1);
    assert_eq!(snapshot.position_deletes.len(), 1);
    let delete = &snapshot.position_deletes[0];
    assert_eq!(delete.path, "table/data/deletes-1.parquet");
    assert_eq!(delete.record_count, 1);
    assert_eq!(delete.sequence_number, 0);
    // Data files keep their metadata URI so delete entries can match them.
    assert_eq!(
        snapshot.data_files[0].uri,
        "s3://fixture-bucket/table/data/part-a.parquet"
    );
    assert_eq!(snapshot.data_files[0].sequence_number, 0);
}

#[tokio::test]
async fn rejects_snapshots_with_equality_deletes() {
    let store = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();
    sample_table_with_deletes(DeleteShape::AliveEqualityDeletes)
        .await
        .seed(&store)
        .await;

    let error = ram_reader(store)
        .current_snapshot(TABLE_ROOT)
        .await
        .expect_err("equality deletes must fail the snapshot");
    assert!(matches!(error, ReaderError::Unsupported(_)), "{error}");
    assert!(
        error.to_string().contains("equality delete files"),
        "the error names the unapplied deletes: {error}"
    );
}

#[tokio::test]
async fn tolerates_tombstoned_delete_manifests() {
    let store = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();
    sample_table_with_deletes(DeleteShape::TombstonedPositionDeletes)
        .await
        .seed(&store)
        .await;

    let snapshot = ram_reader(store)
        .current_snapshot(TABLE_ROOT)
        .await
        .expect("tombstoned delete manifests do not change visibility");
    assert_eq!(snapshot.total_data_files(), 1);
    assert_eq!(snapshot.total_records(), 3);
    assert_eq!(snapshot.position_deletes.len(), 0);
}
