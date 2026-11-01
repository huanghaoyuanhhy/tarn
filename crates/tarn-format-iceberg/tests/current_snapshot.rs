//! End-to-end tests for the Iceberg snapshot reader over the `ram` object
//! store. Fixtures are generated in-process with the `iceberg` crate's own
//! manifest writers, so the reader is exercised against real Avro bytes.

use std::collections::HashMap;

use iceberg::io::FileIO;
use iceberg::spec::{
    DataContentType, DataFileBuilder, DataFileFormat, Datum, ListType, ManifestListWriter,
    ManifestWriterBuilder, NestedField, PartitionSpec, PrimitiveType, Schema as IcebergSchema,
    SchemaRef, Type,
};
use serde_json::json;
use tarn_core::schema::DataType;
use tarn_core::source::SourceSpec;
use tarn_format_iceberg::{IcebergReader, PathResolver, ReaderError};
use tarn_storage::opendal::ObjectStore;

const FIXTURE_BUCKET: &str = "fixture-bucket";
const TABLE_ROOT: &str = "table";
const MANIFEST_LIST_URI: &str = "s3://fixture-bucket/table/metadata/snap-1.avro";
const MANIFEST_URI: &str = "s3://fixture-bucket/table/metadata/manifest-1.avro";

fn fixture_schema() -> SchemaRef {
    let embedding = Type::List(ListType {
        element_field: NestedField::list_element(
            4,
            Type::Primitive(PrimitiveType::Float),
            false,
        )
        .into(),
    });
    let schema = IcebergSchema::builder()
        .with_fields([
            NestedField::required(1, "id", Type::Primitive(PrimitiveType::Long)).into(),
            NestedField::optional(2, "label", Type::Primitive(PrimitiveType::String)).into(),
            NestedField::optional(3, "embedding", embedding).into(),
        ])
        .build()
        .expect("fixture schema builds");
    schema.into()
}

/// Write one manifest tracking a single data file with statistics, return the
/// bytes of the manifest.
async fn write_manifest(
    file_io: &FileIO,
    schema: SchemaRef,
) -> iceberg::Result<iceberg::spec::ManifestFile> {
    let output = file_io.new_output(MANIFEST_URI)?;
    let mut writer = ManifestWriterBuilder::new(
        output,
        Some(1),
        schema.clone(),
        PartitionSpec::unpartition_spec(),
    )
    .build_v2_data();
    let lower = HashMap::from([(1, Datum::long(5)), (2, Datum::string("apple"))]);
    let upper = HashMap::from([(1, Datum::long(9)), (2, Datum::string("zebra"))]);
    let nulls = HashMap::from([(2, 1u64)]);
    let data_file = DataFileBuilder::default()
        .content(DataContentType::Data)
        .file_path("s3://fixture-bucket/table/data/part-a.parquet".to_string())
        .file_format(DataFileFormat::Parquet)
        .record_count(3)
        .file_size_in_bytes(1024)
        .lower_bounds(lower)
        .upper_bounds(upper)
        .null_value_counts(nulls)
        .build()
        .expect("fixture data file builds");
    writer.add_file(data_file, 0)?;
    writer.write_manifest_file().await
}

/// Write the manifest list for snapshot 1 and return its bytes.
async fn write_manifest_list(
    file_io: &FileIO,
    manifest: iceberg::spec::ManifestFile,
) -> iceberg::Result<()> {
    let output = file_io.new_output(MANIFEST_LIST_URI)?;
    let writer = output.writer().await?;
    let mut list_writer = ManifestListWriter::v2(writer, 1, None, 0);
    list_writer.add_manifests([manifest].into_iter())?;
    list_writer.close().await
}

/// Hand-written v2 metadata document referencing the fixture manifests.
fn metadata_document() -> Vec<u8> {
    json!({
        "format-version": 2,
        "table-uuid": "b58eed55-759b-4d1a-9c34-6e165745e2b0",
        "location": "s3://fixture-bucket/table",
        "last-sequence-number": 0,
        "last-updated-ms": 1_700_000_000_000i64,
        "last-column-id": 4,
        "current-schema-id": 0,
        "schemas": [{
            "type": "struct",
            "schema-id": 0,
            "fields": [
                {"id": 1, "name": "id", "required": true, "type": "long"},
                {"id": 2, "name": "label", "required": false, "type": "string"},
                {"id": 3, "name": "embedding", "required": false, "type": {
                    "type": "list", "element-id": 4, "element": "float", "element-required": false
                }}
            ]
        }],
        "default-spec-id": 0,
        "partition-specs": [{"spec-id": 0, "fields": []}],
        "last-partition-id": 0,
        "default-sort-order-id": 0,
        "sort-orders": [{"order-id": 0, "fields": []}],
        "current-snapshot-id": 1,
        "snapshots": [{
            "snapshot-id": 1,
            "sequence-number": 0,
            "timestamp-ms": 1_700_000_000_000i64,
            "manifest-list": MANIFEST_LIST_URI,
            "summary": {"operation": "append"}
        }]
    })
    .to_string()
    .into_bytes()
}

/// Seed the ram store from the iceberg memory `FileIO` so both agree on keys.
async fn seed_store(
    store: &ObjectStore,
    file_io: &FileIO,
    uris: &[&str],
    documents: &[(&str, Vec<u8>)],
) {
    for uri in uris {
        let bytes = file_io
            .new_input(*uri)
            .expect("input file")
            .read()
            .await
            .expect("fixture bytes");
        let key = uri
            .strip_prefix(&format!("s3://{FIXTURE_BUCKET}/"))
            .expect("fixture URI");
        store
            .create_new(key, &bytes)
            .await
            .expect("seed object into ram store");
    }
    for (key, bytes) in documents {
        store
            .create_new(key, bytes)
            .await
            .expect("seed document into ram store");
    }
}

fn ram_reader(store: ObjectStore) -> IcebergReader {
    let resolver = PathResolver::from_source_spec(&SourceSpec::Ram).expect("ram resolver");
    IcebergReader::new(store, resolver)
}

/// Build the complete fixture: metadata document, manifest list, manifest.
async fn seed_fixture(store: &ObjectStore, mutate_metadata: impl FnOnce(&mut serde_json::Value)) {
    let file_io = FileIO::new_with_memory();
    let schema = fixture_schema();
    let manifest = write_manifest(&file_io, schema).await.expect("manifest writes");
    write_manifest_list(&file_io, manifest)
        .await
        .expect("manifest list writes");

    let mut metadata = serde_json::from_slice::<serde_json::Value>(&metadata_document())
        .expect("fixture metadata parses");
    mutate_metadata(&mut metadata);
    let documents = [(
        "table/metadata/v1.metadata.json",
        serde_json::to_vec(&metadata).expect("metadata serializes"),
    )];
    seed_store(
        store,
        &file_io,
        &[MANIFEST_LIST_URI, MANIFEST_URI],
        &documents,
    )
    .await;
}

#[tokio::test]
async fn reads_current_snapshot_with_schema_and_statistics() {
    let store = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();
    seed_fixture(&store, |_| {}).await;

    let snapshot = ram_reader(store.clone())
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
                name: "id".into(),
                data_type: DataType::Int64,
                nullable: false,
            },
            tarn_core::schema::Field {
                name: "label".into(),
                data_type: DataType::String,
                nullable: true,
            },
            tarn_core::schema::Field {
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
        file.statistics.lower_bounds.get("id"),
        Some(&json!(5)),
        "id lower bound normalizes to a JSON number"
    );
    assert_eq!(
        file.statistics.upper_bounds.get("label"),
        Some(&json!("zebra"))
    );
    assert_eq!(file.statistics.null_counts.get("label"), Some(&1));
}

#[tokio::test]
async fn rejects_tables_outside_the_source() {
    let store = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();
    // Point the manifest list at a bucket the Source does not own. The
    // resolver carries the S3 Source identity while the ram store backs it.
    seed_fixture(&store, |metadata| {
        metadata["snapshots"][0]["manifest-list"] =
            json!("s3://other-bucket/table/metadata/snap-1.avro");
    })
    .await;

    let reader = {
        let spec = tarn_core::source::S3ProviderConfig {
            bucket: FIXTURE_BUCKET.into(),
            base_path: String::new(),
            region: None,
            endpoint: None,
            force_path_style: false,
            cred: tarn_core::source::Credentials::Anonymous,
        };
        let resolver =
            PathResolver::from_source_spec(&SourceSpec::S3(spec)).expect("s3 resolver");
        IcebergReader::new(store.clone(), resolver)
    };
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
    let file_io = FileIO::new_with_memory();
    let documents = [(
        "table/metadata/v1.metadata.json",
        metadata_document(),
    )];
    seed_store(&store, &file_io, &[], &documents).await;
    let error = ram_reader(store.clone())
        .current_snapshot(TABLE_ROOT)
        .await
        .expect_err("missing manifest list");
    assert!(matches!(error, ReaderError::ObjectNotFound(_)), "{error}");

    let error = ram_reader(store.clone())
        .current_snapshot("nowhere")
        .await
        .expect_err("no metadata at all");
    assert!(matches!(error, ReaderError::TableNotFound(_)), "{error}");
}

#[tokio::test]
async fn discovers_metadata_versions_and_hint_files() {
    let store = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();
    let metadata = metadata_document();
    store
        .create_new("table/metadata/v1.metadata.json", &metadata)
        .await
        .unwrap();
    store
        .create_new("table/metadata/v2.metadata.json", &metadata)
        .await
        .unwrap();
    // Unrelated objects must not disturb discovery.
    store
        .create_new("table/data/part-0.parquet", b"parquet")
        .await
        .unwrap();

    // The fixture snapshot references a manifest list that is absent here,
    // but version discovery must succeed before that failure.
    let error = ram_reader(store.clone())
        .current_snapshot(TABLE_ROOT)
        .await
        .expect_err("v2 wins, manifest list missing");
    assert!(matches!(error, ReaderError::ObjectNotFound(_)), "{error}");

    // With only a hint file, discovery falls back to it.
    let store = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();
    store
        .create_new("table/metadata/version-hint.text", b"3")
        .await
        .unwrap();
    store
        .create_new("table/metadata/v3.metadata.json", &metadata)
        .await
        .unwrap();
    let error = ram_reader(store.clone())
        .current_snapshot(TABLE_ROOT)
        .await
        .expect_err("hint file locates v3");
    assert!(matches!(error, ReaderError::ObjectNotFound(_)), "{error}");
}

#[tokio::test]
async fn reads_empty_tables_without_snapshots() {
    let store = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();
    let mut metadata: serde_json::Value =
        serde_json::from_slice(&metadata_document()).unwrap();
    metadata["snapshots"] = json!([]);
    metadata["current-snapshot-id"] = serde_json::Value::Null;
    metadata
        .as_object_mut()
        .unwrap()
        .remove("current-snapshot-id");
    store
        .create_new(
            "table/metadata/v1.metadata.json",
            &serde_json::to_vec(&metadata).unwrap(),
        )
        .await
        .unwrap();

    let snapshot = ram_reader(store.clone())
        .current_snapshot(TABLE_ROOT)
        .await
        .expect("empty table reads");
    assert_eq!(snapshot.snapshot_id, None);
    assert_eq!(snapshot.total_data_files(), 0);
    assert_eq!(snapshot.total_records(), 0);
    assert_eq!(snapshot.schema.fields.len(), 3);
}
