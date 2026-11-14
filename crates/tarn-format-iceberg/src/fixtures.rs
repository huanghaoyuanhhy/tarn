//! In-process Iceberg test tables, generated with the `iceberg` crate's own
//! writers so readers are exercised against real Avro bytes.
//!
//! Enabled by the `test-fixtures` feature; never compiled into production
//! builds.

use std::collections::HashMap;

use iceberg::io::FileIO;
use iceberg::spec::{
    DataContentType, DataFileBuilder, DataFileFormat, Datum, ListType, ManifestFile,
    ManifestListWriter, ManifestWriterBuilder, NestedField, PartitionSpec, PrimitiveType,
    Schema as IcebergSchema, SchemaRef, Type,
};
use serde_json::{Value, json};

/// A generated Iceberg table: one snapshot, one manifest, one data file with
/// statistics.
///
/// The schema is `id` (long, required), `label` (string), `embedding`
/// (list<float>); the data file has bounds `id` in 5..=9, `label` from
/// `apple` to `zebra`, and one null `label`.
pub struct SampleTable {
    /// Root the table lives under, relative to the Source.
    pub table_root: String,
    /// The v2 metadata document; mutate it before seeding to test corruption
    /// or reference changes.
    pub metadata: Value,
    /// Manifest list and manifest bytes at their bucket-relative keys.
    pub objects: Vec<(String, Vec<u8>)>,
}

impl SampleTable {
    /// Every object of the table including the serialized metadata document,
    /// ready to seed a store.
    ///
    /// # Panics
    /// Panics when the (fixture-controlled) metadata cannot serialize.
    #[must_use]
    pub fn objects_with_metadata(&self) -> Vec<(String, Vec<u8>)> {
        let mut objects = self.objects.clone();
        let metadata_key = format!("{}/metadata/v1.metadata.json", self.table_root);
        objects.push((
            metadata_key,
            serde_json::to_vec(&self.metadata).expect("fixture metadata serializes"),
        ));
        objects
    }

    /// Seed the table into an object store with atomic creates.
    ///
    /// # Panics
    /// Panics when an object key already exists or the store fails.
    pub async fn seed(&self, store: &tarn_storage::opendal::ObjectStore) {
        for (key, bytes) in self.objects_with_metadata() {
            store
                .create_new(&key, &bytes)
                .await
                .expect("fixture object seeds");
        }
    }
}

/// Which delete-file layout a fixture table carries alongside its data.
#[derive(Clone, Copy)]
pub enum DeleteShape {
    /// No delete manifests: the plain sample table.
    None,
    /// One alive position-delete entry at the snapshot's sequence number.
    AlivePositionDeletes,
    /// One alive equality-delete entry at the snapshot's sequence number.
    AliveEqualityDeletes,
    /// A position-delete manifest whose only entry is a tombstone, the shape
    /// overwrite operations leave behind: it must not change visibility.
    TombstonedPositionDeletes,
}

/// Generate the sample table under the default `s3://fixture-bucket` base.
///
/// # Panics
/// Panics on writer failures; fixtures are expected to be infallible.
pub async fn sample_table() -> SampleTable {
    sample_table_with_deletes_at("s3://fixture-bucket", DeleteShape::None).await
}

/// Generate the sample table carrying the given delete-file layout.
///
/// # Panics
/// Panics on writer failures; fixtures are expected to be infallible.
pub async fn sample_table_with_deletes(shape: DeleteShape) -> SampleTable {
    sample_table_with_deletes_at("s3://fixture-bucket", shape).await
}

/// The data file's declared statistics: the counts and bounds the manifest
/// publishes for the fixture's one data file. Harnesses whose real Parquet
/// file carries different rows (the build validates indexed rows against
/// the plan's pinned counts) override these to match the actual bytes.
#[derive(Clone, Copy)]
pub struct DataFileDeclarations {
    pub record_count: u64,
    pub file_size_in_bytes: u64,
    /// The `id` column's declared lower and upper bounds.
    pub id_bounds: (i64, i64),
    /// The `label` column's declared null count.
    pub label_nulls: u64,
}

impl DataFileDeclarations {
    /// The default three-row fixture: ids 5..=9, one null label, 1 KiB.
    #[must_use]
    pub const fn three_rows() -> Self {
        Self {
            record_count: 3,
            file_size_in_bytes: 1024,
            id_bounds: (5, 9),
            label_nulls: 1,
        }
    }
}

/// Generate the sample table with the data file's declared statistics
/// overridden (and no delete manifests): the same schema, URIs and
/// snapshot shape as [`sample_table`], sized for harnesses whose real
/// data file holds more rows than the three-row default.
///
/// # Panics
/// Panics on writer failures; fixtures are expected to be infallible.
pub async fn sample_table_with_counts(declared: DataFileDeclarations) -> SampleTable {
    sample_table_with_deletes_and_counts("s3://fixture-bucket", DeleteShape::None, declared).await
}

/// Generate the sample table whose URIs share one location base.
///
/// The base is everything before the table path: `s3://bucket` for object
/// storage, or `file:///some/root` for local-directory testing. With an
/// empty base the URIs are scheme-less keys.
///
/// # Panics
/// Panics on writer failures; fixtures are expected to be infallible.
pub async fn sample_table_with_deletes_at(location_base: &str, shape: DeleteShape) -> SampleTable {
    sample_table_with_deletes_and_counts(location_base, shape, DataFileDeclarations::three_rows())
        .await
}

/// The shared generator: the fixture table's manifests, with the data
/// file's declared statistics threaded through.
///
/// # Panics
/// Panics on writer failures; fixtures are expected to be infallible.
async fn sample_table_with_deletes_and_counts(
    location_base: &str,
    shape: DeleteShape,
    declared: DataFileDeclarations,
) -> SampleTable {
    let prefix = if location_base.is_empty() {
        String::new()
    } else {
        format!("{location_base}/")
    };
    let file_io = FileIO::new_with_memory();
    let schema = fixture_schema();

    let manifest_uri = format!("{prefix}table/metadata/manifest-1.avro");
    let deletes_uri = format!("{prefix}table/metadata/manifest-1-deletes.avro");
    let list_uri = format!("{prefix}table/metadata/snap-1.avro");

    let output = file_io.new_output(&manifest_uri).expect("fixture output");
    let mut writer = ManifestWriterBuilder::new(
        output,
        Some(1),
        schema.clone(),
        PartitionSpec::unpartition_spec(),
    )
    .build_v2_data();
    let lower = HashMap::from([
        (1, Datum::long(declared.id_bounds.0)),
        (2, Datum::string("apple")),
    ]);
    let upper = HashMap::from([
        (1, Datum::long(declared.id_bounds.1)),
        (2, Datum::string("zebra")),
    ]);
    let nulls = HashMap::from([(2, declared.label_nulls)]);
    let data_file = DataFileBuilder::default()
        .content(DataContentType::Data)
        .file_path(format!("{prefix}table/data/part-a.parquet"))
        .file_format(DataFileFormat::Parquet)
        .record_count(declared.record_count)
        .file_size_in_bytes(declared.file_size_in_bytes)
        .lower_bounds(lower)
        .upper_bounds(upper)
        .null_value_counts(nulls)
        .build()
        .expect("fixture data file builds");
    writer.add_file(data_file, 0).expect("fixture entry adds");
    let data_manifest = writer
        .write_manifest_file()
        .await
        .expect("fixture manifest writes");

    // Delete manifests are written next to the data manifest; the delete
    // parquet file itself is never created because the metadata reader never
    // opens data or delete files.
    let mut manifests = vec![data_manifest];
    if !matches!(shape, DeleteShape::None) {
        manifests
            .push(write_delete_manifest(&file_io, &schema, &prefix, &deletes_uri, shape).await);
    }

    let list_output = file_io.new_output(&list_uri).expect("fixture list output");
    let list_writer = list_output.writer().await.expect("fixture list writer");
    let mut list_writer = ManifestListWriter::v2(list_writer, 1, None, 0);
    list_writer
        .add_manifests(manifests.into_iter())
        .expect("fixture manifest adds");
    list_writer.close().await.expect("fixture list closes");

    let mut object_uris = vec![manifest_uri.clone()];
    if !matches!(shape, DeleteShape::None) {
        object_uris.push(deletes_uri.clone());
    }
    object_uris.push(list_uri.clone());

    let mut objects = Vec::new();
    for uri in &object_uris {
        let bytes = file_io
            .new_input(uri)
            .expect("fixture input")
            .read()
            .await
            .expect("fixture bytes");
        let key = uri.strip_prefix(&prefix).expect("fixture URI");
        objects.push((key.to_owned(), bytes.to_vec()));
    }

    SampleTable {
        table_root: "table".into(),
        metadata: metadata_document(&prefix),
        objects,
    }
}

/// Write the fixture's delete manifest at `uri` and return it as a
/// manifest-list entry.
///
/// # Panics
/// Panics on writer failures; fixtures are expected to be infallible.
async fn write_delete_manifest(
    file_io: &FileIO,
    schema: &SchemaRef,
    prefix: &str,
    uri: &str,
    shape: DeleteShape,
) -> ManifestFile {
    let content = match shape {
        DeleteShape::AliveEqualityDeletes => DataContentType::EqualityDeletes,
        _ => DataContentType::PositionDeletes,
    };
    let output = file_io.new_output(uri).expect("fixture deletes output");
    let mut writer = ManifestWriterBuilder::new(
        output,
        Some(1),
        schema.clone(),
        PartitionSpec::unpartition_spec(),
    )
    .build_v2_deletes();
    let delete_file = DataFileBuilder::default()
        .content(content)
        .file_path(format!("{prefix}table/data/deletes-1.parquet"))
        .file_format(DataFileFormat::Parquet)
        .record_count(1)
        .file_size_in_bytes(512)
        .build()
        .expect("fixture delete file builds");
    if matches!(shape, DeleteShape::TombstonedPositionDeletes) {
        writer
            .add_delete_file(delete_file, 0, Some(0))
            .expect("fixture tombstone adds");
    } else {
        writer.add_file(delete_file, 0).expect("fixture entry adds");
    }
    writer
        .write_manifest_file()
        .await
        .expect("fixture deletes manifest writes")
}

fn fixture_schema() -> SchemaRef {
    let embedding = Type::List(ListType {
        element_field: NestedField::list_element(4, Type::Primitive(PrimitiveType::Float), false)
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

/// Hand-written v2 metadata document referencing the fixture manifests.
fn metadata_document(prefix: &str) -> Value {
    json!({
        "format-version": 2,
        "table-uuid": "b58eed55-759b-4d1a-9c34-6e165745e2b0",
        "location": format!("{prefix}table"),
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
            "manifest-list": format!("{prefix}table/metadata/snap-1.avro"),
            "summary": {"operation": "append"}
        }]
    })
}
