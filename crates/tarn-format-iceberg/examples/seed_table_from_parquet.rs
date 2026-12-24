//! Scratch helper: wrap an existing directory of Parquet files into an
//! Iceberg v2 table so the index-build reader can consume it.
//!
//! ```text
//! cargo run -p tarn-format-iceberg --example seed_table_from_parquet -- \
//!     <fs-root> <table-dir> <data-subdir> <rows-per-file> [uri-prefix]
//! ```
//!
//! When `uri-prefix` is omitted, URIs default to `file://<fs-root>/`. Pass a
//! prefix such as `gs://my-bucket/warehouse/` or `s3://my-bucket/warehouse/`
//! to emit cloud-ready Iceberg metadata whose object keys match the local
//! relative layout before uploading the directory tree.
//!
//! The Parquet files are left untouched; only `metadata/v1.metadata.json`,
//! `metadata/manifest-1.avro` and `metadata/snap-1.avro` are written under
//! `<fs-root>/<table-dir>/`.

#![allow(clippy::too_many_lines)]

use std::collections::HashMap;
use std::path::PathBuf;

use iceberg::io::FileIO;
use iceberg::spec::{
    DataContentType, DataFileBuilder, DataFileFormat, ListType, ManifestListWriter,
    ManifestWriterBuilder, NestedField, PartitionSpec, PrimitiveType, Schema as IcebergSchema,
    Type,
};

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 5 && args.len() != 6 {
        eprintln!(
            "usage: seed_table_from_parquet <fs-root> <table-dir> <data-subdir> <rows-per-file> [uri-prefix]"
        );
        std::process::exit(2);
    }
    let root = args[1].trim_end_matches('/');
    let table_dir = &args[2];
    let data_subdir = &args[3];
    let rows_per_file: u64 = args[4].parse().expect("rows-per-file");
    let prefix = if args.len() == 6 {
        format!("{}/", args[5].trim_end_matches('/'))
    } else {
        format!("file://{root}/")
    };

    let data_dir = PathBuf::from(format!("{root}/{data_subdir}"));
    let mut names: Vec<String> = std::fs::read_dir(&data_dir)
        .expect("data dir")
        .map(|entry| {
            entry
                .expect("entry")
                .file_name()
                .into_string()
                .expect("utf8")
        })
        .filter(|name| name.ends_with(".parquet"))
        .collect();
    names.sort();
    assert!(
        !names.is_empty(),
        "no parquet files under {}",
        data_dir.display()
    );

    let table_uri = format!("{prefix}{table_dir}");
    let manifest_uri = format!("{table_uri}/metadata/manifest-1.avro");
    let list_uri = format!("{table_uri}/metadata/snap-1.avro");

    let schema: iceberg::spec::SchemaRef = fixture_schema().into();
    let file_io = FileIO::new_with_memory();

    let output = file_io.new_output(&manifest_uri).expect("manifest output");
    let mut writer = ManifestWriterBuilder::new(
        output,
        Some(1),
        schema.clone(),
        PartitionSpec::unpartition_spec(),
    )
    .build_v2_data();

    for (idx, name) in names.iter().enumerate() {
        let rel = format!("{data_subdir}/{name}");
        let size = std::fs::metadata(format!("{root}/{rel}"))
            .expect("data file")
            .len();
        let file_start =
            i64::try_from(u64::try_from(idx).expect("idx fits") * rows_per_file).expect("start");
        let file_end =
            file_start + i64::try_from(rows_per_file.saturating_sub(1)).expect("rows fit");
        let lower = HashMap::from([(2, iceberg::spec::Datum::long(file_start))]);
        let upper = HashMap::from([(2, iceberg::spec::Datum::long(file_end))]);
        let data_file = DataFileBuilder::default()
            .content(DataContentType::Data)
            .file_path(format!("{prefix}{rel}"))
            .file_format(DataFileFormat::Parquet)
            .record_count(rows_per_file)
            .file_size_in_bytes(size)
            .lower_bounds(lower)
            .upper_bounds(upper)
            .build()
            .expect("data file builds");
        writer.add_file(data_file, 0).expect("manifest add");
    }
    let data_manifest = writer.write_manifest_file().await.expect("manifest writes");

    let list_output = file_io.new_output(&list_uri).expect("list output");
    let list_writer = list_output.writer().await.expect("list writer");
    let mut list_writer = ManifestListWriter::v2(list_writer, 1, None, 0);
    list_writer
        .add_manifests(std::iter::once(data_manifest))
        .expect("manifest list add");
    list_writer.close().await.expect("manifest list closes");

    let metadata = serde_json::json!({
        "format-version": 2,
        "table-uuid": "9a9b1c3e-0d2a-4c7f-8f0e-5e6d7c8b9a10",
        "location": table_uri,
        "last-sequence-number": 0,
        "last-updated-ms": 1_700_000_000_000i64,
        "last-column-id": 6,
        "current-schema-id": 0,
        "schemas": [{
            "type": "struct",
            "schema-id": 0,
            "fields": [
                {"id": 1, "name": "id", "required": true, "type": "string"},
                {"id": 2, "name": "ordinal", "required": true, "type": "long"},
                {"id": 3, "name": "tenant_id", "required": true, "type": "long"},
                {"id": 4, "name": "label", "required": false, "type": "string"},
                {"id": 5, "name": "embedding", "required": true, "type": {
                    "type": "list", "element-id": 6, "element": "float", "element-required": true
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
            "manifest-list": format!("{table_uri}/metadata/snap-1.avro"),
            "summary": {"operation": "append"}
        }],
        "snapshot-log": [{"timestamp-ms": 1_700_000_000_000i64, "snapshot-id": 1}],
        "metadata-log": []
    });

    let metadata_dir = format!("{root}/{table_dir}/metadata");
    std::fs::create_dir_all(&metadata_dir).expect("metadata dir");
    for uri in [&manifest_uri, &list_uri] {
        let key = uri.strip_prefix(&prefix).expect("table uri under root");
        let bytes = file_io
            .new_input(uri)
            .expect("input")
            .read()
            .await
            .expect("bytes");
        std::fs::write(format!("{root}/{key}"), bytes).expect("write object");
    }
    std::fs::write(
        format!("{metadata_dir}/v1.metadata.json"),
        serde_json::to_vec_pretty(&metadata).expect("metadata serializes"),
    )
    .expect("write metadata");

    println!(
        "wrote iceberg table {table_uri} over {} files, {} rows each",
        names.len(),
        rows_per_file
    );
}

fn fixture_schema() -> IcebergSchema {
    let embedding = Type::List(ListType {
        element_field: NestedField::list_element(6, Type::Primitive(PrimitiveType::Float), true)
            .into(),
    });
    IcebergSchema::builder()
        .with_fields([
            NestedField::required(1, "id", Type::Primitive(PrimitiveType::String)).into(),
            NestedField::required(2, "ordinal", Type::Primitive(PrimitiveType::Long)).into(),
            NestedField::required(3, "tenant_id", Type::Primitive(PrimitiveType::Long)).into(),
            NestedField::optional(4, "label", Type::Primitive(PrimitiveType::String)).into(),
            NestedField::required(5, "embedding", embedding).into(),
        ])
        .build()
        .expect("schema builds")
}
