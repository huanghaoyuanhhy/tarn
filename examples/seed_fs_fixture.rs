//! Seed the searchable sample Iceberg table into a local `fs` root for
//! exercising the server and command-line build entry points without an
//! object store:
//!
//! ```text
//! cargo run --example seed_fs_fixture -- <fs-root>
//! ```
//!
//! Writes the Iceberg metadata under `<root>/table/` plus the Parquet data
//! file its manifest declares (3 live rows, no delete files, matching
//! `examples/seed_e2e_s3.rs` and `DataFileDeclarations::three_rows()`):
//!
//! - `id = 5`, `label = "apple"`, `embedding = [1.0, 0.0, 0.0]`
//! - `id = 6`, `label = "zebra"`, `embedding = [0.0, 1.0, 0.0]`
//! - `id = 9`, `label = null`, `embedding = [1.0, 1.0, 0.0]`
//!
//! The table URIs use `file://<root>` so an `fs` Source rooted there resolves
//! them. Re-running against an existing directory atomically overwrites the
//! fixture files in place without failing.

use tarn_core::source::{FsProviderConfig, SourceSpec};
use tarn_format_iceberg::fixtures::{DeleteShape, sample_table_with_deletes_at};
use tarn_format_parquet::fixtures::{FixtureColumn, FixtureVector, ParquetFixture, ScalarValues};
use tarn_storage::opendal::ObjectStore;

#[tokio::main]
async fn main() {
    let Some(root) = std::env::args().nth(1) else {
        eprintln!("usage: seed_fs_fixture <fs-root>");
        std::process::exit(2);
    };
    let root = root.trim_end_matches('/');

    let spec = SourceSpec::Fs(FsProviderConfig {
        root: root.to_owned(),
    });
    let store = ObjectStore::from_source_spec(&spec).expect("valid fs source config");

    let table = sample_table_with_deletes_at(&format!("file://{root}"), DeleteShape::None).await;
    println!("seeded sample Iceberg table under {root}:");
    for (key, bytes) in table.objects_with_metadata() {
        let len = bytes.len();
        store
            .put(&key, bytes)
            .await
            .expect("fixture metadata object writes");
        println!("  {key} ({len} bytes)");
    }

    let parquet = searchable_data_file();
    let parquet_len = parquet.len();
    store
        .put("table/data/part-a.parquet", parquet)
        .await
        .expect("data file writes");
    println!("  table/data/part-a.parquet ({parquet_len} bytes)");
}

/// The Parquet data file the fixture manifest declares: 3 rows with schema
/// `id` (required `i64` in `5..=9`), `label` (optional `string` in
/// `"apple"..="zebra"`, 1 null), and `embedding` (3-dimensional `list<float>`),
/// matching `examples/seed_e2e_s3.rs` and `DataFileDeclarations::three_rows()`.
fn searchable_data_file() -> Vec<u8> {
    ParquetFixture {
        columns: vec![
            FixtureColumn {
                id: 1,
                name: "id".into(),
                values: ScalarValues::Int64(vec![Some(5), Some(6), Some(9)]),
                nullable: false,
            },
            FixtureColumn {
                id: 2,
                name: "label".into(),
                values: ScalarValues::String(vec![
                    Some("apple".into()),
                    Some("zebra".into()),
                    None,
                ]),
                nullable: true,
            },
        ],
        vector: Some(FixtureVector {
            id: 3,
            name: "embedding".into(),
            rows: vec![
                Some(vec![Some(1.0), Some(0.0), Some(0.0)]),
                Some(vec![Some(0.0), Some(1.0), Some(0.0)]),
                Some(vec![Some(1.0), Some(1.0), Some(0.0)]),
            ],
        }),
        row_groups: vec![3],
        ..ParquetFixture::default()
    }
    .write()
}
