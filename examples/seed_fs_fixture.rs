//! Seed the searchable sample Iceberg table into a local `fs` root for
//! exercising the command-line build entry point without an object store:
//!
//! ```text
//! cargo run --example seed_fs_fixture -- <fs-root>
//! ```
//!
//! Writes the same objects as the in-process build tests: the Iceberg
//! metadata under `<root>/table/` plus the Parquet data file its manifest
//! promises (24 rows of 3-dimensional embeddings in two row groups). The
//! table URIs use `file://<root>` so an `fs` Source rooted there resolves
//! them.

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
    table.seed(&store).await;
    println!("seeded sample Iceberg table under {root}:");
    for (key, bytes) in table.objects_with_metadata() {
        println!("  {key} ({} bytes)", bytes.len());
    }

    let parquet = searchable_data_file();
    store
        .create_new("table/data/part-a.parquet", &parquet)
        .await
        .expect("data file seeds");
    println!("  table/data/part-a.parquet ({} bytes)", parquet.len());
}

/// The Parquet data file the fixture manifest promises: 24 rows with
/// 3-dimensional embeddings in two row groups, one NULL vector and one
/// zero vector so the sampling counts are visible in the build report.
fn searchable_data_file() -> Vec<u8> {
    let mut rows: Vec<Option<Vec<Option<f32>>>> = (0..22)
        .map(|i| {
            Some(vec![
                Some(i as f32),
                Some((i % 7) as f32 - 3.0),
                Some(if i % 2 == 0 { 1.0 } else { -1.0 }),
            ])
        })
        .collect();
    rows.push(None); // a NULL vector: non-searchable
    rows.push(Some(vec![Some(0.0), Some(0.0), Some(0.0)])); // zero vector
    ParquetFixture {
        columns: vec![FixtureColumn {
            id: 1,
            name: "id".into(),
            values: ScalarValues::Int64((0..24).map(|i| Some(i)).collect()),
            nullable: false,
        }],
        vector: Some(FixtureVector {
            id: 3,
            name: "embedding".into(),
            rows,
        }),
        row_groups: vec![12, 12],
        ..ParquetFixture::default()
    }
    .write()
}
