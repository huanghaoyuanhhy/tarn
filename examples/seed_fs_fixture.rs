//! Seed the searchable sample Iceberg table into a local `fs` root for
//! exercising the command-line build entry point without an object store:
//!
//! ```text
//! cargo run --example seed_fs_fixture -- <fs-root>
//! ```
//!
//! Writes the same objects as the in-process build tests: the Iceberg
//! metadata under `<root>/table/` plus the Parquet data file its manifest
//! promises (3 rows of 3-dimensional embeddings). The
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

/// The Parquet data file the fixture manifest promises: exactly its
/// `record_count` 3 rows with 3-dimensional embeddings in one row group,
/// one NULL vector so the sampling and Map counts are visible in the build
/// report. Every non-NULL vector is encodable, so the build exercises the
/// whole chain through Reduce's segment outputs instead of stopping at a
/// whole-file fallback.
fn searchable_data_file() -> Vec<u8> {
    // Small synthetic coordinates, exact in f32; the first coordinate never
    // vanishes, so the norm is nonzero.
    #[allow(clippy::cast_precision_loss)]
    let rows: Vec<Option<Vec<Option<f32>>>> = vec![
        Some(vec![Some(1.0), Some(2.0), Some(1.0)]),
        None, // a NULL vector: non-searchable, not a fallback
        Some(vec![Some(4.0), Some(-3.0), Some(-1.0)]),
    ];
    ParquetFixture {
        columns: vec![FixtureColumn {
            id: 1,
            name: "id".into(),
            values: ScalarValues::Int64(vec![Some(0), Some(1), Some(2)]),
            nullable: false,
        }],
        vector: Some(FixtureVector {
            id: 3,
            name: "embedding".into(),
            rows,
        }),
        row_groups: vec![3],
        ..ParquetFixture::default()
    }
    .write()
}
