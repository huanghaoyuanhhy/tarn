//! Seed the searchable sample Iceberg table into an S3 bucket for live
//! end-to-end testing:
//!
//! ```text
//! cargo run --example seed_e2e_s3 -- <endpoint> <bucket> <access-key> <secret-key>
//! ```
//!
//! Writes the same objects as the in-process search tests: the Iceberg
//! metadata under `table/` plus the parquet data file its manifest promises,
//! so a mounted Source can serve both GET observations and search. The URIs
//! use `s3://<bucket>` so an S3 Source rooted at that bucket resolves them.

use tarn_core::source::{Credentials, S3ProviderConfig, SourceSpec};
use tarn_format_iceberg::fixtures::{DeleteShape, sample_table_with_deletes_at};
use tarn_format_parquet::fixtures::{FixtureColumn, FixtureVector, ParquetFixture, ScalarValues};
use tarn_storage::opendal::ObjectStore;

#[tokio::main]
async fn main() {
    let mut args = std::env::args().skip(1);
    let (Some(endpoint), Some(bucket), Some(access_key), Some(secret_key)) =
        (args.next(), args.next(), args.next(), args.next())
    else {
        eprintln!("usage: seed_e2e_s3 <endpoint> <bucket> <access-key> <secret-key>");
        std::process::exit(2);
    };

    let spec = SourceSpec::S3(S3ProviderConfig {
        bucket: bucket.clone(),
        base_path: String::new(),
        region: Some("us-east-1".into()),
        endpoint: Some(endpoint),
        force_path_style: true,
        cred: Credentials::Static {
            access_key_id: access_key,
            secret_access_key: secret_key,
            session_token: None,
        },
    });
    let store = ObjectStore::from_source_spec(&spec).expect("valid s3 source config");

    let table = sample_table_with_deletes_at(&format!("s3://{bucket}"), DeleteShape::None).await;
    table.seed(&store).await;
    println!("seeded sample Iceberg table into s3://{bucket}:");
    for (key, bytes) in table.objects_with_metadata() {
        println!("  {key} ({} bytes)", bytes.len());
    }

    let parquet = searchable_data_file();
    let parquet_len = parquet.len();
    store
        .create_new("table/data/part-a.parquet", parquet)
        .await
        .expect("data file seeds");
    println!("  table/data/part-a.parquet ({parquet_len} bytes)");
}

/// The parquet data file the fixture manifest promises: 3 rows with
/// 3-dimensional embeddings, matching the in-process search tests.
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
