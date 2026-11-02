//! Seed a sample Iceberg table into a local directory for manual testing:
//!
//! ```text
//! cargo run -p tarn-format-iceberg --features test-fixtures \
//!     --example seed_iceberg -- /tmp/tarn-demo/data
//! ```
//!
//! The table's URIs use `file://` paths under the directory, so an `fs`
//! Source rooted there resolves them. The data file itself is never written:
//! the reader is metadata-only.

use tarn_core::source::{FsProviderConfig, SourceSpec};
use tarn_format_iceberg::fixtures::{DeleteShape, sample_table_with_deletes_at};
use tarn_storage::opendal::ObjectStore;

#[tokio::main]
async fn main() {
    let root = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "usage: seed_iceberg <dir>".into());

    let table = sample_table_with_deletes_at(&format!("file://{root}"), DeleteShape::None).await;
    let store =
        ObjectStore::from_source_spec(&SourceSpec::Fs(FsProviderConfig { root: root.clone() }))
            .expect("valid fs root");
    table.seed(&store).await;

    println!("seeded sample Iceberg table under {root}:");
    for (key, bytes) in table.objects_with_metadata() {
        println!("  {key} ({} bytes)", bytes.len());
    }
}
