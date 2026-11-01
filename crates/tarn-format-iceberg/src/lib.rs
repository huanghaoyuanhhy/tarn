//! Iceberg table-format adapter.
//!
//! This crate reads Iceberg *metadata*: the table metadata document, the
//! current snapshot's manifest list, and the manifest entries inside it. It
//! produces format-neutral outputs for the query layer — a normalized schema
//! ([`tarn_core::schema::Schema`]) and per-file statistics ([`FileStatistics`])
//! — and never reads data files itself. Vector scans stay in the query
//! pipeline, which fetches Parquet column chunks through `tarn-storage`.
//!
//! Object access goes through `tarn-storage` only: the reader consumes a
//! [`tarn_storage::opendal::ObjectStore`] and resolves absolute file URIs from
//! Iceberg metadata into bucket-relative keys with [`PathResolver`]. The
//! `iceberg` crate is used for its spec layer only (`TableMetadata`, manifest
//! Avro parsing); its scan pipeline and `FileIO` are deliberately not used,
//! because Tarn's pruning and range-read execution replace them.

mod error;
mod locator;
mod reader;
mod stats;

#[cfg(feature = "test-fixtures")]
pub mod fixtures;

pub use error::ReaderError;
pub use locator::{METADATA_DIR, PathResolver, VERSION_HINT_FILE};
pub use reader::{IcebergReader, TableSnapshot};
pub use tarn_core::data::DataFileInfo;
pub use tarn_core::data::FileStatistics;
