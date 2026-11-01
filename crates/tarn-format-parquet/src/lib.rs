//! Byte-range reads of Parquet data files through the object store, decoding
//! into `tarn-query`'s batch vocabulary (search design §4.3).
//!
//! Every scanned file is Parquet regardless of table format, so one reader
//! serves all mounts. Footers and column chunks arrive as
//! `ObjectStore::read_range` GETs and are decoded in memory — no streaming,
//! no Arrow: the pipeline needs exactly two column shapes (`list<float32>`
//! and scalar filter/projection types), which [`ParquetFileScanner`] decodes
//! with the `parquet` crate's typed column readers. Dictionary/RLE encodings
//! and page decompression are handled inside those readers; legacy 2-level
//! lists are rejected as unsupported.
//!
//! The scanner is opened per file by [`ParquetScannerFactory`], which owns
//! the resolved view's object store, the byte limiter and the vector column
//! name — credentials never reach the executor.

// Parquet metadata counts are i64 and file offsets u64; memory indexing is
// usize. Values come from footers this crate just parsed and are bounded by
// the object size, so the crossings cannot truncate in practice.
#![allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]

mod decode;
mod footer;

#[cfg(feature = "test-fixtures")]
pub mod fixtures;


// Parquet metadata counts are i64 and file offsets u64; memory indexing is
// usize. Values come from footers this crate just parsed and are bounded by
// the object size, so the crossings cannot truncate in practice.

use std::ops::Range;
use std::sync::Arc;

use parquet::file::metadata::ParquetMetaData;
use tarn_core::data::DataFileInfo;
use tarn_query::batch::{ProjectionBatch, RowBatch, ScanColumns};
use tarn_query::error::ScanError;
use tarn_query::scan::{ByteLimiter, FileLayout, FileScanner, RowGroupLayout};
use tarn_storage::opendal::ObjectStore;

/// Builds [`ParquetFileScanner`]s for one resolved view: the view's object
/// store plus the vector column name the mounts declare.
pub struct ParquetScannerFactory {
    store: ObjectStore,
    limiter: ByteLimiter,
    vector_column: String,
}

impl ParquetScannerFactory {
    #[must_use]
    pub fn new(store: ObjectStore, limiter: ByteLimiter, vector_column: String) -> Self {
        Self {
            store,
            limiter,
            vector_column,
        }
    }
}

impl tarn_query::scan::FileScannerFactory for ParquetScannerFactory {
    type Scanner = ParquetFileScanner;

    fn open(&self, file: &DataFileInfo) -> Result<Self::Scanner, ScanError> {
        Ok(ParquetFileScanner {
            store: self.store.clone(),
            limiter: self.limiter.clone(),
            vector_column: self.vector_column.clone(),
            key: file.path.clone(),
            metadata: None,
        })
    }
}

/// One opened Parquet data file. The footer is read at most once and cached
/// for the file's task; column chunks are fetched per pass as byte ranges.
pub struct ParquetFileScanner {
    store: ObjectStore,
    limiter: ByteLimiter,
    vector_column: String,
    key: String,
    metadata: Option<Arc<ParquetMetaData>>,
}

impl ParquetFileScanner {
    /// The cached Parquet metadata, loading the footer on first use.
    async fn metadata(&mut self) -> Result<Arc<ParquetMetaData>, ScanError> {
        if let Some(metadata) = &self.metadata {
            return Ok(Arc::clone(metadata));
        }
        let metadata = Arc::new(footer::read_footer(&self.store, &self.key).await?);
        self.metadata = Some(Arc::clone(&metadata));
        Ok(metadata)
    }

    /// One column chunk as in-memory bytes, bounded by the byte limiter.
    async fn read_chunk(&self, start: u64, len: u64) -> Result<bytes::Bytes, ScanError> {
        let _permit = self.limiter.acquire(len).await?;
        let bytes = self
            .store
            .read_range(&self.key, start, start + len)
            .await
            .map_err(|err| ScanError::Store {
                key: self.key.clone(),
                detail: err.to_string(),
            })?;
        Ok(bytes::Bytes::from(bytes))
    }
}

impl FileScanner for ParquetFileScanner {
    async fn metadata(&mut self) -> Result<FileLayout, ScanError> {
        let metadata = self.metadata().await?;
        Ok(FileLayout {
            row_groups: metadata
                .row_groups()
                .iter()
                .map(|rg| RowGroupLayout {
                    num_rows: rg.num_rows() as u64,
                    statistics: footer::row_group_statistics(rg),
                })
                .collect(),
        })
    }

    async fn scan_batch(
        &mut self,
        row_group: usize,
        rows: Range<u64>,
        columns: &ScanColumns,
    ) -> Result<RowBatch, ScanError> {
        let metadata = self.metadata().await?;
        let rg = metadata.row_groups().get(row_group).ok_or_else(|| {
            ScanError::Corrupt {
                key: self.key.clone(),
                detail: format!("row group {row_group} out of range"),
            }
        })?;
        // Row ids are file-local; the row group starts at the sum of its
        // predecessors' row counts.
        let group_start: u64 = metadata
            .row_groups()
            .iter()
            .take(row_group)
            .map(|rg| rg.num_rows() as u64)
            .sum();
        let group_rows = rg.num_rows() as u64;
        if rows.start < group_start || rows.end > group_start + group_rows || rows.end < rows.start
        {
            return Err(ScanError::Corrupt {
                key: self.key.clone(),
                detail: format!(
                    "row range {rows:?} outside row group {row_group} ({group_start}..{group_rows_end})",
                    group_rows_end = group_start + group_rows
                ),
            });
        }
        let mut batch = RowBatch {
            rows: rows.clone(),
            vector: tarn_query::batch::VectorColumn::default(),
            scalars: std::collections::BTreeMap::default(),
        };

        if columns.vector {
            let vector =
                decode::decode_vector_column(self, rg, &self.vector_column).await?;
            batch.vector = decode::slice_vector(vector, rows.start - group_start, &rows);
        }
        for name in &columns.scalars {
            let column = decode::decode_scalar_column(self, rg, name).await?;
            batch
                .scalars
                .insert(name.clone(), decode::slice_scalar(column, rows.start - group_start, &rows));
        }
        Ok(batch)
    }

    async fn fetch_rows(
        &mut self,
        row_group: usize,
        rows: &[u64],
        columns: &[String],
    ) -> Result<ProjectionBatch, ScanError> {
        let metadata = self.metadata().await?;
        let rg = metadata.row_groups().get(row_group).ok_or_else(|| {
            ScanError::Corrupt {
                key: self.key.clone(),
                detail: format!("row group {row_group} out of range"),
            }
        })?;
        let group_start: u64 = metadata
            .row_groups()
            .iter()
            .take(row_group)
            .map(|rg| rg.num_rows() as u64)
            .sum();
        let group_rows = rg.num_rows() as u64;
        // Rows come back sorted ascending (the projection passes sorted,
        // deduped locators); values align with them.
        let mut sorted = rows.to_vec();
        sorted.sort_unstable();
        let mut batch = ProjectionBatch {
            rows: sorted,
            columns: std::collections::BTreeMap::default(),
        };
        for name in columns {
            let column = decode::decode_scalar_column(self, rg, name).await?;
            let values = batch
                .rows
                .iter()
                .map(|row| -> Result<serde_json::Value, ScanError> {
                    let index = row
                        .checked_sub(group_start)
                        .filter(|local| *local < group_rows)
                        .ok_or_else(|| ScanError::Corrupt {
                            key: self.key.clone(),
                            detail: format!(
                                "row id {row} outside row group {row_group} ({group_start}..{})",
                                group_start + group_rows
                            ),
                        })?;
                    Ok(decode::scalar_json_at(&column, index as usize))
                })
                .collect::<Result<Vec<_>, ScanError>>()?;
            batch.columns.insert(name.clone(), values);
        }
        Ok(batch)
    }
}
