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

mod decode;
mod footer;

#[cfg(feature = "test-fixtures")]
pub mod fixtures;

use std::ops::Range;
use std::sync::Arc;

use parquet::file::metadata::ParquetMetaData;
use tarn_core::data::{DataFileInfo, DeleteFileInfo, PositionDelete};
use tarn_query::batch::{ProjectionBatch, RowBatch, ScalarColumn, ScanColumns};
use tarn_query::error::ScanError;
use tarn_query::scan::{ByteLimiter, FileLayout, FileScanner, RowGroupLayout};
use tarn_storage::opendal::ObjectStore;

/// The two columns of an Iceberg position-delete file (Iceberg v2 spec).
const POSITION_DELETE_FILE_PATH: &str = "file_path";
const POSITION_DELETE_POS: &str = "pos";

/// Parquet metadata counts row groups and rows as `i64`; the scan vocabulary
/// is `usize`. A negative count means corrupt metadata, not an empty group.
fn row_count(key: &str, num_rows: i64) -> Result<usize, ScanError> {
    usize::try_from(num_rows).map_err(|_| ScanError::Corrupt {
        key: key.to_owned(),
        detail: format!("row group declares {num_rows} rows"),
    })
}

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

    fn scanner_for(&self, key: &str) -> ParquetFileScanner {
        ParquetFileScanner {
            store: self.store.clone(),
            limiter: self.limiter.clone(),
            vector_column: self.vector_column.clone(),
            key: key.to_owned(),
            metadata: None,
        }
    }
}

impl tarn_query::scan::FileScannerFactory for ParquetScannerFactory {
    type Scanner = ParquetFileScanner;

    fn open(&self, file: &DataFileInfo) -> Result<Self::Scanner, ScanError> {
        Ok(self.scanner_for(&file.path))
    }

    async fn read_position_deletes(
        &self,
        file: &DeleteFileInfo,
    ) -> Result<Vec<PositionDelete>, ScanError> {
        let key = file.path.as_str();
        let mut scanner = self.scanner_for(key);
        let metadata = scanner.metadata().await?;
        let mut entries = Vec::new();
        for (row_group, rg) in metadata.row_groups().iter().enumerate() {
            // Row ids are file-local; whole row groups are read in order.
            let rows = scanner.group_range(&metadata, row_group, rg.num_rows())?;
            let batch = scanner
                .scan_batch(
                    row_group,
                    rows,
                    &ScanColumns {
                        vector: false,
                        scalars: vec![
                            POSITION_DELETE_FILE_PATH.to_owned(),
                            POSITION_DELETE_POS.to_owned(),
                        ],
                    },
                )
                .await?;
            let corrupt = |detail: String| ScanError::Corrupt {
                key: key.to_owned(),
                detail,
            };
            let paths = match batch.scalars.get(POSITION_DELETE_FILE_PATH) {
                Some(ScalarColumn::String(paths)) => paths,
                Some(_) => {
                    return Err(corrupt(format!(
                        "position delete column `{POSITION_DELETE_FILE_PATH}` is not a string"
                    )));
                }
                None => {
                    return Err(corrupt(format!(
                        "position delete file lacks the `{POSITION_DELETE_FILE_PATH}` column"
                    )));
                }
            };
            let positions = match batch.scalars.get(POSITION_DELETE_POS) {
                Some(ScalarColumn::Int64(positions)) => positions,
                Some(_) => {
                    return Err(corrupt(format!(
                        "position delete column `{POSITION_DELETE_POS}` is not an int64"
                    )));
                }
                None => {
                    return Err(corrupt(format!(
                        "position delete file lacks the `{POSITION_DELETE_POS}` column"
                    )));
                }
            };
            for (target, pos) in paths.iter().zip(positions) {
                let target_uri = target.as_deref().ok_or_else(|| {
                    corrupt(format!(
                        "position delete row has a null `{POSITION_DELETE_FILE_PATH}`"
                    ))
                })?;
                let pos = pos.ok_or_else(|| {
                    corrupt(format!(
                        "position delete row has a null `{POSITION_DELETE_POS}`"
                    ))
                })?;
                let pos = usize::try_from(pos).map_err(|_| {
                    corrupt(format!(
                        "position delete row has a negative `{POSITION_DELETE_POS}`"
                    ))
                })?;
                entries.push(PositionDelete {
                    target_uri: target_uri.to_owned(),
                    pos,
                });
            }
        }
        Ok(entries)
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

    /// The file-local row range of one row group: row ids are file-local, so
    /// a group starts at the sum of its predecessors' row counts.
    fn group_range(
        &self,
        metadata: &ParquetMetaData,
        row_group: usize,
        num_rows: i64,
    ) -> Result<Range<usize>, ScanError> {
        let mut start = 0usize;
        for rg in metadata.row_groups().iter().take(row_group) {
            start = start
                .checked_add(row_count(&self.key, rg.num_rows())?)
                .ok_or_else(|| ScanError::Corrupt {
                    key: self.key.clone(),
                    detail: "file row count overflows the address space".into(),
                })?;
        }
        let end = start
            .checked_add(row_count(&self.key, num_rows)?)
            .ok_or_else(|| ScanError::Corrupt {
                key: self.key.clone(),
                detail: "file row count overflows the address space".into(),
            })?;
        Ok(start..end)
    }
}

impl FileScanner for ParquetFileScanner {
    async fn metadata(&mut self) -> Result<FileLayout, ScanError> {
        let metadata = self.metadata().await?;
        let mut row_groups = Vec::with_capacity(metadata.num_row_groups());
        for rg in metadata.row_groups() {
            row_groups.push(RowGroupLayout {
                num_rows: row_count(&self.key, rg.num_rows())?,
                statistics: footer::row_group_statistics(rg),
            });
        }
        Ok(FileLayout { row_groups })
    }

    async fn scan_batch(
        &mut self,
        row_group: usize,
        rows: Range<usize>,
        columns: &ScanColumns,
    ) -> Result<RowBatch, ScanError> {
        let metadata = self.metadata().await?;
        let rg = metadata
            .row_groups()
            .get(row_group)
            .ok_or_else(|| ScanError::Corrupt {
                key: self.key.clone(),
                detail: format!("row group {row_group} out of range"),
            })?;
        // Row ids are file-local; the row group starts at the sum of its
        // predecessors' row counts.
        let group = self.group_range(&metadata, row_group, rg.num_rows())?;
        if rows.start < group.start || rows.end > group.end || rows.end < rows.start {
            return Err(ScanError::Corrupt {
                key: self.key.clone(),
                detail: format!(
                    "row range {rows:?} outside row group {row_group} ({}..{})",
                    group.start, group.end
                ),
            });
        }
        let mut batch = RowBatch {
            rows: rows.clone(),
            vector: tarn_query::batch::VectorColumn::default(),
            scalars: std::collections::BTreeMap::default(),
        };

        if columns.vector {
            let vector = decode::decode_vector_column(self, rg, &self.vector_column).await?;
            batch.vector = decode::slice_vector(vector, rows.start - group.start, &rows);
        }
        for name in &columns.scalars {
            let column = decode::decode_scalar_column(self, rg, name).await?;
            batch.scalars.insert(
                name.clone(),
                decode::slice_scalar(column, rows.start - group.start, &rows),
            );
        }
        Ok(batch)
    }

    async fn fetch_rows(
        &mut self,
        row_group: usize,
        rows: &[usize],
        columns: &[String],
    ) -> Result<ProjectionBatch, ScanError> {
        let metadata = self.metadata().await?;
        let rg = metadata
            .row_groups()
            .get(row_group)
            .ok_or_else(|| ScanError::Corrupt {
                key: self.key.clone(),
                detail: format!("row group {row_group} out of range"),
            })?;
        let group = self.group_range(&metadata, row_group, rg.num_rows())?;
        let group_rows = group.end - group.start;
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
                        .checked_sub(group.start)
                        .filter(|local| *local < group_rows)
                        .ok_or_else(|| ScanError::Corrupt {
                            key: self.key.clone(),
                            detail: format!(
                                "row id {row} outside row group {row_group} starting at {} with {group_rows} rows",
                                group.start
                            ),
                        })?;
                    Ok(decode::scalar_json_at(&column, index))
                })
                .collect::<Result<Vec<_>, ScanError>>()?;
            batch.columns.insert(name.clone(), values);
        }
        Ok(batch)
    }
}
