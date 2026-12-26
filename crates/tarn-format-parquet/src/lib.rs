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
//! Columns are resolved by the stable field ids embedded in the footer
//! (Iceberg's projection rule), never by name: renames and same-named re-adds
//! keep their identity, and a field a file predates is served as nulls when
//! it is nullable. Files whose schema carries no embedded ids are refused.
//! The one exception is position-delete files, whose fixed two-column schema
//! the Iceberg spec pins by name.
//!
//! The scanner is opened per file by [`ParquetScannerFactory`], which owns
//! the resolved view's object store, the byte limiter and the vector field —
//! credentials never reach the executor.

mod decode;
mod footer;
pub mod meta_cache;
mod page_index;

#[cfg(feature = "test-fixtures")]
pub mod fixtures;

pub use meta_cache::ParquetMetaCache;

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;

use parquet::file::metadata::{ParquetMetaData, ParquetOffsetIndex};
use tarn_core::data::{DataFileInfo, DeleteFileInfo, PositionDelete};
use tarn_core::schema::{Field, FieldId};
use tarn_query::batch::{
    ProjectionBatch, RowBatch, ScalarColumn, ScanColumns, Validity, VectorColumn,
};
use tarn_query::error::ScanError;
use tarn_query::scan::{ByteLimiter, FileLayout, FileScanner, RowGroupLayout};
use tarn_storage::opendal::ObjectStore;

use meta_cache::{CachedFooter, CachedOffsetIndex};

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

/// One byte span as in-memory bytes, bounded by the byte limiter and metered
/// as a range GET. Column chunks and offset-index spans both arrive here.
pub(crate) async fn read_span(
    store: &ObjectStore,
    limiter: &ByteLimiter,
    key: &str,
    start: u64,
    len: u64,
) -> Result<bytes::Bytes, ScanError> {
    let _permit = limiter.acquire(len).await?;
    store
        .read_range(key, start, start + len)
        .await
        .map_err(|err| ScanError::Store {
            key: key.to_owned(),
            detail: err.to_string(),
        })
}

/// Builds [`ParquetFileScanner`]s for one resolved view: the view's object
/// store plus the vector field the mount declares, optionally sharing a
/// process-wide [`ParquetMetaCache`] for immutable footers and offset indexes.
pub struct ParquetScannerFactory {
    store: ObjectStore,
    limiter: ByteLimiter,
    vector: Field,
    meta_cache: Option<ParquetMetaCache>,
}

impl ParquetScannerFactory {
    #[must_use]
    pub fn new(store: ObjectStore, limiter: ByteLimiter, vector: Field) -> Self {
        Self {
            store,
            limiter,
            vector,
            meta_cache: None,
        }
    }

    /// Build a scanner factory sharing `meta_cache` across all opened
    /// scanners and requests.
    #[must_use]
    pub fn with_meta_cache(
        store: ObjectStore,
        limiter: ByteLimiter,
        vector: Field,
        meta_cache: ParquetMetaCache,
    ) -> Self {
        Self {
            store,
            limiter,
            vector,
            meta_cache: Some(meta_cache),
        }
    }

    fn scanner_for(&self, key: &str) -> ParquetFileScanner {
        ParquetFileScanner {
            store: self.store.clone(),
            limiter: self.limiter.clone(),
            vector: self.vector.clone(),
            key: key.to_owned(),
            meta_cache: self.meta_cache.clone(),
            resolved: None,
            page_index: PageIndex::Unread,
            vector_buffers: decode::VectorDecodeBuffers::default(),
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
        let footer = scanner.prepare().await?;
        let mut entries = Vec::new();
        for row_group in 0..footer.metadata.num_row_groups() {
            let columns = scanner
                .named_scalars(row_group, &[POSITION_DELETE_FILE_PATH, POSITION_DELETE_POS])
                .await?;
            let corrupt = |detail: String| ScanError::Corrupt {
                key: key.to_owned(),
                detail,
            };
            let paths = match columns.get(POSITION_DELETE_FILE_PATH) {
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
            let positions = match columns.get(POSITION_DELETE_POS) {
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
            for row in 0..paths.len() {
                let target_uri = paths.str_at(row).ok_or_else(|| {
                    corrupt(format!(
                        "position delete row has a null `{POSITION_DELETE_FILE_PATH}`"
                    ))
                })?;
                let pos = positions.value(row).ok_or_else(|| {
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

/// One opened Parquet data file. The footer and the field-id index are read
/// at most once per file's task; column chunks are fetched per pass as byte
/// ranges, and the footer's offset index (read on the first projection)
/// narrows late-projection fetches to the pages covering the requested rows.
/// Consumed vector batches return their buffers for the next row group; scan
/// completion releases these buffers before late projection.
pub struct ParquetFileScanner {
    store: ObjectStore,
    limiter: ByteLimiter,
    vector: Field,
    key: String,
    meta_cache: Option<ParquetMetaCache>,
    resolved: Option<Arc<CachedFooter>>,
    page_index: PageIndex,
    vector_buffers: decode::VectorDecodeBuffers,
}

/// The file's offset index, read once on the first projection and kept for
/// the scanner's lifetime, so a retained scanner serves every projection of
/// the query from one index read.
enum PageIndex {
    /// Not attempted yet.
    Unread,
    /// The file carries no complete offset index; projections fall back to
    /// whole chunks.
    Absent,
    Present(Arc<ParquetOffsetIndex>),
}

/// A file's columns resolved by stable field id — the physical column mapping
/// the read contract projects through. Iceberg writers embed field ids in the
/// footer's schema; Tarn refuses files without them rather than guessing
/// identities from names, which schema evolution invalidates.
#[derive(Debug, Default)]
pub(crate) struct ColumnIndex {
    /// Field id → the top-level scalar leaf's ordinal in the file's column
    /// list (row groups list their columns in the same order).
    scalars: BTreeMap<FieldId, usize>,
    /// Field id → the 3-level LIST column's physical name and element leaf
    /// ordinal, the vector column's decode target.
    lists: BTreeMap<FieldId, ListLeaf>,
    /// Whether any top-level column carries an embedded id at all.
    id_tagged: bool,
}

#[derive(Debug)]
struct ListLeaf {
    /// The column's physical name in this file, which a rename leaves behind
    /// in files written before it: identity follows the id, not the name.
    name: String,
    /// The `[name, "list", "element"]` leaf's ordinal.
    element: usize,
}

impl ParquetFileScanner {
    /// The cached Parquet metadata, field-id index and row-group layout,
    /// consulting the shared [`ParquetMetaCache`] before fetching the footer.
    async fn prepare(&mut self) -> Result<Arc<CachedFooter>, ScanError> {
        if let Some(resolved) = &self.resolved {
            return Ok(Arc::clone(resolved));
        }
        if let Some(cache) = &self.meta_cache
            && let Some(cached) = cache.get_footer(self.store.id(), &self.key)
        {
            self.resolved = Some(Arc::clone(&cached));
            return Ok(cached);
        }
        let metadata = Arc::new(footer::read_footer(&self.store, &self.key).await?);
        let columns = Arc::new(build_index(&metadata, &self.key)?);
        let layout = build_layout(&metadata, &self.key)?;
        let cached = Arc::new(CachedFooter {
            metadata,
            columns,
            layout,
        });
        if let Some(cache) = &self.meta_cache {
            cache.insert_footer(self.store.id(), &self.key, Arc::clone(&cached));
        }
        self.resolved = Some(Arc::clone(&cached));
        Ok(cached)
    }

    /// One column chunk as in-memory bytes, bounded by the byte limiter.
    async fn read_chunk(&self, start: u64, len: u64) -> Result<bytes::Bytes, ScanError> {
        read_span(&self.store, &self.limiter, &self.key, start, len).await
    }

    /// The file's offset index, read once on first use: `None` for files
    /// written without one, which fall back to whole-chunk fetches.
    async fn page_index(&mut self) -> Result<Option<Arc<ParquetOffsetIndex>>, ScanError> {
        match &self.page_index {
            PageIndex::Present(index) => return Ok(Some(Arc::clone(index))),
            PageIndex::Absent => return Ok(None),
            PageIndex::Unread => {}
        }
        if let Some(cache) = &self.meta_cache
            && let Some(cached) = cache.get_offset_index(self.store.id(), &self.key)
        {
            return match cached {
                CachedOffsetIndex::Absent => {
                    self.page_index = PageIndex::Absent;
                    Ok(None)
                }
                CachedOffsetIndex::Present(index) => {
                    self.page_index = PageIndex::Present(Arc::clone(&index));
                    Ok(Some(index))
                }
            };
        }
        let footer = self.prepare().await?;
        let Some(index) =
            page_index::read_offset_index(&self.store, &self.limiter, &self.key, &footer.metadata)
                .await?
        else {
            if let Some(cache) = &self.meta_cache {
                cache.insert_offset_index(self.store.id(), &self.key, CachedOffsetIndex::Absent);
            }
            self.page_index = PageIndex::Absent;
            return Ok(None);
        };
        let index = Arc::new(index);
        if let Some(cache) = &self.meta_cache {
            cache.insert_offset_index(
                self.store.id(),
                &self.key,
                CachedOffsetIndex::Present(Arc::clone(&index)),
            );
        }
        self.page_index = PageIndex::Present(Arc::clone(&index));
        Ok(Some(index))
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

    /// Named scalar columns of one row group, decoded whole. Position-delete
    /// files use this: their two-column schema (`file_path`, `pos`) is pinned
    /// by the Iceberg spec and carries no evolution, so they resolve by name
    /// — the data columns' field-id contract does not apply to them.
    async fn named_scalars(
        &mut self,
        row_group: usize,
        names: &[&str],
    ) -> Result<BTreeMap<String, ScalarColumn>, ScanError> {
        let footer = self.prepare().await?;
        let metadata = &footer.metadata;
        let rg = metadata
            .row_groups()
            .get(row_group)
            .ok_or_else(|| ScanError::Corrupt {
                key: self.key.clone(),
                detail: format!("row group {row_group} out of range"),
            })?;
        let group = self.group_range(metadata, row_group, rg.num_rows())?;
        let mut columns = BTreeMap::new();
        for name in names {
            let column = decode::decode_named_scalar_column(self, rg, name).await?;
            columns.insert((*name).to_owned(), decode::slice_scalar(column, 0, &group));
        }
        Ok(columns)
    }
}

impl FileScanner for ParquetFileScanner {
    async fn metadata(&mut self) -> Result<FileLayout, ScanError> {
        let footer = self.prepare().await?;
        Ok(footer.layout.clone())
    }

    async fn scan_batch(
        &mut self,
        row_group: usize,
        rows: Range<usize>,
        columns: &ScanColumns,
    ) -> Result<RowBatch, ScanError> {
        let footer = self.prepare().await?;
        let metadata = &footer.metadata;
        let index = &footer.columns;
        let rg = metadata
            .row_groups()
            .get(row_group)
            .ok_or_else(|| ScanError::Corrupt {
                key: self.key.clone(),
                detail: format!("row group {row_group} out of range"),
            })?;
        let group = self.group_range(metadata, row_group, rg.num_rows())?;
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
            vector: VectorColumn::default(),
            scalars: Vec::with_capacity(columns.scalars.len()),
        };

        if columns.vector {
            let mut buffers = std::mem::take(&mut self.vector_buffers);
            let decoded =
                decode::decode_vector_column(self, rg, index, &self.vector, &mut buffers).await;
            self.vector_buffers = buffers;
            let vector = decoded?;
            batch.vector = decode::slice_vector(vector, rows.start - group.start, &rows);
        }
        for field in &columns.scalars {
            let column = decode::decode_scalar_column(self, rg, index, field).await?;
            batch.scalars.push(decode::slice_scalar(
                column,
                rows.start - group.start,
                &rows,
            ));
        }
        Ok(batch)
    }

    fn recycle_batch(&mut self, batch: RowBatch) {
        self.vector_buffers.recycle(batch.vector);
    }

    fn finish_scan(&mut self) {
        self.vector_buffers = decode::VectorDecodeBuffers::default();
    }

    /// The rerank pass's vector fetch: the row group's vector chunk
    /// decodes once (reusing the scanner's decode buffers), then the
    /// requested rows gather into a fresh column. Unusable rows (null,
    /// empty, partial) keep their slot with an unset validity bit — the
    /// caller drops them, the same semantics the scan path applies.
    async fn fetch_vectors(
        &mut self,
        row_group: usize,
        rows: &[usize],
    ) -> Result<tarn_query::batch::VectorRows, ScanError> {
        let footer = self.prepare().await?;
        let metadata = &footer.metadata;
        let index = &footer.columns;
        let rg = metadata
            .row_groups()
            .get(row_group)
            .ok_or_else(|| ScanError::Corrupt {
                key: self.key.clone(),
                detail: format!("row group {row_group} out of range"),
            })?;
        let group = self.group_range(metadata, row_group, rg.num_rows())?;
        let group_rows = group.end - group.start;
        // Rows arrive as sorted, deduped locators; the returned rows mirror
        // them so every vector lines up with its row id.
        let mut sorted = rows.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        let mut locals = Vec::with_capacity(sorted.len());
        for row in &sorted {
            let local = row
                .checked_sub(group.start)
                .filter(|local| *local < group_rows)
                .ok_or_else(|| ScanError::Corrupt {
                    key: self.key.clone(),
                    detail: format!(
                        "row id {row} outside row group {row_group} starting at {} with {group_rows} rows",
                        group.start
                    ),
                })?;
            locals.push(local);
        }
        let mut result = tarn_query::batch::VectorRows {
            rows: sorted,
            column: VectorColumn::default(),
        };
        if result.rows.is_empty() {
            return Ok(result);
        }
        let mut buffers = std::mem::take(&mut self.vector_buffers);
        let decoded =
            decode::decode_vector_column(self, rg, index, &self.vector, &mut buffers).await;
        self.vector_buffers = buffers;
        let vector = decoded?;
        // Validate every requested row against the decoded column before
        // copying, so one bad row cannot leave a half-gathered column.
        for &local in &locals {
            if local >= vector.row_count() {
                let decoded_rows = vector.row_count();
                self.vector_buffers.recycle(vector);
                return Err(ScanError::Corrupt {
                    key: self.key.clone(),
                    detail: format!(
                        "row {local} of row group {row_group} is outside the decoded column ({decoded_rows} rows)",
                    ),
                });
            }
        }
        let mut values = Vec::new();
        let mut offsets = Vec::with_capacity(locals.len() + 1);
        offsets.push(0usize);
        let mut flags = Vec::with_capacity(locals.len());
        for &local in &locals {
            values.extend_from_slice(vector.slice(local));
            offsets.push(values.len());
            flags.push(vector.is_usable(local));
        }
        result.column = VectorColumn {
            offsets,
            values,
            validity: Validity::from_flags(flags.into_iter()),
        };
        // The gathered copies own their bytes; the decode buffers return for
        // the next row group.
        self.vector_buffers.recycle(vector);
        Ok(result)
    }

    async fn fetch_rows(
        &mut self,
        row_group: usize,
        rows: &[usize],
        fields: &[Field],
    ) -> Result<ProjectionBatch, ScanError> {
        let footer = self.prepare().await?;
        let metadata = &footer.metadata;
        let index = &footer.columns;
        let rg = metadata
            .row_groups()
            .get(row_group)
            .ok_or_else(|| ScanError::Corrupt {
                key: self.key.clone(),
                detail: format!("row group {row_group} out of range"),
            })?;
        let group = self.group_range(metadata, row_group, rg.num_rows())?;
        let group_rows = group.end - group.start;
        // Rows come back sorted ascending (the projection passes sorted,
        // deduped locators); values align with them.
        let mut sorted = rows.to_vec();
        sorted.sort_unstable();
        let mut batch = ProjectionBatch {
            rows: sorted,
            columns: BTreeMap::new(),
        };
        if batch.rows.is_empty() {
            for field in fields {
                batch.columns.insert(field.id, Vec::new());
            }
            return Ok(batch);
        }
        // The decoder works in group-local rows; the batch keeps the
        // file-local ids the executor's candidates carry.
        let mut local_rows = Vec::with_capacity(batch.rows.len());
        for row in &batch.rows {
            let local = row
                .checked_sub(group.start)
                .filter(|local| *local < group_rows)
                .ok_or_else(|| ScanError::Corrupt {
                    key: self.key.clone(),
                    detail: format!(
                        "row id {row} outside row group {row_group} starting at {} with {group_rows} rows",
                        group.start
                    ),
                })?;
            local_rows.push(local);
        }
        let offsets = self.page_index().await?;
        for field in fields {
            let (column, first_row, span_rows) = decode::decode_scalar_column_rows(
                self,
                row_group,
                rg,
                index,
                field,
                offsets.as_deref(),
                &local_rows,
            )
            .await?;
            let values = batch
                .rows
                .iter()
                .zip(&local_rows)
                .map(|(row, local)| -> Result<serde_json::Value, ScanError> {
                    let span_index = local
                        .checked_sub(first_row)
                        .filter(|index| *index < span_rows)
                        .ok_or_else(|| ScanError::Corrupt {
                            key: self.key.clone(),
                            detail: format!(
                                "row id {row} outside the decoded page span starting at {first_row} with {span_rows} rows"
                            ),
                        })?;
                    Ok(decode::scalar_json_at(&column, span_index))
                })
                .collect::<Result<Vec<_>, ScanError>>()?;
            batch.columns.insert(field.id, values);
        }
        Ok(batch)
    }
}

/// One row group's sampling-relevant layout (index build design §5): the
/// physical row count and the compressed byte size of the vector column's
/// chunk — the physical-read unit budgeted row-group sampling selects on.
#[derive(Clone, Copy, Debug)]
pub struct SampleGroupInfo {
    pub num_rows: usize,
    pub vector_chunk_bytes: u64,
}

/// Read a file's footer once and return, per row group, the row count and
/// the compressed byte size of the vector column's chunk. The vector column
/// resolves by its stable field id exactly as the scanner resolves it; a
/// file whose schema does not carry that id is an explicit error, never an
/// empty layout pretending there is nothing to sample.
///
/// # Errors
/// Footer read/decode failures and an unresolvable vector field id.
pub async fn vector_sample_layout(
    store: &ObjectStore,
    key: &str,
    vector_field_id: FieldId,
) -> Result<Vec<SampleGroupInfo>, ScanError> {
    let metadata = footer::read_footer(store, key).await?;
    let index = build_index(&metadata, key)?;
    let Some(leaf) = index.lists.get(&vector_field_id) else {
        let detail = if index.id_tagged {
            format!("file has no vector column for field id {vector_field_id}")
        } else {
            format!(
                "file carries no embedded field ids; vector field {vector_field_id} cannot be resolved"
            )
        };
        return Err(ScanError::Unsupported {
            key: key.to_owned(),
            detail,
        });
    };
    let corrupt = |detail: String| ScanError::Corrupt {
        key: key.to_owned(),
        detail,
    };
    let mut groups = Vec::with_capacity(metadata.num_row_groups());
    for row_group in metadata.row_groups() {
        let chunk = row_group
            .columns()
            .get(leaf.element)
            .ok_or_else(|| corrupt(format!("row group lacks column ordinal {}", leaf.element)))?;
        let compressed = chunk.compressed_size();
        let compressed = u64::try_from(compressed)
            .map_err(|_| corrupt(format!("row group declares {compressed} compressed bytes")))?;
        groups.push(SampleGroupInfo {
            num_rows: row_count(key, row_group.num_rows())?,
            vector_chunk_bytes: compressed,
        });
    }
    Ok(groups)
}

/// Convert the footer's row-group metadata and scalar bounds into the
/// query layer's [`FileLayout`] once per cached footer.
fn build_layout(metadata: &ParquetMetaData, key: &str) -> Result<FileLayout, ScanError> {
    let mut row_groups = Vec::with_capacity(metadata.num_row_groups());
    for rg in metadata.row_groups() {
        row_groups.push(RowGroupLayout {
            num_rows: row_count(key, rg.num_rows())?,
            statistics: footer::row_group_statistics(rg),
        });
    }
    Ok(FileLayout { row_groups })
}

/// Resolve the file's columns by the field ids its footer embeds.
///
/// # Errors
/// [`ScanError::Corrupt`] when two top-level columns claim the same id; a
/// file without ids stays indexable (`id_tagged == false`) and fails when a
/// column is actually resolved.
fn build_index(metadata: &ParquetMetaData, key: &str) -> Result<ColumnIndex, ScanError> {
    let corrupt = |detail: String| ScanError::Corrupt {
        key: key.to_owned(),
        detail,
    };
    let schema = metadata.file_metadata().schema_descr();
    let mut index = ColumnIndex::default();
    for (ordinal, column) in schema.columns().iter().enumerate() {
        let parts = column.path().parts();
        if parts.len() != 1 {
            continue;
        }
        let basic = column.self_type().get_basic_info();
        if !basic.has_id() {
            continue;
        }
        index.id_tagged = true;
        let id = FieldId(basic.id());
        if index.scalars.insert(id, ordinal).is_some() {
            return Err(corrupt(format!("duplicate {id} among the file's columns")));
        }
    }
    for field in schema.root_schema().get_fields() {
        let basic = field.get_basic_info();
        if !basic.has_id() {
            continue;
        }
        index.id_tagged = true;
        if !field.is_group() {
            continue;
        }
        // A 3-level LIST group serves the vector pass; other groups (structs
        // the schema layer never maps) resolve to nothing.
        let name = field.name();
        let Some(element) = schema
            .columns()
            .iter()
            .position(|column| column.path().parts() == [name, "list", "element"])
        else {
            continue;
        };
        let id = FieldId(basic.id());
        if index
            .lists
            .insert(
                id,
                ListLeaf {
                    name: name.to_owned(),
                    element,
                },
            )
            .is_some()
        {
            return Err(corrupt(format!("duplicate {id} among the file's columns")));
        }
    }
    Ok(index)
}
