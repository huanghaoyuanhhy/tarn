//! Offset-index reads: the footer's per-page row locations turn a requested
//! row subset into the byte window covering its pages (search design §4.3,
//! late projection). The index is optional writer metadata — files without
//! one fall back to whole-chunk fetches, and correctness never depends on it
//! being present.

use std::ops::Range;

use parquet::file::metadata::{
    ColumnChunkMetaData, ParquetMetaData, ParquetMetaDataPushDecoder, ParquetOffsetIndex,
};
use parquet::file::page_index::offset_index::PageLocation;
use tarn_query::error::ScanError;
use tarn_query::scan::ByteLimiter;
use tarn_storage::opendal::ObjectStore;

use crate::{read_span, row_count};

/// The union span of every column's offset index bytes, or `None` when any
/// column lacks one. The v1 policy is all-or-nothing: the projection path
/// serves arbitrary fields, so a single indexless column would reintroduce a
/// whole-chunk fetch mid-span and the fallback covers the whole file.
pub(super) fn offset_index_span(metadata: &ParquetMetaData) -> Option<Range<u64>> {
    let mut span: Option<Range<u64>> = None;
    for row_group in metadata.row_groups() {
        for column in row_group.columns() {
            let offset = u64::try_from(column.offset_index_offset()?).ok()?;
            let length = u64::try_from(column.offset_index_length()?).ok()?;
            let end = offset.checked_add(length)?;
            span = Some(match span {
                Some(covered) => covered.start.min(offset)..covered.end.max(end),
                None => offset..end,
            });
        }
    }
    span
}

/// Read and decode a file's offset index in one ranged GET covering every
/// column's index bytes. `None` means the file was written without a
/// complete offset index and projections fall back to whole chunks. The
/// span comes from the footer's absolute offsets, so the object's length is
/// never needed.
pub(super) async fn read_offset_index(
    store: &ObjectStore,
    limiter: &ByteLimiter,
    key: &str,
    metadata: &ParquetMetaData,
) -> Result<Option<ParquetOffsetIndex>, ScanError> {
    let Some(span) = offset_index_span(metadata) else {
        return Ok(None);
    };
    if span.is_empty() {
        return Err(corrupt(key, "offset index range is empty"));
    }
    let bytes = read_span(store, limiter, key, span.start, span.end - span.start).await?;
    // The push decoder consumes owned metadata, and the scanner keeps its
    // `Arc` for the rest of the query — this clones the structure once per
    // file, paid on the first projection only. The column index is skipped
    // so the decoder's required range is exactly the offset-index span read
    // above; the row locations are the only structure late projection uses.
    let mut decoder = ParquetMetaDataPushDecoder::try_new_with_metadata(u64::MAX, metadata.clone())
        .map_err(|err| corrupt(key, format!("offset index decoder: {err}")))?
        .with_column_index_policy(parquet::file::metadata::PageIndexPolicy::Skip);
    decoder
        .push_range(span, bytes)
        .map_err(|err| corrupt(key, format!("offset index bytes: {err}")))?;
    let decoded_metadata = match decoder.try_decode() {
        Ok(parquet::DecodeResult::Data(metadata)) => metadata,
        Ok(parquet::DecodeResult::NeedsData(_)) => {
            return Err(corrupt(
                key,
                "fetched offset index bytes do not cover the declared ranges",
            ));
        }
        Ok(parquet::DecodeResult::Finished) => {
            return Err(corrupt(
                key,
                "offset index decoder finished without metadata",
            ));
        }
        Err(err) => return Err(corrupt(key, format!("undecodable offset index: {err}"))),
    };
    let index = decoded_metadata
        .offset_index()
        .ok_or_else(|| corrupt(key, "file declares an offset index but decodes none"))?
        .clone();
    validate_offset_index(key, metadata, &index)?;
    Ok(Some(index))
}

/// Reject an offset index that cannot describe its chunks: the dimensions
/// must match the footer and every page must begin inside its row group, at
/// a strictly increasing boundary. The index is writer-produced metadata in
/// the same trust class as the chunk offsets themselves — this catches
/// structural lies (reordered, out-of-range or misaligned pages), not row
/// shifts within a consistent-looking index.
pub(super) fn validate_offset_index(
    key: &str,
    metadata: &ParquetMetaData,
    index: &ParquetOffsetIndex,
) -> Result<(), ScanError> {
    if index.len() != metadata.row_groups().len() {
        return Err(corrupt(
            key,
            "offset index row group count does not match the footer",
        ));
    }
    for (row_group, columns) in metadata.row_groups().iter().zip(index) {
        if columns.len() != row_group.columns().len() {
            return Err(corrupt(
                key,
                "offset index column count does not match the footer",
            ));
        }
        let num_rows = row_count(key, row_group.num_rows())?;
        let num_rows =
            i64::try_from(num_rows).map_err(|_| corrupt(key, "row group row count exceeds i64"))?;
        for column in columns {
            let locations = column.page_locations();
            let Some(first) = locations.first() else {
                return Err(corrupt(key, "offset index declares no pages"));
            };
            if first.first_row_index != 0 {
                return Err(corrupt(
                    key,
                    "offset index's first page does not start the row group",
                ));
            }
            let mut previous = first;
            for location in &locations[1..] {
                if location.first_row_index <= previous.first_row_index {
                    return Err(corrupt(
                        key,
                        "offset index page rows are not strictly increasing",
                    ));
                }
                if location.offset <= previous.offset {
                    return Err(corrupt(key, "offset index pages are not in file order"));
                }
                previous = location;
            }
            if previous.first_row_index >= num_rows {
                return Err(corrupt(
                    key,
                    "offset index's last page starts at or past the row group's end",
                ));
            }
        }
    }
    Ok(())
}

/// The page span covering a sorted, deduplicated, non-empty group-local row
/// set: each row lives in the last page starting at or before it
/// (`first_row_index` is strictly increasing, validated).
pub(super) fn pages_covering(
    key: &str,
    locations: &[PageLocation],
    rows: &[usize],
) -> Result<Range<usize>, ScanError> {
    let Some(first_row) = rows.first() else {
        return Err(corrupt(key, "projection requested no rows"));
    };
    let last_row = rows.last().copied().unwrap_or(*first_row);
    let first = page_of(key, locations, *first_row)?;
    let last = page_of(key, locations, last_row)?;
    Ok(first..last + 1)
}

fn page_of(key: &str, locations: &[PageLocation], row: usize) -> Result<usize, ScanError> {
    let row = i64::try_from(row).map_err(|_| corrupt(key, "row id exceeds i64"))?;
    let started = locations.partition_point(|location| location.first_row_index <= row);
    started
        .checked_sub(1)
        .ok_or_else(|| corrupt(key, "row precedes the offset index's first page"))
}

/// The byte window covering the selected pages, plus whether the chunk
/// carries a dictionary page. A dictionary page sits before the first data
/// page and every page decode needs it, so its chunk forces the window to
/// start at the chunk start; otherwise the window runs exactly from the
/// first to the last selected page. The page reader synthesizes a dictionary
/// page whenever the first location does not start at the window-anchored
/// chunk start, so the window and the location list handed to the reader
/// must agree with this choice.
pub(super) fn fetch_window(
    key: &str,
    column: &ColumnChunkMetaData,
    locations: &[PageLocation],
    pages: Range<usize>,
) -> Result<(Range<u64>, bool), ScanError> {
    let has_dictionary = column.dictionary_page_offset().is_some();
    let (chunk_start, chunk_len) = column.byte_range();
    let chunk_end = chunk_start
        .checked_add(chunk_len)
        .ok_or_else(|| corrupt(key, "column chunk range overflows"))?;
    let start = if has_dictionary {
        chunk_start
    } else {
        page_start(key, &locations[pages.start])?
    };
    let end = page_end(key, &locations[pages.end - 1])?;
    if start < chunk_start || end > chunk_end {
        return Err(corrupt(key, "offset index pages escape their column chunk"));
    }
    Ok((start..end, has_dictionary))
}

/// The group-local row span the selected pages decode: from the first
/// page's first row to the next page boundary past the last one (the row
/// group's end when the final page is selected).
pub(super) fn span_rows(
    key: &str,
    locations: &[PageLocation],
    pages: Range<usize>,
    num_rows: usize,
) -> Result<(usize, usize), ScanError> {
    let first_row = page_row(key, locations[pages.start].first_row_index)?;
    let end = if pages.end == locations.len() {
        num_rows
    } else {
        page_row(key, locations[pages.end].first_row_index)?
    };
    let rows = end
        .checked_sub(first_row)
        .filter(|rows| *rows > 0)
        .ok_or_else(|| corrupt(key, "offset index pages span no rows"))?;
    Ok((first_row, rows))
}

fn page_start(key: &str, location: &PageLocation) -> Result<u64, ScanError> {
    u64::try_from(location.offset).map_err(|_| corrupt(key, "offset index page offset is negative"))
}

fn page_end(key: &str, location: &PageLocation) -> Result<u64, ScanError> {
    let offset = page_start(key, location)?;
    if location.compressed_page_size <= 0 {
        return Err(corrupt(key, "offset index page size is not positive"));
    }
    let size = u64::try_from(location.compressed_page_size)
        .map_err(|_| corrupt(key, "offset index page size is negative"))?;
    offset
        .checked_add(size)
        .ok_or_else(|| corrupt(key, "offset index page range overflows"))
}

fn page_row(key: &str, first_row_index: i64) -> Result<usize, ScanError> {
    usize::try_from(first_row_index).map_err(|_| corrupt(key, "offset index page row is negative"))
}

fn corrupt(key: &str, detail: impl Into<String>) -> ScanError {
    ScanError::Corrupt {
        key: key.to_owned(),
        detail: detail.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use parquet::basic::Type as PhysicalType;
    use parquet::file::metadata::{
        ColumnChunkMetaData, FileMetaData, ParquetMetaDataBuilder, RowGroupMetaData,
    };
    use parquet::file::page_index::offset_index::OffsetIndexMetaData;
    use parquet::schema::types::{ColumnDescriptor, ColumnPath, SchemaDescriptor, Type};

    fn location(offset: i64, size: i32, first_row: i64) -> PageLocation {
        PageLocation {
            offset,
            compressed_page_size: size,
            first_row_index: first_row,
        }
    }

    fn offset_index(locations: Vec<PageLocation>) -> OffsetIndexMetaData {
        OffsetIndexMetaData {
            page_locations: locations,
            unencoded_byte_array_data_bytes: None,
        }
    }

    /// A column chunk occupying bytes 1000..1100 with (or without) an offset
    /// index declared at 100..120.
    fn indexed_column(indexed: bool) -> ColumnChunkMetaData {
        let primitive = Type::primitive_type_builder("a", PhysicalType::INT32)
            .with_id(Some(1))
            .build()
            .expect("primitive builds");
        let descr = ColumnDescriptor::new(Arc::new(primitive), 1, 0, ColumnPath::from("a"));
        let mut builder = ColumnChunkMetaData::builder(Arc::new(descr))
            .set_data_page_offset(1000)
            .set_total_compressed_size(100);
        if indexed {
            builder = builder
                .set_offset_index_offset(Some(100))
                .set_offset_index_length(Some(20));
        }
        builder.build().expect("column meta builds")
    }

    fn metadata(indexed_columns: usize, total_columns: usize) -> ParquetMetaData {
        let fields: Vec<_> = (0..total_columns)
            .map(|ordinal| {
                let id = i32::try_from(ordinal + 1).expect("field id fits i32");
                Type::primitive_type_builder("a", PhysicalType::INT32)
                    .with_id(Some(id))
                    .build()
                    .expect("primitive builds")
            })
            .collect();
        let schema = Type::group_type_builder("schema")
            .with_fields(fields.into_iter().map(Arc::new).collect())
            .build()
            .expect("schema builds");
        let schema = Arc::new(SchemaDescriptor::new(Arc::new(schema)));
        let mut builder = RowGroupMetaData::builder(schema.clone()).set_num_rows(10);
        for ordinal in 0..total_columns {
            builder = builder.add_column_metadata(indexed_column(ordinal < indexed_columns));
        }
        let row_group = builder.build().expect("row group builds");
        let file = FileMetaData::new(1, 10, None, None, schema, None);
        ParquetMetaDataBuilder::new(file)
            .add_row_group(row_group)
            .build()
    }

    fn pages(locations: &[PageLocation], rows: &[usize]) -> Range<usize> {
        pages_covering("part.parquet", locations, rows).expect("pages covering")
    }

    // Three pages over ten rows: rows 0-3, 4-6, 7-9.
    fn three_pages() -> Vec<PageLocation> {
        vec![
            location(1000, 40, 0),
            location(1040, 30, 4),
            location(1070, 30, 7),
        ]
    }

    #[test]
    fn covering_selects_the_pages_holding_the_rows() {
        let locations = three_pages();
        assert_eq!(pages(&locations, &[0]), 0..1);
        assert_eq!(pages(&locations, &[3]), 0..1);
        assert_eq!(pages(&locations, &[4]), 1..2);
        assert_eq!(pages(&locations, &[6]), 1..2);
        assert_eq!(pages(&locations, &[7]), 2..3);
        assert_eq!(pages(&locations, &[9]), 2..3);
        assert_eq!(pages(&locations, &[0, 9]), 0..3);
        assert_eq!(pages(&locations, &[4, 6]), 1..2);
        assert_eq!(pages(&locations, &[3, 4]), 0..2);
    }

    #[test]
    fn covering_rejects_an_empty_row_set() {
        let locations = three_pages();
        let err = pages_covering("part.parquet", &locations, &[]).unwrap_err();
        assert!(err.to_string().contains("no rows"));
    }

    #[test]
    fn span_bounds_reach_the_row_group_end_on_the_last_page() {
        let locations = three_pages();
        assert_eq!(
            span_rows("part.parquet", &locations, 0..1, 10).expect("span rows"),
            (0, 4)
        );
        assert_eq!(
            span_rows("part.parquet", &locations, 2..3, 10).expect("span rows"),
            (7, 3)
        );
        assert_eq!(
            span_rows("part.parquet", &locations, 0..3, 10).expect("span rows"),
            (0, 10)
        );
    }

    #[test]
    fn window_runs_from_the_first_page_without_a_dictionary() {
        let column = indexed_column(true);
        let locations = three_pages();
        let (window, has_dictionary) =
            fetch_window("part.parquet", &column, &locations, 1..3).expect("window");
        assert!(!has_dictionary);
        assert_eq!(window, 1040..1100);
    }

    #[test]
    fn window_escapes_are_rejected() {
        let column = indexed_column(true);
        // The chunk occupies 1000..1100: a page before it and a page ending
        // past it both lie outside the chunk's bytes.
        let before = vec![location(10, 40, 0), location(1040, 30, 4)];
        assert!(fetch_window("part.parquet", &column, &before, 0..1).is_err());
        let beyond = vec![location(1000, 40, 0), location(1090, 9000, 4)];
        assert!(fetch_window("part.parquet", &column, &beyond, 0..2).is_err());
    }

    #[test]
    fn span_all_or_nothing_across_columns() {
        // Every column indexed → the union of their ranges.
        assert_eq!(offset_index_span(&metadata(2, 2)), Some(100..120));
        // One column without an index → the file falls back to whole chunks.
        assert_eq!(offset_index_span(&metadata(1, 2)), None);
    }

    #[test]
    fn validation_accepts_a_consistent_index() {
        let metadata = metadata(2, 2);
        let index = vec![vec![
            offset_index(three_pages()),
            offset_index(vec![location(2000, 40, 0), location(2040, 40, 5)]),
        ]];
        validate_offset_index("part.parquet", &metadata, &index).expect("valid index");
    }

    #[test]
    fn validation_rejects_structural_lies() {
        let metadata = metadata(2, 2);
        let valid = three_pages();
        // First page not starting the row group.
        let shifted = vec![
            location(1000, 40, 1),
            location(1040, 30, 4),
            location(1070, 30, 7),
        ];
        // Row boundaries not strictly increasing.
        let repeated = vec![
            location(1000, 40, 0),
            location(1040, 30, 0),
            location(1070, 30, 7),
        ];
        // Last page starting at or past the row group's end.
        let overrun = vec![
            location(1000, 40, 0),
            location(1040, 30, 4),
            location(1070, 30, 10),
        ];
        // Pages not in file order.
        let reordered = vec![
            location(1070, 30, 0),
            location(1000, 40, 4),
            location(1040, 30, 7),
        ];
        for lie in [shifted, repeated, overrun, reordered] {
            let index = vec![vec![offset_index(lie), offset_index(valid.clone())]];
            assert!(
                validate_offset_index("part.parquet", &metadata, &index).is_err(),
                "a structurally inconsistent index must be rejected"
            );
        }
        // Dimension mismatches: column count, row group count, no pages.
        let one_column = vec![vec![offset_index(valid.clone())]];
        assert!(validate_offset_index("part.parquet", &metadata, &one_column).is_err());
        let two_row_groups = vec![
            vec![offset_index(valid.clone()), offset_index(valid.clone())],
            vec![offset_index(valid.clone()), offset_index(valid.clone())],
        ];
        assert!(validate_offset_index("part.parquet", &metadata, &two_row_groups).is_err());
        let empty = vec![vec![offset_index(Vec::new()), offset_index(valid)]];
        assert!(validate_offset_index("part.parquet", &metadata, &empty).is_err());
    }
}
