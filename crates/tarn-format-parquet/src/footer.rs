//! Footer reads: the last kilobytes of an object decoded into
//! `ParquetMetaData`, plus the row-group statistics the pruning evaluator
//! consumes (typed min/max mapped onto the JSON `FileStatistics` vocabulary).

use bytes::Bytes;
use parquet::file::metadata::{ParquetMetaData, ParquetMetaDataReader, RowGroupMetaData};
use parquet::file::statistics::Statistics;
use tarn_core::data::FileStatistics;
use tarn_core::schema::FieldId;
use tarn_query::error::ScanError;
use tarn_storage::opendal::ObjectStore;

/// How many tail bytes the footer probe fetches before the exact re-read.
/// Real metadata documents fit far below this; oversized schemas trigger the
/// exact second read keyed by the footer length field.
const FOOTER_PROBE_BYTES: u64 = 64 * 1024;

/// Read and decode a file's footer: the object's tail, fetched as one suffix
/// range GET so no stat precedes the read and a shorter object simply
/// returns less. The last bytes hold the serialized `ParquetMetaData`
/// preceded by its length and the `PAR1` magic; every offset is
/// tail-relative, so the stored object's length is never needed.
pub(super) async fn read_footer(
    store: &ObjectStore,
    key: &str,
) -> Result<ParquetMetaData, ScanError> {
    let mut tail = read_suffix(store, key, FOOTER_PROBE_BYTES).await?;
    if tail.len() < 12 {
        return Err(corrupt(key, "file too small to hold a Parquet footer"));
    }
    let magic = tail
        .get(tail.len() - 4..)
        .ok_or_else(|| corrupt(key, "truncated footer tail"))?;
    if magic != b"PAR1" {
        return Err(corrupt(key, "missing trailing PAR1 magic"));
    }
    let raw_len = u32::from_le_bytes(
        tail[tail.len() - 8..tail.len() - 4]
            .try_into()
            .map_err(|_| corrupt(key, "footer length field"))?,
    );
    let footer_len = usize::try_from(raw_len)
        .map_err(|_| corrupt(key, "footer length exceeds the platform's address space"))?;
    if footer_len.saturating_add(8) > tail.len() {
        // Metadata larger than the probe: re-read the exact span. A length
        // field pointing before the object's start is corruption, detected
        // by the clamped read coming back short.
        tail = read_suffix(store, key, u64::from(raw_len) + 8).await?;
    }
    let meta_start = tail
        .len()
        .checked_sub(8 + footer_len)
        .ok_or_else(|| corrupt(key, "footer length field exceeds the file"))?;
    let bytes = &tail[meta_start..tail.len() - 8];
    ParquetMetaDataReader::decode_metadata(bytes)
        .map_err(|err| corrupt(key, format!("undecodable footer metadata: {err}")))
}

/// The last `len` bytes of an object, classified for the footer probe: a
/// missing file is a vanished data file (external snapshot expiration,
/// search design §4.1), not an outage.
async fn read_suffix(store: &ObjectStore, key: &str, len: u64) -> Result<Bytes, ScanError> {
    match store.read_suffix(key, len).await {
        Ok(bytes) => Ok(bytes),
        Err(err) if err.is_not_found() => Err(ScanError::Store {
            key: key.to_owned(),
            detail: "data file is missing from the object store".into(),
        }),
        Err(err) => Err(ScanError::Store {
            key: key.to_owned(),
            detail: err.to_string(),
        }),
    }
}

fn corrupt(key: &str, detail: impl Into<String>) -> ScanError {
    ScanError::Corrupt {
        key: key.to_owned(),
        detail: detail.into(),
    }
}

/// The row group's top-level scalar statistics, keyed by the columns'
/// embedded field id for the bounds evaluator. List columns and nested paths
/// are skipped (filters only compare scalars); columns without embedded ids
/// are skipped too — the id-keyed read contract never names them. Inexact
/// bounds, NaN bounds and non-UTF-8 strings are dropped rather than
/// approximated, matching the manifest-statistics precedent.
pub(super) fn row_group_statistics(row_group: &RowGroupMetaData) -> FileStatistics {
    let mut statistics = FileStatistics::default();
    for column in row_group.columns() {
        let descr = column.column_descr();
        let parts = descr.path().parts();
        if parts.len() != 1 {
            continue;
        }
        let basic = descr.self_type().get_basic_info();
        if !basic.has_id() {
            continue;
        }
        let field = FieldId(basic.id());
        let Some(stats) = column.statistics() else {
            continue;
        };
        if let Some(lower) = statistics_bound(stats, Bound::Min) {
            statistics.lower_bounds.insert(field, lower);
        }
        if let Some(upper) = statistics_bound(stats, Bound::Max) {
            statistics.upper_bounds.insert(field, upper);
        }
        if let Some(null_count) = stats.null_count_opt() {
            statistics.null_counts.insert(field, null_count);
        }
    }
    statistics
}

enum Bound {
    Min,
    Max,
}

fn statistics_bound(stats: &Statistics, bound: Bound) -> Option<serde_json::Value> {
    // A truncated bound cannot exclude values beyond the stored prefix.
    let exact = match bound {
        Bound::Min => stats.min_is_exact(),
        Bound::Max => stats.max_is_exact(),
    };
    if !exact {
        return None;
    }
    let value = match (stats, bound) {
        (Statistics::Boolean(stats), Bound::Min) => serde_json::to_value(stats.min_opt()?).ok()?,
        (Statistics::Boolean(stats), Bound::Max) => serde_json::to_value(stats.max_opt()?).ok()?,
        (Statistics::Int32(stats), Bound::Min) => serde_json::json!(stats.min_opt()?),
        (Statistics::Int32(stats), Bound::Max) => serde_json::json!(stats.max_opt()?),
        (Statistics::Int64(stats), Bound::Min) => serde_json::json!(stats.min_opt()?),
        (Statistics::Int64(stats), Bound::Max) => serde_json::json!(stats.max_opt()?),
        (Statistics::Float(stats), Bound::Min) => {
            float_bound(stats.min_opt().map(|value| f64::from(*value)))?
        }
        (Statistics::Float(stats), Bound::Max) => {
            float_bound(stats.max_opt().map(|value| f64::from(*value)))?
        }
        (Statistics::Double(stats), Bound::Min) => float_bound(stats.min_opt().copied())?,
        (Statistics::Double(stats), Bound::Max) => float_bound(stats.max_opt().copied())?,
        (Statistics::ByteArray(stats), Bound::Min) => string_bound(stats.min_opt())?,
        (Statistics::ByteArray(stats), Bound::Max) => string_bound(stats.max_opt())?,
        _ => return None,
    };
    // NaN bounds never enter the statistics vocabulary (they cannot order).
    if matches!(&value, serde_json::Value::Number(number) if number.as_f64().is_some_and(f64::is_nan))
    {
        return None;
    }
    Some(value)
}

fn float_bound(value: Option<f64>) -> Option<serde_json::Value> {
    let value = value?;
    if value.is_nan() {
        return None;
    }
    serde_json::Number::from_f64(value).map(serde_json::Value::Number)
}

fn string_bound(value: Option<&parquet::data_type::ByteArray>) -> Option<serde_json::Value> {
    let bytes = value?.data();
    std::str::from_utf8(bytes)
        .ok()
        .map(|text| serde_json::Value::String(text.to_owned()))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use parquet::basic::Type as PhysicalType;
    use parquet::file::metadata::{
        ColumnChunkMetaData, FileMetaData, ParquetMetaData, ParquetMetaDataWriter, RowGroupMetaData,
    };
    use parquet::schema::types::{ColumnDescriptor, ColumnPath, SchemaDescriptor, Type};
    use tarn_core::source::SourceSpec;

    use super::*;

    /// A file holding only a footer: `PAR1`, the thrift-encoded metadata,
    /// the metadata length and the trailing `PAR1`. `read_footer` reads
    /// nothing else, so the row-group-less files exercise it fully.
    fn metadata_only_file(field_names: &[&str]) -> Vec<u8> {
        let fields: Vec<_> = field_names
            .iter()
            .map(|name| {
                Arc::new(
                    Type::primitive_type_builder(name, PhysicalType::INT32)
                        .build()
                        .expect("field builds"),
                )
            })
            .collect();
        let schema = Arc::new(
            Type::group_type_builder("schema")
                .with_fields(fields)
                .build()
                .expect("schema builds"),
        );
        let descr = Arc::new(SchemaDescriptor::new(schema));
        let file = FileMetaData::new(1, 0, None, None, descr, None);
        let mut out = b"PAR1".to_vec();
        ParquetMetaDataWriter::new(&mut out, &ParquetMetaData::new(file, Vec::new()))
            .finish()
            .expect("footer writes");
        out
    }

    /// The footer length field from a file's last 8 bytes.
    fn footer_length(bytes: &[u8]) -> u64 {
        u64::from(u32::from_le_bytes(
            bytes[bytes.len() - 8..bytes.len() - 4]
                .try_into()
                .expect("tail"),
        ))
    }

    #[tokio::test]
    async fn an_oversized_footer_triggers_the_exact_reread() {
        // Names long enough that the serialized schema exceeds the 64 KiB
        // probe: the first tail fetch cannot contain the whole footer.
        let names: Vec<String> = (0..900)
            .map(|index| format!("column_{index:03}_{}", "n".repeat(96)))
            .collect();
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let bytes = metadata_only_file(&names);
        let footer_len = footer_length(&bytes);
        assert!(
            footer_len + 8 > FOOTER_PROBE_BYTES,
            "fixture metadata must exceed the probe: {footer_len}"
        );

        let store = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();
        store.create_new("big.parquet", &bytes).await.unwrap();
        let metadata = read_footer(&store, "big.parquet")
            .await
            .expect("the exact re-read reconstructs the footer");
        assert_eq!(metadata.row_groups().len(), 0);
        assert_eq!(metadata.file_metadata().schema_descr().columns().len(), 900);
    }

    #[tokio::test]
    async fn a_footer_length_past_the_file_start_is_refused() {
        let mut bytes = metadata_only_file(&["id"]);
        // Claim a metadata span larger than the object: the clamped exact
        // re-read comes back short and the offset underflows.
        let len = bytes.len();
        bytes[len - 8..len - 4].copy_from_slice(&u32::MAX.to_le_bytes());

        let store = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();
        store.create_new("liar.parquet", &bytes).await.unwrap();
        let err = read_footer(&store, "liar.parquet")
            .await
            .expect_err("the length field is corruption");
        let ScanError::Corrupt { key, detail } = err else {
            panic!("expected Corrupt, got {err:?}");
        };
        assert_eq!(key, "liar.parquet");
        assert_eq!(detail, "footer length field exceeds the file");
    }

    /// One double column with field id 7, carrying `stats`.
    fn double_row_group(min: Option<f64>, max: Option<f64>) -> RowGroupMetaData {
        let field = Arc::new(
            Type::primitive_type_builder("value", PhysicalType::DOUBLE)
                .with_id(Some(7))
                .build()
                .expect("field builds"),
        );
        let descr = Arc::new(SchemaDescriptor::new(Arc::new(
            Type::group_type_builder("schema")
                .with_fields(vec![Arc::clone(&field)])
                .build()
                .expect("schema builds"),
        )));
        let column = ColumnDescriptor::new(field, 0, 0, ColumnPath::new(vec!["value".to_owned()]));
        let chunk = ColumnChunkMetaData::builder(Arc::new(column))
            .set_statistics(Statistics::double(min, max, None, Some(0), false))
            .build()
            .expect("chunk builds");
        RowGroupMetaData::builder(descr)
            .set_num_rows(1)
            .set_column_metadata(vec![chunk])
            .build()
            .expect("row group builds")
    }

    #[test]
    fn nan_bounds_are_dropped_finite_bounds_are_kept() {
        // NaN cannot order values, so neither side may enter the statistics
        // vocabulary; the null count is independent of the bounds.
        let nan = row_group_statistics(&double_row_group(Some(f64::NAN), Some(f64::NAN)));
        assert!(nan.lower_bounds.is_empty(), "{nan:?}");
        assert!(nan.upper_bounds.is_empty(), "{nan:?}");
        assert_eq!(nan.null_counts.get(&FieldId(7)), Some(&0));

        // The same column with finite bounds keeps both sides.
        let finite = row_group_statistics(&double_row_group(Some(-1.5), Some(2.5)));
        assert_eq!(
            finite.lower_bounds.get(&FieldId(7)),
            Some(&serde_json::json!(-1.5))
        );
        assert_eq!(
            finite.upper_bounds.get(&FieldId(7)),
            Some(&serde_json::json!(2.5))
        );
    }
}
