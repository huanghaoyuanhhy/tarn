//! Footer reads: the last kilobytes of an object decoded into
//! `ParquetMetaData`, plus the row-group statistics the pruning evaluator
//! consumes (typed min/max mapped onto the JSON `FileStatistics` vocabulary).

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
async fn read_suffix(store: &ObjectStore, key: &str, len: u64) -> Result<Vec<u8>, ScanError> {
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
