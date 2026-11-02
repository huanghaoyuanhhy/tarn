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

/// Read and decode a file's footer: the stored object's real size (stated,
/// since a table format's declared size is advisory) localizes the tail, whose
/// last bytes hold the serialized `ParquetMetaData` preceded by its length and
/// the `PAR1` magic.
pub(super) async fn read_footer(
    store: &ObjectStore,
    key: &str,
) -> Result<ParquetMetaData, ScanError> {
    let Some(file_size) = store.stat_size(key).await.map_err(|err| ScanError::Store {
        key: key.to_owned(),
        detail: err.to_string(),
    })?
    else {
        // A resolved snapshot's data file vanished: external snapshot
        // expiration deleted it mid-read (search design §4.1).
        return Err(ScanError::Store {
            key: key.to_owned(),
            detail: "data file is missing from the object store".into(),
        });
    };
    if file_size < 12 {
        return Err(corrupt(key, "file too small to hold a Parquet footer"));
    }
    let probe_len = FOOTER_PROBE_BYTES.min(file_size);
    let mut tail = read_range(store, key, file_size - probe_len, file_size).await?;

    let magic = tail
        .get(tail.len() - 4..)
        .ok_or_else(|| corrupt(key, "truncated footer tail"))?;
    if magic != b"PAR1" {
        return Err(corrupt(key, "missing trailing PAR1 magic"));
    }
    let footer_len = u32::from_le_bytes(
        tail[tail.len() - 8..tail.len() - 4]
            .try_into()
            .map_err(|_| corrupt(key, "footer length field"))?,
    );
    let fits_probe =
        usize::try_from(footer_len).is_ok_and(|len| len.saturating_add(8) <= tail.len());
    if !fits_probe {
        // Metadata larger than the probe: re-read the exact span.
        let start = file_size - 8 - u64::from(footer_len);
        tail = read_range(store, key, start, file_size).await?;
    }
    let footer_len = usize::try_from(footer_len)
        .map_err(|_| corrupt(key, "footer length exceeds the platform's address space"))?;
    let meta_start = tail.len() - 8 - footer_len;
    let bytes = &tail[meta_start..tail.len() - 8];
    ParquetMetaDataReader::decode_metadata(bytes)
        .map_err(|err| corrupt(key, format!("undecodable footer metadata: {err}")))
}

async fn read_range(
    store: &ObjectStore,
    key: &str,
    start: u64,
    end: u64,
) -> Result<Vec<u8>, ScanError> {
    match store.read_range(key, start, end).await {
        Ok(bytes) => Ok(bytes),
        // The declared file size does not match the stored object: the
        // manifest entry is wrong or the object was replaced.
        Err(err) if err.is_range_not_satisfiable() => Err(corrupt(
            key,
            format!("declared size {end} does not match the stored object"),
        )),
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
