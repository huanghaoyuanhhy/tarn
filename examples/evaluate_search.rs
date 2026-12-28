//! Execute a prepared search evaluation suite against the real Parquet pipeline.
//!
//! The suite contains a resolved schema, data-file statistics and queries. It
//! deliberately bypasses the catalog and HTTP layer so the same frozen inputs
//! exercise planning, pruning, vector scoring, Top-K merging and projection.
//! The companion Python script prepares suites and checks these JSONL results
//! against an independent numerical oracle.

use std::collections::BTreeSet;
use std::error::Error;
use std::fs::{File, OpenOptions};
use std::future::Future;
use std::io::{BufReader, BufWriter, Write};
use std::num::NonZeroUsize;
use std::path::{Component, Path, PathBuf};

use clap::Parser;
use serde::Deserialize;
use serde_json::{Value, json};
use tarn_core::data::{DataFileInfo, FileStatistics};
use tarn_core::mount::{CachePolicy, DistanceMetric, MountSpec, TableFormat, VectorSchema};
use tarn_core::query::SearchQuery;
use tarn_core::schema::Schema;
use tarn_core::source::{FsProviderConfig, SourceName, SourceSpec};
use tarn_core::tenant::TenantId;
use tarn_format_parquet::ParquetScannerFactory;
use tarn_query::error::ScanError;
use tarn_query::{
    ByteLimiter, IndexSource, PublishedIndex, ScanSource, SearchExecutor, SearchLimits,
    SearchResponse,
};
use tarn_storage::opendal::ObjectStore;

#[derive(Parser)]
#[command(about = "Run a prepared vector-search suite through Tarn's Parquet executor")]
struct Args {
    /// Prepared JSON suite; its parent directory is the object-store root.
    #[arg(long)]
    suite: PathBuf,
    /// New JSONL results file. Existing files are never overwritten.
    #[arg(long)]
    output: PathBuf,
    /// Maximum concurrently scanned files (the normal executor default is 8).
    #[arg(long, default_value = "8")]
    max_file_tasks: NonZeroUsize,
    /// Rows per scoring morsel (the normal executor default is 8192).
    #[arg(long, default_value = "8192")]
    morsel_rows: NonZeroUsize,
}

#[derive(Deserialize)]
struct Suite {
    version: u32,
    dimension: u32,
    schema: Schema,
    files: Vec<SuiteFile>,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct SuiteFile {
    path: String,
    file_size_in_bytes: u64,
    record_count: u64,
    #[serde(default)]
    statistics: FileStatistics,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    metric: DistanceMetric,
    query: SearchQuery,
}

/// The evaluation harness runs exact scans only; the index seam is never
/// consulted because every request arrives as `PublishedIndex::NotConsulted`.
#[derive(Clone)]
struct NoIndex;

impl IndexSource for NoIndex {
    fn read(&self, key: &str) -> impl Future<Output = Result<bytes::Bytes, ScanError>> + Send {
        let key = key.to_owned();
        async move {
            Err(ScanError::Store {
                key,
                detail: "the evaluation harness runs exact scans only".into(),
            })
        }
    }

    fn read_range(
        &self,
        key: &str,
        _start: u64,
        _end: u64,
    ) -> impl Future<Output = Result<bytes::Bytes, ScanError>> + Send {
        let key = key.to_owned();
        async move {
            Err(ScanError::Store {
                key,
                detail: "the evaluation harness runs exact scans only".into(),
            })
        }
    }
}

impl Suite {
    fn validate(&self) -> Result<(), Box<dyn Error>> {
        if self.version != 1 {
            return Err(format!("unsupported suite version {}; expected 1", self.version).into());
        }
        if self.dimension == 0 || self.cases.is_empty() {
            return Err("suite dimension and case count must be positive".into());
        }
        if self.schema.field_by_name("embedding").is_none()
            || self.schema.field_by_name("id").is_none()
        {
            return Err("suite schema must include 'embedding' and 'id' fields".into());
        }
        let mut names = BTreeSet::new();
        for case in &self.cases {
            if case.name.is_empty() || !names.insert(&case.name) {
                return Err(format!("empty or duplicate case name {:?}", case.name).into());
            }
        }
        for file in &self.files {
            if file.path.is_empty()
                || file.path.contains('\\')
                || !Path::new(&file.path)
                    .components()
                    .all(|component| matches!(component, Component::Normal(_)))
            {
                return Err(format!("data-file path must be relative: {:?}", file.path).into());
            }
        }
        Ok(())
    }

    fn scan_source(&self) -> Result<ScanSource, Box<dyn Error>> {
        Ok(ScanSource {
            tenant: TenantId::new("evaluation")?,
            index_id: String::new(),
            mount_path: String::new(),
            mount_revision: String::new(),
            source_name: String::new(),
            source_revision: String::new(),
            table_identity: String::new(),
            schema_identity: String::new(),
            vector_field_id: 3,
            spec: MountSpec {
                source: SourceName::new("evaluation")?,
                subpath: String::new(),
                format: TableFormat::Parquet,
                vector_schema: VectorSchema {
                    column: "embedding".into(),
                    metric: DistanceMetric::Cosine,
                    dimension: self.dimension,
                },
                id_column: Some("id".into()),
                cache_policy: CachePolicy {
                    metadata_ttl_seconds: 0,
                },
            },
            snapshot_id: Some(1),
            schema: self.schema.clone(),
            files: self
                .files
                .iter()
                .map(|file| DataFileInfo {
                    path: file.path.clone(),
                    uri: file.path.clone(),
                    file_size_in_bytes: file.file_size_in_bytes,
                    record_count: file.record_count,
                    sequence_number: 0,
                    statistics: file.statistics.clone(),
                })
                .collect(),
            position_deletes: Vec::new(),
        })
    }
}

fn success_record(case: &Case, response: &SearchResponse) -> Value {
    json!({
        "name": case.name,
        "metric": case.metric,
        "hits": response.hits,
        "returned_hits": response.returned_hits,
        "took_ms": response.took_ms,
        "counters": {
            "files_total": response.counters.files_total,
            "files_scanned": response.counters.files_scanned,
            "row_groups_total": response.counters.row_groups_total,
            "row_groups_scanned": response.counters.row_groups_scanned,
            "rows_scanned": response.counters.rows_scanned,
            "rows_selected": response.counters.rows_selected,
        },
    })
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();
    let suite_path = args.suite.canonicalize()?;
    let suite: Suite = serde_json::from_reader(BufReader::new(File::open(&suite_path)?))?;
    suite.validate()?;
    let root = suite_path.parent().ok_or("suite has no parent directory")?;
    let store = ObjectStore::from_source_spec(&SourceSpec::Fs(FsProviderConfig {
        root: root.to_str().ok_or("suite directory must be UTF-8")?.into(),
    }))?;
    let mut source = suite.scan_source()?;
    let vector = source
        .schema
        .field_by_name("embedding")
        .ok_or("suite schema has no embedding field")?
        .clone();
    let limits = SearchLimits {
        max_file_tasks: args.max_file_tasks.get(),
        morsel_rows: args.morsel_rows.get(),
        ..SearchLimits::default()
    };
    let factory =
        ParquetScannerFactory::new(store, ByteLimiter::new(limits.inflight_bytes), vector);
    let executor = SearchExecutor::with_limits(factory, NoIndex, limits);
    // create_new also protects the suite, Parquet inputs and previous results
    // from accidental truncation, including paths reached through symlinks.
    let output = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args.output)?;
    let mut writer = BufWriter::new(output);
    let mut failures = 0;
    for (index, case) in suite.cases.iter().enumerate() {
        source.spec.vector_schema.metric = case.metric;
        let record = match executor
            .search(&source, &case.query, &PublishedIndex::NotConsulted)
            .await
        {
            Ok(response) => {
                println!(
                    "[{}/{}] {}: {} hits in {} ms",
                    index + 1,
                    suite.cases.len(),
                    case.name,
                    response.returned_hits,
                    response.took_ms
                );
                success_record(case, &response)
            }
            Err(error) => {
                failures += 1;
                eprintln!("{}: {error}", case.name);
                json!({"name": case.name, "metric": case.metric, "error": error.to_string()})
            }
        };
        serde_json::to_writer(&mut writer, &record)?;
        writeln!(writer)?;
        writer.flush()?;
    }
    if failures > 0 {
        return Err(format!(
            "{failures} search cases failed; see {}",
            args.output.display()
        )
        .into());
    }
    Ok(())
}
