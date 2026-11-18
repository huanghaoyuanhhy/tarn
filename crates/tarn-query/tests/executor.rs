//! Executor integration tests over a fake [`FileScanner`]: the morsel pump,
//! file and row-group pruning, Top-K merge, per-metric scoring, dimension
//! validation and late projection, without an object store.

use std::collections::BTreeMap;
use std::future::Future;
use std::ops::Range;
use std::sync::{Arc, Mutex};

use serde_json::Value;
use tarn_core::data::{DataFileInfo, DeleteFileInfo, FileStatistics, PositionDelete};
use tarn_core::io::ObjectReads;
use tarn_core::mount::{CachePolicy, DistanceMetric, MountSpec, TableFormat, VectorSchema};
use tarn_core::query::{CompareOp, Comparison, Filter, SearchQuery};
use tarn_core::schema::{DataType, Field, FieldId, Schema};
use tarn_core::source::SourceName;
use tarn_query::batch::{
    ProjectionBatch, RowBatch, ScalarColumn, ScanColumns, StrColumn, TypedColumn, Validity,
    VectorColumn,
};
use tarn_query::error::{ScanError, SearchError};
use tarn_query::scan::{FileLayout, FileScanner, FileScannerFactory, RowGroupLayout, SearchLimits};
use tarn_query::{PublishedIndex, ScanSource, SearchExecutor};

// ---- fake data ----

/// One scalar column of a fake row group.
#[derive(Clone)]
enum FakeValues {
    Int64(Vec<Option<i64>>),
    Str(Vec<Option<String>>),
}

impl FakeValues {
    fn column(&self, start: usize, len: usize) -> ScalarColumn {
        match self {
            Self::Int64(values) => ScalarColumn::Int64(TypedColumn::from_options(
                values[start..start + len].to_vec(),
            )),
            Self::Str(values) => {
                ScalarColumn::String(StrColumn::from_options(values[start..start + len].to_vec()))
            }
        }
    }

    fn json_at(&self, row: usize) -> Value {
        match self {
            Self::Int64(values) => {
                values[row].map_or(Value::Null, |value| serde_json::json!(value))
            }
            Self::Str(values) => values[row]
                .as_ref()
                .map_or(Value::Null, |value| Value::String(value.clone())),
        }
    }
}

struct FakeGroup {
    vectors: Vec<Option<Vec<f32>>>,
    scalars: BTreeMap<FieldId, FakeValues>,
    statistics: FileStatistics,
}

struct FakeFile {
    path: String,
    groups: Vec<FakeGroup>,
    statistics: FileStatistics,
}

struct FakeStore {
    files: Vec<FakeFile>,
    /// `(file index, row group)` of every `scan_batch` call, in order.
    scans: Mutex<Vec<(usize, usize)>>,
    /// The file index of every `FileScannerFactory::open` call, in order: the
    /// pump opens one scanner per scanned file, and the projection must reuse
    /// it instead of opening the file again.
    opens: Mutex<Vec<usize>>,
    /// Buffer handoffs and scan completion, in order per file.
    lifecycle: Mutex<Vec<(usize, &'static str)>>,
    /// The entries `read_position_deletes` serves per delete-file path.
    deletes: BTreeMap<String, Vec<PositionDelete>>,
}

impl FakeStore {
    fn group_start(&self, file: usize, row_group: usize) -> usize {
        self.files[file].groups[..row_group]
            .iter()
            .map(|group| group.vectors.len())
            .sum()
    }

    fn file_info(&self) -> Vec<DataFileInfo> {
        self.files
            .iter()
            .map(|file| DataFileInfo {
                path: file.path.clone(),
                uri: file.path.clone(),
                file_size_in_bytes: 1024,
                record_count: file
                    .groups
                    .iter()
                    .map(|group| u64::try_from(group.vectors.len()).expect("row count"))
                    .sum(),
                sequence_number: 0,
                statistics: file.statistics.clone(),
            })
            .collect()
    }
}

fn vector(x: f32, y: f32, z: f32) -> Vec<f32> {
    vec![x, y, z]
}

fn group(
    vectors: Vec<Option<Vec<f32>>>,
    labels: Vec<Option<&str>>,
    ids: Vec<i64>,
    statistics: FileStatistics,
) -> FakeGroup {
    let rows = vectors.len();
    assert_eq!(labels.len(), rows);
    assert_eq!(ids.len(), rows);
    let mut scalars = BTreeMap::new();
    scalars.insert(
        FieldId(1),
        FakeValues::Int64(ids.into_iter().map(Some).collect()),
    );
    scalars.insert(
        FieldId(2),
        FakeValues::Str(
            labels
                .into_iter()
                .map(|label| label.map(str::to_owned))
                .collect(),
        ),
    );
    FakeGroup {
        vectors,
        scalars,
        statistics,
    }
}

fn bounds(field: FieldId, lower: Value, upper: Value) -> FileStatistics {
    FileStatistics {
        lower_bounds: [(field, lower)].into_iter().collect(),
        upper_bounds: [(field, upper)].into_iter().collect(),
        null_counts: BTreeMap::new(),
    }
}

// ---- fake scanner ----

struct FakeScanner {
    store: Arc<FakeStore>,
    file: usize,
}

impl FileScanner for FakeScanner {
    fn metadata(&mut self) -> impl Future<Output = Result<FileLayout, ScanError>> + Send {
        let layout = FileLayout {
            row_groups: self.store.files[self.file]
                .groups
                .iter()
                .map(|group| RowGroupLayout {
                    num_rows: group.vectors.len(),
                    statistics: group.statistics.clone(),
                })
                .collect(),
        };
        async move { Ok(layout) }
    }

    fn scan_batch(
        &mut self,
        row_group: usize,
        rows: Range<usize>,
        columns: &ScanColumns,
    ) -> impl Future<Output = Result<RowBatch, ScanError>> + Send {
        let store = Arc::clone(&self.store);
        let file = self.file;
        let scalars = columns.scalars.clone();
        let want_vector = columns.vector;
        async move {
            store.scans.lock().unwrap().push((file, row_group));
            let group =
                store.files[file]
                    .groups
                    .get(row_group)
                    .ok_or_else(|| ScanError::Corrupt {
                        key: format!("fake/{file}"),
                        detail: format!("row group {row_group} out of range"),
                    })?;
            let start = rows.start - store.group_start(file, row_group);
            let len = rows.end - rows.start;

            let mut batch = RowBatch {
                rows: rows.clone(),
                vector: VectorColumn::default(),
                scalars: Vec::with_capacity(scalars.len()),
            };
            if want_vector {
                batch.vector = vector_column(group, start, len);
            }
            for field in &scalars {
                let values = group
                    .scalars
                    .get(&field.id)
                    .ok_or_else(|| ScanError::Corrupt {
                        key: format!("fake/{file}"),
                        detail: format!("column `{}` ({}) missing", field.name, field.id),
                    })?;
                batch.scalars.push(values.column(start, len));
            }
            Ok(batch)
        }
    }

    fn fetch_vectors(
        &mut self,
        row_group: usize,
        rows: &[usize],
    ) -> impl Future<Output = Result<tarn_query::batch::VectorRows, ScanError>> + Send {
        let store = Arc::clone(&self.store);
        let file = self.file;
        let rows = rows.to_vec();
        async move {
            let group =
                store.files[file]
                    .groups
                    .get(row_group)
                    .ok_or_else(|| ScanError::Corrupt {
                        key: format!("fake/{file}"),
                        detail: format!("row group {row_group} out of range"),
                    })?;
            let start = store.group_start(file, row_group);
            let mut sorted = rows;
            sorted.sort_unstable();
            sorted.dedup();
            let mut values = Vec::new();
            let mut offsets = Vec::with_capacity(sorted.len() + 1);
            offsets.push(0usize);
            let mut flags = Vec::with_capacity(sorted.len());
            for row in &sorted {
                let local = *row - start;
                match group.vectors.get(local).and_then(Option::as_deref) {
                    Some(vector) => {
                        values.extend_from_slice(vector);
                        flags.push(true);
                    }
                    None => flags.push(false),
                }
                offsets.push(values.len());
            }
            Ok(tarn_query::batch::VectorRows {
                rows: sorted,
                column: VectorColumn {
                    offsets,
                    values,
                    validity: Validity::from_flags(flags.into_iter()),
                },
            })
        }
    }

    fn fetch_rows(
        &mut self,
        row_group: usize,
        rows: &[usize],
        fields: &[Field],
    ) -> impl Future<Output = Result<ProjectionBatch, ScanError>> + Send {
        let store = Arc::clone(&self.store);
        let file = self.file;
        let rows = rows.to_vec();
        let fields = fields.to_vec();
        async move {
            assert!(
                store
                    .lifecycle
                    .lock()
                    .unwrap()
                    .contains(&(file, "finished")),
                "scan scratch must be released before projection"
            );
            let group =
                store.files[file]
                    .groups
                    .get(row_group)
                    .ok_or_else(|| ScanError::Corrupt {
                        key: format!("fake/{file}"),
                        detail: format!("row group {row_group} out of range"),
                    })?;
            let group_start = store.group_start(file, row_group);
            let mut rendered = BTreeMap::new();
            for field in &fields {
                let values = group
                    .scalars
                    .get(&field.id)
                    .ok_or_else(|| ScanError::Corrupt {
                        key: format!("fake/{file}"),
                        detail: format!("column `{}` ({}) missing", field.name, field.id),
                    })?;
                let cells = rows
                    .iter()
                    .map(|row| values.json_at(*row - group_start))
                    .collect();
                rendered.insert(field.id, cells);
            }
            Ok(ProjectionBatch {
                rows: rows.clone(),
                columns: rendered,
            })
        }
    }

    fn recycle_batch(&mut self, batch: RowBatch) {
        assert_eq!(batch.rows.len(), batch.vector.row_count());
        self.store
            .lifecycle
            .lock()
            .unwrap()
            .push((self.file, "recycled"));
    }

    fn finish_scan(&mut self) {
        self.store
            .lifecycle
            .lock()
            .unwrap()
            .push((self.file, "finished"));
    }
}

fn vector_column(group: &FakeGroup, start: usize, len: usize) -> VectorColumn {
    let mut offsets = vec![0usize];
    let mut values = Vec::new();
    let mut flags = Vec::new();
    for vector in group.vectors.iter().skip(start).take(len) {
        match vector {
            Some(vector) => {
                values.extend_from_slice(vector);
                flags.push(true);
            }
            None => flags.push(false),
        }
        offsets.push(values.len());
    }
    let validity = Validity::from_flags(flags.into_iter());
    VectorColumn {
        offsets,
        values,
        validity,
    }
}

struct FakeFactory {
    store: Arc<FakeStore>,
}

impl FileScannerFactory for FakeFactory {
    type Scanner = FakeScanner;

    fn open(&self, file: &DataFileInfo) -> Result<Self::Scanner, ScanError> {
        let index = self
            .store
            .files
            .iter()
            .position(|candidate| candidate.path == file.path)
            .ok_or_else(|| ScanError::Corrupt {
                key: file.path.clone(),
                detail: "file not seeded in the fake store".into(),
            })?;
        self.store.opens.lock().unwrap().push(index);
        Ok(FakeScanner {
            store: Arc::clone(&self.store),
            file: index,
        })
    }

    fn read_position_deletes(
        &self,
        file: &DeleteFileInfo,
    ) -> impl Future<Output = Result<Vec<PositionDelete>, ScanError>> + Send {
        std::future::ready(Ok(self
            .store
            .deletes
            .get(&file.path)
            .cloned()
            .unwrap_or_default()))
    }
}

// ---- fixtures ----

fn schema() -> Schema {
    Schema {
        fields: vec![
            Field {
                id: FieldId(1),
                name: "id".into(),
                data_type: DataType::Int64,
                nullable: false,
            },
            Field {
                id: FieldId(2),
                name: "label".into(),
                data_type: DataType::String,
                nullable: true,
            },
            Field {
                id: FieldId(3),
                name: "embedding".into(),
                data_type: DataType::List {
                    element: Box::new(DataType::Float32),
                },
                nullable: true,
            },
        ],
    }
}

fn source(store: &FakeStore, metric: DistanceMetric) -> ScanSource {
    ScanSource {
        spec: MountSpec {
            source: SourceName::new("lake").unwrap(),
            subpath: String::new(),
            format: TableFormat::Parquet,
            vector_schema: VectorSchema {
                column: "embedding".into(),
                metric,
                dimension: 3,
            },
            id_column: Some("label".into()),
            cache_policy: CachePolicy {
                metadata_ttl_seconds: 0,
            },
        },
        tenant: "default".into(),
        index_id: "01927441-8ea5-7f47-a2b5-6f42a2f79c1f".into(),
        mount_path: "/m".into(),
        mount_revision: "m1".into(),
        source_name: "lake".into(),
        source_revision: "s1".into(),
        table_identity: "table".into(),
        schema_identity: "abc123".into(),
        vector_field_id: 3,
        snapshot_id: Some(1),
        schema: schema(),
        files: store.file_info(),
        position_deletes: Vec::new(),
    }
}

/// These tests exercise the scan path only; the seam is never called
/// because every request arrives as `PublishedIndex::NotConsulted`.
#[derive(Clone)]
struct NoIndex;

impl tarn_query::IndexSource for NoIndex {
    fn read(&self, key: &str) -> impl Future<Output = Result<bytes::Bytes, ScanError>> + Send {
        let key = key.to_owned();
        async move {
            Err(ScanError::Store {
                key,
                detail: "no index in this test".into(),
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
                detail: "no index in this test".into(),
            })
        }
    }
}

fn query(vector: Vec<f32>, top_k: usize, filter: Option<Filter>, columns: &[&str]) -> SearchQuery {
    SearchQuery {
        vector,
        top_k: std::num::NonZeroUsize::new(top_k).unwrap(),
        filter,
        columns: columns.iter().map(|column| (*column).to_owned()).collect(),
        mode: None,
        ann: None,
    }
}

/// Two files, three row groups total; cosine with query `[1, 0, 0]`:
/// `a` = 1.0, `c` and `e` = 1/√2 (ties break by locator), `b`/`d` = 0, and
/// `f`'s vector is null.
fn store_fixture() -> Arc<FakeStore> {
    Arc::new(FakeStore {
        files: vec![
            FakeFile {
                path: "a.parquet".into(),
                statistics: FileStatistics::default(),
                groups: vec![
                    group(
                        vec![
                            Some(vector(1.0, 0.0, 0.0)),
                            Some(vector(0.0, 1.0, 0.0)),
                            Some(vector(1.0, 1.0, 0.0)),
                        ],
                        vec![Some("a"), Some("b"), Some("c")],
                        vec![5, 6, 7],
                        bounds(FieldId(2), serde_json::json!("a"), serde_json::json!("c")),
                    ),
                    group(
                        vec![Some(vector(0.0, 0.0, 1.0))],
                        vec![Some("d")],
                        vec![8],
                        bounds(FieldId(2), serde_json::json!("d"), serde_json::json!("d")),
                    ),
                ],
            },
            FakeFile {
                path: "b.parquet".into(),
                // Lets the row-group pruning test drop this file at file
                // level: its labels cannot contain the filter literal.
                statistics: bounds(FieldId(2), serde_json::json!("e"), serde_json::json!("f")),
                groups: vec![group(
                    vec![Some(vector(1.0, 0.0, 1.0)), None],
                    vec![Some("e"), Some("f")],
                    vec![9, 10],
                    FileStatistics::default(),
                )],
            },
        ],
        scans: Mutex::new(Vec::new()),
        opens: Mutex::new(Vec::new()),
        lifecycle: Mutex::new(Vec::new()),
        deletes: BTreeMap::new(),
    })
}

async fn run(
    store: &Arc<FakeStore>,
    metric: DistanceMetric,
    query: SearchQuery,
) -> Result<tarn_query::SearchResponse, SearchError> {
    let factory = FakeFactory {
        store: Arc::clone(store),
    };
    let executor = SearchExecutor::with_limits(factory, NoIndex, SearchLimits::default());
    executor
        .search(
            &source(store, metric),
            &query,
            &PublishedIndex::NotConsulted,
        )
        .await
}

// ---- tests ----

#[tokio::test]
async fn merges_files_ranks_by_cosine_and_projects_payload() {
    let store = store_fixture();
    let response = run(
        &store,
        DistanceMetric::Cosine,
        query(vec![1.0, 0.0, 0.0], 3, None, &["id"]),
    )
    .await
    .unwrap();

    assert_eq!(response.returned_hits, 3);
    let ids: Vec<&str> = response.hits.iter().map(|hit| hit.id.as_str()).collect();
    // `c` (file 0) and `e` (file 1) tie at 1/√2; the locator tie-break keeps
    // the lower (file_idx, row) first.
    assert_eq!(ids, vec!["a", "c", "e"]);
    assert_eq!(response.hits[0].score, 1.0);
    let tied = 1.0f32 / 2.0f32.sqrt();
    assert!((response.hits[1].score - tied).abs() < 1e-6);
    assert!((response.hits[2].score - tied).abs() < 1e-6);
    // Payload columns come through the late projection.
    assert_eq!(response.hits[0].fields["id"], 5);
    assert_eq!(response.hits[2].fields["id"], 9);
}

#[tokio::test]
async fn projection_reuses_the_scan_scanner() {
    let store = store_fixture();
    let response = run(
        &store,
        DistanceMetric::Cosine,
        query(vec![1.0, 0.0, 0.0], 3, None, &["label"]),
    )
    .await
    .unwrap();

    assert_eq!(response.returned_hits, 3);
    // Both files contribute a hit, and each was opened exactly once: the
    // projection fetched through the scanner the scan task handed back rather
    // than opening the file again (one open per scanned file, no more).
    let mut opens = store.opens.lock().unwrap().clone();
    opens.sort_unstable();
    assert_eq!(opens, vec![0, 1]);
    let events = store.lifecycle.lock().unwrap();
    for (file, expected) in [
        (0, vec!["recycled", "recycled", "finished"]),
        (1, vec!["recycled", "finished"]),
    ] {
        let actual: Vec<_> = events
            .iter()
            .filter_map(|(index, event)| (*index == file).then_some(*event))
            .collect();
        assert_eq!(actual, expected);
    }
}

#[tokio::test]
async fn locator_ids_without_payload_skip_the_projection_reads() {
    let store = store_fixture();
    let mut source = source(&store, DistanceMetric::Cosine);
    // No non-nullable string field and no requested columns: hit ids are
    // locators and there is nothing to project.
    source.spec.id_column = None;
    let executor = SearchExecutor::with_limits(
        FakeFactory {
            store: Arc::clone(&store),
        },
        NoIndex,
        SearchLimits::default(),
    );
    let response = executor
        .search(
            &source,
            &query(vec![1.0, 0.0, 0.0], 3, None, &[]),
            &PublishedIndex::NotConsulted,
        )
        .await
        .unwrap();

    assert_eq!(response.returned_hits, 3);
    assert!(response.hits.iter().all(|hit| hit.fields.is_empty()));
    assert!(response.hits.iter().all(|hit| hit.id.contains('#')));
    // The scan's two opens are all the query makes; the projection opens
    // nothing when it has no columns to fetch.
    assert_eq!(store.opens.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn row_group_statistics_prune_before_the_scan() {
    let store = store_fixture();
    let filter = Filter::Comparison(Comparison {
        field: "label".into(),
        op: CompareOp::Eq,
        value: Some(serde_json::json!("a")),
    });
    let response = run(
        &store,
        DistanceMetric::Cosine,
        query(vec![1.0, 0.0, 0.0], 5, Some(filter), &[]),
    )
    .await
    .unwrap();

    assert_eq!(response.returned_hits, 1);
    assert_eq!(response.hits[0].id, "a");
    // Only file 0's first row group could match: the second row group's label
    // bounds and the whole of file 1 are out of range. A surviving row group
    // is read twice — filter columns first, then the vector column.
    let scans = store.scans.lock().unwrap().clone();
    assert_eq!(scans, vec![(0, 0), (0, 0)]);

    // The response carries the pruning counters the span records (search
    // design §11). `row_groups_total` covers opened files only — the file
    // pruned at file level never has its layout read. The fake scanner
    // touches no store, so `io` stays empty.
    assert_eq!(response.counters.files_total, 2);
    assert_eq!(response.counters.files_scanned, 1);
    assert_eq!(response.counters.row_groups_total, 2);
    assert_eq!(response.counters.row_groups_scanned, 1);
    assert_eq!(response.counters.rows_scanned, 3);
    assert_eq!(response.counters.rows_selected, 1);
    assert_eq!(response.io, ObjectReads::default());
}

#[tokio::test]
async fn file_statistics_prune_the_whole_file() {
    let store = Arc::new(FakeStore {
        files: vec![FakeFile {
            path: "a.parquet".into(),
            statistics: bounds(FieldId(1), serde_json::json!(5), serde_json::json!(9)),
            groups: vec![group(
                vec![Some(vector(1.0, 0.0, 0.0))],
                vec![Some("a")],
                vec![5],
                FileStatistics::default(),
            )],
        }],
        scans: Mutex::new(Vec::new()),
        opens: Mutex::new(Vec::new()),
        lifecycle: Mutex::new(Vec::new()),
        deletes: BTreeMap::new(),
    });
    let filter = Filter::Comparison(Comparison {
        field: "id".into(),
        op: CompareOp::Eq,
        value: Some(serde_json::json!(99)),
    });
    let response = run(
        &store,
        DistanceMetric::Cosine,
        query(vec![1.0, 0.0, 0.0], 5, Some(filter), &[]),
    )
    .await
    .unwrap();

    assert_eq!(response.returned_hits, 0);
    assert!(store.scans.lock().unwrap().is_empty());
}

#[tokio::test]
async fn null_semantics_match_file_pruning_and_null_checks() {
    let all_null = FileStatistics {
        lower_bounds: BTreeMap::new(),
        upper_bounds: BTreeMap::new(),
        null_counts: [(FieldId(2), 2)].into_iter().collect(),
    };
    let store = Arc::new(FakeStore {
        files: vec![FakeFile {
            path: "a.parquet".into(),
            statistics: all_null.clone(),
            groups: vec![group(
                vec![Some(vector(1.0, 0.0, 0.0)), Some(vector(0.0, 1.0, 0.0))],
                vec![None, None],
                vec![1, 2],
                all_null,
            )],
        }],
        scans: Mutex::new(Vec::new()),
        opens: Mutex::new(Vec::new()),
        lifecycle: Mutex::new(Vec::new()),
        deletes: BTreeMap::new(),
    });
    let not_eq = Filter::Not {
        not: Box::new(Filter::Comparison(Comparison {
            field: "label".into(),
            op: CompareOp::Eq,
            value: Some(serde_json::json!("apple")),
        })),
    };
    let response = run(
        &store,
        DistanceMetric::Cosine,
        query(vec![1.0, 0.0, 0.0], 5, Some(not_eq), &[]),
    )
    .await
    .unwrap();
    assert_eq!(response.returned_hits, 0);
    assert!(store.scans.lock().unwrap().is_empty());

    let is_null: Filter = serde_json::from_str(r#"{"field":"label","op":"is_null"}"#).unwrap();
    let response = run(
        &store,
        DistanceMetric::Cosine,
        query(vec![1.0, 0.0, 0.0], 5, Some(is_null), &[]),
    )
    .await
    .unwrap();
    assert_eq!(response.returned_hits, 2);
    assert_eq!(store.scans.lock().unwrap().len(), 2);

    let store = store_fixture();
    let not_eq = Filter::Not {
        not: Box::new(Filter::Comparison(Comparison {
            field: "label".into(),
            op: CompareOp::Eq,
            value: Some(serde_json::json!("apple")),
        })),
    };
    let response = run(
        &store,
        DistanceMetric::Cosine,
        query(vec![1.0, 0.0, 0.0], 5, Some(not_eq), &[]),
    )
    .await
    .unwrap();
    let ids: Vec<&str> = response.hits.iter().map(|hit| hit.id.as_str()).collect();
    assert_eq!(ids, vec!["a", "c", "e", "b", "d"]);

    let is_not_null: Filter =
        serde_json::from_str(r#"{"field":"label","op":"is_not_null"}"#).unwrap();
    let response = run(
        &store,
        DistanceMetric::Cosine,
        query(vec![1.0, 0.0, 0.0], 5, Some(is_not_null), &[]),
    )
    .await
    .unwrap();
    assert_eq!(response.returned_hits, 5);
}

#[tokio::test]
async fn vector_null_checks_filter_through_the_pump() {
    let store = store_fixture();
    let is_null: Filter = serde_json::from_str(r#"{"field":"embedding","op":"is_null"}"#).unwrap();
    let response = run(
        &store,
        DistanceMetric::Cosine,
        query(vec![1.0, 0.0, 0.0], 5, Some(is_null), &[]),
    )
    .await
    .unwrap();

    // `is_null` selects exactly `f`, which carries no vector — and a row
    // without a vector has no distance to rank by, so the scorer yields no
    // hit. The filter still ran through the vector column: each row group
    // was scanned once, the filter batch doubling as the scoring batch.
    assert_eq!(response.returned_hits, 0);
    let mut scans = store.scans.lock().unwrap().clone();
    scans.sort_unstable();
    assert_eq!(scans, vec![(0, 0), (0, 1), (1, 0)]);

    // `is_not_null` is the useful direction: every row but `f` survives and
    // ranks.
    let store = store_fixture();
    let not_null: Filter =
        serde_json::from_str(r#"{"field":"embedding","op":"is_not_null"}"#).unwrap();
    let response = run(
        &store,
        DistanceMetric::Cosine,
        query(vec![1.0, 0.0, 0.0], 5, Some(not_null), &[]),
    )
    .await
    .unwrap();
    assert_eq!(response.returned_hits, 5);
    assert!(response.hits.iter().all(|hit| hit.id != "f"));
}

#[tokio::test]
async fn l2_reports_squared_distances_without_collapsing_near_duplicates() {
    let store = Arc::new(FakeStore {
        files: vec![FakeFile {
            path: "a.parquet".into(),
            statistics: FileStatistics::default(),
            groups: vec![group(
                vec![
                    Some(vector(10_000.001, 0.0, 0.0)),
                    Some(vector(10_000.0, 0.0, 0.0)),
                    Some(vector(10_000.5, 0.0, 0.0)),
                ],
                vec![Some("near"), Some("exact"), Some("far")],
                vec![1, 2, 3],
                FileStatistics::default(),
            )],
        }],
        scans: Mutex::new(Vec::new()),
        opens: Mutex::new(Vec::new()),
        lifecycle: Mutex::new(Vec::new()),
        deletes: BTreeMap::new(),
    });
    let response = run(
        &store,
        DistanceMetric::L2,
        query(vec![10_000.0, 0.0, 0.0], 3, None, &[]),
    )
    .await
    .unwrap();

    let ids: Vec<&str> = response.hits.iter().map(|hit| hit.id.as_str()).collect();
    assert_eq!(ids, vec!["exact", "near", "far"]);
    assert_eq!(response.hits[0].score, 0.0);
    // 1/1024 is exact in f32; the expansion form reports 0 here.
    let near = (1.0f32 / 1024.0) * (1.0 / 1024.0);
    assert_eq!(response.hits[1].score, near);
    assert_eq!(response.hits[2].score, 0.25);
}

#[tokio::test]
async fn ragged_vectors_fail_the_query_as_corrupt_data() {
    let store = Arc::new(FakeStore {
        files: vec![FakeFile {
            path: "a.parquet".into(),
            statistics: FileStatistics::default(),
            groups: vec![group(
                vec![Some(vector(1.0, 0.0, 0.0)), Some(vec![1.0, 0.0])],
                vec![Some("a"), Some("b")],
                vec![1, 2],
                FileStatistics::default(),
            )],
        }],
        scans: Mutex::new(Vec::new()),
        opens: Mutex::new(Vec::new()),
        lifecycle: Mutex::new(Vec::new()),
        deletes: BTreeMap::new(),
    });
    let err = run(
        &store,
        DistanceMetric::Cosine,
        query(vec![1.0, 0.0, 0.0], 5, None, &[]),
    )
    .await
    .unwrap_err();

    assert!(
        matches!(&err, SearchError::Internal(detail) if detail.contains("dimensional")),
        "{err}"
    );
    // Errors also release scratch before the completed task returns its
    // scanner; the bad batch itself is dropped while unwinding scan_file.
    assert_eq!(*store.lifecycle.lock().unwrap(), vec![(0, "finished")]);
}

#[tokio::test]
async fn query_dimension_mismatch_is_invalid_input() {
    let store = store_fixture();
    let err = run(
        &store,
        DistanceMetric::Cosine,
        query(vec![1.0, 0.0], 5, None, &[]),
    )
    .await
    .unwrap_err();

    assert!(matches!(err, SearchError::InvalidInput(_)), "{err}");
}

/// One file, two row groups (`a`, `b`, `c` | `d`); the delete file removes
/// absolute rows 1 and 3 — one per group, exercising the cursor across the
/// group boundary.
fn deleted_rows_store() -> Arc<FakeStore> {
    Arc::new(FakeStore {
        files: vec![FakeFile {
            path: "a.parquet".into(),
            statistics: FileStatistics::default(),
            groups: vec![
                group(
                    vec![
                        Some(vector(1.0, 0.0, 0.0)),
                        Some(vector(0.0, 1.0, 0.0)),
                        Some(vector(1.0, 1.0, 0.0)),
                    ],
                    vec![Some("a"), Some("b"), Some("c")],
                    vec![5, 6, 7],
                    FileStatistics::default(),
                ),
                group(
                    vec![Some(vector(0.0, 0.0, 1.0))],
                    vec![Some("d")],
                    vec![8],
                    FileStatistics::default(),
                ),
            ],
        }],
        scans: Mutex::new(Vec::new()),
        opens: Mutex::new(Vec::new()),
        lifecycle: Mutex::new(Vec::new()),
        deletes: BTreeMap::from([(
            "deletes.parquet".into(),
            vec![
                PositionDelete {
                    target_uri: "s3://lake/a.parquet".into(),
                    pos: 1,
                },
                PositionDelete {
                    target_uri: "s3://lake/a.parquet".into(),
                    pos: 3,
                },
            ],
        )]),
    })
}

#[tokio::test]
async fn position_deletes_remove_their_rows() {
    let store = deleted_rows_store();
    let mut source = source(&store, DistanceMetric::Cosine);
    source.files[0].uri = "s3://lake/a.parquet".into();
    source.files[0].sequence_number = 2;
    source.position_deletes = vec![DeleteFileInfo {
        path: "deletes.parquet".into(),
        file_size_in_bytes: 512,
        record_count: 2,
        sequence_number: 3,
    }];
    let executor = SearchExecutor::new(
        FakeFactory {
            store: Arc::clone(&store),
        },
        NoIndex,
    );

    // The delete file's sequence number is above the data file's, so it
    // applies: rows 1 (`b`) and 3 (`d`) never reach the Top-K.
    let response = executor
        .search(
            &source,
            &query(vec![1.0, 0.0, 0.0], 5, None, &[]),
            &PublishedIndex::NotConsulted,
        )
        .await
        .unwrap();
    let ids: Vec<&str> = response.hits.iter().map(|hit| hit.id.as_str()).collect();
    assert_eq!(ids, vec!["a", "c"]);

    // A delete file written in the same transaction (equal sequence number)
    // does not apply to the data file (Iceberg v2 spec). `b` and `d` tie at
    // zero; the locator tie-break keeps `b` first.
    source.position_deletes[0].sequence_number = 2;
    let response = executor
        .search(
            &source,
            &query(vec![1.0, 0.0, 0.0], 5, None, &[]),
            &PublishedIndex::NotConsulted,
        )
        .await
        .unwrap();
    let ids: Vec<&str> = response.hits.iter().map(|hit| hit.id.as_str()).collect();
    assert_eq!(ids, vec!["a", "c", "b", "d"]);
}
