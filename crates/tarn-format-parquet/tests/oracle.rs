//! The pipeline oracle (search design §12): a brute-force reference executor
//! — single thread, no pruning, no late materialization, plain f64 math —
//! compared against the real engine on randomized fixtures. The property
//! "filtered Top-K equals brute-force Top-K" is the correctness contract.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap
)]

use tarn_core::data::DataFileInfo;
use tarn_core::mount::DistanceMetric;
use tarn_core::query::{CompareOp, Comparison, Filter, SearchHit, SearchQuery};
use tarn_core::schema::{DataType, Field, FieldId};
use tarn_core::source::SourceSpec;
use tarn_format_parquet::ParquetScannerFactory;
use tarn_format_parquet::fixtures::{FixtureColumn, FixtureVector, ParquetFixture, ScalarValues};
use tarn_query::error::ScanError;
use tarn_query::error::SearchError;
use tarn_query::scan::{ByteLimiter, FileScanner, FileScannerFactory, SearchLimits};
use tarn_query::{PublishedIndex, ScanSource, SearchExecutor};
use tarn_storage::opendal::ObjectStore;

/// A tiny deterministic LCG so the property test needs no rand dependency.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 11
    }

    fn below(&mut self, bound: u64) -> u64 {
        self.next() % bound.max(1)
    }
}

/// Vector values from a coarse grid keep scores exactly representable, so
/// ties are exact and the tie-break is observable.
fn grid_value(rng: &mut Rng) -> f32 {
    (rng.below(9) as f32 - 4.0) / 2.0
}

fn random_vector(rng: &mut Rng, dim: usize) -> Vec<f32> {
    (0..dim).map(|_| grid_value(rng)).collect()
}

struct World {
    /// (path, bytes, reported file size — overridable to break a file).
    files: Vec<(String, Vec<u8>, u64)>,
    rows: Vec<Row>,
}

/// The oracle's flat row model across all files: exactly what a full,
/// unpruned scan would see, in (file, row-group, row) order.
struct Row {
    file: usize,
    index: u64,
    vector: Option<Vec<f32>>,
    int: Option<i64>,
    label: Option<String>,
}

/// Build a random table: `files` data files, each with 1–3 row groups.
fn build_world(rng: &mut Rng, file_count: usize, dim: usize) -> World {
    let mut files = Vec::new();
    let mut rows = Vec::new();
    for file in 0..file_count {
        let total = 3 + rng.below(12) as usize;
        let group_size = 1 + rng.below(4) as usize;
        let mut row_groups = Vec::new();
        let mut left = total;
        while left > 0 {
            let size = group_size.min(left);
            row_groups.push(size);
            left -= size;
        }

        let ids: Vec<Option<i64>> = (0..total)
            .map(|_| {
                if rng.below(8) == 0 {
                    None
                } else {
                    Some(rng.below(50) as i64)
                }
            })
            .collect();
        let labels: Vec<Option<String>> = (0..total)
            .map(|_| {
                if rng.below(8) == 0 {
                    None
                } else {
                    Some(["apple", "zebra", "mango"][rng.below(3) as usize].to_owned())
                }
            })
            .collect();
        let vectors: Vec<Option<Vec<Option<f32>>>> = (0..total)
            .map(|_| match rng.below(6) {
                0 => None,             // null vector
                1 => Some(Vec::new()), // empty vector
                _ => Some(random_vector(rng, dim).into_iter().map(Some).collect()),
            })
            .collect();

        let fixture = ParquetFixture {
            columns: vec![
                FixtureColumn {
                    id: 1,
                    name: "n".into(),
                    values: ScalarValues::Int64(ids.clone()),
                    nullable: true,
                },
                FixtureColumn {
                    id: 2,
                    name: "label".into(),
                    values: ScalarValues::String(labels.clone()),
                    nullable: true,
                },
            ],
            vector: Some(FixtureVector {
                id: 3,
                name: "embedding".into(),
                rows: vectors.clone(),
            }),
            row_groups,
            ..ParquetFixture::default()
        };
        let bytes = fixture.write();
        rows.extend(ids.into_iter().zip(labels).zip(vectors).enumerate().map(
            |(row, ((int, label), vector))| Row {
                file,
                index: row as u64,
                vector: vector.map(|elements| {
                    elements
                        .into_iter()
                        .collect::<Option<Vec<f32>>>()
                        .unwrap_or_default()
                }),
                int,
                label,
            },
        ));
        files.push((
            format!("table/data/part-{file}.parquet"),
            bytes.clone(),
            bytes.len() as u64,
        ));
    }
    World { files, rows }
}

/// The brute-force reference: filter and score every row in f64, order by
/// (score desc, file asc, row asc), truncate to `top_k`.
fn brute_force(world: &World, query: &SearchQuery, metric: DistanceMetric) -> Vec<(String, f32)> {
    let q: Vec<f64> = query.vector.iter().map(|v| f64::from(*v)).collect();
    let q_sq: f64 = q.iter().map(|v| v * v).sum();
    let mut scored: Vec<(f64, usize, u64)> = Vec::new();
    for row in &world.rows {
        if let Some(filter) = &query.filter
            && !passes(filter, row)
        {
            continue;
        }
        let Some(vector) = &row.vector else { continue };
        if vector.len() != q.len() {
            continue;
        }
        let mut dot = 0.0;
        let mut sq = 0.0;
        for (a, b) in q.iter().zip(vector) {
            let b = f64::from(*b);
            dot += a * b;
            sq += b * b;
        }
        let score = match metric {
            DistanceMetric::Ip => dot,
            DistanceMetric::Cosine => {
                if sq == 0.0 || q_sq == 0.0 {
                    0.0
                } else {
                    dot / (q_sq * sq).sqrt()
                }
            }
            DistanceMetric::L2 => -(q_sq + sq - 2.0 * dot),
        };
        if score.is_nan() {
            continue;
        }
        scored.push((score, row.file, row.index));
    }
    // The engine keeps higher scores; equal scores prefer smaller locators.
    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then((a.1, a.2).cmp(&(b.1, b.2)))
    });
    scored
        .into_iter()
        .take(query.top_k.get())
        .map(|(score, file, row)| {
            // The response reports native values: L2 arrives as negative
            // squared distance internally and is reported as distance.
            let native = match metric {
                DistanceMetric::L2 => -score,
                _ => score,
            };
            (
                format!("table/data/part-{file}.parquet#{row}"),
                native as f32,
            )
        })
        .collect()
}

/// The reference filter semantics, evaluated directly on fixture rows using
/// SQL three-valued logic. Only TRUE rows pass the final WHERE predicate.
#[derive(Clone, Copy)]
enum Truth {
    True,
    False,
    Unknown,
}

fn passes(filter: &Filter, row: &Row) -> bool {
    matches!(truth(filter, row), Truth::True)
}

fn sql_bool(value: bool) -> Truth {
    if value { Truth::True } else { Truth::False }
}

fn truth(filter: &Filter, row: &Row) -> Truth {
    match filter {
        Filter::And { and } => {
            let mut result = Truth::True;
            for child in and {
                result = match (result, truth(child, row)) {
                    (Truth::False, _) | (_, Truth::False) => Truth::False,
                    (Truth::True, other) | (other, Truth::True) => other,
                    _ => Truth::Unknown,
                };
            }
            result
        }
        Filter::Or { or } => {
            let mut result = Truth::False;
            for child in or {
                result = match (result, truth(child, row)) {
                    (Truth::True, _) | (_, Truth::True) => Truth::True,
                    (Truth::False, other) | (other, Truth::False) => other,
                    _ => Truth::Unknown,
                };
            }
            result
        }
        Filter::Not { not } => match truth(not, row) {
            Truth::True => Truth::False,
            Truth::False => Truth::True,
            Truth::Unknown => Truth::Unknown,
        },
        Filter::Comparison(comparison) => {
            let value = match comparison.field.as_str() {
                "n" => row.int.is_none(),
                "label" => row.label.is_none(),
                _ => return Truth::Unknown,
            };
            match comparison.op {
                CompareOp::IsNull => return sql_bool(value),
                CompareOp::IsNotNull => return sql_bool(!value),
                _ => {}
            }
            let Some(value) = comparison.value.as_ref() else {
                return Truth::Unknown;
            };
            match comparison.field.as_str() {
                "n" => {
                    let Some(actual) = row.int else {
                        return Truth::Unknown;
                    };
                    if comparison.op == CompareOp::In {
                        let Some(values) = value.as_array() else {
                            return Truth::Unknown;
                        };
                        return sql_bool(
                            values
                                .iter()
                                .filter_map(serde_json::Value::as_i64)
                                .any(|expected| actual == expected),
                        );
                    }
                    match value.as_i64() {
                        Some(expected) => sql_bool(int_compare(actual, comparison.op, expected)),
                        None => Truth::Unknown,
                    }
                }
                "label" => {
                    let Some(actual) = row.label.as_deref() else {
                        return Truth::Unknown;
                    };
                    if comparison.op == CompareOp::In {
                        let Some(values) = value.as_array() else {
                            return Truth::Unknown;
                        };
                        return sql_bool(
                            values
                                .iter()
                                .filter_map(serde_json::Value::as_str)
                                .any(|expected| actual == expected),
                        );
                    }
                    match value.as_str() {
                        Some(expected) => sql_bool(str_compare(actual, comparison.op, expected)),
                        None => Truth::Unknown,
                    }
                }
                _ => Truth::Unknown,
            }
        }
    }
}

fn str_compare(actual: &str, op: CompareOp, expected: &str) -> bool {
    match op {
        CompareOp::Eq => actual == expected,
        CompareOp::Neq => actual != expected,
        CompareOp::Gt => actual > expected,
        CompareOp::Gte => actual >= expected,
        CompareOp::Lt => actual < expected,
        CompareOp::Lte => actual <= expected,
        CompareOp::In | CompareOp::IsNull | CompareOp::IsNotNull => false,
    }
}

fn int_compare(actual: i64, op: CompareOp, expected: i64) -> bool {
    match op {
        CompareOp::Eq => actual == expected,
        CompareOp::Neq => actual != expected,
        CompareOp::Gt => actual > expected,
        CompareOp::Gte => actual >= expected,
        CompareOp::Lt => actual < expected,
        CompareOp::Lte => actual <= expected,
        CompareOp::In | CompareOp::IsNull | CompareOp::IsNotNull => false,
    }
}

/// Run the engine over the world's files.
async fn engine_top_k(
    store: &ObjectStore,
    world: &World,
    query: &SearchQuery,
    metric: DistanceMetric,
) -> Result<Vec<SearchHit>, SearchError> {
    let files = world
        .files
        .iter()
        .map(|(path, _bytes, size)| DataFileInfo {
            path: path.clone(),
            uri: path.clone(),
            file_size_in_bytes: *size,
            record_count: u64::MAX, // no file-level pruning in the oracle
            sequence_number: 0,
            statistics: tarn_core::data::FileStatistics::default(),
        })
        .collect();
    let source = ScanSource {
        spec: spec(metric, query.vector.len() as u32),
        tenant: tarn_core::tenant::TenantId::default_tenant(),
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
        files,
        position_deletes: Vec::new(),
    };
    let factory = ParquetScannerFactory::new(
        store.clone(),
        ByteLimiter::new(64 * 1024 * 1024),
        Field {
            id: FieldId(3),
            name: "embedding".into(),
            data_type: DataType::List {
                element: Box::new(DataType::Float32),
            },
            nullable: true,
        },
    );
    let executor = SearchExecutor::with_limits(factory, NoIndex, SearchLimits::default());
    executor
        .search(&source, query, &PublishedIndex::NotConsulted)
        .await
        .map(|response| response.hits)
}

/// The oracle runs the scan path only; the index seam is never consulted.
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

fn spec(metric: DistanceMetric, dimension: u32) -> tarn_core::mount::MountSpec {
    tarn_core::mount::MountSpec {
        source: tarn_core::source::SourceName::new("lake").unwrap(),
        subpath: String::new(),
        format: tarn_core::mount::TableFormat::Iceberg,
        vector_schema: tarn_core::mount::VectorSchema {
            column: "embedding".into(),
            metric,
            dimension,
        },
        id_column: None,
        cache_policy: tarn_core::mount::CachePolicy {
            metadata_ttl_seconds: 0,
        },
    }
}

fn schema() -> tarn_core::schema::Schema {
    tarn_core::schema::Schema {
        fields: vec![
            tarn_core::schema::Field {
                id: FieldId(1),
                name: "n".into(),
                data_type: DataType::Int64,
                nullable: true,
            },
            tarn_core::schema::Field {
                id: FieldId(2),
                name: "label".into(),
                data_type: DataType::String,
                nullable: true,
            },
            tarn_core::schema::Field {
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

async fn seeded_store(world: &World) -> ObjectStore {
    let store = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();
    for (path, bytes, _) in &world.files {
        store.create_new(path, bytes.clone()).await.unwrap();
    }
    store
}

/// Compare engine hits with the brute-force reference: same ids in order,
/// scores within tolerance.
fn assert_matches(world: &World, query: &SearchQuery, metric: DistanceMetric, hits: &[SearchHit]) {
    let expected = brute_force(world, query, metric);
    assert_eq!(
        hits.len(),
        expected.len(),
        "hit count mismatch for query {query:?}"
    );
    for (hit, (id, score)) in hits.iter().zip(&expected) {
        assert_eq!(&hit.id, id, "hit order mismatch; scores {hit:?} vs {score}");
        assert!(
            (hit.score - score).abs() <= 1e-4 * score.abs().max(1.0),
            "score mismatch: {} vs {score}",
            hit.score
        );
    }
}

#[tokio::test]
async fn filtered_top_k_equals_brute_force_top_k() {
    let mut rng = Rng(0x7EED_5EED);
    for iteration in 0..12 {
        let dim = 1 + rng.below(6) as usize;
        let metric = [
            DistanceMetric::Cosine,
            DistanceMetric::L2,
            DistanceMetric::Ip,
        ][rng.below(3) as usize];
        let file_count = 1 + rng.below(3) as usize;
        let world = build_world(&mut rng, file_count, dim);
        let store = seeded_store(&world).await;
        let filter = match rng.below(4) {
            0 => Some(Filter::Comparison(Comparison {
                field: "n".into(),
                op: CompareOp::Gte,
                value: Some(serde_json::json!(rng.below(30) as i64)),
            })),
            1 => Some(
                serde_json::from_str::<Filter>(
                    r#"{"or": [{"field": "label", "op": "eq", "value": "apple"},
                                 {"field": "n", "op": "lt", "value": 10}]}"#,
                )
                .unwrap(),
            ),
            _ => None,
        };
        let query = SearchQuery {
            vector: random_vector(&mut rng, dim),
            top_k: std::num::NonZeroUsize::new((1 + rng.below(8)) as usize).unwrap(),
            filter,
            columns: vec!["n".into(), "label".into()],
            mode: None,
            ann: None,
            consistency: None,
        };
        let hits = engine_top_k(&store, &world, &query, metric)
            .await
            .unwrap_or_else(|err| panic!("iteration {iteration}: {err}"));
        assert_matches(&world, &query, metric, &hits);
    }
}

#[tokio::test]
async fn dimension_mismatch_fails_the_request() {
    let mut rng = Rng(42);
    let world = build_world(&mut rng, 1, 3);
    let store = seeded_store(&world).await;
    let query = SearchQuery {
        vector: vec![0.0, 1.0],
        top_k: std::num::NonZeroUsize::new(3).unwrap(),
        filter: None,
        columns: vec![],
        mode: None,
        ann: None,
        consistency: None,
    };
    let err = engine_top_k(&store, &world, &query, DistanceMetric::Cosine)
        .await
        .unwrap_err();
    assert!(matches!(err, SearchError::InvalidInput(_)), "{err}");
}

#[tokio::test]
async fn wrong_declared_file_size_is_tolerated() {
    let mut rng = Rng(43);
    let mut world = build_world(&mut rng, 2, 2);
    // The manifest's declared size is advisory: the footer probe stats the
    // stored object, so a drifted size must not break the scan.
    world.files[1].2 = 999_999;
    let store = seeded_store(&world).await;
    let query = SearchQuery {
        vector: vec![0.0, 0.0],
        top_k: std::num::NonZeroUsize::new(3).unwrap(),
        filter: None,
        columns: vec![],
        mode: None,
        ann: None,
        consistency: None,
    };
    let hits = engine_top_k(&store, &world, &query, DistanceMetric::Cosine)
        .await
        .expect("scan tolerates a wrong declared size");
    assert_matches(&world, &query, DistanceMetric::Cosine, &hits);
}

#[tokio::test]
async fn footer_statistics_map_onto_the_pruning_vocabulary() {
    // Two row groups with known bounds; the scanner's layout must carry them.
    let ids: Vec<Option<i64>> = (0..8).map(|i| Some(i64::from(i))).collect();
    let labels: Vec<Option<String>> = (0..8).map(|_| Some("apple".to_owned())).collect();
    let vectors: Vec<Option<Vec<Option<f32>>>> = (0..8)
        .map(|i| Some(vec![Some(i as f32), Some(1.0)]))
        .collect();
    let fixture = ParquetFixture {
        columns: vec![
            FixtureColumn {
                id: 1,
                name: "n".into(),
                values: ScalarValues::Int64(ids),
                nullable: true,
            },
            FixtureColumn {
                id: 2,
                name: "label".into(),
                values: ScalarValues::String(labels),
                nullable: true,
            },
        ],
        vector: Some(FixtureVector {
            id: 3,
            name: "embedding".into(),
            rows: vectors,
        }),
        row_groups: vec![4, 4],
        ..ParquetFixture::default()
    };
    let bytes = fixture.write();
    let file_size_in_bytes = bytes.len() as u64;
    let store = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();
    store.create_new("part.parquet", bytes).await.unwrap();

    let factory = ParquetScannerFactory::new(
        store,
        ByteLimiter::new(1024 * 1024),
        Field {
            id: FieldId(3),
            name: "embedding".into(),
            data_type: DataType::List {
                element: Box::new(DataType::Float32),
            },
            nullable: true,
        },
    );
    let mut scanner = factory
        .open(&DataFileInfo {
            path: "part.parquet".into(),
            uri: "part.parquet".into(),
            file_size_in_bytes,
            record_count: 8,
            sequence_number: 0,
            statistics: tarn_core::data::FileStatistics::default(),
        })
        .unwrap();
    let layout = scanner.metadata().await.unwrap();
    assert_eq!(
        layout.row_groups[0]
            .statistics
            .lower_bounds
            .get(&FieldId(1)),
        Some(&serde_json::json!(0))
    );
    assert_eq!(
        layout.row_groups[0]
            .statistics
            .upper_bounds
            .get(&FieldId(1)),
        Some(&serde_json::json!(3))
    );
    assert_eq!(
        layout.row_groups[1]
            .statistics
            .lower_bounds
            .get(&FieldId(1)),
        Some(&serde_json::json!(4))
    );
    assert_eq!(
        layout.row_groups[1]
            .statistics
            .upper_bounds
            .get(&FieldId(2)),
        Some(&serde_json::json!("apple"))
    );
}
