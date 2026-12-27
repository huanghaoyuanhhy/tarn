//! The ANN request-path end to end (search design §14, acceptance §15.3):
//! a real index build published through the meta version chain, queried
//! through the composition seam (`SearchService`), with the exact scan as
//! the oracle. Correctness and recall are deliberately separated: this
//! suite pins identity, scoring, coverage and fallback behavior on small
//! fixtures where probing every cluster keeps every indexed row, so the
//! ANN result must *equal* the exact scan — recall quality against larger
//! datasets belongs to the offline harness.

use tarn_catalog::repository::{Catalog, MountEntity};
use tarn_core::clock::unix_now;
use tarn_core::mount::{
    CachePolicy, DistanceMetric, MountPath, MountSpec, TableFormat, VectorSchema,
};
use tarn_core::query::{SearchMode, SearchQuery};
use tarn_core::source::{SourceName, SourceSpec};
use tarn_format_iceberg::fixtures::{
    DeleteShape, sample_table_with_counts, sample_table_with_deletes,
};
use tarn_format_parquet::fixtures::{FixtureColumn, FixtureVector, ParquetFixture, ScalarValues};
use tarn_index_build::{
    BuildDriver, BuildState, DriverConfig, IndexBuildConfig, IndexBuildService,
};
use tarn_storage::opendal::ObjectStore;
use tarn_storage::store_cache::ObjectStoreCache;

use crate::service::{MountService, SearchService, SearchServiceError};

/// The ram catalog + store cache + mount service the whole chain composes
/// over. Two ram stores back the fixture: the catalog store (which is the
/// index plane — the driver publishes the meta chain through the catalog's
/// store) and the Source store cache, whose `ram` operator is per-operator
/// isolated memory, so every party that reads Source data must share one
/// `ObjectStoreCache`.
async fn compose() -> (Catalog, MountService, ObjectStoreCache, ObjectStore) {
    let store = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();
    let catalog = Catalog::new(store.clone(), tarn_core::vault::Vault::Noop);
    catalog.init("ann-e2e").await.unwrap();
    let store_cache = ObjectStoreCache::new();
    let mounts = MountService::new(catalog.clone(), store_cache.clone());
    (catalog, mounts, store_cache, store)
}

async fn register_mount_with(
    catalog: &Catalog,
    path: &str,
    metric: DistanceMetric,
    dimension: usize,
) -> MountPath {
    catalog
        .sources()
        .put(
            &SourceName::new("lake").unwrap(),
            SourceSpec::Ram,
            unix_now(),
        )
        .await
        .unwrap();
    let spec = MountSpec {
        source: SourceName::new("lake").unwrap(),
        subpath: "table".into(),
        format: TableFormat::Iceberg,
        vector_schema: VectorSchema {
            column: "embedding".into(),
            metric,
            dimension: u32::try_from(dimension).expect("dimension fits u32"),
        },
        id_column: Some("label".into()),
        cache_policy: CachePolicy {
            metadata_ttl_seconds: 300,
        },
    };
    let path = MountPath::new(path).unwrap();
    catalog.mounts().put(&path, spec, unix_now()).await.unwrap();
    path
}

async fn mount_entity(catalog: &Catalog, path: &MountPath) -> MountEntity {
    catalog.mounts().get(path).await.unwrap()
}

/// Seed the fixture table's metadata and its real data file: three rows —
/// `apple` [1,0,0], a null label [0.6,0.8,0], `zebra` [0,1,0] — matching
/// the manifest's declared bounds (ids 5..=9, one null label).
async fn seed_table(store: &ObjectStore, deletes: DeleteShape) {
    let table = sample_table_with_deletes(deletes).await;
    table.seed(store).await;
    let fixture = ParquetFixture {
        columns: vec![
            FixtureColumn {
                id: 1,
                name: "id".into(),
                values: ScalarValues::Int64(vec![Some(5), Some(6), Some(7)]),
                nullable: true,
            },
            FixtureColumn {
                id: 2,
                name: "label".into(),
                values: ScalarValues::String(vec![
                    Some("apple".into()),
                    None,
                    Some("zebra".into()),
                ]),
                nullable: true,
            },
        ],
        vector: Some(FixtureVector {
            id: 3,
            name: "embedding".into(),
            rows: vec![
                Some(vec![Some(1.0), Some(0.0), Some(0.0)]),
                Some(vec![Some(0.6), Some(0.8), Some(0.0)]),
                Some(vec![Some(0.0), Some(1.0), Some(0.0)]),
            ],
        }),
        row_groups: vec![3],
        ..ParquetFixture::default()
    };
    store
        .create_new("table/data/part-a.parquet", fixture.write())
        .await
        .unwrap();
}

/// Build one generation over the mount: two clusters, one partition, a
/// seed-fixed trainer. Returns the published generation's id.
async fn build_index(
    catalog: &Catalog,
    mounts: &MountService,
    store_cache: &ObjectStoreCache,
    path: &MountPath,
) -> String {
    let service = IndexBuildService::new(catalog.clone(), mounts.clone(), store_cache.clone());
    let driver = BuildDriver::new(catalog.clone(), service, DriverConfig::default());
    let outcome = driver
        .run(
            path,
            IndexBuildConfig {
                num_clusters: 2,
                num_segments: 1,
                training_seed: 0,
                segment_target_bytes: 1024 * 1024,
                max_segments: 4,
                chunk_payload_target_bytes: 1024 * 1024,
            },
        )
        .await
        .expect("the build completes");
    match outcome.state {
        BuildState::Published { .. } => outcome.index_generation,
        other => panic!("expected a published build, got {other:?}"),
    }
}

/// The published generation's declared indexed-row total, read straight
/// from the meta chain head.
async fn published_indexed_rows(store: &ObjectStore, catalog: &Catalog, path: &MountPath) -> u64 {
    let index_id = mount_entity(catalog, path).await.index_id;
    let tenant = catalog.tenant();
    let prefix = tarn_index::meta::index_meta_versions_prefix(tenant.as_str(), &index_id);
    let keys = store.list(&prefix).await.unwrap();
    let head =
        tarn_index::meta::index_meta_head_from_keys(tenant.as_str(), &index_id, &keys).unwrap();
    let head_key =
        tarn_index::meta::index_meta_version_key(tenant.as_str(), &index_id, head).unwrap();
    let meta: tarn_index::meta::IndexMeta =
        serde_json::from_slice(&store.read_plain(&head_key).await.unwrap().unwrap()).unwrap();
    meta.indexed_files
        .iter()
        .map(|file| file.indexed_row_count.parse::<u64>().unwrap())
        .sum()
}

fn query(vector: &[f32], top_k: usize, mode: Option<SearchMode>) -> SearchQuery {
    SearchQuery {
        vector: vector.to_vec(),
        top_k: std::num::NonZeroUsize::new(top_k).unwrap(),
        filter: None,
        columns: Vec::new(),
        mode,
        ann: None,
        consistency: None,
    }
}

fn hit_ids(outcome: &crate::service::SearchOutcome) -> Vec<String> {
    outcome
        .response
        .hits
        .iter()
        .map(|hit| hit.id.clone())
        .collect::<Vec<_>>()
}

/// The full happy path: auto goes ANN over the published chain, exact
/// scans, and — because every cluster is probed and the candidate budget
/// covers every indexed row — both agree on ids. The ANN scores are
/// refine-code estimates, not exact distances, so only the ids compare.
#[tokio::test]
async fn ann_equals_exact_when_every_cluster_is_probed() {
    let (catalog, mounts, store_cache, store) = compose().await;
    let source_store = store_cache.get(&SourceSpec::Ram).unwrap();
    seed_table(&source_store, DeleteShape::None).await;
    let path = register_mount_with(&catalog, "/vectors", DistanceMetric::Cosine, 3).await;
    let generation = build_index(&catalog, &mounts, &store_cache, &path).await;

    let service = SearchService::with_index_cache(mounts.clone(), store.clone(), None);
    let request = query(&[1.0, 0.0, 0.0], 3, None);

    let ann = service.search(&path, &request).await.unwrap();
    assert_eq!(ann.response.execution, tarn_query::Execution::Ann);
    assert_eq!(
        ann.response.plan_reason,
        tarn_query::PlanReason::AnnSelected
    );
    assert_eq!(
        ann.response.index_generation.as_deref(),
        Some(generation.as_str())
    );
    let ann_counters = ann
        .response
        .ann
        .as_ref()
        .expect("an ann run reports counters");
    assert_eq!(ann_counters.segments_opened, 1, "one nonempty partition");
    assert_eq!(ann_counters.candidates_kept, 3, "every row is a candidate");
    assert_eq!(ann_counters.rerank_rows, 3, "every candidate is reranked");
    assert_eq!(ann_counters.supplement_files, 0, "full file coverage");
    assert_eq!(ann.response.returned_hits, 3);

    let mut exact_request = query(&[1.0, 0.0, 0.0], 3, None);
    exact_request.mode = Some(SearchMode::Exact);
    let exact = service.search(&path, &exact_request).await.unwrap();
    assert_eq!(exact.response.execution, tarn_query::Execution::Scan);
    assert_eq!(
        exact.response.plan_reason,
        tarn_query::PlanReason::ExactRequested
    );
    assert_eq!(exact.response.index_generation, None);
    assert_eq!(
        exact.index_io.object_gets, 0,
        "exact never reads the index plane"
    );
    assert_eq!(exact.index_io.bytes_read, 0);

    // The oracle: same ids. The ANN scores are refine-code estimates, not
    // exact distances, so only the ids compare — the per-hit assertions
    // below pin the order this fixture must keep.
    let mut ann_ids = hit_ids(&ann);
    let mut exact_ids = hit_ids(&exact);
    ann_ids.sort();
    exact_ids.sort();
    assert_eq!(ann_ids, exact_ids);
    // Top hit is `apple`; the null label row falls back to its locator id.
    assert_eq!(ann.response.hits[0].id, "apple");
    assert!(
        ann.response.hits[1].id.contains('#'),
        "a null id column value uses the locator"
    );
    assert_eq!(ann.response.hits[2].id, "zebra");
    assert!(
        ann.response.hits.iter().all(|hit| hit.score.is_finite()),
        "refine estimates stay finite"
    );
    assert!(
        ann.response.hits[0].score > 0.5,
        "self similarity ranks first"
    );
}

/// An explicit `nprobe = 1` probes one of the two clusters; a candidate
/// budget of `R = 1` truncates the generation phase, so the response may
/// legitimately return fewer than `top_k` hits — never silently widened.
#[tokio::test]
async fn bounded_probes_and_budgets_return_fewer_hits_without_widening() {
    let (catalog, mounts, store_cache, store) = compose().await;
    let source_store = store_cache.get(&SourceSpec::Ram).unwrap();
    seed_table(&source_store, DeleteShape::None).await;
    let path = register_mount_with(&catalog, "/vectors", DistanceMetric::Cosine, 3).await;
    build_index(&catalog, &mounts, &store_cache, &path).await;

    let service = SearchService::with_index_cache(mounts.clone(), store.clone(), None);
    let mut request = query(&[1.0, 0.0, 0.0], 3, None);
    // One probe of the two frozen clusters, with the default candidate
    // budget: the probed cluster's rows are the entire candidate set, and
    // no widening fills top_k beyond them.
    request.ann = Some(tarn_core::query::AnnParams {
        nprobe: Some(std::num::NonZeroUsize::new(1).unwrap()),
        candidate_limit: None,
    });
    let outcome = service.search(&path, &request).await.unwrap();
    assert_eq!(outcome.response.execution, tarn_query::Execution::Ann);
    let ann = outcome.response.ann.as_ref().unwrap();
    assert_eq!(ann.probed_clusters, 1, "exactly the requested probe budget");
    assert!(
        ann.candidates_kept < 3,
        "one probe cannot cover both clusters: {} candidates",
        ann.candidates_kept
    );
    assert_eq!(
        ann.rerank_rows, ann.candidates_kept,
        "every candidate is reranked"
    );
    assert_eq!(
        outcome.response.returned_hits, ann.candidates_kept,
        "no widening to fill top_k"
    );

    // Every returned hit is a true hit: the same id appears in the exact
    // oracle's result. The scores are SQ8 estimates — exact distances to
    // the dequantized reconstructions — so only the ids compare.
    let mut exact_request = query(&[1.0, 0.0, 0.0], 3, None);
    exact_request.mode = Some(SearchMode::Exact);
    let exact = service.search(&path, &exact_request).await.unwrap();
    let exact_ids = exact
        .response
        .hits
        .iter()
        .map(|hit| hit.id.as_str())
        .collect::<Vec<_>>();
    for hit in &outcome.response.hits {
        assert!(
            exact_ids.contains(&hit.id.as_str()),
            "{} with {} is not an exact hit",
            hit.id,
            hit.score
        );
        assert!(hit.score.is_finite(), "{} scored nonfinite", hit.id);
    }
}

/// A missing segment object aborts the attempt once: every candidate and
/// rerank result is dropped, the full snapshot is scanned with the same
/// bound query, counters keep accumulating, and the response reports a
/// scan — never an ANN success.
#[tokio::test]
async fn a_missing_segment_falls_back_to_a_full_scan() {
    let (catalog, mounts, store_cache, store) = compose().await;
    let source_store = store_cache.get(&SourceSpec::Ram).unwrap();
    seed_table(&source_store, DeleteShape::None).await;
    let path = register_mount_with(&catalog, "/vectors", DistanceMetric::Cosine, 3).await;
    let generation = build_index(&catalog, &mounts, &store_cache, &path).await;

    // Publish a second head version whose segment object is missing. The
    // meta is otherwise the real published record, so binding checks pass
    // and the failure lands inside execution.
    let index_id = mount_entity(&catalog, &path).await.index_id;
    let tenant = catalog.tenant().as_str().to_owned();
    let prefix = tarn_index::meta::index_meta_versions_prefix(&tenant, &index_id);
    let keys = store.list(&prefix).await.unwrap();
    let head = tarn_index::meta::index_meta_head_from_keys(&tenant, &index_id, &keys).unwrap();
    let head_key = tarn_index::meta::index_meta_version_key(&tenant, &index_id, head).unwrap();
    let mut meta: tarn_index::meta::IndexMeta =
        serde_json::from_slice(&store.read_plain(&head_key).await.unwrap().unwrap()).unwrap();
    meta.segments[0].object_key = format!(
        "{}{index_id}/generations/{generation}/segments/missing.tidx",
        tarn_index::meta::indexes_prefix(&tenant)
    );
    let next_key = tarn_index::meta::index_meta_version_key(&tenant, &index_id, head + 1).unwrap();
    store
        .create_new(&next_key, serde_json::to_vec(&meta).unwrap())
        .await
        .unwrap();

    let service = SearchService::with_index_cache(mounts.clone(), store.clone(), None);
    let request = query(&[1.0, 0.0, 0.0], 3, None);
    let outcome = service.search(&path, &request).await.unwrap();

    // The fallback completed as a scan that still answers the query.
    assert_eq!(outcome.response.execution, tarn_query::Execution::Scan);
    assert!(matches!(
        outcome.response.plan_reason,
        tarn_query::PlanReason::AnnFallback(_)
    ));
    assert!(
        outcome
            .response
            .plan_reason
            .to_string()
            .contains("missing.tidx"),
        "the abort reason names the fault: {}",
        outcome.response.plan_reason
    );
    let ann = outcome
        .response
        .ann
        .as_ref()
        .expect("the aborted attempt is recorded");
    assert_eq!(
        ann.attempted_generation.as_deref(),
        Some(generation.as_str()),
        "a failed attempt records its generation"
    );
    assert_eq!(
        outcome.response.returned_hits, 3,
        "the fallback scan is complete"
    );
    assert!(
        outcome.index_io.bytes_read > 0,
        "the failed attempt's reads stay counted"
    );

    // Same hits as exact: the fallback is the oracle path itself.
    let mut exact_request = query(&[1.0, 0.0, 0.0], 3, None);
    exact_request.mode = Some(SearchMode::Exact);
    let exact = service.search(&path, &exact_request).await.unwrap();
    assert_eq!(hit_ids(&outcome), hit_ids(&exact));
}

/// Parameter validation runs before anything else: `exact` rejects `ann`
/// parameters, and an invalid candidate budget is a 400 even when no index
/// is published at all.
#[tokio::test]
async fn parameter_validation_precedes_the_index_plane() {
    let (catalog, mounts, store_cache, store) = compose().await;
    let source_store = store_cache.get(&SourceSpec::Ram).unwrap();
    seed_table(&source_store, DeleteShape::None).await;
    let path = register_mount_with(&catalog, "/vectors", DistanceMetric::Cosine, 3).await;
    build_index(&catalog, &mounts, &store_cache, &path).await;

    let service = SearchService::with_index_cache(mounts.clone(), store.clone(), None);

    let mut request = query(&[1.0, 0.0, 0.0], 3, None);
    request.mode = Some(SearchMode::Exact);
    request.ann = Some(tarn_core::query::AnnParams {
        nprobe: None,
        candidate_limit: Some(std::num::NonZeroUsize::new(8).unwrap()),
    });
    let err = service.search(&path, &request).await.unwrap_err();
    assert!(
        matches!(
            err,
            SearchServiceError::Query(tarn_query::SearchError::InvalidInput(_))
        ),
        "{err}"
    );

    // A valid table with no published chain cannot bypass validation
    // either: a second mount over the same table has its own empty chain.
    let plain = register_mount_with(&catalog, "/plain", DistanceMetric::Cosine, 3).await;
    let mut request = query(&[1.0, 0.0, 0.0], 3, None);
    request.ann = Some(tarn_core::query::AnnParams {
        nprobe: None,
        candidate_limit: Some(std::num::NonZeroUsize::new(2).unwrap()),
    });
    let err = service.search(&plain, &request).await.unwrap_err();
    assert!(
        matches!(
            err,
            SearchServiceError::Query(tarn_query::SearchError::InvalidInput(_))
        ),
        "{err}"
    );

    // The same mount without parameters simply scans: absent is not an
    // error.
    let outcome = service
        .search(&plain, &query(&[1.0, 0.0, 0.0], 3, None))
        .await
        .unwrap();
    assert_eq!(outcome.response.execution, tarn_query::Execution::Scan);
    assert_eq!(
        outcome.response.plan_reason,
        tarn_query::PlanReason::IndexAbsent
    );
}

/// Deleting and recreating a mount mints a new index identity: the old
/// generation stays published but no longer binds the fresh view, so the
/// request scans its own snapshot instead of mixing generations.
#[tokio::test]
async fn a_recreated_mount_does_not_inherit_the_old_generation() {
    let (catalog, mounts, store_cache, store) = compose().await;
    let source_store = store_cache.get(&SourceSpec::Ram).unwrap();
    seed_table(&source_store, DeleteShape::None).await;
    let path = register_mount_with(&catalog, "/vectors", DistanceMetric::Cosine, 3).await;
    build_index(&catalog, &mounts, &store_cache, &path).await;
    let first_index_id = mount_entity(&catalog, &path).await.index_id;

    // Delete and recreate: same path, same spec, new revision and index id.
    catalog.mounts().delete(&path, unix_now()).await.unwrap();
    let recreated = register_mount_with(&catalog, "/vectors", DistanceMetric::Cosine, 3).await;
    assert_eq!(recreated, path);
    let second_index_id = mount_entity(&catalog, &path).await.index_id;
    assert_ne!(
        first_index_id, second_index_id,
        "recreate mints a new identity"
    );

    let service = SearchService::with_index_cache(mounts.clone(), store.clone(), None);
    let outcome = service
        .search(&path, &query(&[1.0, 0.0, 0.0], 3, None))
        .await
        .unwrap();
    assert_eq!(outcome.response.execution, tarn_query::Execution::Scan);
    // The old chain is keyed by the old index id; the new mount's chain is
    // empty. Either way the request scans rather than mixing generations.
    assert_eq!(
        outcome.response.plan_reason,
        tarn_query::PlanReason::IndexAbsent
    );
    assert_eq!(outcome.response.returned_hits, 3);
}

/// Position-deleted rows never reach the ANN response when the generation
/// declares them indexed away: the response matches the published meta's
/// declared coverage and the exact oracle's visibility.
#[tokio::test]
async fn the_ann_response_matches_the_published_coverage() {
    let (catalog, mounts, store_cache, store) = compose().await;
    let source_store = store_cache.get(&SourceSpec::Ram).unwrap();
    seed_table(&source_store, DeleteShape::AlivePositionDeletes).await;
    // The fixture's delete manifest names `deletes-1.parquet`; the delete
    // file's rows decide what is deleted. One alive entry: physical row 1.
    let fixture = ParquetFixture {
        columns: vec![
            FixtureColumn {
                id: 1,
                name: "file_path".into(),
                values: ScalarValues::String(vec![Some(
                    "s3://fixture-bucket/table/data/part-a.parquet".into(),
                )]),
                nullable: false,
            },
            FixtureColumn {
                id: 2,
                name: "pos".into(),
                values: ScalarValues::Int64(vec![Some(1)]),
                nullable: false,
            },
        ],
        vector: None,
        row_groups: vec![1],
        ..ParquetFixture::default()
    };
    source_store
        .create_new("table/data/deletes-1.parquet", fixture.write())
        .await
        .unwrap();

    let path = register_mount_with(&catalog, "/vectors", DistanceMetric::Cosine, 3).await;
    let generation = build_index(&catalog, &mounts, &store_cache, &path).await;
    let indexed_rows = published_indexed_rows(&store, &catalog, &path).await;

    let service = SearchService::with_index_cache(mounts.clone(), store.clone(), None);
    let request = query(&[1.0, 0.0, 0.0], 3, None);
    let ann = service.search(&path, &request).await.unwrap();
    assert_eq!(ann.response.execution, tarn_query::Execution::Ann);
    assert_eq!(
        ann.response.index_generation.as_deref(),
        Some(generation.as_str())
    );
    assert_eq!(
        ann.response.returned_hits as u64, indexed_rows,
        "the response covers exactly the generation's declared rows"
    );

    // The exact oracle agrees.
    let mut exact_request = query(&[1.0, 0.0, 0.0], 3, None);
    exact_request.mode = Some(SearchMode::Exact);
    let exact = service.search(&path, &exact_request).await.unwrap();
    assert_eq!(exact.response.returned_hits as u64, indexed_rows);
    assert_eq!(hit_ids(&ann), hit_ids(&exact));
}

/// Warm ANN queries reuse every metadata cache layer — Iceberg snapshot,
/// published `IndexMeta`, Parquet footer/offset-index, and parsed
/// `Training`/`SegmentCatalog` — without changing hit results.
#[tokio::test]
async fn warm_ann_queries_reuse_all_metadata_caches() {
    let (catalog, mounts, store_cache, store) = compose().await;
    let source_store = store_cache.get(&SourceSpec::Ram).unwrap();
    seed_table(&source_store, DeleteShape::None).await;
    let path = register_mount_with(&catalog, "/vectors", DistanceMetric::Cosine, 3).await;
    build_index(&catalog, &mounts, &store_cache, &path).await;

    let service = SearchService::with_index_cache(mounts.clone(), store.clone(), None);
    let request = query(&[1.0, 0.0, 0.0], 3, None);

    let cold = service.search(&path, &request).await.unwrap();
    assert_eq!(cold.response.execution, tarn_query::Execution::Ann);
    assert!(cold.io.object_gets >= 3, "cold reads Iceberg metadata");
    assert!(cold.io.range_gets >= 2, "cold reads footer and projection");
    assert_eq!(
        cold.index_io.object_gets, 2,
        "cold reads published index meta + training artifact"
    );
    assert!(
        cold.index_io.range_gets > 6,
        "cold reads segment trailer, footer, 4 routing sections, and chunks"
    );

    let warm = service.search(&path, &request).await.unwrap();
    assert_eq!(warm.response.execution, tarn_query::Execution::Ann);
    assert_eq!(hit_ids(&warm), hit_ids(&cold));
    assert_eq!(
        warm.io.object_gets, 0,
        "warm query reuses cached Iceberg snapshot"
    );
    assert_eq!(
        warm.io.range_gets, 1,
        "warm query reads only the projection column page (footer + offset index cached)"
    );
    assert_eq!(
        warm.index_io.object_gets, 0,
        "warm query reuses cached index meta and parsed training artifact"
    );
    assert_eq!(
        warm.index_io.range_gets + 6,
        cold.index_io.range_gets,
        "warm query skips all 6 segment header/routing range reads"
    );
}

/// An ANN fallback invalidates the cached published index meta so a repaired
/// generation published to the meta chain is discovered immediately on the
/// next request.
#[tokio::test]
async fn ann_fallback_invalidates_cached_index_meta() {
    let (catalog, mounts, store_cache, store) = compose().await;
    let source_store = store_cache.get(&SourceSpec::Ram).unwrap();
    seed_table(&source_store, DeleteShape::None).await;
    let path = register_mount_with(&catalog, "/vectors", DistanceMetric::Cosine, 3).await;
    build_index(&catalog, &mounts, &store_cache, &path).await;

    let service = SearchService::with_index_cache(mounts.clone(), store.clone(), None);
    let request = query(&[1.0, 0.0, 0.0], 3, None);

    // Warm the index-meta cache with the healthy generation.
    let first = service.search(&path, &request).await.unwrap();
    assert_eq!(first.response.execution, tarn_query::Execution::Ann);

    // Read the current head meta and delete its segment object so the cached
    // meta triggers a fallback.
    let index_id = mount_entity(&catalog, &path).await.index_id;
    let tenant = catalog.tenant().as_str().to_owned();
    let prefix = tarn_index::meta::index_meta_versions_prefix(&tenant, &index_id);
    let keys = store.list(&prefix).await.unwrap();
    let head = tarn_index::meta::index_meta_head_from_keys(&tenant, &index_id, &keys).unwrap();
    let head_key = tarn_index::meta::index_meta_version_key(&tenant, &index_id, head).unwrap();
    let meta: tarn_index::meta::IndexMeta =
        serde_json::from_slice(&store.read_plain(&head_key).await.unwrap().unwrap()).unwrap();
    store.delete(&meta.segments[0].object_key).await.unwrap();

    // The cached meta tries to read the deleted chunk and falls back,
    // invalidating its cache slot.
    let fallback = service.search(&path, &request).await.unwrap();
    assert_eq!(fallback.response.execution, tarn_query::Execution::Scan);
    assert!(matches!(
        fallback.response.plan_reason,
        tarn_query::PlanReason::AnnFallback(_)
    ));

    // Rebuilding publishes a new generation v2 for the same snapshot; the
    // very next query must see it immediately rather than staying pinned to v1.
    let new_generation = build_index(&catalog, &mounts, &store_cache, &path).await;
    let recovered = service.search(&path, &request).await.unwrap();
    assert_eq!(recovered.response.execution, tarn_query::Execution::Ann);
    assert_eq!(
        recovered.response.index_generation.as_deref(),
        Some(new_generation.as_str())
    );
}

/// Default (`eventual`) search serves from catalog, table-snapshot, and
/// index-meta caches with zero metadata fetches; `consistency: "strong"`
/// bypasses all three caches to observe an externally published generation
/// and an externally removed mount immediately.
#[tokio::test]
async fn strong_consistency_bypasses_all_three_metadata_caches() {
    let store = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();
    let writer_catalog = Catalog::new(store.clone(), tarn_core::vault::Vault::Noop);
    writer_catalog.init("epoch-1").await.unwrap();
    let reader_catalog = Catalog::with_cache_ttl(
        store.clone(),
        tarn_core::vault::Vault::Noop,
        std::time::Duration::from_secs(300),
    );

    let store_cache = ObjectStoreCache::new();
    let source_store = store_cache.get(&SourceSpec::Ram).unwrap();
    seed_table(&source_store, DeleteShape::None).await;
    let path = register_mount_with(&writer_catalog, "/vectors", DistanceMetric::Cosine, 3).await;

    let writer_mounts = MountService::new(writer_catalog.clone(), store_cache.clone());
    let gen1 = build_index(&writer_catalog, &writer_mounts, &store_cache, &path).await;

    let reader_mounts = MountService::new(reader_catalog, store_cache.clone());
    let service = SearchService::with_index_cache(reader_mounts, store, None);

    let eventual = query(&[1.0, 0.0, 0.0], 3, None);
    let mut strong = query(&[1.0, 0.0, 0.0], 3, None);
    strong.consistency = Some(tarn_core::query::ReadConsistency::Strong);

    // Cold eventual search warms catalog, Iceberg snapshot, and index-meta caches.
    let cold = service.search(&path, &eventual).await.unwrap();
    assert_eq!(
        cold.response.index_generation.as_deref(),
        Some(gen1.as_str())
    );

    // Publish a second generation externally; eventual still serves cached gen1.
    let gen2 = build_index(&writer_catalog, &writer_mounts, &store_cache, &path).await;
    assert_ne!(gen1, gen2);
    let cached = service.search(&path, &eventual).await.unwrap();
    assert_eq!(
        cached.response.index_generation.as_deref(),
        Some(gen1.as_str())
    );
    assert_eq!(cached.io.object_gets, 0);
    assert_eq!(cached.index_io.object_gets, 0);

    // Strong search bypasses Iceberg snapshot & index-meta caches and sees gen2.
    let fresh = service.search(&path, &strong).await.unwrap();
    assert_eq!(
        fresh.response.index_generation.as_deref(),
        Some(gen2.as_str())
    );
    assert!(
        fresh.io.object_gets >= 3,
        "strong must re-read Iceberg table metadata"
    );
    assert!(
        fresh.index_io.object_gets >= 1,
        "strong must re-read the published index meta head"
    );

    // Delete the mount via the external catalog: eventual still serves from
    // the 300s catalog cache, while strong triggers LIST and observes NotFound.
    writer_catalog.mounts().delete(&path, 999).await.unwrap();
    assert!(service.search(&path, &eventual).await.is_ok());
    let err = service.search(&path, &strong).await.unwrap_err();
    assert!(
        matches!(
            err,
            crate::service::SearchServiceError::Resolve(crate::service::MountError::NotFound)
        ),
        "expected NotFound on strong probe after external delete, got {err}"
    );
}

/// Recall against the exact-scan oracle over a larger real generation
/// (search design §12: recall is verified separately, and the oracle is
/// explicitly `exact`). A clustered dataset is built through the real
/// driver, published through the chain, and the same random queries run
/// with mode=exact (the oracle) and mode=auto across probe budgets; the
/// harness reports recall@k and the ANN counters per budget. Run with
/// `--nocapture` to see the table.
#[tokio::test]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_wrap)] // recall arithmetic over small counters
#[allow(clippy::too_many_lines)] // one recall sweep, spelled as a table
async fn recall_against_the_exact_oracle() {
    const ROWS: usize = 2000;
    const BLOBS: usize = 16;
    const DIM: usize = 32;
    const QUERIES: usize = 40;
    const TOP_K: usize = 10;

    let mut rng = Rng(0x5EED_2026_1114);
    let mut centers = Vec::with_capacity(BLOBS);
    for _ in 0..BLOBS {
        let mut center = Vec::with_capacity(DIM);
        for _ in 0..DIM {
            center.push(rng.unit());
        }
        centers.push(normalize(center));
    }
    let mut vectors = Vec::with_capacity(ROWS);
    for row in 0..ROWS {
        let center = &centers[row % BLOBS];
        let mut vector = Vec::with_capacity(DIM);
        for &value in center {
            vector.push(value + rng.unit() * 0.08);
        }
        vectors.push(normalize(vector));
    }
    let ids: Vec<i64> = (0..ROWS).map(|row| 1000 + row as i64).collect();

    let (catalog, mounts, store_cache, store) = compose().await;
    let source_store = store_cache.get(&SourceSpec::Ram).unwrap();
    sample_table_with_counts(tarn_format_iceberg::fixtures::DataFileDeclarations {
        record_count: u64::try_from(ROWS).expect("rows fit u64"),
        file_size_in_bytes: 512 * 1024,
        id_bounds: (1000, 1000 + i64::try_from(ROWS).expect("rows fit i64") - 1),
        label_nulls: 0,
    })
    .await
    .seed(&source_store)
    .await;
    let fixture = ParquetFixture {
        columns: vec![FixtureColumn {
            id: 1,
            name: "id".into(),
            values: ScalarValues::Int64(ids.iter().map(|id| Some(*id)).collect()),
            nullable: false,
        }],
        vector: Some(FixtureVector {
            id: 3,
            name: "embedding".into(),
            rows: vectors
                .iter()
                .map(|vector| Some(vector.iter().map(|value| Some(*value)).collect::<Vec<_>>()))
                .collect(),
        }),
        row_groups: vec![500, 500, 500, 500],
        ..ParquetFixture::default()
    };
    source_store
        .create_new("table/data/part-a.parquet", fixture.write())
        .await
        .unwrap();

    let path = register_mount_with(&catalog, "/vectors", DistanceMetric::Cosine, DIM).await;
    let service = IndexBuildService::new(catalog.clone(), mounts.clone(), store_cache.clone());
    let driver = BuildDriver::new(catalog.clone(), service, DriverConfig::default());
    let outcome = driver
        .run(
            &path,
            IndexBuildConfig {
                num_clusters: 256,
                num_segments: 2,
                training_seed: 0,
                segment_target_bytes: 64 * 1024 * 1024,
                max_segments: 8,
                chunk_payload_target_bytes: 1024 * 1024,
            },
        )
        .await
        .expect("the build completes");
    let (actual_k, actual_s) = match &outcome.state {
        BuildState::Published { actual_routing, .. } => actual_routing.unwrap_or((0, 0)),
        other => panic!("expected a published build, got {other:?}"),
    };
    println!(
        "published generation {} (K={actual_k}, S={actual_s})",
        outcome.index_generation
    );

    let search = SearchService::with_index_cache(mounts.clone(), store.clone(), None);

    // Independent queries: one random blob member per query, perturbed.
    let queries: Vec<Vec<f32>> = (0..QUERIES)
        .map(|_| {
            let center = &centers[rng.below(BLOBS)];
            let mut vector = Vec::with_capacity(DIM);
            for &value in center {
                vector.push(value + rng.unit() * 0.08);
            }
            normalize(vector)
        })
        .collect();

    // The oracle: explicit exact mode, same queries; it must run as a scan.
    let mut oracle_hits = Vec::with_capacity(QUERIES);
    for query in &queries {
        let mut request = query_of(query, TOP_K);
        request.mode = Some(SearchMode::Exact);
        let outcome = search.search(&path, &request).await.unwrap();
        assert_eq!(outcome.response.execution, tarn_query::Execution::Scan);
        oracle_hits.push(hit_ids(&outcome));
    }

    println!(
        "\n{:>7} {:>6} {:>8} {:>8} {:>8} {:>10} {:>10} {:>10}",
        "nprobe", "R", "recall", "hits", "chunks", "scored", "idx GETs", "idx bytes"
    );
    for nprobe in [1usize, 4, 16, 64] {
        for candidate_limit in [64usize, 512] {
            let mut recall_sum = 0.0_f64;
            let mut hits_sum = 0.0_f64;
            let mut chunks = 0;
            let mut scored = 0;
            let mut gets = 0;
            let mut bytes = 0;
            for (query, truth) in queries.iter().zip(&oracle_hits) {
                let mut request = query_of(query, TOP_K);
                request.ann = Some(tarn_core::query::AnnParams {
                    nprobe: Some(std::num::NonZeroUsize::new(nprobe).unwrap()),
                    candidate_limit: Some(std::num::NonZeroUsize::new(candidate_limit).unwrap()),
                });
                let outcome = search.search(&path, &request).await.unwrap();
                let ann = outcome
                    .response
                    .ann
                    .as_ref()
                    .expect("auto reports ann counters");
                chunks += ann.chunks_read;
                scored += ann.rows_scored;
                gets += outcome.index_io.object_gets + outcome.index_io.range_gets;
                bytes += outcome.index_io.bytes_read;
                hits_sum += outcome.response.returned_hits as f64;
                let found = truth
                    .iter()
                    .take(TOP_K)
                    .filter(|expected| {
                        outcome
                            .response
                            .hits
                            .iter()
                            .any(|hit| hit.id == expected.as_str())
                    })
                    .count();
                recall_sum += found as f64 / truth.len().min(TOP_K) as f64;
            }
            let runs = QUERIES as f64;
            println!(
                "{nprobe:>7} {candidate_limit:>6} {:>8.3} {:>8.1} {:>8.1} {:>10.1} {gets:>10} {bytes:>10}",
                recall_sum / runs,
                hits_sum / runs,
                chunks as f64 / runs,
                scored as f64 / runs,
            );
        }
    }
    println!(
        "\nrecall = |ANN top-{TOP_K} ∩ exact top-{TOP_K}| / {TOP_K}, averaged over \
         {QUERIES} queries; the oracle runs with mode=exact and never reads the index."
    );
}

/// A query over the recall harness's schema with no mode or ann yet.
fn query_of(vector: &[f32], top_k: usize) -> SearchQuery {
    SearchQuery {
        vector: vector.to_vec(),
        top_k: std::num::NonZeroUsize::new(top_k).unwrap(),
        filter: None,
        columns: Vec::new(),
        mode: None,
        ann: None,
        consistency: None,
    }
}

fn normalize(mut vector: Vec<f32>) -> Vec<f32> {
    let norm = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
    if norm > 0.0 {
        for value in &mut vector {
            *value /= norm;
        }
    }
    vector
}

/// A deterministic splitmix64 so the dataset and queries are reproducible.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[allow(clippy::cast_precision_loss)] // 24-bit integer -> f32 is exact
    fn unit(&mut self) -> f32 {
        // [-1, 1) from the top 24 bits.
        ((self.next() >> 40) as f32 / (1 << 24) as f32) * 2.0 - 1.0
    }

    fn below(&mut self, bound: usize) -> usize {
        usize::try_from(self.next() % bound as u64).unwrap_or(0)
    }
}
