//! Search over the HTTP surface: ranked hits, payload columns, filters and
//! the error categories.

use axum::http::StatusCode;
use serde_json::json;

use tarn_storage::opendal::ObjectStore;

use super::{ram_body, router, send, state};
use tarn_core::source::SourceSpec;
use tarn_format_iceberg::fixtures::sample_table;

// ---- Search (POST /v1/search/{*path}) ----

use tarn_format_parquet::fixtures::{FixtureColumn, FixtureVector, ParquetFixture, ScalarValues};

/// Seed the data file the iceberg fixture's manifest promises:
/// `table/data/part-a.parquet`, 3 rows (id 5..=9, label apple..zebra, one
/// null label), with 3-dimensional embeddings.
async fn seed_searchable_data(store: &ObjectStore) {
    let fixture = ParquetFixture {
        columns: vec![
            FixtureColumn {
                id: 1,
                name: "id".into(),
                values: ScalarValues::Int64(vec![Some(5), Some(6), Some(9)]),
                nullable: false,
            },
            FixtureColumn {
                id: 2,
                name: "label".into(),
                values: ScalarValues::String(vec![
                    Some("apple".into()),
                    Some("zebra".into()),
                    None,
                ]),
                nullable: true,
            },
        ],
        vector: Some(FixtureVector {
            id: 3,
            name: "embedding".into(),
            rows: vec![
                Some(vec![Some(1.0), Some(0.0), Some(0.0)]),
                Some(vec![Some(0.0), Some(1.0), Some(0.0)]),
                Some(vec![Some(1.0), Some(1.0), Some(0.0)]),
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

#[tokio::test]
async fn search_returns_ranked_hits_with_payload_columns() {
    let app_state = state().await;
    let app = router(app_state.clone());

    let (status, _) = send(&app, "PUT", "/v1/sources/lake", Some(ram_body())).await;
    assert_eq!(status, StatusCode::CREATED);
    let store = app_state.service.test_store(&SourceSpec::Ram).unwrap();
    sample_table().await.seed(&store).await;
    seed_searchable_data(&store).await;

    let mount = json!({
        "source": "lake",
        "subpath": "table",
        "format": "iceberg",
        "vector_schema": { "column": "embedding", "metric": "cosine", "dimension": 3 },
        "cache_policy": { "metadata_ttl_seconds": 300 }
    });
    let (status, _) = send(&app, "PUT", "/v1/mounts/finance/reports", Some(mount)).await;
    assert_eq!(status, StatusCode::CREATED);

    let query = json!({
        "vector": [1.0, 0.0, 0.0],
        "top_k": 2,
        "columns": ["id", "label"]
    });
    let (status, body) = send(&app, "POST", "/v1/search/finance/reports", Some(query)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(body["took_ms"].is_number());
    assert_eq!(body["returned_hits"], 2);

    // The response carries the request's loss vector (search design §11):
    // Iceberg resolution (manifest list, manifest) and the parquet scanner
    // (footer probe, column chunks) all read through the metered store, and
    // the counters mirror the scan's pruning decisions.
    assert!(body["io"]["object_gets"].as_u64().unwrap() >= 2, "{body}");
    assert!(body["io"]["range_gets"].as_u64().unwrap() >= 2, "{body}");
    assert!(body["io"]["bytes_read"].as_u64().unwrap() > 0, "{body}");
    assert_eq!(body["counters"]["files_total"], 1);
    assert_eq!(body["counters"]["files_scanned"], 1);
    assert_eq!(body["counters"]["row_groups_total"], 1);
    assert_eq!(body["counters"]["row_groups_scanned"], 1);
    assert_eq!(body["counters"]["rows_scanned"], 3);
    assert_eq!(body["counters"]["rows_selected"], 3);

    let hits = body["hits"].as_array().unwrap();
    // No non-nullable string field exists: the id falls back to the locator.
    assert_eq!(hits[0]["id"], "table/data/part-a.parquet#0");
    assert_eq!(hits[1]["id"], "table/data/part-a.parquet#2");
    assert_eq!(hits[0]["score"], 1.0);
    let second = hits[1]["score"].as_f64().unwrap();
    assert!(
        (second - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-6,
        "{second}"
    );
    assert_eq!(hits[0]["fields"]["id"], 5);
    assert_eq!(hits[0]["fields"]["label"], "apple");
    assert_eq!(hits[1]["fields"]["label"], serde_json::Value::Null);

    let query = json!({
        "vector": [1.0, 0.0, 0.0],
        "top_k": 3,
        "filter": { "field": "id", "op": "in", "value": [5, 9] },
        "columns": ["id"]
    });
    let (status, body) = send(&app, "POST", "/v1/search/finance/reports", Some(query)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["returned_hits"], 2);
    assert_eq!(body["hits"][0]["fields"]["id"], 5);
    assert_eq!(body["hits"][1]["fields"]["id"], 9);

    let query = json!({
        "vector": [1.0, 0.0, 0.0],
        "top_k": 3,
        "filter": { "field": "id", "op": "in", "value": [] }
    });
    let (status, body) = send(&app, "POST", "/v1/search/finance/reports", Some(query)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["returned_hits"], 0);

    let query = json!({
        "vector": [1.0, 0.0, 0.0],
        "top_k": 3,
        "filter": { "field": "label", "op": "is_null" },
        "columns": ["id"]
    });
    let (status, body) = send(&app, "POST", "/v1/search/finance/reports", Some(query)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["returned_hits"], 1);
    assert_eq!(body["hits"][0]["fields"]["id"], 9);

    let query = json!({
        "vector": [1.0, 0.0, 0.0],
        "top_k": 3,
        "filter": { "field": "label", "op": "is_not_null" }
    });
    let (status, body) = send(&app, "POST", "/v1/search/finance/reports", Some(query)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["returned_hits"], 2);

    let query = json!({
        "vector": [1.0, 0.0, 0.0],
        "top_k": 3,
        "filter": { "not": { "field": "label", "op": "eq", "value": "apple" } }
    });
    let (status, body) = send(&app, "POST", "/v1/search/finance/reports", Some(query)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["returned_hits"], 1);
    assert_eq!(body["hits"][0]["id"], "table/data/part-a.parquet#1");
}

#[tokio::test]
async fn search_filters_rows_and_uses_the_id_column() {
    let app_state = state().await;
    let app = router(app_state.clone());

    send(&app, "PUT", "/v1/sources/lake", Some(ram_body())).await;
    let store = app_state.service.test_store(&SourceSpec::Ram).unwrap();
    sample_table().await.seed(&store).await;
    seed_searchable_data(&store).await;

    let mount = json!({
        "source": "lake",
        "subpath": "table",
        "format": "iceberg",
        "vector_schema": { "column": "embedding", "metric": "cosine", "dimension": 3 },
        "id_column": "label",
        "cache_policy": { "metadata_ttl_seconds": 300 }
    });
    send(&app, "PUT", "/v1/mounts/finance/reports", Some(mount)).await;

    let query = json!({
        "vector": [1.0, 0.0, 0.0],
        "top_k": 5,
        "filter": { "field": "label", "op": "eq", "value": "apple" },
        "columns": ["id"]
    });
    let (status, body) = send(&app, "POST", "/v1/search/finance/reports", Some(query)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["returned_hits"], 1);
    let hit = &body["hits"][0];
    // The id column's own value serves as the hit id.
    assert_eq!(hit["id"], "apple");
    assert_eq!(hit["score"], 1.0);
    assert_eq!(hit["fields"]["id"], 5);

    // L2 scores are reported as positive distances, lower is better.
    let mount_l2 = json!({
        "source": "lake",
        "subpath": "table",
        "format": "iceberg",
        "vector_schema": { "column": "embedding", "metric": "l2", "dimension": 3 },
        "cache_policy": { "metadata_ttl_seconds": 300 }
    });
    send(&app, "PUT", "/v1/mounts/l2", Some(mount_l2)).await;
    let query = json!({ "vector": [1.0, 0.0, 0.0], "top_k": 2, "columns": [] });
    let (status, body) = send(&app, "POST", "/v1/search/l2", Some(query)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let scores: Vec<f64> = body["hits"]
        .as_array()
        .unwrap()
        .iter()
        .map(|hit| hit["score"].as_f64().unwrap())
        .collect();
    assert_eq!(scores.len(), 2);
    assert!(scores[0] <= scores[1], "distances ascending: {scores:?}");
    assert!(scores[0] >= 0.0, "native L2 distances: {scores:?}");
    // The fixture rows are [1,0,0], [0,1,0], [1,1,0] and the query is
    // [1,0,0], so the best two distances are 0 (the query row itself) and
    // 1 (the [1,1,0] row) — exact values, not merely an ordering.
    assert_eq!(
        scores[0], 0.0,
        "the query row is a perfect match: {scores:?}"
    );
    assert!(
        (scores[1] - 1.0).abs() < 1e-6,
        "the [1,1,0] row is at distance 1: {scores:?}"
    );
}

#[tokio::test]
async fn search_errors_follow_the_design_categories() {
    let app_state = state().await;
    let app = router(app_state.clone());

    send(&app, "PUT", "/v1/sources/lake", Some(ram_body())).await;
    let store = app_state.service.test_store(&SourceSpec::Ram).unwrap();
    sample_table().await.seed(&store).await;
    seed_searchable_data(&store).await;
    let mount = json!({
        "source": "lake",
        "subpath": "table",
        "format": "iceberg",
        "vector_schema": { "column": "embedding", "metric": "cosine", "dimension": 3 },
        "cache_policy": { "metadata_ttl_seconds": 300 }
    });
    send(&app, "PUT", "/v1/mounts/finance/reports", Some(mount)).await;
    // An `auto` mount whose subpath holds no table.
    let mount = json!({
        "source": "lake",
        "subpath": "elsewhere",
        "format": "auto",
        "vector_schema": { "column": "embedding", "metric": "cosine", "dimension": 3 },
        "cache_policy": { "metadata_ttl_seconds": 300 }
    });
    send(&app, "PUT", "/v1/mounts/pending", Some(mount)).await;
    // An explicit raw-parquet mount: no search reader yet.
    let mount = json!({
        "source": "lake",
        "subpath": "table",
        "format": "parquet",
        "vector_schema": { "column": "embedding", "metric": "cosine", "dimension": 3 },
        "cache_policy": { "metadata_ttl_seconds": 300 }
    });
    send(&app, "PUT", "/v1/mounts/raw", Some(mount)).await;

    let query = json!({ "vector": [1.0, 0.0, 0.0], "top_k": 1 });

    // Unknown mount → 404.
    let (status, body) = send(&app, "POST", "/v1/search/nowhere", Some(query.clone())).await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
    assert_eq!(body["error"], "not_found");

    // `auto` with no table under the subpath → 404 (search design §10).
    let (status, body) = send(&app, "POST", "/v1/search/pending", Some(query.clone())).await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");

    // A non-finite coordinate → 400. JSON cannot carry NaN/inf literals,
    // but 1e40 is finite in the f64 JSON parse and overflows the f32
    // coordinate into inf; the rejection happens before any catalog read
    // (the mount is unknown, so a 404 here would mean the check ran too
    // late).
    let overflowing = json!({ "vector": [1.0, 1e40, 0.0], "top_k": 1 });
    let (status, body) = send(&app, "POST", "/v1/search/nowhere", Some(overflowing)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"], "invalid_input");
    assert!(body["message"].as_str().unwrap().contains("vector[1]"));

    // Raw parquet: search cannot serve the format yet → 500.
    let (status, body) = send(&app, "POST", "/v1/search/raw", Some(query.clone())).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{body}");

    // Unknown filter field → 400.
    let bad_filter = json!({
        "vector": [1.0, 0.0, 0.0],
        "top_k": 1,
        "filter": { "field": "absent", "op": "eq", "value": 1 }
    });
    let (status, body) = send(&app, "POST", "/v1/search/finance/reports", Some(bad_filter)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"], "invalid_input");

    // Non-coercible literal → 400.
    let bad_literal = json!({
        "vector": [1.0, 0.0, 0.0],
        "top_k": 1,
        "filter": { "field": "id", "op": "eq", "value": "five" }
    });
    let (status, body) = send(
        &app,
        "POST",
        "/v1/search/finance/reports",
        Some(bad_literal),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");

    // `in` requires an array whose elements coerce to the field type.
    for value in [json!(5), json!([5, "bad"])] {
        let bad_in = json!({
            "vector": [1.0, 0.0, 0.0],
            "top_k": 1,
            "filter": { "field": "id", "op": "in", "value": value }
        });
        let (status, body) = send(&app, "POST", "/v1/search/finance/reports", Some(bad_in)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert_eq!(body["error"], "invalid_input");
    }

    // Null checks take no value; `value: null` is not an alias for them.
    let bad_null = json!({
        "vector": [1.0, 0.0, 0.0],
        "top_k": 1,
        "filter": { "field": "label", "op": "is_null", "value": null }
    });
    let (status, body) = send(&app, "POST", "/v1/search/finance/reports", Some(bad_null)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");

    // Dimension mismatch → 400, at resolution time: the wrong-length query is
    // checked against the mount's declaration before any table metadata read.
    let wrong_dim = json!({ "vector": [1.0, 0.0], "top_k": 1 });
    let (status, body) = send(&app, "POST", "/v1/search/finance/reports", Some(wrong_dim)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    let message = body["message"].as_str().unwrap();
    assert!(message.contains("2 dimensions"), "{body}");
    assert!(message.contains("declares 3"), "{body}");

    // top_k must be positive.
    let zero_k = json!({ "vector": [1.0, 0.0, 0.0], "top_k": 0 });
    let (status, body) = send(&app, "POST", "/v1/search/finance/reports", Some(zero_k)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");

    // A deleted Source fails the search with 503.
    send(&app, "DELETE", "/v1/sources/lake", None).await;
    let (status, body) = send(&app, "POST", "/v1/search/finance/reports", Some(query)).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
    assert_eq!(body["error"], "unavailable");
}

/// The mode and ann vocabulary over HTTP: an auto request reports its
/// execution and plan reason, exact reports a scan without index reads,
/// and an exact request carrying ann parameters is a 400 — even though no
/// index is published in this fixture at all.
#[tokio::test]
async fn search_reports_execution_and_enforces_the_mode_rules() {
    let app_state = state().await;
    let app = router(app_state.clone());

    send(&app, "PUT", "/v1/sources/lake", Some(ram_body())).await;
    let store = app_state.service.test_store(&SourceSpec::Ram).unwrap();
    sample_table().await.seed(&store).await;
    seed_searchable_data(&store).await;
    let mount = json!({
        "source": "lake",
        "subpath": "table",
        "format": "iceberg",
        "vector_schema": { "column": "embedding", "metric": "cosine", "dimension": 3 },
        "cache_policy": { "metadata_ttl_seconds": 300 }
    });
    send(&app, "PUT", "/v1/mounts/finance/reports", Some(mount)).await;

    // Omitted mode == explicit auto, and both accept ann parameters; with
    // nothing published the request scans and says why.
    let query = json!({
        "vector": [1.0, 0.0, 0.0],
        "top_k": 2,
        "mode": "auto",
        "ann": { "nprobe": 2 }
    });
    let (status, body) = send(&app, "POST", "/v1/search/finance/reports", Some(query)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["execution"], "scan");
    assert_eq!(body["plan_reason"], "no index is published for this mount");
    assert!(body["index_generation"].is_null());
    assert_eq!(body["index_io"]["object_gets"], 0);

    let query = json!({ "vector": [1.0, 0.0, 0.0], "top_k": 2 });
    let (status, body) = send(&app, "POST", "/v1/search/finance/reports", Some(query)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["execution"], "scan");
    assert_eq!(body["plan_reason"], "no index is published for this mount");

    // Exact scans without consulting the index plane.
    let query = json!({
        "vector": [1.0, 0.0, 0.0],
        "top_k": 2,
        "mode": "exact"
    });
    let (status, body) = send(&app, "POST", "/v1/search/finance/reports", Some(query)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["execution"], "scan");
    assert_eq!(
        body["plan_reason"],
        "exact mode requested a full snapshot scan"
    );

    // exact + ann → 400, before any index or store read.
    let query = json!({
        "vector": [1.0, 0.0, 0.0],
        "top_k": 2,
        "mode": "exact",
        "ann": { "nprobe": 2 }
    });
    let (status, body) = send(&app, "POST", "/v1/search/finance/reports", Some(query)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"], "invalid_input");
    assert!(
        body["message"]
            .as_str()
            .unwrap()
            .contains("does not accept"),
        "{body}"
    );

    // R below top_k → 400 even with no index available.
    let query = json!({
        "vector": [1.0, 0.0, 0.0],
        "top_k": 8,
        "ann": { "candidate_limit": 4 }
    });
    let (status, body) = send(&app, "POST", "/v1/search/finance/reports", Some(query)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(
        body["message"].as_str().unwrap().contains("at least top_k"),
        "{body}"
    );

    // A nprobe over the service bound → 400.
    let query = json!({
        "vector": [1.0, 0.0, 0.0],
        "top_k": 2,
        "ann": { "nprobe": 5000 }
    });
    let (status, body) = send(&app, "POST", "/v1/search/finance/reports", Some(query)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");

    // Unknown mode spellings are rejected by the request decode.
    let query = json!({
        "vector": [1.0, 0.0, 0.0],
        "top_k": 2,
        "mode": "fast"
    });
    let (status, body) = send(&app, "POST", "/v1/search/finance/reports", Some(query)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
}

#[tokio::test]
async fn search_honors_eventual_and_strong_consistency() {
    let app_state = state().await;
    let app = router(app_state.clone());

    let (status, _) = send(&app, "PUT", "/v1/sources/lake", Some(ram_body())).await;
    assert_eq!(status, StatusCode::CREATED);
    let store = app_state.service.test_store(&SourceSpec::Ram).unwrap();
    sample_table().await.seed(&store).await;
    seed_searchable_data(&store).await;

    let mount = json!({
        "source": "lake",
        "subpath": "table",
        "format": "iceberg",
        "vector_schema": { "column": "embedding", "metric": "cosine", "dimension": 3 },
        "cache_policy": { "metadata_ttl_seconds": 300 }
    });
    let (status, _) = send(&app, "PUT", "/v1/mounts/finance/reports", Some(mount)).await;
    assert_eq!(status, StatusCode::CREATED);

    // Cold default (eventual) search populates the metadata caches.
    let cold = json!({
        "vector": [1.0, 0.0, 0.0],
        "top_k": 2
    });
    let (status, body) = send(&app, "POST", "/v1/search/finance/reports", Some(cold)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(body["io"]["object_gets"].as_u64().unwrap() >= 2, "{body}");

    // Warm eventual search reuses cached Iceberg metadata (zero object GETs).
    let warm_eventual = json!({
        "vector": [1.0, 0.0, 0.0],
        "top_k": 2,
        "consistency": "eventual"
    });
    let (status, body) = send(
        &app,
        "POST",
        "/v1/search/finance/reports",
        Some(warm_eventual),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["io"]["object_gets"], 0, "{body}");

    // Strong search bypasses the metadata caches and re-reads Iceberg metadata.
    let strong = json!({
        "vector": [1.0, 0.0, 0.0],
        "top_k": 2,
        "consistency": "strong"
    });
    let (status, body) = send(&app, "POST", "/v1/search/finance/reports", Some(strong)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(body["io"]["object_gets"].as_u64().unwrap() >= 2, "{body}");

    // Unknown consistency values fail request decoding with 400 invalid_input.
    let bad_consistency = json!({
        "vector": [1.0, 0.0, 0.0],
        "top_k": 2,
        "consistency": "relaxed"
    });
    let (status, body) = send(
        &app,
        "POST",
        "/v1/search/finance/reports",
        Some(bad_consistency),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"], "invalid_input");
}
