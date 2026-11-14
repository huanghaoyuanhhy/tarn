//! Handler tests against the `ram`-backed repository via `oneshot`. The fs
//! backend shares the repository logic; its extra behavior (flock) is covered
//! by the catalog crate's tests.

use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

use super::{AppState, router};
use tarn_catalog::repository::Catalog;
use tarn_core::source::SourceSpec;
use tarn_core::vault::Vault;
use tarn_format_iceberg::fixtures::sample_table;
use tarn_storage::opendal::ObjectStore;

async fn state() -> Arc<AppState> {
    let catalog = Catalog::new(
        ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap(),
        Vault::Noop,
    );
    catalog.init("epoch-test").await.unwrap();
    // GET and search share one MountService — and therefore one data plane —
    // so both resolve through the same operators (a `ram` store is
    // per-instance memory).
    let service = crate::service::MountService::new(
        catalog.clone(),
        tarn_storage::data_plane::DataPlane::new(),
    );
    Arc::new(AppState {
        service: service.clone(),
        search: crate::service::SearchService::new(service),
        catalog,
    })
}

async fn app() -> axum::Router {
    router(state().await)
}

async fn send(
    app: &axum::Router,
    method: &str,
    path: &str,
    body: Option<Value>,
) -> (StatusCode, Value) {
    let builder = Request::builder().method(method).uri(path);
    let request = match body {
        Some(value) => builder
            .header("content-type", "application/json")
            .body(Body::from(value.to_string()))
            .unwrap(),
        None => builder.body(Body::empty()).unwrap(),
    };
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let parsed = if bytes.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&bytes).unwrap()
    };
    (status, parsed)
}

fn s3_body(bucket: &str) -> Value {
    json!({
        "provider": "s3",
        "provider_config": {
            "bucket": bucket,
            "region": "us-west-2",
            "force_path_style": true,
            "cred": { "type": "static",
                      "access_key_id": "AKIAIOSFODNN7EXAMPLE",
                      "secret_access_key": "wJalrXUtnFEMI/K7MDENG" }
        }
    })
}

/// RAM-backed bodies keep the CRUD test hermetic: the GET connectivity probe
/// succeeds without any network access.
fn ram_body() -> Value {
    json!({ "provider": "ram" })
}

#[tokio::test]
async fn source_crud_round_trip_over_http() {
    let app = app().await;

    let (status, body) = send(&app, "PUT", "/v1/sources/s3-prod", Some(ram_body())).await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(body["source_name"], "s3-prod");
    assert_eq!(body["provider"], "ram");
    // PUT observes nothing about the backend, so the phase is `published`.
    assert_eq!(body["status"]["phase"], "published");
    assert!(
        body["revision"]
            .as_str()
            .is_some_and(|revision| !revision.is_empty())
    );
    assert!(body["updated_at"].is_number());
    // Credentials must never be echoed.
    assert!(body.get("provider_config").is_none());

    let (status, body) = send(&app, "GET", "/v1/sources/s3-prod", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["provider"], "ram");
    // The probe answers: observed state, not a transport error.
    assert_eq!(body["status"]["phase"], "ready");

    // An update publishes the next version with 200.
    let (status, body) = send(
        &app,
        "PUT",
        "/v1/sources/s3-prod",
        Some(s3_body("bucket-b")),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["provider"], "s3");

    // Republishing the identical spec is a no-op (still 200).
    let (status, _) = send(
        &app,
        "PUT",
        "/v1/sources/s3-prod",
        Some(s3_body("bucket-b")),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let (status, _) = send(&app, "DELETE", "/v1/sources/s3-prod", None).await;
    assert_eq!(status, StatusCode::NO_CONTENT);

    let (status, _) = send(&app, "GET", "/v1/sources/s3-prod", None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    // Re-registering a deleted name recreates it with 201.
    let (status, body) = send(&app, "PUT", "/v1/sources/s3-prod", Some(ram_body())).await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(body["status"]["phase"], "published");
}

#[tokio::test]
async fn invalid_requests_map_to_400_and_404() {
    let app = app().await;

    // Non-ASCII names violate the SourceName contract.
    let (status, body) = send(
        &app,
        "PUT",
        "/v1/sources/%E8%B4%A2%E5%8A%A1",
        Some(ram_body()),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"], "invalid_input");

    let (status, _) = send(&app, "GET", "/v1/sources/missing", None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    let (status, _) = send(&app, "DELETE", "/v1/sources/missing", None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    let malformed = json!({"provider": "s3", "provider_config": {
        "bucket": "bucket", "cred": {"type": "static"},
        "unknown_field": true }});
    let (status, body) = send(&app, "PUT", "/v1/sources/ok-name", Some(malformed)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"], "invalid_input");

    let bad_provider = json!({"provider": "s3", "provider_config": {
        "bucket": "", "cred": {"type": "iam"} }});
    let (status, body) = send(&app, "PUT", "/v1/sources/ok-name", Some(bad_provider)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"], "invalid_input");
}

/// Sealed credentials are the catalog's storage-internal form; a client must
/// not be able to plant one through the API.
#[tokio::test]
async fn sealed_credentials_are_rejected_as_input() {
    let app = app().await;
    let mut body = s3_body("bucket-a");
    body["provider_config"]["cred"] = json!({
        "type": "sealed",
        "blob": "tarnenc:v1:static:k1:AAAA",
    });
    let (status, body) = send(&app, "PUT", "/v1/sources/s3-prod", Some(body)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"], "invalid_input");
    assert!(
        body["message"]
            .as_str()
            .unwrap()
            .contains("sealed credentials"),
        "{body}"
    );
}

#[tokio::test]
async fn get_connectivity_probe_reports_unreachable_backends() {
    let app = app().await;
    // An s3 endpoint that does not exist: registration is control-plane only
    // and succeeds, but the connectivity check must report unreachable.
    let (status, _) = send(
        &app,
        "PUT",
        "/v1/sources/dead-endpoint",
        Some(s3_body("bucket")),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);

    let unreachable = json!({
        "provider": "s3",
        "provider_config": {
            "bucket": "bucket",
            "endpoint": "http://127.0.0.1:1",
            "region": "us-west-2",
            "force_path_style": true,
            "cred": { "type": "static",
                      "access_key_id": "k", "secret_access_key": "s" }
        }
    });
    let (status, _) = send(&app, "PUT", "/v1/sources/dead-endpoint", Some(unreachable)).await;
    assert_eq!(status, StatusCode::OK);

    // The probe failure is observed state under `status`, not a transport
    // error: the source itself exists and the request succeeded.
    let (status, body) = send(&app, "GET", "/v1/sources/dead-endpoint", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["status"]["phase"], "unreachable");
    assert!(body["status"]["reason"].is_string());
}

/// Mount request bodies follow design/ch.md §3.2. `parquet` keeps these tests
/// hermetic: the GET handler resolves only formats that have a reader.
fn mount_body(source: &str) -> Value {
    json!({
        "source": source,
        "subpath": "finance/quarterly_reports",
        "format": "parquet",
        "vector_schema": { "column": "embedding", "metric": "cosine", "dimension": 3 },
        "cache_policy": { "metadata_ttl_seconds": 300 }
    })
}

#[tokio::test]
async fn list_endpoints_return_active_entities_in_order() {
    let app = app().await;

    // Empty catalog: an empty JSON array, not 404.
    let (status, body) = send(&app, "GET", "/v1/sources", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body, json!([]));
    let (status, body) = send(&app, "GET", "/v1/mounts", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body, json!([]));

    for name in ["s3-prod", "another"] {
        let (status, _) = send(
            &app,
            "PUT",
            &format!("/v1/sources/{name}"),
            Some(ram_body()),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{name}");
    }
    for path in ["finance/reports", "finance", "algo/recall"] {
        let (status, _) = send(
            &app,
            "PUT",
            &format!("/v1/mounts/{path}"),
            Some(mount_body("s3-prod")),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{path}");
    }

    let (status, body) = send(&app, "GET", "/v1/sources", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        body.as_array()
            .unwrap()
            .iter()
            .map(|s| s["source_name"].clone())
            .collect::<Vec<_>>(),
        ["another", "s3-prod"]
    );
    assert!(body[0].get("provider_config").is_none());

    let (status, body) = send(&app, "GET", "/v1/mounts", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        body.as_array()
            .unwrap()
            .iter()
            .map(|m| m["path"].clone())
            .collect::<Vec<_>>(),
        ["/algo/recall", "/finance", "/finance/reports"]
    );

    // Deleted entities disappear from the listings.
    let (status, _) = send(&app, "DELETE", "/v1/sources/s3-prod", None).await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    let (status, _) = send(&app, "DELETE", "/v1/mounts/finance", None).await;
    assert_eq!(status, StatusCode::NO_CONTENT);

    let (status, body) = send(&app, "GET", "/v1/sources", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body.as_array().unwrap().len(), 1);
    let (status, body) = send(&app, "GET", "/v1/mounts", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        body.as_array()
            .unwrap()
            .iter()
            .map(|m| m["path"].clone())
            .collect::<Vec<_>>(),
        ["/algo/recall", "/finance/reports"]
    );
}

#[tokio::test]
async fn mount_crud_round_trip_over_http() {
    let app = app().await;

    // The referenced Source must be registered before mounting.
    let (status, body) = send(
        &app,
        "PUT",
        "/v1/mounts/finance/reports",
        Some(mount_body("missing")),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(body["error"], "not_found");

    let (status, _) = send(&app, "PUT", "/v1/sources/s3-prod", Some(ram_body())).await;
    assert_eq!(status, StatusCode::CREATED);

    let (status, body) = send(
        &app,
        "PUT",
        "/v1/mounts/finance/reports",
        Some(mount_body("s3-prod")),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(body["path"], "/finance/reports");
    assert_eq!(body["source"], "s3-prod");
    assert_eq!(body["subpath"], "finance/quarterly_reports");
    assert_eq!(body["format"], "parquet");
    // PUT observes nothing about the table, so the phase is `published`.
    assert_eq!(body["status"]["phase"], "published");
    assert!(
        body["revision"]
            .as_str()
            .is_some_and(|revision| !revision.is_empty())
    );
    // The engine minted the index id at creation; the response publishes it
    // in its canonical spelling.
    let index_id = body["index_id"].as_str().unwrap().to_owned();
    let parsed = uuid::Uuid::parse_str(&index_id).expect("the index id is a UUID");
    assert_eq!(parsed.to_string(), index_id);
    assert_eq!(body["vector_schema"]["column"], "embedding");
    assert_eq!(body["vector_schema"]["metric"], "cosine");
    assert_eq!(body["vector_schema"]["dimension"], 3);
    assert_eq!(body["cache_policy"]["metadata_ttl_seconds"], 300);

    let (status, body) = send(&app, "GET", "/v1/mounts/finance/reports", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["path"], "/finance/reports");
    assert_eq!(body["source"], "s3-prod");
    assert_eq!(body["index_id"], index_id);
    // No reader for `parquet`: nothing observed, so the phase stays
    // `published` and the observed fields are absent.
    assert_eq!(body["status"]["phase"], "published");
    assert!(body["status"].get("snapshot_id").is_none());

    // Updating replaces the single record with 200, keeping the binding.
    let update = json!({
        "source": "s3-prod",
        "subpath": "finance/other",
        "vector_schema": { "column": "embedding", "metric": "l2", "dimension": 3 },
        "cache_policy": { "metadata_ttl_seconds": -1 }
    });
    let (status, body) = send(&app, "PUT", "/v1/mounts/finance/reports", Some(update)).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["subpath"], "finance/other");
    assert_eq!(body["vector_schema"]["metric"], "l2");
    assert_eq!(body["cache_policy"]["metadata_ttl_seconds"], -1);
    assert_eq!(body["index_id"], index_id);

    let (status, _) = send(&app, "DELETE", "/v1/mounts/finance/reports", None).await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    let (status, _) = send(&app, "GET", "/v1/mounts/finance/reports", None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (status, _) = send(&app, "DELETE", "/v1/mounts/finance/reports", None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    // Re-mounting a deleted path recreates it with 201 — and mints a fresh
    // index id, so no state from the old incarnation can be reached.
    let (status, body) = send(
        &app,
        "PUT",
        "/v1/mounts/finance/reports",
        Some(mount_body("s3-prod")),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_ne!(body["index_id"], index_id);
}

#[tokio::test]
async fn mount_paths_route_and_round_trip() {
    let app = app().await;
    let (status, _) = send(&app, "PUT", "/v1/sources/s3-prod", Some(ram_body())).await;
    assert_eq!(status, StatusCode::CREATED);

    // Deep paths and percent-encoded segments resolve to canonical paths.
    let (status, body) = send(
        &app,
        "PUT",
        "/v1/mounts/finance/reports/2025/%E8%B4%A2%E5%8A%A1",
        Some(mount_body("s3-prod")),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(body["path"], "/finance/reports/2025/财务");

    let (status, body) = send(
        &app,
        "GET",
        "/v1/mounts/finance/reports/2025/%E8%B4%A2%E5%8A%A1",
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["path"], "/finance/reports/2025/财务");

    // Prefixes do not implicitly mount: the parent path stays unmapped.
    let (status, _) = send(&app, "GET", "/v1/mounts/finance", None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn invalid_mount_requests_map_to_400() {
    let app = app().await;
    let (status, _) = send(&app, "PUT", "/v1/sources/s3-prod", Some(ram_body())).await;
    assert_eq!(status, StatusCode::CREATED);

    // Non-canonical logical paths are rejected before any catalog access.
    for path in [
        "/v1/mounts/finance/",
        "/v1/mounts/finance//reports",
        "/v1/mounts/finance/../secrets",
        "/v1/mounts/.",
    ] {
        let (status, body) = send(&app, "PUT", path, Some(mount_body("s3-prod"))).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{path}");
        assert_eq!(body["error"], "invalid_input");
    }

    for body in [
        // Unknown fields are rejected.
        json!({
            "source": "s3-prod", "subpath": "x",
            "vector_schema": { "column": "v", "dimension": 3 },
            "cache_policy": { "metadata_ttl_seconds": 1 },
            "unknown": true
        }),
        // TTL below -1 is out of range.
        json!({
            "source": "s3-prod",
            "vector_schema": { "column": "v", "dimension": 3 },
            "cache_policy": { "metadata_ttl_seconds": -2 }
        }),
        // Blank vector column.
        json!({
            "source": "s3-prod",
            "vector_schema": { "column": " ", "dimension": 3 },
            "cache_policy": { "metadata_ttl_seconds": 1 }
        }),
        // Absolute subpath.
        json!({
            "source": "s3-prod", "subpath": "/abs",
            "vector_schema": { "column": "v", "dimension": 3 },
            "cache_policy": { "metadata_ttl_seconds": 1 }
        }),
        // Traversal subpath.
        json!({
            "source": "s3-prod", "subpath": "a/../b",
            "vector_schema": { "column": "v", "dimension": 3 },
            "cache_policy": { "metadata_ttl_seconds": 1 }
        }),
        // The declared dimension is required.
        json!({
            "source": "s3-prod",
            "vector_schema": { "column": "v", "metric": "cosine" },
            "cache_policy": { "metadata_ttl_seconds": 1 }
        }),
        // …and must be positive.
        json!({
            "source": "s3-prod",
            "vector_schema": { "column": "v", "dimension": 0 },
            "cache_policy": { "metadata_ttl_seconds": 1 }
        }),
    ] {
        let (status, body) = send(&app, "PUT", "/v1/mounts/ok/path", Some(body)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"], "invalid_input");
    }
}

/// An Iceberg mount GET resolves the table through the format reader: the
/// response carries the observed snapshot, schema and stats (the status
/// analogue), not just the published mapping.
#[tokio::test]
async fn iceberg_mount_get_returns_snapshot_schema_and_stats() {
    let app_state = state().await;
    let app = router(app_state.clone());

    let (status, _) = send(&app, "PUT", "/v1/sources/lake", Some(ram_body())).await;
    assert_eq!(status, StatusCode::CREATED);

    let store = app_state.service.test_store(&SourceSpec::Ram).unwrap();
    sample_table().await.seed(&store).await;

    let mount = json!({
        "source": "lake",
        "subpath": "table",
        "format": "iceberg",
        "vector_schema": { "column": "embedding", "metric": "cosine", "dimension": 3 },
        "cache_policy": { "metadata_ttl_seconds": 300 }
    });
    let (status, _) = send(&app, "PUT", "/v1/mounts/finance/reports", Some(mount)).await;
    assert_eq!(status, StatusCode::CREATED);

    let (status, body) = send(&app, "GET", "/v1/mounts/finance/reports", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["status"]["phase"], "ready");
    assert_eq!(body["status"]["snapshot_id"], 1);
    let fields = body["status"]["schema"].as_array().unwrap();
    assert_eq!(fields[0]["name"], "id");
    assert_eq!(fields[0]["type"], "int64");
    assert_eq!(fields[0]["nullable"], false);
    assert_eq!(fields[2]["type"], "list[float32]");
    assert_eq!(body["status"]["stats"]["total_data_files"], 1);
    assert_eq!(body["status"]["stats"]["total_records"], 3);

    // Listing stays metadata-only: no per-mount probing.
    let (status, body) = send(&app, "GET", "/v1/mounts", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body[0]["status"]["phase"], "published");
    assert!(body[0]["status"].get("snapshot_id").is_none());
}

#[tokio::test]
async fn iceberg_mount_get_publishes_resolution_failures_under_status() {
    let app_state = state().await;
    let app = router(app_state.clone());
    let (status, _) = send(&app, "PUT", "/v1/sources/lake", Some(ram_body())).await;
    assert_eq!(status, StatusCode::CREATED);

    let mount = |column: &str, format: &str| {
        json!({
            "source": "lake",
            "subpath": "table",
            "format": format,
            "vector_schema": { "column": column, "metric": "cosine", "dimension": 3 },
            "cache_policy": { "metadata_ttl_seconds": 300 }
        })
    };

    // No table under the subpath: observed state under `status` with 200,
    // not a 404 — the mount itself exists.
    let (status, _) = send(
        &app,
        "PUT",
        "/v1/mounts/empty",
        Some(mount("embedding", "iceberg")),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let (status, body) = send(&app, "GET", "/v1/mounts/empty", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["status"]["phase"], "unresolvable");
    assert!(body["status"]["reason"].is_string());
    assert!(body["status"].get("snapshot_id").is_none());

    // `auto` over the same empty subpath is waiting for its table.
    let (status, _) = send(
        &app,
        "PUT",
        "/v1/mounts/waiting",
        Some(mount("embedding", "auto")),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let (status, body) = send(&app, "GET", "/v1/mounts/waiting", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["status"]["phase"], "pending");

    // A vector column that is not a list<float32> is a broken mount.
    let store = app_state.service.test_store(&SourceSpec::Ram).unwrap();
    sample_table().await.seed(&store).await;
    let (status, _) = send(
        &app,
        "PUT",
        "/v1/mounts/wrong",
        Some(mount("id", "iceberg")),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let (status, body) = send(&app, "GET", "/v1/mounts/wrong", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["status"]["phase"], "invalid");
    assert!(body["status"]["reason"].is_string());

    // `auto` over an Iceberg table detects the format and resolves it.
    let (status, body) = send(&app, "GET", "/v1/mounts/waiting", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["status"]["phase"], "ready");
    assert_eq!(body["status"]["snapshot_id"], 1);

    // Deleting the Source unresolves every mount that names it.
    let (status, _) = send(&app, "DELETE", "/v1/sources/lake", None).await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    let (status, body) = send(&app, "GET", "/v1/mounts/empty", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["status"]["phase"], "unresolvable");
    assert!(body["status"]["reason"].as_str().unwrap().contains("lake"));
}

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
        .create_new("table/data/part-a.parquet", &fixture.write())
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
