//! Mount CRUD, routing and the GET observation surface.

use axum::http::StatusCode;
use serde_json::{Value, json};

use tarn_format_iceberg::fixtures::sample_table;

use super::{app, ram_body, router, send, state};
use tarn_core::source::SourceSpec;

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
