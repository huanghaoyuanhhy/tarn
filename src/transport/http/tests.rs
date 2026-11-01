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
use tarn_storage::opendal::ObjectStore;

fn app() -> axum::Router {
    let state = Arc::new(AppState {
        catalog: Catalog::new(ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap()),
    });
    router(state)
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
    let app = app();

    let (status, body) = send(&app, "PUT", "/v1/sources/s3-prod", Some(ram_body())).await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(body["source_name"], "s3-prod");
    assert_eq!(body["provider"], "ram");
    assert_eq!(body["status"], "ready");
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
    assert_eq!(body["status"], "ready");
}

#[tokio::test]
async fn invalid_requests_map_to_400_and_404() {
    let app = app();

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

#[tokio::test]
async fn get_connectivity_probe_reports_unreachable_backends() {
    let app = app();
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

    let (status, body) = send(&app, "GET", "/v1/sources/dead-endpoint", None).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body["error"], "unavailable");
}

/// Mount request bodies follow design/ch.md §3.2.
fn mount_body(source: &str) -> Value {
    json!({
        "source": source,
        "subpath": "finance/quarterly_reports",
        "format": "iceberg",
        "vector_schema": { "column": "embedding", "metric": "cosine" },
        "cache_policy": { "metadata_ttl_seconds": 300 }
    })
}

#[tokio::test]
async fn list_endpoints_return_active_entities_in_order() {
    let app = app();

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
    let app = app();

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
    assert_eq!(body["format"], "iceberg");
    assert_eq!(body["status"], "ready");
    assert!(
        body["revision"]
            .as_str()
            .is_some_and(|revision| !revision.is_empty())
    );
    assert_eq!(body["vector_schema"]["column"], "embedding");
    assert_eq!(body["vector_schema"]["metric"], "cosine");
    assert_eq!(body["cache_policy"]["metadata_ttl_seconds"], 300);

    let (status, body) = send(&app, "GET", "/v1/mounts/finance/reports", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["path"], "/finance/reports");
    assert_eq!(body["source"], "s3-prod");

    // Updating replaces the single record with 200.
    let update = json!({
        "source": "s3-prod",
        "subpath": "finance/other",
        "vector_schema": { "column": "embedding", "metric": "l2" },
        "cache_policy": { "metadata_ttl_seconds": -1 }
    });
    let (status, body) = send(&app, "PUT", "/v1/mounts/finance/reports", Some(update)).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["subpath"], "finance/other");
    assert_eq!(body["vector_schema"]["metric"], "l2");
    assert_eq!(body["cache_policy"]["metadata_ttl_seconds"], -1);

    let (status, _) = send(&app, "DELETE", "/v1/mounts/finance/reports", None).await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    let (status, _) = send(&app, "GET", "/v1/mounts/finance/reports", None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (status, _) = send(&app, "DELETE", "/v1/mounts/finance/reports", None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    // Re-mounting a deleted path recreates it with 201.
    let (status, _) = send(
        &app,
        "PUT",
        "/v1/mounts/finance/reports",
        Some(mount_body("s3-prod")),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
}

#[tokio::test]
async fn mount_paths_route_and_round_trip() {
    let app = app();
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
    let app = app();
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
            "vector_schema": { "column": "v" },
            "cache_policy": { "metadata_ttl_seconds": 1 },
            "unknown": true
        }),
        // TTL below -1 is out of range.
        json!({
            "source": "s3-prod",
            "vector_schema": { "column": "v" },
            "cache_policy": { "metadata_ttl_seconds": -2 }
        }),
        // Blank vector column.
        json!({
            "source": "s3-prod",
            "vector_schema": { "column": " " },
            "cache_policy": { "metadata_ttl_seconds": 1 }
        }),
        // Absolute subpath.
        json!({
            "source": "s3-prod", "subpath": "/abs",
            "vector_schema": { "column": "v" },
            "cache_policy": { "metadata_ttl_seconds": 1 }
        }),
        // Traversal subpath.
        json!({
            "source": "s3-prod", "subpath": "a/../b",
            "vector_schema": { "column": "v" },
            "cache_policy": { "metadata_ttl_seconds": 1 }
        }),
    ] {
        let (status, body) = send(&app, "PUT", "/v1/mounts/ok/path", Some(body)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"], "invalid_input");
    }
}
