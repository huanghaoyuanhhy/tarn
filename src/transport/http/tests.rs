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
use tarn_catalog::repository::SourceRepository;
use tarn_core::source::SourceSpec;
use tarn_storage::opendal::ObjectStore;

fn app() -> axum::Router {
    let store = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();
    let state = Arc::new(AppState {
        catalog: SourceRepository::new(store),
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
