//! Source CRUD over the HTTP surface: request validation, the sealed-input
//! refusal, and the GET connectivity probe.

use axum::http::StatusCode;
use serde_json::json;

use super::{app, ram_body, s3_body, send};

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

/// `sealed` was once a catalog-internal credential form; the credential
/// schema is closed, so a client cannot plant a foreign type through the API.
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
            .contains("unknown variant"),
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

#[tokio::test]
async fn gcs_sources_validate_and_probe_over_http() {
    let app = app().await;

    let gcs_body = json!({
        "provider": "gcs",
        "provider_config": {
            "bucket": "corp-lakehouse-gcs",
            "base_path": "warehouse",
            "endpoint": "http://127.0.0.1:1",
            "cred": { "type": "anonymous" }
        }
    });
    let (status, body) = send(&app, "PUT", "/v1/sources/gcs-prod", Some(gcs_body)).await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(body["provider"], "gcs");
    assert_eq!(body["status"]["phase"], "published");
    assert!(body.get("provider_config").is_none());

    let (status, body) = send(&app, "GET", "/v1/sources/gcs-prod", None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["provider"], "gcs");
    assert_eq!(body["status"]["phase"], "unreachable");
    assert!(body["status"]["reason"].is_string());

    let invalid_sa = json!({
        "provider": "gcs",
        "provider_config": {
            "bucket": "corp-lakehouse-gcs",
            "cred": { "type": "service_account", "key": "not-json" }
        }
    });
    let (status, body) = send(&app, "PUT", "/v1/sources/gcs-bad", Some(invalid_sa)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(body["error"], "invalid_input");
}
