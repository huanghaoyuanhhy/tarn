//! Handler tests against the `ram`-backed repository via `oneshot`. The fs
//! backend shares the repository logic; its extra behavior (flock) is covered
//! by the catalog crate's tests. The suite splits per handler: sources,
//! mounts, search.

mod mounts;
mod search;
mod sources;

use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

use super::AppState;

// Re-exported for the per-handler test modules.
pub(crate) use super::router;
use tarn_catalog::repository::Catalog;
use tarn_core::source::SourceSpec;
use tarn_core::vault::Vault;
use tarn_storage::opendal::ObjectStore;

pub(crate) async fn state() -> Arc<AppState> {
    let store = ObjectStore::from_source_spec(&SourceSpec::Ram).unwrap();
    let catalog = Catalog::new(store.clone(), Vault::Noop);
    catalog.init("epoch-test").await.unwrap();
    // GET and search share one MountService — and therefore one store cache —
    // so both resolve through the same operators (a `ram` store is
    // per-instance memory).
    let service = crate::service::MountService::new(
        catalog.clone(),
        tarn_storage::store_cache::ObjectStoreCache::new(),
    );
    Arc::new(AppState {
        service: service.clone(),
        search: crate::service::SearchService::with_index_cache(service, store, None),
        catalog,
    })
}

pub(crate) async fn app() -> axum::Router {
    router(state().await)
}

pub(crate) async fn send(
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

pub(crate) fn s3_body(bucket: &str) -> Value {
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
pub(crate) fn ram_body() -> Value {
    json!({ "provider": "ram" })
}
