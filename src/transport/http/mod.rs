//! The axum HTTP service: routing and shared state only. Handlers live in
//! sibling modules; DTOs are converted at this boundary into domain types.

pub mod dto;
pub mod error;
pub mod mounts;
pub mod sources;

use std::sync::Arc;

use axum::Router;
use axum::routing::{get, put};
use tarn_catalog::repository::{MountRepository, SourceRepository};

pub use error::ApiError;

/// Shared service state. Both repositories share one object store, so their
/// guarded writers serialize with each other.
pub struct AppState {
    pub catalog: SourceRepository,
    pub mounts: MountRepository,
}

/// Build the `/v1` router for the current API surface. The collection routes
/// (`/v1/sources`, `/v1/mounts`) are static and take precedence over the
/// `{*path}` wildcards for the bare paths.
pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/v1/sources", get(sources::list_sources))
        .route(
            "/v1/sources/{source_name}",
            put(sources::put_source)
                .get(sources::get_source)
                .delete(sources::delete_source),
        )
        .route("/v1/mounts", get(mounts::list_mounts))
        .route(
            "/v1/mounts/{*path}",
            put(mounts::put_mount)
                .get(mounts::get_mount)
                .delete(mounts::delete_mount),
        )
        .with_state(state)
}

#[cfg(test)]
mod tests;
