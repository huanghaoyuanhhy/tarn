//! The axum HTTP service: routing and shared state only. Handlers live in
//! sibling modules; DTOs are converted at this boundary into domain types.

pub mod dto;
pub mod error;
pub mod mounts;
pub mod search;
pub mod sources;

use std::sync::Arc;

use axum::Router;
use axum::routing::{get, post, put};
use tarn_catalog::repository::Catalog;

use crate::service::{MountService, SearchService};

pub use error::ApiError;

/// Shared service state. The catalog shares one object store between the
/// Source and Mount repositories, so their guarded writers serialize with each
/// other; the mount service composes catalog records with the table-format
/// readers and the search service executes queries over resolved mounts.
pub struct AppState {
    pub service: MountService,
    pub search: SearchService,
    pub catalog: Catalog,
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
        .route("/v1/search/{*path}", post(search::post_search))
        .with_state(state)
}

#[cfg(test)]
mod tests;
