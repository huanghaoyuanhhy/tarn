//! The axum HTTP service: routing and shared state only. Handlers live in
//! sibling modules; DTOs are converted at this boundary into domain types.

pub mod dto;
pub mod error;
pub mod sources;

use std::sync::Arc;

use axum::Router;
use axum::routing::put;
use tarn_catalog::repository::SourceRepository;

pub use error::ApiError;

/// Shared service state.
pub struct AppState {
    pub catalog: SourceRepository,
}

/// Build the `/v1` router for the current API surface.
pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route(
            "/v1/sources/{source_name}",
            put(sources::put_source)
                .get(sources::get_source)
                .delete(sources::delete_source),
        )
        .with_state(state)
}

#[cfg(test)]
mod tests;
