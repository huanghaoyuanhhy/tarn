//! Control-plane metadata persistence contracts.
//!
//! The catalog persists Source and Mount metadata as one JSON snapshot per
//! tenant version, committed by atomically creating the next version object
//! (design/catalog.md). This crate owns the key layout, the snapshot schema,
//! head discovery via 1-RTT `LIST`, and the atomic-create submit loop. Reads
//! and conditional writes are delegated to `tarn-storage`. History and audit
//! are not part of the chain.

pub mod error;
mod head;
pub mod layout;
pub mod repository;
pub mod snapshot;

pub use error::RepoError;
pub use layout::{DEFAULT_TENANT, InvalidTenant, TENANTS_PREFIX, TenantId};
pub use repository::{Catalog, DEFAULT_CATALOG_CACHE_TTL, PutOutcome};
pub use snapshot::{CatalogSnapshot, MountEntity, SourceEntity};
