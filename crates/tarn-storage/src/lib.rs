//! Physical object-storage concerns.
//!
//! This crate owns object access: bucket-relative locations and the
//! `OpenDAL` operator with the conditional-write semantics the catalog record
//! protocol needs (`read`, `create_new`, `compare_and_swap`, `list`). It does
//! not interpret logical mount paths, table formats, or queries, and it never
//! exposes credentials beyond what a caller's config already contains.

pub mod data_plane;
pub mod location;
pub mod opendal;
