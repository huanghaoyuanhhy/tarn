//! Physical object-storage concerns.
//!
//! This crate owns object access: bucket-relative locations and the `OpenDAL`
//! operator with the write semantics the version-chain protocol needs
//! (`read_plain`/ranged/suffix reads, `create_new` as the only conditional
//! write, an unconditional `put` for advisory bookkeeping, `delete` for
//! compaction, and `list`). It does not interpret logical mount paths, table
//! formats, or queries, and it never exposes credentials beyond what a
//! caller's config already contains.

pub use bytes::Bytes;

pub mod cache;
pub mod location;
pub mod opendal;
pub mod store_cache;
