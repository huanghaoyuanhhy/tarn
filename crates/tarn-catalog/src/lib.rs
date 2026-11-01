//! Control-plane metadata persistence contracts.
//!
//! The catalog owns Source and Mount records as one object per entity. Reads
//! and conditional writes are delegated to `tarn-storage`; this crate owns the
//! key layout, the record schema, revision/tombstone semantics and the commit
//! protocol. History and audit are not part of the entity object.

pub mod layout;
pub mod model;
pub mod repository;
