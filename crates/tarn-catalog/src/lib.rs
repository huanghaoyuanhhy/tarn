//! Control-plane metadata persistence contracts.
//!
//! The catalog persists Source and Mount metadata as one JSON snapshot per
//! tenant version, committed by atomically creating the next version object
//! (design/catalog.md). This crate owns the key layout, the snapshot schema,
//! head discovery with its freshness probe, and the submit loop. Reads and
//! conditional writes are delegated to `tarn-storage`. History and audit are
//! not part of the chain.

pub mod head;
pub mod layout;
pub mod repository;
pub mod snapshot;
