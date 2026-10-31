//! Control-plane metadata persistence contracts.
//!
//! The catalog owns Source and Mount records. In-memory namespace routes and
//! format metadata are disposable projections of these records, not their source
//! of truth. Object access is delegated to `tarn-storage`; this crate owns the
//! key layout, the commit state machine and the repository protocols.

pub mod layout;
pub mod model;
pub mod repository;
