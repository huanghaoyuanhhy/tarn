//! Control-plane metadata persistence contracts.
//!
//! The catalog owns Source and Mount records. In-memory namespace routes and
//! format metadata are disposable projections of these records, not their source
//! of truth.

pub mod layout;
pub mod model;
