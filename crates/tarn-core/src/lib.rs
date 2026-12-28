//! Transport-independent domain types shared by Tarn components.
//!
//! This crate must not depend on object-storage clients, table-format readers,
//! HTTP frameworks, or async runtimes.

pub mod clock;

pub mod chain;
pub mod data;
pub mod io;
pub mod mount;
pub mod query;
pub mod schema;
pub mod source;
pub mod tenant;
pub mod vault;
