//! Vector index algorithms, on-disk formats, and metadata contracts for Tarn.
//!
//! This crate is the IO-free core shared by durable index construction
//! (`tarn-index-build`) and ANN query execution (`tarn-query`). It provides
//! one-bit `RaBitQ` coarse quantization with signed 8-bit (`SQ8`) residual
//! refinement, shared metric preprocessing and orthogonal rotation, capacity
//! planning, static cluster routing, immutable binary formats for training
//! artifacts (`TTRN`), Map-stage spills (`TSPL`), and `.tidx` segments, plus
//! the published index-meta schema and version-chain key layout.
//!
//! # Modules
//!
//! - [`rabitq`]: One-bit `RaBitQ` coarse encoding/scoring and `SQ8` residual
//!   refinement with mixed-precision query preparation.
//! - [`preprocess`]: Metric preprocessing (cosine unit-normalization),
//!   seeded orthogonal rotation, and the eight-lane `f64` dot kernel shared
//!   by build and query.
//! - [`plan`]: Overflow-checked capacity planning (`N_plan` / `N_indexed`,
//!   coarse and refine code widths, cluster count `K`, partition count `S`).
//! - [`routing`]: `RANGE_UNIFORM` static cluster-to-partition routing and
//!   empty/non-empty ordinal partition contracts.
//! - [`identity`]: Immutable UUID identities (`IndexGeneration`, `TrainingId`,
//!   `SegmentId`) and build/segment ID vocabulary (`SegmentOrdinal`,
//!   `InputFileId`, `LocalFileId`).
//! - [`training`]: Immutable training artifact (`TTRN`) carrying the frozen
//!   rotation matrix, ordered centroids, and algorithm contract.
//! - [`spill`]: Versioned Map-stage spill-part (`TSPL`) streaming writer and
//!   binding-checked reader.
//! - [`tidx`]: Pure-vector `.tidx` segment streaming writer, validating
//!   reader, bounded-I/O range reader, and verification routines. Scalar
//!   index sections (kinds 5–7) are not emitted in this release.
//! - [`meta`]: Published index-meta JSON vocabulary, tenant index-plane
//!   version-chain key layout
//!   (`_tarn/v1/tenants/<tenant>/indexes/<index_id>/meta/versions/`),
//!   schema-identity digest, and query-side binding validation.
//! - [`bitset`]: `PLAIN_DENSE_LSB` dense bitsets and the scalar-bitmap cost
//!   model.
//! - [`config`]: Frozen on-disk configuration enums shared by training
//!   artifacts and `.tidx` `VectorConfig` sections.
//! - [`crc32c`]: Streaming CRC-32C (Castagnoli) checksums backed by
//!   `crc-fast`.
//!
//! # Quick Example
//!
//! ```rust
//! use tarn_index::rabitq::{Metric, RaBitQ};
//!
//! fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     let quantizer = RaBitQ::new(Metric::SquaredL2, vec![0.0, 0.0])?;
//!     let code = quantizer.encode(&[1.0, -1.0])?;
//!     let query = quantizer.prepare_query(&[2.0, 0.0])?;
//!     let distance = query.estimate(&code)?;
//!     assert!((distance - 2.0).abs() < 1e-5);
//!     Ok(())
//! }
//! ```
//!
//! Callers apply the same orthogonal rotation to centroids, database vectors,
//! and queries (see [`preprocess`]). For cosine similarity, unit-normalize
//! vectors and queries before rotating and score with
//! [`rabitq::Metric::InnerProduct`].

pub mod bitset;
pub mod config;
pub mod crc32c;
pub mod identity;
pub mod meta;
pub mod plan;
pub mod preprocess;
pub mod rabitq;
pub mod routing;
pub mod spill;
pub mod tidx;
pub mod training;
