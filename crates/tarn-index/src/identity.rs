//! Immutable index identities and the id vocabulary of the build pipeline
//! (index build design §2).
//!
//! The identity pairs that this module keeps deliberately distinct:
//!
//! - [`IndexGeneration`] (a build's published generation), [`TrainingId`]
//!   (frozen shared parameters) and [`SegmentId`] (one immutable `.tidx`
//!   object) are UUIDs. Writers mint `UUIDv4` values; readers treat the 16
//!   bytes as opaque and compare them against externally fixed expectations.
//! - [`SegmentOrdinal`] is the arithmetic routing coordinate
//!   `floor(cluster * S / K)` in `[0, S)`. It is *not* an object identity:
//!   Reduce retries may assign different segment UUIDs to the same ordinal.
//! - [`InputFileId`] names a source file inside a build plan; the
//!   segment-local [`LocalFileId`] indexes a segment's `FileManifest`. The
//!   same source file can carry different local ids in different segments,
//!   and spill records must be remapped before they become locators.

use std::fmt;

use uuid::Uuid;

macro_rules! uuid_identity {
    ($(#[$doc:meta])* $name:ident) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
        pub struct $name(Uuid);

        impl $name {
            /// Mint a fresh random (`UUIDv4`) identity.
            #[must_use]
            pub fn generate() -> Self {
                Self(Uuid::new_v4())
            }

            /// Wrap already-known bytes without re-randomizing them.
            #[must_use]
            pub const fn from_uuid(uuid: Uuid) -> Self {
                Self(uuid)
            }

            /// The raw UUID for byte-serialization into versioned layouts.
            #[must_use]
            pub const fn as_uuid(&self) -> Uuid {
                self.0
            }

            /// The 16 big-endian bytes as serialized on disk.
            #[must_use]
            pub const fn as_bytes(&self) -> [u8; 16] {
                *self.0.as_bytes()
            }

            /// Parse from the 16 on-disk bytes.
            #[must_use]
            pub const fn from_bytes(bytes: [u8; 16]) -> Self {
                Self(Uuid::from_bytes(bytes))
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}", self.0)
            }
        }
    };
}

uuid_identity! {
    /// One full publication of an index: fixed inputs, configuration and
    /// every immutable object it references.
    IndexGeneration
}
uuid_identity! {
    /// Frozen shared index parameters: centroids, rotation, preprocessing
    /// and the algorithm contract.
    TrainingId
}
uuid_identity! {
    /// One immutable `.tidx` segment object.
    SegmentId
}
uuid_identity! {
    /// One saved build plan. Spill headers carry it so readers can bind
    /// records to the plan that produced them.
    PlanId
}

macro_rules! numeric_id {
    ($(#[$doc:meta])* $name:ident($inner:ty)) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
        pub struct $name($inner);

        impl $name {
            /// Wrap an already-validated value.
            #[must_use]
            pub const fn new(value: $inner) -> Self {
                Self(value)
            }

            /// The numeric value in its on-disk width.
            #[must_use]
            pub const fn get(self) -> $inner {
                self.0
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}", self.0)
            }
        }
    };
}

numeric_id! {
    /// A source file inside one build plan (spill records and Map results
    /// use this id; it is *not* a segment-local `FileManifest` index).
    ///
    /// ```compile_fail
    /// use tarn_index::identity::{InputFileId, LocalFileId};
    /// let input: InputFileId = LocalFileId::new(3);
    /// ```
    InputFileId(u32)
}
numeric_id! {
    /// A file's index inside one segment's `FileManifest`; locator payloads
    /// carry this id and it is meaningless outside its segment.
    LocalFileId(u32)
}
numeric_id! {
    /// A physical row number in the original source file, unaffected by
    /// deletes or cluster reordering.
    PhysicalRowOffset(u32)
}
numeric_id! {
    /// A centroid's index in the frozen training artifact.
    GlobalClusterId(u32)
}
numeric_id! {
    /// A cluster's index inside one segment's directory, valid only within
    /// that segment's `[start(ordinal), end(ordinal))` interval.
    LocalClusterId(u32)
}
numeric_id! {
    /// The routing coordinate `floor(cluster * S / K)`; many clusters share
    /// one ordinal and one ordinal may be empty or map to no object yet.
    ///
    /// This is deliberately a distinct type from [`SegmentId`]: a Reduce
    /// retry may mint a new segment UUID for the same ordinal, so passing one
    /// where the other is expected must not compile.
    ///
    /// ```compile_fail
    /// use tarn_index::identity::{SegmentId, SegmentOrdinal};
    /// let ordinal: SegmentOrdinal = SegmentId::generate();
    /// ```
    SegmentOrdinal(u32)
}
numeric_id! {
    /// A chunk's index inside one segment, assigned contiguously by the
    /// segment writer.
    ChunkId(u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uuid_identities_round_trip_through_bytes() {
        let generation = IndexGeneration::generate();
        let parsed = IndexGeneration::from_bytes(generation.as_bytes());
        assert_eq!(generation, parsed);
        assert_eq!(generation.as_uuid(), parsed.as_uuid());
    }

    #[test]
    fn generated_identities_are_unique() {
        let a = SegmentId::generate();
        let b = SegmentId::generate();
        assert_ne!(a, b);
    }

    #[test]
    fn numeric_ids_compare_by_value() {
        let a = InputFileId::new(7);
        let b = InputFileId::new(7);
        let c = InputFileId::new(8);
        assert_eq!(a, b);
        assert!(a < c);
        assert_eq!(a.get(), 7);
    }
}
