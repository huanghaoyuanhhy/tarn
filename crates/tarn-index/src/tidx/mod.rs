//! The minimal pure-vector `.tidx` segment format: constants, codecs, a
//! streaming writer and a validating reader (TIDX design §2–§6, §8).
//!
//! This is the first-release slice of the TIDX design: one immutable
//! segment object per non-empty partition, holding `IVF` chunks of `RaBitQ`
//! codes, factors and locators plus the metadata sections needed to
//! decode them independently. Scalar sections (kinds 5–7) are *not*
//! written and not faked: a reader that needs scalar filtering must fall
//! back to scan, exactly as the design's capability rules require. The
//! reserved kinds 10–12 are likewise never emitted.
//!
//! Layout invariants this module enforces:
//!
//! - little-endian integers and IEEE-754 `f32` bit patterns throughout;
//! - chunk starts 4 KiB aligned, `stored_len = align_up(payload_len, 4096)`;
//! - hot subsections (codes, bias, multiplier, locators) 64 B aligned
//!   *relative to the chunk start* — on-disk alignment never implies the
//!   in-memory base address is aligned, and this crate contains no
//!   `unsafe` to pretend otherwise;
//! - CRC32C over every section payload and every chunk payload including
//!   internal padding but excluding trailing alignment padding;
//! - reserved fields and padding bytes are zero and are validated as such.

pub mod bounded;
pub mod reader;
pub mod records;
pub mod verify;
pub mod writer;

use crate::config;

/// File magic (ASCII `TIDX`).
pub const MAGIC: [u8; 4] = *b"TIDX";
/// First supported format major version.
pub const FORMAT_MAJOR: u16 = 1;
/// First supported format minor version.
pub const FORMAT_MINOR: u16 = 0;

/// Prefix size.
pub const PREFIX_LEN: u64 = 16;
/// Trailer size.
pub const TRAILER_LEN: u64 = 64;
/// Footer header size.
pub const FOOTER_HEADER_LEN: u64 = 64;
/// Section entry size.
pub const SECTION_ENTRY_LEN: u64 = 64;
/// Chunk header size.
pub const CHUNK_HEADER_LEN: u64 = 64;
/// Sub-section entry size.
pub const SUBSECTION_ENTRY_LEN: u64 = 32;
/// Chunk directory entry size.
pub const CHUNK_DIR_ENTRY_LEN: u64 = 64;
/// Minimum legal file length: prefix + footer header + trailer.
pub const MIN_FILE_LEN: u64 = PREFIX_LEN + FOOTER_HEADER_LEN + TRAILER_LEN;
/// The tail-read window bound: footer + trailer must fit 64 KiB.
pub const MAX_TAIL_BYTES: u64 = 64 * 1024;
/// Maximum sections a footer may index.
pub const MAX_SECTIONS: u32 = 1022;

/// Chunk absolute-start alignment.
pub const CHUNK_ALIGN: u64 = 4096;
/// Hot-array alignment relative to the chunk start.
pub const HOT_ALIGN: u64 = 64;
/// Metadata-section alignment for small sections and the footer.
pub const SECTION_ALIGN: u64 = 8;
/// Large hot sections (centroids, rotation) alignment.
pub const HOT_SECTION_ALIGN: u64 = 64;

/// File-level section kinds (TIDX design §2). Each kind appears at most
/// once in the first version.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SectionKind {
    VectorConfig,
    FileManifest,
    Centroids,
    Transform,
    ScalarFieldDir,
    ScalarDicts,
    ClusterEquality,
    ClusterDirectory,
    ChunkDirectory,
    ClusterMinMax,
    ChunkMinMax,
    ScalarValues,
}

impl SectionKind {
    /// Every kind in on-disk code order, so `ALL[i].code() == i + 1`.
    pub const ALL: [Self; 12] = [
        Self::VectorConfig,
        Self::FileManifest,
        Self::Centroids,
        Self::Transform,
        Self::ScalarFieldDir,
        Self::ScalarDicts,
        Self::ClusterEquality,
        Self::ClusterDirectory,
        Self::ChunkDirectory,
        Self::ClusterMinMax,
        Self::ChunkMinMax,
        Self::ScalarValues,
    ];

    /// Static name for error messages.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::VectorConfig => "VectorConfig",
            Self::FileManifest => "FileManifest",
            Self::Centroids => "Centroids",
            Self::Transform => "Transform",
            Self::ScalarFieldDir => "ScalarFieldDir",
            Self::ScalarDicts => "ScalarDicts",
            Self::ClusterEquality => "ClusterEquality",
            Self::ClusterDirectory => "ClusterDirectory",
            Self::ChunkDirectory => "ChunkDirectory",
            Self::ClusterMinMax => "ClusterMinMax",
            Self::ChunkMinMax => "ChunkMinMax",
            Self::ScalarValues => "ScalarValues",
        }
    }

    /// The on-disk kind code.
    #[must_use]
    pub const fn code(self) -> u16 {
        match self {
            Self::VectorConfig => 1,
            Self::FileManifest => 2,
            Self::Centroids => 3,
            Self::Transform => 4,
            Self::ScalarFieldDir => 5,
            Self::ScalarDicts => 6,
            Self::ClusterEquality => 7,
            Self::ClusterDirectory => 8,
            Self::ChunkDirectory => 9,
            Self::ClusterMinMax => 10,
            Self::ChunkMinMax => 11,
            Self::ScalarValues => 12,
        }
    }

    /// Decode a kind code; unknown codes are reported for caller-level
    /// optional/required decisions.
    #[must_use]
    pub const fn from_code(code: u16) -> Option<Self> {
        match code {
            1 => Some(Self::VectorConfig),
            2 => Some(Self::FileManifest),
            3 => Some(Self::Centroids),
            4 => Some(Self::Transform),
            5 => Some(Self::ScalarFieldDir),
            6 => Some(Self::ScalarDicts),
            7 => Some(Self::ClusterEquality),
            8 => Some(Self::ClusterDirectory),
            9 => Some(Self::ChunkDirectory),
            10 => Some(Self::ClusterMinMax),
            11 => Some(Self::ChunkMinMax),
            12 => Some(Self::ScalarValues),
            _ => None,
        }
    }

    /// Sections a pure-vector segment must contain. The scalar sections
    /// (5–7) are deliberately absent: this release provides no scalar
    /// index, and a missing scalar component must disable scalar paths
    /// instead of masquerading as empty coverage.
    #[must_use]
    pub const fn is_required(self) -> bool {
        matches!(
            self,
            Self::VectorConfig
                | Self::FileManifest
                | Self::Centroids
                | Self::Transform
                | Self::ClusterDirectory
                | Self::ChunkDirectory
        )
    }
}

/// Chunk sub-section kinds (TIDX design §4.4). A distinct numbering space
/// from [`SectionKind`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SubsectionKind {
    LocalScalarIndex,
    Codes,
    Bias,
    Multiplier,
    Locators,
    LocalMinMax,
    ScalarValues,
}

impl SubsectionKind {
    /// The on-disk kind code.
    #[must_use]
    pub const fn code(self) -> u16 {
        match self {
            Self::LocalScalarIndex => 1,
            Self::Codes => 2,
            Self::Bias => 3,
            Self::Multiplier => 4,
            Self::Locators => 5,
            Self::LocalMinMax => 6,
            Self::ScalarValues => 7,
        }
    }

    /// Decode a kind code.
    #[must_use]
    pub const fn from_code(code: u16) -> Option<Self> {
        match code {
            1 => Some(Self::LocalScalarIndex),
            2 => Some(Self::Codes),
            3 => Some(Self::Bias),
            4 => Some(Self::Multiplier),
            5 => Some(Self::Locators),
            6 => Some(Self::LocalMinMax),
            7 => Some(Self::ScalarValues),
            _ => None,
        }
    }
}

/// The sub-sections a first-version pure-vector chunk contains, in
/// canonical write order.
pub const VECTOR_SUBSECTIONS: [SubsectionKind; 4] = [
    SubsectionKind::Codes,
    SubsectionKind::Bias,
    SubsectionKind::Multiplier,
    SubsectionKind::Locators,
];

/// A checked `u64 -> usize` conversion for byte sizes already bounded by
/// validation; truncating `as` casts are not allowed in this crate.
pub(crate) fn to_usize(value: u64, what: &'static str) -> Result<usize, TidxError> {
    usize::try_from(value).map_err(|_| TidxError::Overflow(what))
}

/// `align_up` with overflow checking.
pub(crate) fn align_up(value: u64, alignment: u64) -> Option<u64> {
    debug_assert!(alignment.is_power_of_two());
    let mask = alignment - 1;
    value.checked_add(mask).map(|rounded| rounded & !mask)
}

/// Format-level failures shared by the writer and the reader.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum TidxError {
    #[error("TIDX object is truncated: {0}")]
    Truncated(String),
    #[error("TIDX magic mismatch")]
    BadMagic,
    #[error("unsupported TIDX format major version {found_major}")]
    UnsupportedFormatVersion { found_major: u16 },
    #[error("unsupported required component kind {kind} version {version}")]
    UnsupportedComponent { kind: u32, version: u16 },
    #[error("unsupported codec {codec}")]
    UnsupportedCodec { codec: u16 },
    #[error("unsupported TIDX feature: {0}")]
    UnsupportedFeature(String),
    #[error("TIDX structure violation: {0}")]
    Corrupt(String),
    #[error("TIDX arithmetic overflow: {0}")]
    Overflow(&'static str),
    #[error("TIDX resource limit exceeded: {0}")]
    Limit(String),
    #[error("TIDX identity mismatch: expected {expected}, found {found}")]
    IdentityMismatch { expected: String, found: String },
    #[error(
        "TIDX checksum mismatch in {location}: stored {stored:#010x}, computed {computed:#010x}"
    )]
    Checksum {
        location: &'static str,
        stored: u32,
        computed: u32,
    },
    /// The sink rejected a write; `kind` and `message` come straight from
    /// the underlying [`std::io::Error`]. Poisoned-writer refusals use
    /// `ErrorKind::Other`, because no new I/O is attempted.
    #[error("TIDX sink I/O error: {message}")]
    Io {
        kind: std::io::ErrorKind,
        message: String,
    },
    #[error(transparent)]
    UnknownCode(#[from] config::UnknownCode),
}

impl From<std::io::Error> for TidxError {
    fn from(err: std::io::Error) -> Self {
        Self::Io {
            kind: err.kind(),
            message: err.to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn align_up_checks_overflow_and_rounds() {
        assert_eq!(align_up(0, 4096), Some(0));
        assert_eq!(align_up(1, 4096), Some(4096));
        assert_eq!(align_up(4096, 4096), Some(4096));
        assert_eq!(align_up(4097, 4096), Some(8192));
        assert_eq!(align_up(u64::MAX, 4096), None);
        assert_eq!(align_up(u64::MAX - 3, 4096), None);
    }

    /// The on-disk kind codes are frozen. A consistent renumbering of both
    /// `code` and `from_code` would still round-trip, so the numbers are
    /// spelled out here instead of derived from the enum.
    #[test]
    fn section_kind_codes_are_frozen() {
        let expected = [
            (SectionKind::VectorConfig, 1_u16),
            (SectionKind::FileManifest, 2),
            (SectionKind::Centroids, 3),
            (SectionKind::Transform, 4),
            (SectionKind::ScalarFieldDir, 5),
            (SectionKind::ScalarDicts, 6),
            (SectionKind::ClusterEquality, 7),
            (SectionKind::ClusterDirectory, 8),
            (SectionKind::ChunkDirectory, 9),
            (SectionKind::ClusterMinMax, 10),
            (SectionKind::ChunkMinMax, 11),
            (SectionKind::ScalarValues, 12),
        ];
        for (kind, code) in expected {
            assert_eq!(kind.code(), code, "{kind:?}");
            assert_eq!(SectionKind::from_code(code), Some(kind), "code {code}");
        }
        assert_eq!(SectionKind::ALL, expected.map(|(kind, _)| kind));
        assert!(SectionKind::from_code(0).is_none());
        assert!(SectionKind::from_code(13).is_none());
        // Required set of the pure-vector release.
        assert!(SectionKind::VectorConfig.is_required());
        assert!(SectionKind::ChunkDirectory.is_required());
        assert!(!SectionKind::ClusterEquality.is_required());
        assert!(!SectionKind::ScalarDicts.is_required());
    }

    /// Sub-section codes live in their own numbering space and are frozen
    /// for the same reason.
    #[test]
    fn subsection_kind_codes_are_frozen() {
        let expected = [
            (SubsectionKind::LocalScalarIndex, 1_u16),
            (SubsectionKind::Codes, 2),
            (SubsectionKind::Bias, 3),
            (SubsectionKind::Multiplier, 4),
            (SubsectionKind::Locators, 5),
            (SubsectionKind::LocalMinMax, 6),
            (SubsectionKind::ScalarValues, 7),
        ];
        for (kind, code) in expected {
            assert_eq!(kind.code(), code, "{kind:?}");
            assert_eq!(SubsectionKind::from_code(code), Some(kind), "code {code}");
        }
        assert!(SubsectionKind::from_code(8).is_none());
    }
}
