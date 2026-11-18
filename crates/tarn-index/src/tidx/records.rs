//! Byte-level codecs for the fixed structures of a pure-vector `.tidx`:
//! `VectorConfig`, `FileManifest`, the cluster and chunk directories, and
//! the chunk payload with its fixed-width parts.
//!
//! Every codec validates before it allocates: declared counts feed
//! `checked` arithmetic against the caller's limits, and nothing is
//! interpreted from Rust struct memory — all fields go through explicit
//! little-endian conversions. These encodings are frozen by the tests in
//! `tests/tidx_format.rs`; changing them means a new version.

use crate::config::{
    CodeLayout, FactorCodec, LocatorCodec, Metric, Normalization, QuantizerKind, RefineEncoding,
    TransformKind, ZeroVectorPolicy,
};
use crate::identity::{
    ChunkId, GlobalClusterId, LocalClusterId, LocalFileId, PhysicalRowOffset, TrainingId,
};
use crate::plan::{BITS_PER_DIM, refine_code_len_bytes};
use crate::routing::ClusterRouting;

use super::{
    CHUNK_HEADER_LEN, SUBSECTION_ENTRY_LEN, SubsectionKind, TidxError, VECTOR_SUBSECTIONS,
};

/// One source file in the segment's local `FileManifest`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ManifestFile {
    /// Canonical URI or source-internal key.
    pub uri: String,
    /// Immutable content identity; size alone is never identity.
    pub object_identity: String,
    /// File length in bytes.
    pub byte_len: u64,
    /// Physical row count. The `FILE_U32_ROW_U32` locator codec addresses
    /// rows below `2^32`; anything larger must fall back to scan and
    /// cannot appear here.
    pub physical_row_count: u64,
    /// Sequence number for position-delete application.
    pub sequence_number: i64,
}

/// The `VectorConfig` section (kind 1, version 1): the physical decoding
/// parameters of this segment. The generation and segment identities live
/// in the footer header, not here.
///
/// # Frozen byte layout (72 bytes, little-endian)
///
/// ```text
///   0  training_id u8[16]
///  16  vector_field_id i32
///  20  dimension u32
///  24  metric u8                     // config::Metric
///  25  normalization u8              // config::Normalization
///  26  zero_vector_policy u8         // config::ZeroVectorPolicy
///  27  quantizer_kind u8             // 0 = RaBitQ 1-bit coarse
///  28  quantizer_version u16         // 1
///  30  code_layout u8                // 0 = ROW_MAJOR_LSB
///  31  bits_per_dim u8               // 1 (the coarse code width)
///  32  code_layout_version u16       // 1
///  34  factor_codec u16              // 0 = F32_BIAS_MULTIPLIER_SOA
///  36  locator_codec u16             // 0 = FILE_U32_ROW_U32
///  38  transform_kind u8             // config::TransformKind
///  39  refine_encoding u8            // 1 = SQ8 residual + per-vector scale
///  40  transform_version u16         // 1
///  42  reserved_1 u16 = 0
///  44  global_num_clusters u32       // frozen K
///  48  num_segments u32              // frozen S
///  52  segment_ordinal u32
///  56  num_clusters u32              // local count = end(j) - start(j)
///  60  reserved_2 u32 = 0
///  64  total_vectors u64
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VectorConfig {
    pub training_id: TrainingId,
    pub vector_field_id: i32,
    pub dimension: u32,
    pub metric: Metric,
    pub normalization: Normalization,
    pub zero_vector_policy: ZeroVectorPolicy,
    pub transform_kind: TransformKind,
    /// Frozen `K` and `S`.
    pub routing: ClusterRouting,
    pub segment_ordinal: u32,
    /// Local cluster count including empty clusters.
    pub num_clusters: u32,
    /// Rows encoded in this segment (sum of cluster vector counts).
    pub total_vectors: u64,
}

impl VectorConfig {
    /// The section's payload length.
    pub const PAYLOAD_LEN: u64 = 72;
    /// Quantizer/layout/transform versions this release reads.
    pub const VERSION: u16 = 1;

    /// Serialize in the frozen layout.
    #[must_use]
    /// # Panics
    /// Never: the payload length is a format constant well below any
    /// address space.
    pub fn encode(&self) -> Vec<u8> {
        #[allow(clippy::cast_possible_truncation)] // fixed 72-byte constant
        let mut out = Vec::with_capacity(Self::PAYLOAD_LEN as usize);
        out.extend_from_slice(&self.training_id.as_bytes());
        out.extend_from_slice(&self.vector_field_id.to_le_bytes());
        out.extend_from_slice(&self.dimension.to_le_bytes());
        out.push(self.metric.code());
        out.push(self.normalization.code());
        out.push(self.zero_vector_policy.code());
        out.push(QuantizerKind::RaBitQ1.code());
        out.extend_from_slice(&Self::VERSION.to_le_bytes());
        out.push(CodeLayout::RowMajorLsb.code());
        out.push(BITS_PER_DIM);
        out.extend_from_slice(&Self::VERSION.to_le_bytes());
        out.extend_from_slice(&FactorCodec::F32BiasMultiplierSoa.code().to_le_bytes());
        out.extend_from_slice(&LocatorCodec::FileU32RowU32.code().to_le_bytes());
        out.push(self.transform_kind.code());
        out.push(RefineEncoding::Sq8ResidualScale.code());
        out.extend_from_slice(&Self::VERSION.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&self.routing.num_clusters().to_le_bytes());
        out.extend_from_slice(&self.routing.num_segments().to_le_bytes());
        out.extend_from_slice(&self.segment_ordinal.to_le_bytes());
        out.extend_from_slice(&self.num_clusters.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&self.total_vectors.to_le_bytes());
        debug_assert_eq!(out.len() as u64, Self::PAYLOAD_LEN);
        out
    }

    /// Decode and validate a `VectorConfig` payload.
    ///
    /// # Panics
    /// Never: every internal `expect` is guarded by the exact-length
    /// check at the top.
    ///
    /// # Errors
    /// Length mismatch, reserved bytes, unknown codes, unsupported
    /// versions, and inconsistent routing arithmetic: the local cluster
    /// count must equal this ordinal's interval length, and a segment
    /// object exists only for a non-empty partition, so `total_vectors >= 1`.
    pub fn decode(bytes: &[u8]) -> Result<Self, TidxError> {
        if u64::try_from(bytes.len()).map_err(|_| TidxError::Overflow("payload length"))?
            != Self::PAYLOAD_LEN
        {
            return Err(TidxError::Corrupt(format!(
                "VectorConfig payload must be {} bytes, found {}",
                Self::PAYLOAD_LEN,
                bytes.len()
            )));
        }
        let u32_at = |offset: usize| {
            u32::from_le_bytes(
                bytes[offset..offset + 4]
                    .try_into()
                    .expect("bounds checked"),
            )
        };
        let u16_at = |offset: usize| {
            u16::from_le_bytes(
                bytes[offset..offset + 2]
                    .try_into()
                    .expect("bounds checked"),
            )
        };
        if u16_at(42) != 0 || u32_at(60) != 0 {
            return Err(TidxError::Corrupt(
                "VectorConfig reserved fields are not zero".to_owned(),
            ));
        }
        if bytes[31] != BITS_PER_DIM {
            return Err(TidxError::Corrupt("bits_per_dim is fixed to 1".to_owned()));
        }
        if RefineEncoding::from_code(bytes[39])? != RefineEncoding::Sq8ResidualScale {
            return Err(TidxError::Corrupt(
                "refine_encoding is fixed to sq8_residual_scale".to_owned(),
            ));
        }
        decode_component_codes(bytes, &u16_at)?;
        let metric = Metric::from_code(bytes[24])?;
        let normalization = Normalization::from_code(bytes[25])?;
        if metric == Metric::SquaredL2 && normalization != Normalization::None {
            return Err(TidxError::Corrupt(
                "squared L2 requires normalization none".to_owned(),
            ));
        }
        let dimension = u32_at(20);
        if dimension == 0 {
            return Err(TidxError::Corrupt("dimension must be positive".to_owned()));
        }
        let routing = ClusterRouting::new(u32_at(44), u32_at(48))
            .map_err(|_| TidxError::Corrupt("routing must satisfy 1 <= S <= K".to_owned()))?;
        let segment_ordinal = u32_at(52);
        if segment_ordinal >= routing.num_segments() {
            return Err(TidxError::Corrupt(
                "segment_ordinal outside [0, S)".to_owned(),
            ));
        }
        let num_clusters = u32_at(56);
        if num_clusters != routing.interval_len(segment_ordinal) {
            return Err(TidxError::Corrupt(
                "local num_clusters does not match the routing interval".to_owned(),
            ));
        }
        let total_vectors = u64::from_le_bytes(bytes[64..72].try_into().expect("bounds checked"));
        if total_vectors == 0 {
            return Err(TidxError::Corrupt(
                "an existing segment always holds vectors".to_owned(),
            ));
        }
        Ok(Self {
            training_id: TrainingId::from_bytes(bytes[0..16].try_into().expect("bounds checked")),
            vector_field_id: i32::from_le_bytes(bytes[16..20].try_into().expect("bounds checked")),
            dimension,
            metric,
            normalization,
            zero_vector_policy: ZeroVectorPolicy::from_code(bytes[26])?,
            transform_kind: TransformKind::from_code(bytes[38])?,
            routing,
            segment_ordinal,
            num_clusters,
            total_vectors,
        })
    }
}

/// Decode and check `VectorConfig`'s fixed component codes and versions.
fn decode_component_codes(bytes: &[u8], u16_at: &impl Fn(usize) -> u16) -> Result<(), TidxError> {
    QuantizerKind::from_code(bytes[27])?;
    CodeLayout::from_code(bytes[30])?;
    FactorCodec::from_code(u16_at(34))?;
    LocatorCodec::from_code(u16_at(36))?;
    // Component versions at their fixed offsets; the kind code beside each
    // version travels in the error, so no per-component label is needed.
    for offset in [28, 32, 40] {
        if u16_at(offset) != VectorConfig::VERSION {
            return Err(TidxError::UnsupportedComponent {
                kind: u32::from(u16_at(offset)),
                version: u16_at(offset),
            });
        }
    }
    Ok(())
}

/// `FileManifest` section (kind 2, version 1): the segment-local
/// `file_id -> source file` table. `file_id` is the entry index.
///
/// # Frozen byte layout (little-endian)
///
/// ```text
///   0  file_count u32
///   4  reserved u32 = 0
///   8  entries, each:
///        uri_len u32
///        uri UTF-8 bytes
///        object_identity_len u32
///        object_identity UTF-8 bytes
///        byte_len u64
///        physical_row_count u64
///        sequence_number i64
/// ```
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FileManifest {
    pub files: Vec<ManifestFile>,
}

impl FileManifest {
    pub const VERSION: u16 = 1;

    /// Serialize the table.
    ///
    /// # Errors
    /// Overflow while sizing variable-length fields.
    pub fn encode(&self) -> Result<Vec<u8>, TidxError> {
        let count = u32::try_from(self.files.len())
            .map_err(|_| TidxError::Overflow("file_count exceeds u32"))?;
        let mut out = Vec::new();
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        for file in &self.files {
            let uri = file.uri.as_bytes();
            let uri_len = u32::try_from(uri.len())
                .map_err(|_| TidxError::Overflow("uri length exceeds u32"))?;
            let identity = file.object_identity.as_bytes();
            let identity_len = u32::try_from(identity.len())
                .map_err(|_| TidxError::Overflow("identity length exceeds u32"))?;
            out.extend_from_slice(&uri_len.to_le_bytes());
            out.extend_from_slice(uri);
            out.extend_from_slice(&identity_len.to_le_bytes());
            out.extend_from_slice(identity);
            out.extend_from_slice(&file.byte_len.to_le_bytes());
            out.extend_from_slice(&file.physical_row_count.to_le_bytes());
            out.extend_from_slice(&file.sequence_number.to_le_bytes());
        }
        Ok(out)
    }

    /// Decode and validate the table against resource limits.
    ///
    /// # Panics
    /// Never: every internal `expect` is guarded by the preceding length
    /// checks.
    ///
    /// # Errors
    /// Truncation, non-UTF-8 strings, row counts beyond the locator
    /// codec's `2^32` physical-row bound, or trailing bytes.
    pub fn decode(bytes: &[u8], max_files: u32, max_string_bytes: u64) -> Result<Self, TidxError> {
        if bytes.len() < 8 {
            return Err(TidxError::Truncated("FileManifest header".to_owned()));
        }
        if bytes[4..8] != [0; 4] {
            return Err(TidxError::Corrupt(
                "FileManifest reserved field is not zero".to_owned(),
            ));
        }
        let count = u32::from_le_bytes(bytes[0..4].try_into().expect("bounds checked"));
        if count > max_files {
            return Err(TidxError::Limit(format!(
                "FileManifest declares {count} files above the {max_files} limit"
            )));
        }
        let mut files = Vec::with_capacity(count as usize);
        let mut cursor = 8usize;
        for _ in 0..count {
            let (file, next) = decode_manifest_entry(bytes, cursor, max_string_bytes)?;
            files.push(file);
            cursor = next;
        }
        if cursor != bytes.len() {
            return Err(TidxError::Corrupt(
                "FileManifest has trailing bytes".to_owned(),
            ));
        }
        Ok(Self { files })
    }
}

/// Decode one `FileManifest` entry starting at `cursor`; returns the file
/// and the offset just past the entry.
///
/// # Panics
/// Never: the entry bounds are checked before any fixed-offset slice.
///
/// # Errors
/// Truncation, non-UTF-8 strings, string budget, or a row count beyond
/// the locator codec's `2^32` bound.
#[allow(clippy::too_many_lines)] // one variable-width entry, parsed once
fn decode_manifest_entry(
    bytes: &[u8],
    cursor: usize,
    max_string_bytes: u64,
) -> Result<(ManifestFile, usize), TidxError> {
    let read_u32 = |cursor: usize| -> Result<u32, TidxError> {
        bytes
            .get(cursor..cursor + 4)
            .and_then(|chunk| chunk.try_into().ok())
            .map(u32::from_le_bytes)
            .ok_or_else(|| TidxError::Truncated("FileManifest entry".to_owned()))
    };
    let read_u64 = |cursor: usize| -> Result<u64, TidxError> {
        bytes
            .get(cursor..cursor + 8)
            .and_then(|chunk| chunk.try_into().ok())
            .map(u64::from_le_bytes)
            .ok_or_else(|| TidxError::Truncated("FileManifest entry".to_owned()))
    };
    let uri_len =
        usize::try_from(read_u32(cursor)?).map_err(|_| TidxError::Overflow("string length"))?;
    let uri_start = cursor
        .checked_add(4)
        .ok_or(TidxError::Overflow("entry offset"))?;
    let uri_end = uri_start
        .checked_add(uri_len)
        .ok_or(TidxError::Overflow("uri end"))?;
    let identity_len =
        usize::try_from(read_u32(uri_end)?).map_err(|_| TidxError::Overflow("string length"))?;
    let identity_start = uri_end
        .checked_add(4)
        .ok_or(TidxError::Overflow("entry offset"))?;
    let identity_end = identity_start
        .checked_add(identity_len)
        .ok_or(TidxError::Overflow("identity end"))?;
    let strings = uri_len
        .checked_add(identity_len)
        .ok_or(TidxError::Overflow("string lengths"))?;
    if u64::try_from(strings).map_err(|_| TidxError::Overflow("string lengths"))? > max_string_bytes
    {
        return Err(TidxError::Limit(
            "FileManifest strings exceed max_string_bytes".to_owned(),
        ));
    }
    let end = identity_end
        .checked_add(24)
        .ok_or(TidxError::Overflow("entry end"))?;
    if end > bytes.len() {
        return Err(TidxError::Truncated("FileManifest entry".to_owned()));
    }
    let uri = std::str::from_utf8(&bytes[uri_start..uri_end])
        .map_err(|_| TidxError::Corrupt("manifest uri is not UTF-8".to_owned()))?
        .to_owned();
    let object_identity = std::str::from_utf8(&bytes[identity_start..identity_end])
        .map_err(|_| TidxError::Corrupt("manifest object identity is not UTF-8".to_owned()))?
        .to_owned();
    let numbers = identity_end;
    let byte_len = read_u64(numbers)?;
    let physical_row_count = read_u64(numbers + 8)?;
    if physical_row_count > u64::from(u32::MAX) {
        return Err(TidxError::UnsupportedFeature(format!(
            "source file {uri:?} declares {physical_row_count} physical rows; the \
             FILE_U32_ROW_U32 locator codec addresses fewer than 2^32, so the file \
             must fall back to scan instead of being referenced here"
        )));
    }
    let sequence_number = i64::from_le_bytes(
        bytes[numbers + 16..numbers + 24]
            .try_into()
            .expect("bounds checked"),
    );
    Ok((
        ManifestFile {
            uri,
            object_identity,
            byte_len,
            physical_row_count,
            sequence_number,
        },
        end,
    ))
}

/// One `ClusterDirectory` entry (kind 3, version 1), 24 bytes.
///
/// ```text
///   0  global_cluster_id u32
///   4  first_chunk_id u32
///   8  chunk_count u32
///  12  reserved u32 = 0
///  16  vector_count u64
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ClusterDirEntry {
    pub global_cluster_id: GlobalClusterId,
    pub first_chunk_id: ChunkId,
    pub chunk_count: u32,
    pub vector_count: u64,
}

impl ClusterDirEntry {
    pub const ENTRY_LEN: u64 = 24;
    pub const VERSION: u16 = 1;
    /// The canonical zero entry of an empty local cluster.
    pub const EMPTY: Self = Self {
        global_cluster_id: GlobalClusterId::new(0),
        first_chunk_id: ChunkId::new(0),
        chunk_count: 0,
        vector_count: 0,
    };

    /// Encode the whole directory: a `u32` count, a reserved `u32`, then
    /// the entries.
    ///
    /// # Errors
    /// Entry count beyond `u32`.
    ///
    /// # Panics
    /// Never.
    pub fn encode_all(entries: &[Self]) -> Result<Vec<u8>, TidxError> {
        let count = u32::try_from(entries.len())
            .map_err(|_| TidxError::Overflow("cluster count exceeds u32"))?;
        let mut out = Vec::with_capacity(entries.len() * 24 + 8);
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        for entry in entries {
            out.extend_from_slice(&entry.encode());
        }
        Ok(out)
    }

    /// Encode one entry.
    #[must_use]
    pub fn encode(&self) -> [u8; 24] {
        let mut out = [0u8; 24];
        out[0..4].copy_from_slice(&self.global_cluster_id.get().to_le_bytes());
        out[4..8].copy_from_slice(&self.first_chunk_id.get().to_le_bytes());
        out[8..12].copy_from_slice(&self.chunk_count.to_le_bytes());
        out[16..24].copy_from_slice(&self.vector_count.to_le_bytes());
        out
    }

    /// Decode the directory; `expected_count` must match the declared
    /// count and the payload must end exactly there.
    ///
    /// # Panics
    /// Never: every internal `expect` is guarded by the length equation.
    ///
    /// # Errors
    /// Truncation, reserved bytes, count mismatches, trailing bytes.
    pub fn decode_all(bytes: &[u8], expected_count: u32) -> Result<Vec<Self>, TidxError> {
        if bytes.len() < 8 {
            return Err(TidxError::Truncated("ClusterDirectory header".to_owned()));
        }
        let count = u32::from_le_bytes(bytes[0..4].try_into().expect("bounds checked"));
        if bytes[4..8] != [0; 4] {
            return Err(TidxError::Corrupt(
                "ClusterDirectory reserved field is not zero".to_owned(),
            ));
        }
        if count != expected_count {
            return Err(TidxError::Corrupt(format!(
                "ClusterDirectory declares {count} entries, expected {expected_count}"
            )));
        }
        let count_len = usize::try_from(u64::from(count))
            .map_err(|_| TidxError::Overflow("cluster count"))?
            .checked_mul(24)
            .ok_or(TidxError::Overflow("directory size"))?;
        let body = 8usize
            .checked_add(count_len)
            .ok_or(TidxError::Overflow("directory size"))?;
        if bytes.len() != body {
            return Err(TidxError::Corrupt(
                "ClusterDirectory length does not match its count".to_owned(),
            ));
        }
        let mut entries = Vec::with_capacity(count as usize);
        for index in 0..count as usize {
            let base = 8 + index * 24;
            if bytes[base + 12..base + 16] != [0; 4] {
                return Err(TidxError::Corrupt(
                    "ClusterDirectory reserved field is not zero".to_owned(),
                ));
            }
            entries.push(Self {
                global_cluster_id: GlobalClusterId::new(u32::from_le_bytes(
                    bytes[base..base + 4].try_into().expect("bounds checked"),
                )),
                first_chunk_id: ChunkId::new(u32::from_le_bytes(
                    bytes[base + 4..base + 8]
                        .try_into()
                        .expect("bounds checked"),
                )),
                chunk_count: u32::from_le_bytes(
                    bytes[base + 8..base + 12]
                        .try_into()
                        .expect("bounds checked"),
                ),
                vector_count: u64::from_le_bytes(
                    bytes[base + 16..base + 24]
                        .try_into()
                        .expect("bounds checked"),
                ),
            });
        }
        Ok(entries)
    }
}

/// One `ChunkDirectory` entry (kind 4, version 2), 64 bytes.
///
/// The coarse payload block keeps the version-1 fields; the refine block is
/// a second 4096-aligned extent per chunk holding the signed SQ8 codes
/// and the per-vector refine scales (its length is derived from the row
/// count and dimension, never stored). The refine block directly follows
/// the coarse block's alignment padding.
///
/// ```text
///   0  chunk_id u32
///   4  cluster_id u32
///   8  cluster_row_start u64
///  16  row_count u32
///  20  chunk_version u16 = 2
///  22  flags u16 = 0
///  24  offset u64                 // file-absolute, 4096-aligned
///  32  payload_len u64
///  40  stored_len u64             // align_up(payload_len, 4096)
///  48  payload_crc32c u32
///  52  refine_offset u64            // file-absolute, 4096-aligned
///  60  refine_crc32c u32            // over refine_region_len bytes
/// ```
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ChunkDirEntry {
    pub chunk_id: ChunkId,
    pub cluster_id: LocalClusterId,
    pub cluster_row_start: u64,
    pub row_count: u32,
    pub offset: u64,
    pub payload_len: u64,
    pub stored_len: u64,
    pub payload_crc32c: u32,
    pub refine_offset: u64,
    pub refine_crc32c: u32,
}

impl ChunkDirEntry {
    pub const ENTRY_LEN: u64 = 64;
    pub const VERSION: u16 = 2;

    /// Encode the whole directory: a `u32` count, a reserved `u32`, then
    /// the entries.
    ///
    /// # Errors
    /// Chunk count beyond `u32`.
    pub fn encode_all(entries: &[Self]) -> Result<Vec<u8>, TidxError> {
        let count = u32::try_from(entries.len())
            .map_err(|_| TidxError::Overflow("chunk count exceeds u32"))?;
        let mut out = Vec::with_capacity(entries.len() * 64 + 8);
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        for entry in entries {
            out.extend_from_slice(&entry.encode());
        }
        Ok(out)
    }

    /// Encode one entry.
    #[must_use]
    pub fn encode(&self) -> [u8; 64] {
        let mut out = [0u8; 64];
        out[0..4].copy_from_slice(&self.chunk_id.get().to_le_bytes());
        out[4..8].copy_from_slice(&self.cluster_id.get().to_le_bytes());
        out[8..16].copy_from_slice(&self.cluster_row_start.to_le_bytes());
        out[16..20].copy_from_slice(&self.row_count.to_le_bytes());
        out[20..22].copy_from_slice(&Self::VERSION.to_le_bytes());
        out[22..24].copy_from_slice(&0u16.to_le_bytes());
        out[24..32].copy_from_slice(&self.offset.to_le_bytes());
        out[32..40].copy_from_slice(&self.payload_len.to_le_bytes());
        out[40..48].copy_from_slice(&self.stored_len.to_le_bytes());
        out[48..52].copy_from_slice(&self.payload_crc32c.to_le_bytes());
        out[52..60].copy_from_slice(&self.refine_offset.to_le_bytes());
        out[60..64].copy_from_slice(&self.refine_crc32c.to_le_bytes());
        out
    }

    /// Decode the directory with the declared chunk count.
    ///
    /// # Panics
    /// Never: every internal `expect` is guarded by the length equation.
    ///
    /// # Errors
    /// Truncation, reserved bytes, unknown chunk versions, flag bits,
    /// count mismatch, trailing bytes.
    #[allow(clippy::too_many_lines)] // one fixed field table, walked once
    pub fn decode_all(bytes: &[u8], expected_count: u32) -> Result<Vec<Self>, TidxError> {
        if bytes.len() < 8 {
            return Err(TidxError::Truncated("ChunkDirectory header".to_owned()));
        }
        let count = u32::from_le_bytes(bytes[0..4].try_into().expect("bounds checked"));
        if bytes[4..8] != [0; 4] {
            return Err(TidxError::Corrupt(
                "ChunkDirectory reserved field is not zero".to_owned(),
            ));
        }
        if count != expected_count {
            return Err(TidxError::Corrupt(format!(
                "ChunkDirectory declares {count} entries, expected {expected_count}"
            )));
        }
        let count_len = usize::try_from(u64::from(count))
            .map_err(|_| TidxError::Overflow("chunk count"))?
            .checked_mul(64)
            .ok_or(TidxError::Overflow("directory size"))?;
        let body = 8usize
            .checked_add(count_len)
            .ok_or(TidxError::Overflow("directory size"))?;
        if bytes.len() != body {
            return Err(TidxError::Corrupt(
                "ChunkDirectory length does not match its count".to_owned(),
            ));
        }
        let mut entries = Vec::with_capacity(count as usize);
        for index in 0..count as usize {
            let base = 8 + index * 64;
            let version = u16::from_le_bytes(
                bytes[base + 20..base + 22]
                    .try_into()
                    .expect("bounds checked"),
            );
            if version != Self::VERSION {
                return Err(TidxError::UnsupportedComponent {
                    kind: u32::from(super::SectionKind::ChunkDirectory.code()),
                    version,
                });
            }
            let flags = u16::from_le_bytes(
                bytes[base + 22..base + 24]
                    .try_into()
                    .expect("bounds checked"),
            );
            if flags != 0 {
                return Err(TidxError::Corrupt(
                    "ChunkDirectory entry flags are not zero".to_owned(),
                ));
            }
            entries.push(Self {
                chunk_id: ChunkId::new(u32::from_le_bytes(
                    bytes[base..base + 4].try_into().expect("bounds checked"),
                )),
                cluster_id: LocalClusterId::new(u32::from_le_bytes(
                    bytes[base + 4..base + 8]
                        .try_into()
                        .expect("bounds checked"),
                )),
                cluster_row_start: u64::from_le_bytes(
                    bytes[base + 8..base + 16]
                        .try_into()
                        .expect("bounds checked"),
                ),
                row_count: u32::from_le_bytes(
                    bytes[base + 16..base + 20]
                        .try_into()
                        .expect("bounds checked"),
                ),
                offset: u64::from_le_bytes(
                    bytes[base + 24..base + 32]
                        .try_into()
                        .expect("bounds checked"),
                ),
                payload_len: u64::from_le_bytes(
                    bytes[base + 32..base + 40]
                        .try_into()
                        .expect("bounds checked"),
                ),
                stored_len: u64::from_le_bytes(
                    bytes[base + 40..base + 48]
                        .try_into()
                        .expect("bounds checked"),
                ),
                payload_crc32c: u32::from_le_bytes(
                    bytes[base + 48..base + 52]
                        .try_into()
                        .expect("bounds checked"),
                ),
                refine_offset: u64::from_le_bytes(
                    bytes[base + 52..base + 60]
                        .try_into()
                        .expect("bounds checked"),
                ),
                refine_crc32c: u32::from_le_bytes(
                    bytes[base + 60..base + 64]
                        .try_into()
                        .expect("bounds checked"),
                ),
            });
        }
        Ok(entries)
    }
}

/// A validated sub-section's layout within one chunk payload.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct SubsectionLayout {
    pub offset: u64,
    pub length: u64,
    pub item_count: u32,
}

impl SubsectionLayout {
    /// Pre-slot filler replaced by [`parse_subsection_directory`]-style
    /// validation before use.
    pub(crate) const PLACEHOLDER: Self = Self {
        offset: 0,
        length: 0,
        item_count: 0,
    };
}

/// One encoded row as the writer accepts it.
#[derive(Clone, Debug, PartialEq)]
pub struct ChunkRowSpec {
    /// LSB-first sign bytes, `ceil(D/8)` long, tail bits clear.
    pub code: Vec<u8>,
    pub bias: f32,
    pub multiplier: f32,
    /// Signed SQ8 refine codes, exactly `D` bytes. All zero exactly when
    /// `multiplier` and `refine_scale` are zero.
    pub refine_code: Vec<u8>,
    pub refine_scale: f32,
    /// Segment-local `FileManifest` index.
    pub file_id: LocalFileId,
    pub physical_row_offset: PhysicalRowOffset,
}

impl ChunkRowSpec {
    /// Borrow this row for validation.
    #[must_use]
    pub fn row_ref(&self) -> ChunkRowRef<'_> {
        ChunkRowRef {
            code: &self.code,
            bias: self.bias,
            multiplier: self.multiplier,
            file_id: self.file_id,
            physical_row_offset: self.physical_row_offset,
        }
    }

    /// Borrow this row's refine block fields for validation.
    #[must_use]
    pub fn refine_ref(&self) -> RefineRowRef<'_> {
        RefineRowRef {
            refine_code: &self.refine_code,
            refine_scale: self.refine_scale,
        }
    }
}

/// One row borrowed from a payload or an owned spec: what the row
/// invariant checks actually read.
#[derive(Clone, Copy, Debug)]
pub struct ChunkRowRef<'a> {
    pub code: &'a [u8],
    pub bias: f32,
    pub multiplier: f32,
    pub file_id: LocalFileId,
    pub physical_row_offset: PhysicalRowOffset,
}

/// One row's refine block fields, borrowed from a refine region or an owned
/// spec.
#[derive(Clone, Copy, Debug)]
pub struct RefineRowRef<'a> {
    pub refine_code: &'a [u8],
    pub refine_scale: f32,
}

/// A parsed chunk's decoded rows.
#[derive(Clone, Debug, PartialEq)]
pub struct ChunkData {
    pub chunk_id: ChunkId,
    pub cluster_id: LocalClusterId,
    pub cluster_row_start: u64,
    pub row_count: u32,
    /// `row_count * code_len` row-major sign bytes.
    pub codes: Vec<u8>,
    pub bias: Vec<f32>,
    pub multiplier: Vec<f32>,
    /// `row_count * refine_code_len` row-major packed refine codes.
    pub refine_codes: Vec<u8>,
    /// One refine factor per row, zero marking an exactly-zero residual.
    pub refine_scales: Vec<f32>,
    /// `(file_id, physical_row_offset)` per row.
    pub locators: Vec<(LocalFileId, PhysicalRowOffset)>,
}

/// The computed sub-section layout of one chunk payload, all values in
/// `u64` checked arithmetic bounded by `payload_len`.
struct ChunkPlan {
    codes_offset: u64,
    bias_offset: u64,
    multiplier_offset: u64,
    locators_offset: u64,
    payload_len: u64,
}

/// Compute the chunk layout: each hot sub-section 64 B aligned relative
/// to the chunk start, after the fixed header and directory.
fn compute_chunk_layout(row_count: u32, dimension: u32) -> Result<ChunkPlan, TidxError> {
    let code_len =
        usize::try_from(dimension.div_ceil(8)).map_err(|_| TidxError::Overflow("code length"))?;
    let code_len = u64::try_from(code_len).map_err(|_| TidxError::Overflow("code length"))?;
    let n = u64::from(row_count);
    let codes_span = n
        .checked_mul(code_len)
        .ok_or(TidxError::Overflow("codes length"))?;
    let factors_len = n
        .checked_mul(4)
        .ok_or(TidxError::Overflow("factor length"))?;
    let locators_len = n
        .checked_mul(8)
        .ok_or(TidxError::Overflow("locator length"))?;
    let directory_end = CHUNK_HEADER_LEN + SUBSECTION_ENTRY_LEN * VECTOR_SUBSECTIONS.len() as u64;
    let codes_offset = super::align_up(directory_end, super::HOT_ALIGN)
        .ok_or(TidxError::Overflow("codes offset"))?;
    let bias_offset = super::align_up(codes_offset + codes_span, super::HOT_ALIGN)
        .ok_or(TidxError::Overflow("bias offset"))?;
    let multiplier_offset = super::align_up(bias_offset + factors_len, super::HOT_ALIGN)
        .ok_or(TidxError::Overflow("multiplier offset"))?;
    let locators_offset = super::align_up(multiplier_offset + factors_len, super::HOT_ALIGN)
        .ok_or(TidxError::Overflow("locators offset"))?;
    let payload_len = locators_offset
        .checked_add(locators_len)
        .ok_or(TidxError::Overflow("payload length"))?;
    Ok(ChunkPlan {
        codes_offset,
        bias_offset,
        multiplier_offset,
        locators_offset,
        payload_len,
    })
}

/// Compute one chunk's payload length from its row count and dimension
/// without allocating the payload: writers check resource limits against
/// this value before building the bytes, so an over-limit row set is a
/// recoverable rejection that consumes nothing.
///
/// # Errors
/// Overflow in the layout arithmetic, or a zero `row_count` (chunks
/// always hold at least one row).
pub fn chunk_payload_len(row_count: u32, dimension: u32) -> Result<u64, TidxError> {
    if row_count == 0 {
        return Err(TidxError::Corrupt(
            "chunks always hold at least one row".to_owned(),
        ));
    }
    Ok(compute_chunk_layout(row_count, dimension)?.payload_len)
}

/// One chunk's refine block length: `row_count * D` signed SQ8 refine codes
/// followed by `row_count` little-endian `f32` refine scales, packed tight
/// with no header. The block's own extent is
/// `align_up(refine_region_len, 4096)`; its CRC covers exactly this length.
///
/// # Errors
/// A zero `row_count` (chunks always hold at least one row).
#[must_use]
pub fn refine_region_len(row_count: u32, dimension: u32) -> u64 {
    let n = u64::from(row_count);
    n * refine_code_len_bytes(dimension) + n * 4
}

/// Build one chunk's refine block: the packed refine codes, then the refine
/// factors, both row-major, packed tight with no header. Row invariants
/// were validated by [`validate_row`] before this runs, so the lengths are
/// exact.
#[must_use]
pub fn build_refine_region(rows: &[ChunkRowSpec]) -> Vec<u8> {
    let mut out = Vec::new();
    for row in rows {
        out.extend_from_slice(&row.refine_code);
    }
    for row in rows {
        out.extend_from_slice(&row.refine_scale.to_le_bytes());
    }
    out
}

/// Build one chunk payload: the full 64-byte header (chunk id left as a
/// zero placeholder the writer patches), the sub-section directory and
/// the four vector sub-sections, each hot array 64 B aligned relative to
/// the chunk start. Internal padding belongs to the payload and
/// participates in its CRC.
///
/// Returns the payload and its row count.
///
/// # Panics
/// Never: the layout was computed with checked arithmetic bounded by the
/// payload length before the allocation.
///
/// # Errors
/// Overflow in the layout arithmetic, a `row_count` beyond `u32`, or an
/// empty row set.
pub fn build_chunk_payload(
    cluster_id: LocalClusterId,
    cluster_row_start: u64,
    rows: &[ChunkRowSpec],
    dimension: u32,
) -> Result<(Vec<u8>, u32), TidxError> {
    let row_count =
        u32::try_from(rows.len()).map_err(|_| TidxError::Overflow("row_count exceeds u32"))?;
    if row_count == 0 {
        return Err(TidxError::Corrupt(
            "chunks always hold at least one row".to_owned(),
        ));
    }
    let plan = compute_chunk_layout(row_count, dimension)?;
    let payload_len = super::to_usize(plan.payload_len, "payload length")?;
    let mut payload = vec![0u8; payload_len];
    write_chunk_header_fields(
        &mut payload,
        cluster_id,
        cluster_row_start,
        row_count,
        plan.payload_len,
    )?;
    place_subsection_entries(
        &mut payload,
        &plan,
        row_count,
        u64::try_from(
            usize::try_from(dimension.div_ceil(8))
                .map_err(|_| TidxError::Overflow("code length"))?,
        )
        .map_err(|_| TidxError::Overflow("code length"))?,
    )?;
    copy_chunk_rows(&mut payload, rows, dimension, &plan)?;
    Ok((payload, row_count))
}

/// Fill the fixed `ChunkHeader` fields except the chunk id, which the
/// writer patches in.
fn write_chunk_header_fields(
    payload: &mut [u8],
    cluster_id: LocalClusterId,
    cluster_row_start: u64,
    row_count: u32,
    payload_len: u64,
) -> Result<(), TidxError> {
    payload[0..4].copy_from_slice(&0u32.to_le_bytes());
    payload[4..8].copy_from_slice(&cluster_id.get().to_le_bytes());
    payload[8..12].copy_from_slice(&row_count.to_le_bytes());
    let subsection_count = u16::try_from(VECTOR_SUBSECTIONS.len())
        .map_err(|_| TidxError::Overflow("sub-section count"))?;
    payload[12..14].copy_from_slice(&subsection_count.to_le_bytes());
    payload[14..16].copy_from_slice(&1u16.to_le_bytes());
    payload[16..24].copy_from_slice(&cluster_row_start.to_le_bytes());
    payload[24..32].copy_from_slice(&payload_len.to_le_bytes());
    payload[32..36].copy_from_slice(
        &u32::try_from(CHUNK_HEADER_LEN)
            .map_err(|_| TidxError::Overflow("header length"))?
            .to_le_bytes(),
    );
    payload[36..38].copy_from_slice(
        &u16::try_from(SUBSECTION_ENTRY_LEN)
            .map_err(|_| TidxError::Overflow("entry size"))?
            .to_le_bytes(),
    );
    payload[38..40].copy_from_slice(
        &u16::try_from(CHUNK_HEADER_LEN)
            .map_err(|_| TidxError::Overflow("header length"))?
            .to_le_bytes(),
    );
    // 40..64 reserved zeros from the allocation.
    Ok(())
}

/// Lay out the four sub-section directory entries.
fn place_subsection_entries(
    payload: &mut [u8],
    plan: &ChunkPlan,
    row_count: u32,
    code_len: u64,
) -> Result<(), TidxError> {
    let n = u64::from(row_count);
    let codes_span = n
        .checked_mul(code_len)
        .ok_or(TidxError::Overflow("codes length"))?;
    let factors_len = n
        .checked_mul(4)
        .ok_or(TidxError::Overflow("factor length"))?;
    let locators_len = n
        .checked_mul(8)
        .ok_or(TidxError::Overflow("locator length"))?;
    let place = |payload: &mut [u8],
                 entry_index: usize,
                 kind: SubsectionKind,
                 offset: u64,
                 length: u64,
                 item_count: u32| {
        // entry_index < 4 and the entry size are format constants.
        #[allow(clippy::cast_possible_truncation)]
        let base = (CHUNK_HEADER_LEN + SUBSECTION_ENTRY_LEN * entry_index as u64) as usize;
        payload[base..base + 2].copy_from_slice(&kind.code().to_le_bytes());
        payload[base + 2..base + 4].copy_from_slice(&1u16.to_le_bytes());
        payload[base + 4..base + 8].copy_from_slice(&1u32.to_le_bytes()); // REQUIRED
        payload[base + 8..base + 16].copy_from_slice(&offset.to_le_bytes());
        payload[base + 16..base + 24].copy_from_slice(&length.to_le_bytes());
        payload[base + 24..base + 28].copy_from_slice(&item_count.to_le_bytes());
        payload[base + 28..base + 30].copy_from_slice(&0u16.to_le_bytes()); // codec NONE
        payload[base + 30] = 6; // alignment_log2 = 64 B
        payload[base + 31] = 0; // reserved
    };
    place(
        payload,
        0,
        SubsectionKind::Codes,
        plan.codes_offset,
        codes_span,
        row_count,
    );
    place(
        payload,
        1,
        SubsectionKind::Bias,
        plan.bias_offset,
        factors_len,
        row_count,
    );
    place(
        payload,
        2,
        SubsectionKind::Multiplier,
        plan.multiplier_offset,
        factors_len,
        row_count,
    );
    place(
        payload,
        3,
        SubsectionKind::Locators,
        plan.locators_offset,
        locators_len,
        row_count,
    );
    Ok(())
}

/// Copy the encoded rows into their sub-sections. The layout offsets were
/// checked against the payload length before the allocation, so the
/// per-row `usize` bases cannot overflow.
fn copy_chunk_rows(
    payload: &mut [u8],
    rows: &[ChunkRowSpec],
    dimension: u32,
    plan: &ChunkPlan,
) -> Result<(), TidxError> {
    let code_len = super::to_usize(u64::from(dimension.div_ceil(8)), "code length")?;
    let codes_off = super::to_usize(plan.codes_offset, "codes offset")?;
    let bias_off = super::to_usize(plan.bias_offset, "bias offset")?;
    let multiplier_off = super::to_usize(plan.multiplier_offset, "multiplier offset")?;
    let locators_off = super::to_usize(plan.locators_offset, "locators offset")?;
    for (index, row) in rows.iter().enumerate() {
        let codes_base = codes_off + index * code_len;
        payload[codes_base..codes_base + code_len].copy_from_slice(&row.code);
        let bias_base = bias_off + index * 4;
        payload[bias_base..bias_base + 4].copy_from_slice(&row.bias.to_le_bytes());
        let multiplier_base = multiplier_off + index * 4;
        payload[multiplier_base..multiplier_base + 4]
            .copy_from_slice(&row.multiplier.to_le_bytes());
        let locator_base = locators_off + index * 8;
        payload[locator_base..locator_base + 4].copy_from_slice(&row.file_id.get().to_le_bytes());
        payload[locator_base + 4..locator_base + 8]
            .copy_from_slice(&row.physical_row_offset.get().to_le_bytes());
    }
    Ok(())
}

/// Validate one row's `RaBitQ` encoding invariants. Shared by the writer
/// (accepting rows) and the reader (validating decoded chunks).
///
/// # Errors
/// Length, tail-bit, factor, metric and locator violations.
pub fn validate_row(
    row: ChunkRowRef<'_>,
    dimension: u32,
    metric: Metric,
    files: &[ManifestFile],
) -> Result<(), TidxError> {
    let code_len =
        usize::try_from(dimension.div_ceil(8)).map_err(|_| TidxError::Overflow("code length"))?;
    if row.code.len() != code_len {
        return Err(TidxError::Corrupt(format!(
            "row code must be {code_len} bytes, found {}",
            row.code.len()
        )));
    }
    if crate::bitset::code_tail_bits_set(row.code, u64::from(dimension % 8)) {
        return Err(TidxError::Corrupt(
            "row code tail bits must be clear".to_owned(),
        ));
    }
    if !row.bias.is_finite() {
        return Err(TidxError::Corrupt("row bias must be finite".to_owned()));
    }
    if !row.multiplier.is_finite() || row.multiplier < 0.0 {
        return Err(TidxError::Corrupt(
            "row multiplier must be finite and nonnegative".to_owned(),
        ));
    }
    if row.multiplier == 0.0 && row.code.iter().any(|&byte| byte != 0) {
        return Err(TidxError::Corrupt(
            "zero multiplier requires an exactly-zero residual".to_owned(),
        ));
    }
    if metric == Metric::SquaredL2 && row.bias < 0.0 {
        return Err(TidxError::Corrupt(
            "squared-L2 bias is a squared norm and cannot be negative".to_owned(),
        ));
    }
    let file_id = usize::try_from(row.file_id.get()).map_err(|_| TidxError::Overflow("file id"))?;
    let file = files.get(file_id).ok_or_else(|| {
        TidxError::Corrupt(format!(
            "row file_id {} exceeds the manifest",
            row.file_id.get()
        ))
    })?;
    if u64::from(row.physical_row_offset.get()) >= file.physical_row_count {
        return Err(TidxError::Corrupt(format!(
            "row physical offset {} exceeds file {}'s {} physical rows",
            row.physical_row_offset.get(),
            file.uri,
            file.physical_row_count
        )));
    }
    Ok(())
}

/// Validate one row's refine block invariants: exact length, a finite
/// nonnegative scale, and the zero-residual sentinel. The coarse↔refine
/// sentinel agreement is checked by [`validate_row_with_refine`], which
/// needs both blocks.
///
/// # Errors
/// Length, scale and sentinel violations.
pub fn validate_refine_row(refine: RefineRowRef<'_>, dimension: u32) -> Result<(), TidxError> {
    let refine_len = refine_code_len_bytes(dimension);
    let refine_len =
        usize::try_from(refine_len).map_err(|_| TidxError::Overflow("refine code length"))?;
    if refine.refine_code.len() != refine_len {
        return Err(TidxError::Corrupt(format!(
            "row refine code must be {refine_len} bytes, found {}",
            refine.refine_code.len()
        )));
    }
    if !refine.refine_scale.is_finite() || refine.refine_scale < 0.0 {
        return Err(TidxError::Corrupt(
            "row refine scale must be finite and nonnegative".to_owned(),
        ));
    }
    if refine.refine_scale == 0.0 && refine.refine_code.iter().any(|&byte| byte != 0) {
        return Err(TidxError::Corrupt(
            "zero refine scale requires an exactly-zero residual".to_owned(),
        ));
    }
    Ok(())
}

/// Validate one row's coarse and refine invariants together: everything in
/// [`validate_row`] and [`validate_refine_row`], plus the zero-residual
/// sentinels agreeing across both blocks.
///
/// # Errors
/// Any coarse or refine violation, or disagreeing sentinels.
pub fn validate_row_with_refine(
    row: ChunkRowRef<'_>,
    refine: RefineRowRef<'_>,
    dimension: u32,
    metric: Metric,
    files: &[ManifestFile],
) -> Result<(), TidxError> {
    validate_row(row, dimension, metric, files)?;
    validate_refine_row(refine, dimension)?;
    if (row.multiplier == 0.0) != (refine.refine_scale == 0.0) {
        return Err(TidxError::Corrupt(
            "the coarse and refine zero-residual sentinels must agree".to_owned(),
        ));
    }
    Ok(())
}

/// Decode a raw little-endian `f32` run with finiteness validation.
///
/// # Errors
/// Non-finite values.
pub fn decode_f32_values(bytes: &[u8], what: &'static str) -> Result<Vec<f32>, TidxError> {
    let values: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect();
    if values.iter().all(|value: &f32| value.is_finite()) {
        Ok(values)
    } else {
        Err(TidxError::Corrupt(format!("{what} must be finite")))
    }
}
