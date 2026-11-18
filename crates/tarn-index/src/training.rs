//! The immutable training artifact: frozen shared index parameters
//! (index build design §6, TIDX design §1.4).
//!
//! One artifact binds one [`TrainingId`] to the *actual* `f32` rotation
//! and the complete ordered centroid table of one generation, plus the
//! logical contract (metric, preprocessing, algorithm versions and the
//! deterministic tie-breaks). Every worker scores against the same
//! parameter bytes; a TIDX segment carries a validated subset of this
//! artifact for independent decoding.
//!
//! # Frozen byte layout (version 1, little-endian)
//!
//! ```text
//! Header
//!   0   magic u8[4] = "TTRN"
//!   4   artifact_version u16 = 1
//!   6   reserved u16 = 0
//!   8   header_len u32               // offset of the rotation matrix
//!   12  index_generation u8[16]
//!   28  training_id u8[16]
//!   44  vector_field_id i32
//!   48  dimension u32
//!   52  global_num_clusters u32
//!   56  metric u8                    // config::Metric
//!   57  normalization u8             // config::Normalization
//!   58  zero_vector_policy u8        // config::ZeroVectorPolicy
//!   59  assignment_rule u8           // config::AssignmentRule
//!   60  selection_rule u16           // config::SelectionRule
//!   62  bits_per_dim u8              // 1
//!   63  transform_kind u8            // config::TransformKind
//!   64  quantizer_version u16        // 1
//!   66  reserved u16 = 0
//!   68  diagnostics_len u32
//!   72  diagnostics UTF-8 bytes      // ends exactly at header_len
//! Rotation  f32[D * D] row-major
//! Centroids f32[K * D] in global_cluster_id order
//! Trailer (16 B)
//!   0   crc32c u32                   // over all preceding bytes
//!   4   reserved u32 = 0
//!   8   magic u8[4] = "TTRN"
//!   12  artifact_version u32 = 1
//! ```
//!
//! The object length is exactly `header_len + (D*D + K*D)*4 + 16`; both
//! shorter and longer objects are rejected. Restored parameters rebuild
//! [`RaBitQ`] contexts through their validated constructor — the `Arc`
//! identity of the encoding-time quantizers is never serialized, and
//! codes restored from storage must be re-attached via
//! [`RaBitQ::restore_code`].

use crate::config;
use crate::crc32c::crc32c;
use crate::identity::{IndexGeneration, TrainingId};
use crate::rabitq::{self, RaBitQ};

/// Header magic.
pub const MAGIC: [u8; 4] = *b"TTRN";
/// The only artifact version this release writes and reads.
pub const ARTIFACT_VERSION: u16 = 1;
/// Fixed trailer size.
pub const TRAILER_LEN: usize = 16;
/// Minimum header size (everything through `diagnostics_len`).
pub const MIN_HEADER_LEN: usize = 72;
/// Quantization semantics version (the `RaBitQ` factor convention below).
pub const QUANTIZER_VERSION: u16 = 1;

/// Inputs for building one artifact. Rotation and centroids are the
/// already-frozen `f32` values in the artifact's coordinate space.
#[derive(Clone, Debug)]
pub struct TrainingSpec {
    pub index_generation: IndexGeneration,
    pub training_id: TrainingId,
    /// Stable source field id the vectors were read from.
    pub vector_field_id: i32,
    pub dimension: u32,
    pub num_clusters: u32,
    pub metric: config::Metric,
    pub normalization: config::Normalization,
    pub zero_vector_policy: config::ZeroVectorPolicy,
    pub assignment_rule: config::AssignmentRule,
    pub selection_rule: config::SelectionRule,
    pub transform_kind: config::TransformKind,
    /// Sampling source and training diagnostics; may be empty.
    pub diagnostics: String,
    /// Row-major `D * D` matrix, `y[i] = sum_j R[i][j] * v[j]`.
    pub rotation: Vec<f32>,
    /// `K * D` centroids in `global_cluster_id` order.
    pub centroids: Vec<f32>,
}

/// Invalid artifact contents or unsupported values.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum TrainingError {
    #[error("training artifact is truncated: {0}")]
    Truncated(&'static str),
    #[error("training artifact magic mismatch")]
    BadMagic,
    #[error("unsupported training artifact version {found}")]
    UnsupportedVersion { found: u16 },
    #[error("invalid training artifact: {0}")]
    Invalid(&'static str),
    #[error("identity transform declared but the stored matrix differs at [{i}][{j}]")]
    IdentityMismatch { i: u32, j: u32 },
    #[error(
        "training artifact checksum mismatch: stored {stored:#010x}, computed {computed:#010x}"
    )]
    ChecksumMismatch { stored: u32, computed: u32 },
    #[error("training artifact exceeds the resource limit: {0}")]
    Limit(&'static str),
    #[error("training artifact arithmetic overflow: {0}")]
    Overflow(&'static str),
    #[error(transparent)]
    UnknownCode(#[from] config::UnknownCode),
    #[error(transparent)]
    Quantizer(#[from] rabitq::RabitqError),
}

/// Reader resource caps, checked before any allocation sized by the
/// artifact's declared counts.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TrainingLimits {
    pub max_dimension: u32,
    pub max_clusters: u32,
    pub max_header_bytes: u64,
    pub max_artifact_bytes: u64,
}

impl Default for TrainingLimits {
    fn default() -> Self {
        Self {
            max_dimension: 1 << 20,
            max_clusters: 1 << 20,
            max_header_bytes: 1024 * 1024,
            max_artifact_bytes: 1024 * 1024 * 1024,
        }
    }
}

/// A parsed and validated training artifact.
///
/// The `training_*`/`index_*` field names follow the design's vocabulary
/// (index build design §6) and are not redundant within this type.
#[allow(clippy::struct_field_names)]
#[derive(Clone, Debug)]
pub struct Training {
    index_generation: IndexGeneration,
    training_id: TrainingId,
    vector_field_id: i32,
    dimension: u32,
    num_clusters: u32,
    metric: config::Metric,
    normalization: config::Normalization,
    zero_vector_policy: config::ZeroVectorPolicy,
    assignment_rule: config::AssignmentRule,
    selection_rule: config::SelectionRule,
    transform_kind: config::TransformKind,
    quantizer_version: u16,
    diagnostics: String,
    rotation: Vec<f32>,
    centroids: Vec<f32>,
}

impl Training {
    /// Validate and take the prepared parameters.
    ///
    /// # Errors
    /// [`TrainingError::Invalid`] for shape/finiteness violations,
    /// [`TrainingError::IdentityMismatch`] when `TransformKind::Identity`
    /// does not store the exact identity, [`TrainingError::Overflow`] when
    /// the `D*D`/`K*D` products overflow the address space, and
    /// [`TrainingError::Quantizer`] propagation is not triggered here (the
    /// metric/normalization pairing is checked directly).
    pub fn new(spec: TrainingSpec) -> Result<Self, TrainingError> {
        if spec.dimension == 0 {
            return Err(TrainingError::Invalid("dimension must be positive"));
        }
        if spec.num_clusters == 0 {
            return Err(TrainingError::Invalid("num_clusters must be positive"));
        }
        // Cosine is unit-normalized inner product; plain L2/IP stay raw.
        if spec.metric == config::Metric::SquaredL2
            && spec.normalization != config::Normalization::None
        {
            return Err(TrainingError::Invalid(
                "squared L2 requires normalization none",
            ));
        }
        let d = spec.dimension as usize;
        let k = spec.num_clusters as usize;
        let rotation_len = checked_product(d, d)?;
        let centroid_len = checked_product(k, d)?;
        if spec.rotation.len() != rotation_len {
            return Err(TrainingError::Invalid("rotation must hold D*D values"));
        }
        if spec.centroids.len() != centroid_len {
            return Err(TrainingError::Invalid(
                "centroids must hold K*D values in global cluster order",
            ));
        }
        if !spec.rotation.iter().all(|value: &f32| value.is_finite()) {
            return Err(TrainingError::Invalid("rotation must be finite"));
        }
        if !spec.centroids.iter().all(|value: &f32| value.is_finite()) {
            return Err(TrainingError::Invalid("centroids must be finite"));
        }
        if spec.transform_kind == config::TransformKind::Identity
            && let Some((i, j)) = identity_mismatch(&spec.rotation, d)
        {
            return Err(TrainingError::IdentityMismatch { i, j });
        }
        Ok(Self {
            index_generation: spec.index_generation,
            training_id: spec.training_id,
            vector_field_id: spec.vector_field_id,
            dimension: spec.dimension,
            num_clusters: spec.num_clusters,
            metric: spec.metric,
            normalization: spec.normalization,
            zero_vector_policy: spec.zero_vector_policy,
            assignment_rule: spec.assignment_rule,
            selection_rule: spec.selection_rule,
            transform_kind: spec.transform_kind,
            quantizer_version: QUANTIZER_VERSION,
            diagnostics: spec.diagnostics,
            rotation: spec.rotation,
            centroids: spec.centroids,
        })
    }

    /// Canonical serialization of the frozen parameters.
    ///
    /// # Errors
    /// Overflow while sizing the output (possible only near `usize::MAX`
    /// products).
    ///
    /// # Panics
    /// Never: the CRC sink's `write_all` is infallible by construction.
    pub fn write(&self) -> Result<Vec<u8>, TrainingError> {
        let diagnostics = self.diagnostics.as_bytes();
        let header_len = MIN_HEADER_LEN + diagnostics.len();
        let rotation_len = checked_product(self.dimension as usize, self.dimension as usize)?;
        let centroid_len = checked_product(self.num_clusters as usize, self.dimension as usize)?;
        let body_len = rotation_len * size_of::<f32>() + centroid_len * size_of::<f32>();
        let total = header_len
            .checked_add(body_len)
            .and_then(|len| len.checked_add(TRAILER_LEN))
            .ok_or(TrainingError::Overflow("artifact size"))?;
        let mut out = Vec::with_capacity(total);
        let header_len =
            u32::try_from(header_len).map_err(|_| TrainingError::Overflow("header_len"))?;
        let diagnostics_len = u32::try_from(diagnostics.len())
            .map_err(|_| TrainingError::Overflow("diagnostics_len"))?;
        push(&mut out, &MAGIC);
        push(&mut out, &ARTIFACT_VERSION.to_le_bytes());
        push(&mut out, &0u16.to_le_bytes());
        push(&mut out, &header_len.to_le_bytes());
        push(&mut out, &self.index_generation.as_bytes());
        push(&mut out, &self.training_id.as_bytes());
        push(&mut out, &self.vector_field_id.to_le_bytes());
        push(&mut out, &self.dimension.to_le_bytes());
        push(&mut out, &self.num_clusters.to_le_bytes());
        push(
            &mut out,
            &[
                self.metric.code(),
                self.normalization.code(),
                self.zero_vector_policy.code(),
                self.assignment_rule.code(),
            ],
        );
        push(&mut out, &self.selection_rule.code().to_le_bytes());
        push(
            &mut out,
            &[crate::plan::BITS_PER_DIM, self.transform_kind.code()],
        );
        push(&mut out, &self.quantizer_version.to_le_bytes());
        push(&mut out, &0u16.to_le_bytes());
        push(&mut out, &diagnostics_len.to_le_bytes());
        push(&mut out, diagnostics);
        debug_assert_eq!(out.len(), header_len as usize);
        for value in &self.rotation {
            push(&mut out, &value.to_le_bytes());
        }
        for value in &self.centroids {
            push(&mut out, &value.to_le_bytes());
        }
        let mut crc = crate::crc32c::Crc32c::new();
        std::io::Write::write_all(&mut crc, &out).expect("CRC writes are infallible");
        push(&mut out, &crc.finish().to_le_bytes());
        push(&mut out, &0u32.to_le_bytes());
        push(&mut out, &MAGIC);
        push(&mut out, &u32::from(ARTIFACT_VERSION).to_le_bytes());
        Ok(out)
    }

    /// Parse and validate an artifact's bytes against resource limits.
    ///
    /// # Errors
    /// Everything [`Training::new`] rejects, plus truncation, bad magic,
    /// unknown versions, checksum mismatches and exceeded limits.
    ///
    /// # Panics
    /// Never: the internal `expect` sits behind the exact `tail` bounds
    /// computed above it.
    pub fn read(bytes: &[u8], limits: &TrainingLimits) -> Result<Self, TrainingError> {
        if bytes.len() > usize::try_from(limits.max_artifact_bytes).unwrap_or(usize::MAX) {
            return Err(TrainingError::Limit("artifact exceeds max_artifact_bytes"));
        }
        let tail = bytes
            .len()
            .checked_sub(TRAILER_LEN)
            .filter(|&body| body >= MIN_HEADER_LEN)
            .ok_or(TrainingError::Truncated("header and trailer do not fit"))?;
        // The checksum covers the whole artifact, so it is verified before
        // any field is parsed or allocated.
        let stored_crc = u32::from_le_bytes(
            bytes[tail..tail + 4]
                .try_into()
                .expect("tail length checked"),
        );
        let computed_crc = crc32c(&bytes[..tail]);
        if stored_crc != computed_crc {
            return Err(TrainingError::ChecksumMismatch {
                stored: stored_crc,
                computed: computed_crc,
            });
        }
        let header = parse_header(bytes, tail, limits)?;
        let body = parse_body(
            bytes,
            tail,
            header.header_len,
            header.dimension,
            header.num_clusters,
        )?;
        Self::new(TrainingSpec {
            index_generation: header.index_generation,
            training_id: header.training_id,
            vector_field_id: header.vector_field_id,
            dimension: header.dimension,
            num_clusters: header.num_clusters,
            metric: header.metric,
            normalization: header.normalization,
            zero_vector_policy: header.zero_vector_policy,
            assignment_rule: header.assignment_rule,
            selection_rule: header.selection_rule,
            transform_kind: header.transform_kind,
            diagnostics: header.diagnostics,
            rotation: body.rotation,
            centroids: body.centroids,
        })
    }

    #[must_use]
    pub const fn index_generation(&self) -> IndexGeneration {
        self.index_generation
    }

    #[must_use]
    pub const fn training_id(&self) -> TrainingId {
        self.training_id
    }

    #[must_use]
    pub const fn vector_field_id(&self) -> i32 {
        self.vector_field_id
    }

    #[must_use]
    pub const fn dimension(&self) -> u32 {
        self.dimension
    }

    #[must_use]
    pub const fn num_clusters(&self) -> u32 {
        self.num_clusters
    }

    #[must_use]
    pub const fn metric(&self) -> config::Metric {
        self.metric
    }

    #[must_use]
    pub const fn normalization(&self) -> config::Normalization {
        self.normalization
    }

    #[must_use]
    pub const fn zero_vector_policy(&self) -> config::ZeroVectorPolicy {
        self.zero_vector_policy
    }

    #[must_use]
    pub const fn assignment_rule(&self) -> config::AssignmentRule {
        self.assignment_rule
    }

    #[must_use]
    pub const fn selection_rule(&self) -> config::SelectionRule {
        self.selection_rule
    }

    #[must_use]
    pub const fn transform_kind(&self) -> config::TransformKind {
        self.transform_kind
    }

    #[must_use]
    pub const fn quantizer_version(&self) -> u16 {
        self.quantizer_version
    }

    /// Sampling source and training diagnostics.
    #[must_use]
    pub fn diagnostics(&self) -> &str {
        &self.diagnostics
    }

    /// The stored row-major rotation, flattened `[D * D]`.
    #[must_use]
    pub fn rotation(&self) -> &[f32] {
        &self.rotation
    }

    /// All centroids, flattened `[K * D]` in global cluster order.
    #[must_use]
    pub fn centroids(&self) -> &[f32] {
        &self.centroids
    }

    /// One centroid's `D` coordinates.
    ///
    /// # Errors
    /// [`TrainingError::Invalid`] when `cluster >= K`.
    pub fn centroid(&self, cluster: u32) -> Result<&[f32], TrainingError> {
        if cluster >= self.num_clusters {
            return Err(TrainingError::Invalid("cluster id out of range"));
        }
        let d = self.dimension as usize;
        let start = cluster as usize * d;
        Ok(&self.centroids[start..start + d])
    }

    /// Rebuild the validated per-cluster quantizer context from the
    /// artifact's centroid. The returned context is freshly constructed —
    /// never the encoder's `Arc` identity — so codes must be attached to
    /// *this* instance with [`RaBitQ::restore_code`].
    ///
    /// # Errors
    /// Out-of-range cluster ids or a centroid the quantizer rejects.
    pub fn quantizer(&self, cluster: u32) -> Result<RaBitQ, TrainingError> {
        let centroid = self.centroid(cluster)?;
        Ok(RaBitQ::new(self.metric.into(), centroid.to_vec())?)
    }

    /// Apply the stored rotation: `y[i] = sum_j R[i][j] * v[j]`, products
    /// accumulated in `f64` and stored as `f32`. Metric preprocessing
    /// (e.g. cosine unit normalization) happens *before* this call.
    ///
    /// # Errors
    /// Dimension mismatch or a non-finite rotated vector.
    pub fn apply_rotation(&self, vector: &[f32]) -> Result<Vec<f32>, TrainingError> {
        let len = u32::try_from(vector.len())
            .map_err(|_| TrainingError::Invalid("vector dimension mismatch"))?;
        if len != self.dimension {
            return Err(TrainingError::Invalid("vector dimension mismatch"));
        }
        let widened: Vec<f64> = vector.iter().map(|&value| f64::from(value)).collect();
        let out = crate::preprocess::rotate(&self.rotation, &widened, self.dimension as usize);
        if out.iter().all(|value: &f32| value.is_finite()) {
            Ok(out)
        } else {
            Err(TrainingError::Invalid(
                "rotation produced a non-finite vector",
            ))
        }
    }
}

/// Fields parsed from the artifact header, before body validation.
struct ParsedHeader {
    header_len: usize,
    index_generation: IndexGeneration,
    training_id: TrainingId,
    vector_field_id: i32,
    dimension: u32,
    num_clusters: u32,
    metric: config::Metric,
    normalization: config::Normalization,
    zero_vector_policy: config::ZeroVectorPolicy,
    assignment_rule: config::AssignmentRule,
    selection_rule: config::SelectionRule,
    transform_kind: config::TransformKind,
    diagnostics: String,
}

struct ParsedBody {
    rotation: Vec<f32>,
    centroids: Vec<f32>,
}

/// Parse the header block (magic, versions, identity, logical config and
/// diagnostics) out of a checksum-verified artifact.
///
/// # Errors
/// Truncation, bad magic, unknown versions, reserved bytes, limits,
/// non-UTF-8 diagnostics and envelope violations.
#[allow(clippy::too_many_lines)] // one field table, walked once
fn parse_header(
    bytes: &[u8],
    tail: usize,
    limits: &TrainingLimits,
) -> Result<ParsedHeader, TrainingError> {
    if bytes.len() < 4 || bytes[..4] != MAGIC {
        return Err(TrainingError::BadMagic);
    }
    let version = u16::from_le_bytes(
        bytes
            .get(4..6)
            .and_then(|b| b.try_into().ok())
            .ok_or(TrainingError::Truncated("version"))?,
    );
    if version != ARTIFACT_VERSION {
        return Err(TrainingError::UnsupportedVersion { found: version });
    }
    let reserved = u16::from_le_bytes(
        bytes
            .get(6..8)
            .and_then(|b| b.try_into().ok())
            .ok_or(TrainingError::Truncated("header"))?,
    );
    if reserved != 0 {
        return Err(TrainingError::Invalid("header reserved field is not zero"));
    }
    let header_len = u32::from_le_bytes(
        bytes
            .get(8..12)
            .and_then(|b| b.try_into().ok())
            .ok_or(TrainingError::Truncated("header_len"))?,
    );
    let header_len =
        usize::try_from(header_len).map_err(|_| TrainingError::Overflow("header_len"))?;
    if header_len > usize::try_from(limits.max_header_bytes).unwrap_or(usize::MAX) {
        return Err(TrainingError::Limit("header exceeds max_header_bytes"));
    }
    if header_len < MIN_HEADER_LEN || header_len > tail {
        return Err(TrainingError::Invalid("header_len out of bounds"));
    }
    let u32_at = |offset: usize| -> Result<u32, TrainingError> {
        bytes
            .get(offset..offset + 4)
            .and_then(|b| b.try_into().ok())
            .map(u32::from_le_bytes)
            .ok_or(TrainingError::Truncated("header field"))
    };
    let i32_at = |offset: usize| -> Result<i32, TrainingError> {
        bytes
            .get(offset..offset + 4)
            .and_then(|b| b.try_into().ok())
            .map(i32::from_le_bytes)
            .ok_or(TrainingError::Truncated("header field"))
    };
    let uuid_at = |offset: usize| -> Result<[u8; 16], TrainingError> {
        bytes
            .get(offset..offset + 16)
            .and_then(|b| b.try_into().ok())
            .ok_or(TrainingError::Truncated("header identity"))
    };
    let dimension = u32_at(48)?;
    let num_clusters = u32_at(52)?;
    if dimension > limits.max_dimension {
        return Err(TrainingError::Limit("dimension exceeds max_dimension"));
    }
    if num_clusters > limits.max_clusters {
        return Err(TrainingError::Limit("num_clusters exceeds max_clusters"));
    }
    let [
        metric_code,
        normalization_code,
        policy_code,
        assignment_code,
    ] = bytes
        .get(56..60)
        .and_then(|b| <[u8; 4]>::try_from(b).ok())
        .ok_or(TrainingError::Truncated("config codes"))?;
    let selection_rule = config::SelectionRule::from_code(u16::from_le_bytes(
        bytes
            .get(60..62)
            .and_then(|b| b.try_into().ok())
            .ok_or(TrainingError::Truncated("selection_rule"))?,
    ))?;
    let [bits_per_dim, transform_code] = bytes
        .get(62..64)
        .and_then(|b| <[u8; 2]>::try_from(b).ok())
        .ok_or(TrainingError::Truncated("layout codes"))?;
    if bits_per_dim != crate::plan::BITS_PER_DIM {
        return Err(TrainingError::Invalid("bits_per_dim is fixed to 1"));
    }
    let quantizer_version = u16::from_le_bytes(
        bytes
            .get(64..66)
            .and_then(|b| b.try_into().ok())
            .ok_or(TrainingError::Truncated("quantizer_version"))?,
    );
    if quantizer_version != QUANTIZER_VERSION {
        return Err(TrainingError::UnsupportedVersion {
            found: quantizer_version,
        });
    }
    let reserved_tail = u16::from_le_bytes(
        bytes
            .get(66..68)
            .and_then(|b| b.try_into().ok())
            .ok_or(TrainingError::Truncated("header"))?,
    );
    if reserved_tail != 0 {
        return Err(TrainingError::Invalid("header reserved field is not zero"));
    }
    let diagnostics_len =
        usize::try_from(u32_at(68)?).map_err(|_| TrainingError::Overflow("diagnostics"))?;
    let diagnostics_end = MIN_HEADER_LEN
        .checked_add(diagnostics_len)
        .ok_or(TrainingError::Overflow("diagnostics"))?;
    if diagnostics_end != header_len {
        return Err(TrainingError::Invalid(
            "diagnostics do not end at header_len",
        ));
    }
    let diagnostics = std::str::from_utf8(&bytes[MIN_HEADER_LEN..header_len])
        .map_err(|_| TrainingError::Invalid("diagnostics are not UTF-8"))?
        .to_owned();
    // Trailer magic and version are part of the envelope contract.
    if bytes[tail + 8..tail + 12] != MAGIC {
        return Err(TrainingError::BadMagic);
    }
    let trailer_version = u32::from_le_bytes(
        bytes
            .get(tail + 12..tail + 16)
            .and_then(|b| b.try_into().ok())
            .ok_or(TrainingError::Truncated("trailer version"))?,
    );
    if trailer_version != u32::from(ARTIFACT_VERSION) {
        return Err(TrainingError::UnsupportedVersion {
            found: u16::try_from(trailer_version)
                .map_err(|_| TrainingError::Invalid("trailer version out of u16"))?,
        });
    }
    let trailer_reserved = u32::from_le_bytes(
        bytes
            .get(tail + 4..tail + 8)
            .and_then(|b| b.try_into().ok())
            .ok_or(TrainingError::Truncated("trailer"))?,
    );
    if trailer_reserved != 0 {
        return Err(TrainingError::Invalid("trailer reserved field is not zero"));
    }
    Ok(ParsedHeader {
        header_len,
        index_generation: IndexGeneration::from_bytes(uuid_at(12)?),
        training_id: TrainingId::from_bytes(uuid_at(28)?),
        vector_field_id: i32_at(44)?,
        dimension,
        num_clusters,
        metric: config::Metric::from_code(metric_code)?,
        normalization: config::Normalization::from_code(normalization_code)?,
        zero_vector_policy: config::ZeroVectorPolicy::from_code(policy_code)?,
        assignment_rule: config::AssignmentRule::from_code(assignment_code)?,
        selection_rule,
        transform_kind: config::TransformKind::from_code(transform_code)?,
        diagnostics,
    })
}

/// Slice the rotation and centroid tables out of a checksum-verified
/// artifact, checking the exact-length equation before converting.
///
/// # Errors
/// Length mismatches against the declared counts, or size overflow.
fn parse_body(
    bytes: &[u8],
    tail: usize,
    header_len: usize,
    dimension: u32,
    num_clusters: u32,
) -> Result<ParsedBody, TrainingError> {
    let d = usize::try_from(dimension).map_err(|_| TrainingError::Overflow("dimension"))?;
    let k = usize::try_from(num_clusters).map_err(|_| TrainingError::Overflow("clusters"))?;
    let rotation_bytes = checked_product(d, d)?
        .checked_mul(size_of::<f32>())
        .ok_or(TrainingError::Overflow("rotation size"))?;
    let centroid_bytes = checked_product(k, d)?
        .checked_mul(size_of::<f32>())
        .ok_or(TrainingError::Overflow("centroid size"))?;
    if header_len
        .checked_add(rotation_bytes)
        .and_then(|len| len.checked_add(centroid_bytes))
        != Some(tail)
    {
        return Err(TrainingError::Invalid(
            "body length does not match the declared counts",
        ));
    }
    let rotation = f32_from_le(&bytes[header_len..header_len + rotation_bytes]);
    let centroids = f32_from_le(
        &bytes[header_len + rotation_bytes..header_len + rotation_bytes + centroid_bytes],
    );
    Ok(ParsedBody {
        rotation,
        centroids,
    })
}

/// Append serialized bytes to an output buffer.
fn push(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend_from_slice(bytes);
}

fn checked_product(a: usize, b: usize) -> Result<usize, TrainingError> {
    a.checked_mul(b)
        .ok_or(TrainingError::Overflow("D*D or K*D product"))
}

/// Decode `f32` values from little-endian bytes; the caller guarantees the
/// length is a multiple of four. The crate forbids `unsafe`, so no
/// zero-copy reinterpretation of the buffer is possible anyway.
fn f32_from_le(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

// Exact comparisons are the contract: an identity matrix stores exact
// ones and zeros; d is bounded by the format's u32 dimension.
#[allow(clippy::float_cmp, clippy::cast_possible_truncation)]
fn identity_mismatch(rotation: &[f32], d: usize) -> Option<(u32, u32)> {
    for i in 0..d {
        for j in 0..d {
            let expected = if i == j { 1.0 } else { 0.0 };
            if rotation[i * d + j] != expected {
                return Some((i as u32, j as u32));
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{
        AssignmentRule, Metric, Normalization, SelectionRule, TransformKind, ZeroVectorPolicy,
    };

    fn spec(dimension: u32, k: u32) -> TrainingSpec {
        TrainingSpec {
            index_generation: IndexGeneration::generate(),
            training_id: TrainingId::generate(),
            vector_field_id: 4,
            dimension,
            num_clusters: k,
            metric: Metric::SquaredL2,
            normalization: Normalization::None,
            zero_vector_policy: ZeroVectorPolicy::RawScanFallback,
            assignment_rule: AssignmentRule::LowestClusterId,
            selection_rule: SelectionRule::MetricSpecificV1,
            transform_kind: TransformKind::Identity,
            diagnostics: "unit-test sample".to_owned(),
            rotation: (0..dimension as usize)
                .flat_map(|i| (0..dimension as usize).map(move |j| if i == j { 1.0 } else { 0.0 }))
                .collect(),
            // Synthetic values below 2^23 are exact in f32, and u32 test
            // dimensions always widen into usize losslessly.
            #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
            centroids: (0..(k as usize) * (dimension as usize))
                .map(|i| (i % 7) as f32 - 3.0)
                .collect(),
        }
    }

    #[test]
    fn round_trip_preserves_every_parameter() {
        let artifact = Training::new(spec(5, 3)).unwrap();
        let bytes = artifact.write().unwrap();
        let parsed = Training::read(&bytes, &TrainingLimits::default()).unwrap();
        assert_eq!(parsed.training_id(), artifact.training_id());
        assert_eq!(parsed.index_generation(), artifact.index_generation());
        assert_eq!(parsed.dimension(), 5);
        assert_eq!(parsed.num_clusters(), 3);
        assert_eq!(parsed.vector_field_id(), 4);
        assert_eq!(parsed.metric(), Metric::SquaredL2);
        assert_eq!(parsed.normalization(), Normalization::None);
        assert_eq!(
            parsed.zero_vector_policy(),
            ZeroVectorPolicy::RawScanFallback
        );
        assert_eq!(parsed.assignment_rule(), AssignmentRule::LowestClusterId);
        assert_eq!(parsed.selection_rule(), SelectionRule::MetricSpecificV1);
        assert_eq!(parsed.transform_kind(), TransformKind::Identity);
        assert_eq!(parsed.diagnostics(), "unit-test sample");
        assert_eq!(parsed.rotation(), artifact.rotation());
        assert_eq!(parsed.centroids(), artifact.centroids());
    }

    #[test]
    fn restored_context_scores_like_the_original() {
        // An encoded vector attached to the *restored* context must score
        // identically: parameters are recovered as bytes, never as Arc
        // identity.
        let artifact = Training::new(spec(13, 2)).unwrap();
        let bytes = artifact.write().unwrap();
        let restored = Training::read(&bytes, &TrainingLimits::default()).unwrap();
        let quantizer = artifact.quantizer(1).unwrap();
        #[allow(clippy::cast_precision_loss)] // small synthetic coordinates
        let vector = (0..13).map(|i| (i as f32) * 0.5 - 3.0).collect::<Vec<_>>();
        let encoded = quantizer.encode(&vector).unwrap();
        let prepared = quantizer.prepare_query(&[0.25; 13]).unwrap();
        let original_score = prepared.estimate(&encoded).unwrap();

        let restored_quantizer = restored.quantizer(1).unwrap();
        let restored_code = restored_quantizer
            .restore_code(
                encoded.sign_bits(),
                encoded.factors()[0],
                encoded.factors()[1],
                encoded.refine_code(),
                encoded.refine_scale(),
            )
            .unwrap();
        let restored_prepared = restored_quantizer.prepare_query(&[0.25; 13]).unwrap();
        let restored_score = restored_prepared.estimate(&restored_code).unwrap();
        assert_eq!(original_score, restored_score);

        // A code attached to an unrelated context still fails.
        let foreign = Training::new(spec(13, 2)).unwrap().quantizer(1).unwrap();
        let mismatch = foreign
            .prepare_query(&[0.25; 13])
            .unwrap()
            .estimate(&encoded)
            .unwrap_err();
        assert_eq!(mismatch, rabitq::RabitqError::ContextMismatch);
    }

    #[test]
    fn restore_rejects_broken_codes() {
        let artifact = Training::new(spec(10, 1)).unwrap();
        let quantizer = artifact.quantizer(0).unwrap();
        // D = 10: code_len = 2 bytes with 6 unused tail bits; the refine code
        // holds 30 bits in 4 bytes with 2 unused tail bits.
        let refine_ok = &[0u8; 4];
        // Wrong coarse length.
        assert_eq!(
            quantizer
                .restore_code(&[0], 1.0, 1.0, refine_ok, 1.0)
                .unwrap_err(),
            rabitq::RabitqError::InvalidCode
        );
        // Tail bits set beyond dimension 10.
        assert_eq!(
            quantizer
                .restore_code(&[0b1111_1111, 0b0001_0000], 1.0, 1.0, refine_ok, 1.0)
                .unwrap_err(),
            rabitq::RabitqError::InvalidCode
        );
        // NaN factor, negative multiplier, negative L2 bias.
        assert_eq!(
            quantizer
                .restore_code(&[0; 2], f32::NAN, 1.0, refine_ok, 1.0)
                .unwrap_err(),
            rabitq::RabitqError::InvalidCode
        );
        assert_eq!(
            quantizer
                .restore_code(&[0; 2], 1.0, -1.0, refine_ok, 1.0)
                .unwrap_err(),
            rabitq::RabitqError::InvalidCode
        );
        assert_eq!(
            quantizer
                .restore_code(&[0; 2], -0.5, 1.0, refine_ok, 1.0)
                .unwrap_err(),
            rabitq::RabitqError::InvalidCode
        );
        // Zero multiplier with set sign bits contradicts a zero residual.
        assert_eq!(
            quantizer
                .restore_code(&[0b0000_0001, 0], 0.0, 0.0, refine_ok, 1.0)
                .unwrap_err(),
            rabitq::RabitqError::InvalidCode
        );
        // The refine code has its own invariants: wrong length, set tail
        // bits, a negative factor, and a zero factor over nonzero bytes.
        assert_eq!(
            quantizer
                .restore_code(&[0; 2], 1.0, 1.0, &[0; 3], 1.0)
                .unwrap_err(),
            rabitq::RabitqError::InvalidCode
        );
        assert_eq!(
            quantizer
                .restore_code(&[0; 2], 1.0, 1.0, &[0, 0, 0, 0b1100_0000], 1.0)
                .unwrap_err(),
            rabitq::RabitqError::InvalidCode
        );
        assert_eq!(
            quantizer
                .restore_code(&[0; 2], 1.0, 1.0, refine_ok, -1.0)
                .unwrap_err(),
            rabitq::RabitqError::InvalidCode
        );
        assert_eq!(
            quantizer
                .restore_code(&[0; 2], 1.0, 1.0, &[0, 0, 0, 1], 0.0)
                .unwrap_err(),
            rabitq::RabitqError::InvalidCode
        );
        // The two zero-residual sentinels must agree.
        assert_eq!(
            quantizer
                .restore_code(&[0; 2], 1.0, 0.0, refine_ok, 1.0)
                .unwrap_err(),
            rabitq::RabitqError::InvalidCode
        );
    }

    /// Truncation is refused before any allocation. Payload corruption and
    /// unknown versions are pinned against the committed fixture, with an
    /// independent checksum, in `tests/training_format.rs`.
    #[test]
    fn truncated_artifacts_are_rejected() {
        let bytes = Training::new(spec(4, 2)).unwrap().write().unwrap();
        assert_eq!(
            Training::read(&bytes[..12], &TrainingLimits::default()).unwrap_err(),
            TrainingError::Truncated("header and trailer do not fit")
        );
    }

    #[test]
    fn unknown_versions_are_rejected_after_a_matching_checksum() {
        let mut bytes = Training::new(spec(4, 2)).unwrap().write().unwrap();
        bytes[4] = 9;
        // Re-sign the corrupted bytes so the checksum no longer masks the
        // version rejection: the point is the explicit error kind.
        let body = bytes.len() - TRAILER_LEN;
        let mut crc = crate::crc32c::Crc32c::new();
        std::io::Write::write_all(&mut crc, &bytes[..body]).unwrap();
        bytes[body..body + 4].copy_from_slice(&crc.finish().to_le_bytes());
        assert_eq!(
            Training::read(&bytes, &TrainingLimits::default()).unwrap_err(),
            TrainingError::UnsupportedVersion { found: 9 }
        );
    }

    #[test]
    fn identity_declaration_must_store_the_identity() {
        let mut bad = spec(3, 2);
        bad.transform_kind = TransformKind::Identity;
        bad.rotation[0] = 2.0;
        assert_eq!(
            Training::new(bad).unwrap_err(),
            TrainingError::IdentityMismatch { i: 0, j: 0 }
        );
        // A dense matrix with the same kind is fine.
        let mut dense = spec(3, 2);
        dense.transform_kind = TransformKind::DenseF32RowMajor;
        dense.rotation[0] = 2.0;
        assert!(Training::new(dense).is_ok());
    }

    #[test]
    fn metric_normalization_contract_is_enforced() {
        let mut cosine = spec(4, 2);
        cosine.metric = Metric::InnerProduct;
        cosine.normalization = Normalization::UnitL2;
        assert!(Training::new(cosine).is_ok());
        let mut wrong = spec(4, 2);
        wrong.metric = Metric::SquaredL2;
        wrong.normalization = Normalization::UnitL2;
        assert_eq!(
            Training::new(wrong).unwrap_err(),
            TrainingError::Invalid("squared L2 requires normalization none")
        );
    }

    #[test]
    fn limits_are_checked_before_allocating() {
        let bytes = Training::new(spec(4, 2)).unwrap().write().unwrap();
        let limits = TrainingLimits {
            max_dimension: 3,
            ..TrainingLimits::default()
        };
        assert_eq!(
            Training::read(&bytes, &limits).unwrap_err(),
            TrainingError::Limit("dimension exceeds max_dimension")
        );
        let limits = TrainingLimits {
            max_clusters: 1,
            ..TrainingLimits::default()
        };
        assert_eq!(
            Training::read(&bytes, &limits).unwrap_err(),
            TrainingError::Limit("num_clusters exceeds max_clusters")
        );
        let limits = TrainingLimits {
            max_artifact_bytes: bytes.len() as u64 - 1,
            ..TrainingLimits::default()
        };
        assert_eq!(
            Training::read(&bytes, &limits).unwrap_err(),
            TrainingError::Limit("artifact exceeds max_artifact_bytes")
        );
    }

    #[test]
    fn invalid_shapes_are_rejected() {
        let mut empty_centroids = spec(4, 2);
        empty_centroids.centroids.truncate(4);
        assert_eq!(
            Training::new(empty_centroids).unwrap_err(),
            TrainingError::Invalid("centroids must hold K*D values in global cluster order")
        );
        let mut nonfinite = spec(2, 1);
        nonfinite.centroids[0] = f32::NAN;
        assert_eq!(
            Training::new(nonfinite).unwrap_err(),
            TrainingError::Invalid("centroids must be finite")
        );
    }

    #[test]
    fn rotation_applies_rows_to_the_vector() {
        // R = [[1, 2, 0], [0, 1, 2], [2, 0, 1]] is deliberately asymmetric:
        // reading it column-major would yield [7, 4, 7] instead.
        let mut s = spec(3, 1);
        s.transform_kind = TransformKind::DenseF32RowMajor;
        s.rotation = vec![1.0, 2.0, 0.0, 0.0, 1.0, 2.0, 2.0, 0.0, 1.0];
        let artifact = Training::new(s).unwrap();
        assert_eq!(
            artifact.apply_rotation(&[1.0, 2.0, 3.0]).unwrap(),
            vec![5.0, 8.0, 5.0]
        );
        assert_eq!(
            artifact.apply_rotation(&[1.0]).unwrap_err(),
            TrainingError::Invalid("vector dimension mismatch")
        );
    }

    #[test]
    fn rotation_accumulates_in_f64() {
        // 1e10 and -1e10 are exact in f32 and the only inexact step is the
        // middle product's partial sum: 1e10 + 1 rounds back to 1e10 in f32,
        // so a sequential f32 accumulator loses the 1 and returns 0.
        let mut s = spec(3, 1);
        s.transform_kind = TransformKind::DenseF32RowMajor;
        s.rotation = vec![1e10, 1.0, -1e10, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let artifact = Training::new(s).unwrap();
        assert_eq!(
            artifact.apply_rotation(&[1.0, 1.0, 1.0]).unwrap(),
            vec![1.0, 1.0, 1.0]
        );
    }
}
