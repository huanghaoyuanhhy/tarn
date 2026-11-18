//! Durable Map-stage spill parts (index build design §7.1).
//!
//! A spill part holds the encoded records one Map task produced for one
//! target segment ordinal: `RaBitQ` codes, the two metric factors, and the
//! source-row locator inputs. Reduce consumes only accepted parts and
//! never reads source Parquet, so the format carries the plan binding
//! (generation, training, plan, target ordinal, dimension, `K`/`S`) and
//! the input-file mapping instead of trusting conventions.
//!
//! # Frozen byte layout (version 1, little-endian)
//!
//! ```text
//! Header
//!   0   magic u8[4] = "TSPL"
//!   4   header_version u16 = 1
//!   6   reserved u16 = 0
//!   8   header_len u32               // through the input-file mapping
//!   12  index_generation u8[16]
//!   28  training_id u8[16]
//!   44  plan_id u8[16]
//!   60  task_id u32
//!   64  attempt_id u32
//!   68  part_id u32
//!   72  target_ordinal u32
//!   76  dimension u32
//!   80  global_num_clusters u32
//!   84  num_segments u32
//!   88  record_version u16 = 2
//!   90  scalar_field_count u16       // 0: this release encodes no scalars
//!   92  bits_per_dim u8              // 1 (the coarse code width)
//!   93  refine_encoding u8           // 1 = SQ8 residual + per-vector scale
//!   94  reserved u8[2] = 0
//!   96  input_file_count u32
//!   100 reserved u64 = 0
//!   108 input-file entries, each:
//!         input_file_id u32
//!         identity_len u32
//!         identity UTF-8 bytes
//! Records (record_len = 24 + ceil(D/8) + D), repeated
//! record_count times:
//!   0   global_cluster_id u32
//!   4   input_file_id u32
//!   8   physical_row_offset u32
//!   12  bias f32
//!   16  multiplier f32
//!   20  refine_scale f32
//!   24  code bytes [ceil(D/8)]
//!       refine_code bytes [D] (signed SQ8, two's complement)
//! Trailer (16 B)
//!   0   record_count u32
//!   4   crc32c u32                   // header + records, not the trailer
//!   8   magic u8[4] = "SPL0"
//!   12  reserved u32 = 0
//! ```
//!
//! The object length is exactly `header_len + record_count * record_len +
//! 16`. Readers verify the checksum before parsing, then the binding,
//! lengths, boundaries and every record's invariants. This release
//! encodes no scalar values; a declared `scalar_field_count > 0` is an
//! explicit unsupported-feature error, never an empty component pretending
//! at scalar coverage.

use std::collections::BTreeSet;

use crate::config::RefineEncoding;
use crate::crc32c::{Crc32c, crc32c};
use crate::identity::{
    GlobalClusterId, IndexGeneration, InputFileId, PhysicalRowOffset, PlanId, SegmentOrdinal,
    TrainingId,
};
use crate::plan::BITS_PER_DIM;
use crate::routing::ClusterRouting;

/// Header magic.
pub const MAGIC: [u8; 4] = *b"TSPL";
/// Trailer magic.
pub const TRAILER_MAGIC: [u8; 4] = *b"SPL0";
/// The only header version this release writes and reads.
pub const HEADER_VERSION: u16 = 1;
/// The only record layout version this release defines: the version-2
/// record adds the refine scale and the packed SQ8 refine codes.
pub const RECORD_VERSION: u16 = 2;
/// Fixed trailer size.
pub const TRAILER_LEN: usize = 16;
/// Minimum header size: everything through `input_file_count` with no
/// mapping entries.
pub const MIN_HEADER_LEN: usize = 108;
/// Fixed part of one record, before the code bytes.
const RECORD_FIXED_LEN: u32 = 24;

/// The binding stamped into one spill part's header.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpillIdentity {
    pub index_generation: IndexGeneration,
    pub training_id: TrainingId,
    pub plan_id: PlanId,
    pub task_id: u32,
    pub attempt_id: u32,
    pub part_id: u32,
    pub target_ordinal: SegmentOrdinal,
    pub dimension: u32,
    pub num_clusters: u32,
    pub num_segments: u32,
}

/// One input-file mapping entry: the plan's `input_file_id` and the
/// immutable source-file identity it resolved to.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InputFile {
    pub id: InputFileId,
    pub identity: String,
}

/// One encoded record, as the writer accepts it and the reader returns it.
///
/// `bias`/`multiplier`, `code`, `refine_scale` and `refine_code` follow the
/// `RaBitQ` conventions of [`crate::rabitq`]: finite factors, nonnegative
/// multipliers whose zero values mark an exactly-zero residual (the two
/// sentinels agree), and LSB-first code bytes with clear tail bits.
#[derive(Clone, Debug)]
pub struct SpillRecord {
    pub global_cluster_id: GlobalClusterId,
    pub input_file_id: InputFileId,
    pub physical_row_offset: PhysicalRowOffset,
    pub bias: f32,
    pub multiplier: f32,
    pub refine_scale: f32,
    pub code: Vec<u8>,
    pub refine_code: Vec<u8>,
}

/// A borrowed record view over the reader's buffer.
#[derive(Clone, Copy, Debug)]
pub struct SpillRecordView<'a> {
    pub global_cluster_id: GlobalClusterId,
    pub input_file_id: InputFileId,
    pub physical_row_offset: PhysicalRowOffset,
    pub bias: f32,
    pub multiplier: f32,
    pub refine_scale: f32,
    pub code: &'a [u8],
    pub refine_code: &'a [u8],
}

/// Spill write/read failures.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum SpillError {
    #[error("spill part is truncated: {0}")]
    Truncated(&'static str),
    #[error("spill part magic mismatch")]
    BadMagic,
    #[error("unsupported spill header version {found}")]
    UnsupportedVersion { found: u16 },
    #[error("unsupported spill feature: {0}")]
    Unsupported(&'static str),
    #[error("invalid spill part: {0}")]
    Invalid(&'static str),
    #[error("spill binding mismatch on {field}")]
    IdentityMismatch { field: &'static str },
    #[error("spill checksum mismatch: stored {stored:#010x}, computed {computed:#010x}")]
    ChecksumMismatch { stored: u32, computed: u32 },
    #[error("spill part exceeds the resource limit: {0}")]
    Limit(&'static str),
    #[error("spill arithmetic overflow: {0}")]
    Overflow(&'static str),
    /// The sink rejected a write; `kind` and `message` come straight from
    /// the underlying [`std::io::Error`].
    #[error("spill sink I/O error: {message}")]
    Io {
        kind: std::io::ErrorKind,
        message: String,
    },
}

impl From<std::io::Error> for SpillError {
    fn from(err: std::io::Error) -> Self {
        Self::Io {
            kind: err.kind(),
            message: err.to_string(),
        }
    }
}

/// Reader resource caps, checked before allocating from declared counts.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpillLimits {
    pub max_header_bytes: u64,
    pub max_input_files: u32,
    pub max_object_bytes: u64,
    pub max_dimension: u32,
}

impl Default for SpillLimits {
    fn default() -> Self {
        Self {
            max_header_bytes: 1024 * 1024,
            max_input_files: 100_000,
            max_object_bytes: 2 * 1024 * 1024 * 1024,
            max_dimension: 1 << 20,
        }
    }
}

/// Coarse code bytes per record for the given dimension.
#[must_use]
pub fn record_code_len(dimension: u32) -> u32 {
    dimension.div_ceil(8)
}

/// Refine code bytes per record for the given dimension: the SQ8 encoding
/// stores one signed byte per dimension.
#[must_use]
pub fn record_refine_code_len(dimension: u32) -> u32 {
    dimension
}

/// Full record length in bytes for the given dimension.
#[must_use]
pub fn record_len(dimension: u32) -> u32 {
    RECORD_FIXED_LEN + record_code_len(dimension) + record_refine_code_len(dimension)
}

/// Streaming writer for one spill part. Records are written and
/// checksummed incrementally; the writer never holds the whole part.
///
/// The writer is *poisoned* by its first sink failure: a partially written
/// object can never satisfy the exact length/CRC contract a reader checks,
/// so every later call fails with the recorded error instead of letting
/// `finish` produce a seemingly valid trailer over corrupt bytes.
pub struct SpillWriter<W: std::io::Write> {
    sink: W,
    crc: Crc32c,
    identity: SpillIdentity,
    /// Declared input files, indexed for the per-record membership
    /// check.
    input_file_ids: BTreeSet<InputFileId>,
    record_len: u32,
    count: u32,
    /// The first sink failure, retained to fail every later call.
    failed: Option<SpillError>,
}

impl<W: std::io::Write> SpillWriter<W> {
    /// Write the versioned header and the input-file mapping, then accept
    /// records.
    ///
    /// # Errors
    /// Header arithmetic overflow, an invalid routing shape, or sink I/O
    /// errors.
    pub fn new(
        mut sink: W,
        identity: SpillIdentity,
        input_files: &[InputFile],
    ) -> Result<Self, SpillError> {
        // Routing must be well-formed so record routing checks are sound.
        ClusterRouting::new(identity.num_clusters, identity.num_segments).map_err(|_| {
            SpillError::Invalid("num_clusters/num_segments must satisfy 1 <= S <= K")
        })?;
        // The reader refuses a zero dimension before allocating; the writer
        // must refuse it too so both sides agree on the record length.
        if identity.dimension == 0 {
            return Err(SpillError::Limit("dimension outside the allowed range"));
        }
        let mapping_len: usize = input_files.iter().try_fold(0usize, |len, file| {
            len.checked_add(8)
                .and_then(|len| len.checked_add(file.identity.len()))
                .ok_or(SpillError::Overflow("input-file mapping size"))
        })?;
        let header_len = MIN_HEADER_LEN
            .checked_add(mapping_len)
            .ok_or(SpillError::Overflow("header size"))?;
        let header_len =
            u32::try_from(header_len).map_err(|_| SpillError::Overflow("header_len"))?;
        let mut header = Vec::with_capacity(header_len as usize);
        header.extend_from_slice(&MAGIC);
        header.extend_from_slice(&HEADER_VERSION.to_le_bytes());
        header.extend_from_slice(&0u16.to_le_bytes());
        header.extend_from_slice(&header_len.to_le_bytes());
        header.extend_from_slice(&identity.index_generation.as_bytes());
        header.extend_from_slice(&identity.training_id.as_bytes());
        header.extend_from_slice(&identity.plan_id.as_bytes());
        header.extend_from_slice(&identity.task_id.to_le_bytes());
        header.extend_from_slice(&identity.attempt_id.to_le_bytes());
        header.extend_from_slice(&identity.part_id.to_le_bytes());
        header.extend_from_slice(&identity.target_ordinal.get().to_le_bytes());
        header.extend_from_slice(&identity.dimension.to_le_bytes());
        header.extend_from_slice(&identity.num_clusters.to_le_bytes());
        header.extend_from_slice(&identity.num_segments.to_le_bytes());
        header.extend_from_slice(&RECORD_VERSION.to_le_bytes());
        // This release encodes no scalar values.
        header.extend_from_slice(&0u16.to_le_bytes());
        header.push(BITS_PER_DIM);
        header.push(RefineEncoding::Sq8ResidualScale.code());
        header.extend_from_slice(&[0u8; 2]);
        header.extend_from_slice(
            &u32::try_from(input_files.len())
                .map_err(|_| SpillError::Overflow("input files"))?
                .to_le_bytes(),
        );
        header.extend_from_slice(&0u64.to_le_bytes());
        for file in input_files {
            header.extend_from_slice(&file.id.get().to_le_bytes());
            let identity_len =
                u32::try_from(file.identity.len()).map_err(|_| SpillError::Overflow("identity"))?;
            header.extend_from_slice(&identity_len.to_le_bytes());
            header.extend_from_slice(file.identity.as_bytes());
        }
        debug_assert_eq!(header.len(), header_len as usize);
        let mut crc = Crc32c::new();
        crc.update(&header);
        sink.write_all(&header)?;
        Ok(Self {
            sink,
            crc,
            identity,
            input_file_ids: input_files.iter().map(|file| file.id).collect(),
            record_len: record_len(identity.dimension),
            count: 0,
            failed: None,
        })
    }

    /// The sink failure recorded by an earlier call, if any. A failed writer
    /// refuses every later operation: its object is already partially
    /// written and cannot satisfy the exact length/CRC contract.
    fn poisoned(&self) -> Option<SpillError> {
        self.failed.clone()
    }

    /// Append one record. The record must belong to this part's target
    /// ordinal and to a declared input file.
    ///
    /// # Errors
    /// [`SpillError::Invalid`] for routing or encoding invariant
    /// violations, [`SpillError::Overflow`] at the `u32` record-count cap,
    /// and sink I/O errors. Byte-budget based part switching is an
    /// orchestration decision (phase 2) and stays with the caller.
    ///
    /// # Panics
    /// Never: the routing used for the ordinal check was validated at
    /// construction.
    pub fn push(&mut self, record: &SpillRecord) -> Result<(), SpillError> {
        if let Some(err) = self.poisoned() {
            return Err(err);
        }
        let result = self.push_validated(record);
        if let Err(err @ SpillError::Io { .. }) = &result {
            // A sink failure leaves the object truncated mid-record: the
            // writer must never finish "successfully" from here.
            self.failed = Some(err.clone());
        }
        result
    }

    /// Validate and append one record, the writer's failure-free path.
    ///
    /// # Errors
    /// [`SpillError::Invalid`] for routing or encoding invariant
    /// violations, [`SpillError::Overflow`] at the `u32` record-count cap,
    /// and sink I/O errors. Byte-budget based part switching is an
    /// orchestration decision (phase 2) and stays with the caller.
    ///
    /// # Panics
    /// Never: the routing used for the ordinal check was validated at
    /// construction.
    fn push_validated(&mut self, record: &SpillRecord) -> Result<(), SpillError> {
        if record.global_cluster_id.get() >= self.identity.num_clusters {
            return Err(SpillError::Invalid("record cluster id out of range"));
        }
        let routing = ClusterRouting::new(self.identity.num_clusters, self.identity.num_segments)
            .expect("validated at construction");
        if routing.ordinal(record.global_cluster_id.get()) != self.identity.target_ordinal.get() {
            return Err(SpillError::Invalid(
                "record does not route to this part's target ordinal",
            ));
        }
        if !self.input_file_ids.contains(&record.input_file_id) {
            return Err(SpillError::Invalid("record input_file_id is not declared"));
        }
        let code_len =
            u32::try_from(record.code.len()).map_err(|_| SpillError::Overflow("code length"))?;
        if code_len != record_code_len(self.identity.dimension) {
            return Err(SpillError::Invalid("record code length mismatch"));
        }
        // The reader rejects set tail bits, so the writer must too: both
        // sides of the format agree on what a stored code may contain.
        if crate::bitset::code_tail_bits_set(&record.code, u64::from(self.identity.dimension % 8)) {
            return Err(SpillError::Invalid("record code tail bits are set"));
        }
        let refine_len = u32::try_from(record.refine_code.len())
            .map_err(|_| SpillError::Overflow("refine code length"))?;
        if refine_len != record_refine_code_len(self.identity.dimension) {
            return Err(SpillError::Invalid("record refine code length mismatch"));
        }
        if !record.bias.is_finite() || !record.multiplier.is_finite() {
            return Err(SpillError::Invalid("record factors must be finite"));
        }
        if record.multiplier < 0.0 {
            return Err(SpillError::Invalid("record multiplier must be nonnegative"));
        }
        if record.multiplier == 0.0 && record.code.iter().any(|&byte| byte != 0) {
            return Err(SpillError::Invalid(
                "zero multiplier requires an exactly-zero residual",
            ));
        }
        if !record.refine_scale.is_finite() || record.refine_scale < 0.0 {
            return Err(SpillError::Invalid(
                "record refine scale must be finite and nonnegative",
            ));
        }
        if record.refine_scale == 0.0 && record.refine_code.iter().any(|&byte| byte != 0) {
            return Err(SpillError::Invalid(
                "zero refine scale requires an exactly-zero residual",
            ));
        }
        if (record.multiplier == 0.0) != (record.refine_scale == 0.0) {
            return Err(SpillError::Invalid(
                "the coarse and refine zero-residual sentinels must agree",
            ));
        }
        let next = self
            .count
            .checked_add(1)
            .ok_or(SpillError::Overflow("record_count reached u32::MAX"))?;
        self.count = next;
        let mut row = Vec::with_capacity(self.record_len as usize);
        row.extend_from_slice(&record.global_cluster_id.get().to_le_bytes());
        row.extend_from_slice(&record.input_file_id.get().to_le_bytes());
        row.extend_from_slice(&record.physical_row_offset.get().to_le_bytes());
        row.extend_from_slice(&record.bias.to_le_bytes());
        row.extend_from_slice(&record.multiplier.to_le_bytes());
        row.extend_from_slice(&record.refine_scale.to_le_bytes());
        row.extend_from_slice(&record.code);
        row.extend_from_slice(&record.refine_code);
        self.crc.update(&row);
        self.sink.write_all(&row)?;
        Ok(())
    }

    /// Write the fixed trailer and return the sink plus the summary an
    /// acceptance manifest records (design §7.1: key, length, checksum,
    /// count).
    ///
    /// # Errors
    /// A poisoned writer (an earlier sink failure), or sink I/O errors
    /// while writing the trailer.
    pub fn finish(mut self) -> Result<(W, SpillSummary), SpillError> {
        if let Some(err) = self.poisoned() {
            return Err(err);
        }
        let crc = self.crc.finish();
        let mut trailer = Vec::with_capacity(TRAILER_LEN);
        trailer.extend_from_slice(&self.count.to_le_bytes());
        trailer.extend_from_slice(&crc.to_le_bytes());
        trailer.extend_from_slice(&TRAILER_MAGIC);
        trailer.extend_from_slice(&0u32.to_le_bytes());
        // finish consumes the writer, so its own trailer failure is terminal
        // by construction; the poisoned guard above covers the earlier
        // failures that would otherwise finish over a truncated object.
        self.sink.write_all(&trailer)?;
        let summary = SpillSummary {
            record_count: self.count,
            crc32c: crc,
        };
        Ok((self.sink, summary))
    }
}

/// What the acceptance manifest records for one finished part.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpillSummary {
    pub record_count: u32,
    pub crc32c: u32,
}

/// The reader-side expectations a consumer checks the header against.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpillBinding {
    pub index_generation: IndexGeneration,
    pub training_id: TrainingId,
    pub plan_id: PlanId,
    pub target_ordinal: SegmentOrdinal,
    pub dimension: u32,
    pub num_clusters: u32,
    pub num_segments: u32,
}

/// A validated spill part over an in-memory object. Whole-part residency
/// is the phase-1 contract: one part is bounded by the writer's byte
/// budget, and object-store range reads arrive with the streaming Reduce
/// of phase 2.
#[derive(Clone, Debug)]
pub struct SpillReader<'a> {
    bytes: &'a [u8],
    header_len: usize,
    identity: SpillIdentity,
    input_files: Vec<InputFile>,
    /// Declared input files, indexed for the per-record membership
    /// check.
    input_file_ids: BTreeSet<InputFileId>,
    record_count: u32,
    record_len: u32,
}

impl<'a> SpillReader<'a> {
    /// Validate a spill object against the expected binding and limits.
    ///
    /// The checksum is verified first; then the header, its binding, the
    /// exact record-boundary equation, and finally every record's
    /// invariants. No record is yielded before all of them pass.
    ///
    /// # Errors
    /// See [`SpillError`]: truncation, magic, versions, limits, binding
    /// mismatches, checksum failures, boundary violations and record
    /// invariant violations.
    ///
    /// # Panics
    /// Never: fixed-offset slices are guarded by the header bounds
    /// validated before them.
    pub fn open(
        bytes: &'a [u8],
        binding: &SpillBinding,
        limits: &SpillLimits,
    ) -> Result<Self, SpillError> {
        if bytes.len() as u64 > limits.max_object_bytes {
            return Err(SpillError::Limit("part exceeds max_object_bytes"));
        }
        let body = bytes
            .len()
            .checked_sub(TRAILER_LEN)
            .filter(|&len| len >= MIN_HEADER_LEN)
            .ok_or(SpillError::Truncated("header and trailer do not fit"))?;
        verify_trailer(bytes, body)?;
        let (identity, header_len) = parse_header(bytes, body, binding, limits)?;
        let input_files = parse_input_files(bytes, header_len, limits)?;
        let record_len = record_len(identity.dimension);
        let record_count = verify_record_boundary(bytes, body, header_len, record_len)?;
        let reader = Self {
            bytes,
            header_len,
            identity,
            input_file_ids: input_files.iter().map(|file| file.id).collect(),
            input_files,
            record_count,
            record_len,
        };
        // Validate every record's invariants up front so iteration can be
        // infallible.
        for record in reader.iter_raw() {
            validate_record(&reader, record)?;
        }
        Ok(reader)
    }

    /// The header identity this part declares (already binding-checked).
    #[must_use]
    pub const fn identity(&self) -> &SpillIdentity {
        &self.identity
    }

    /// The declared input-file mapping.
    #[must_use]
    pub fn input_files(&self) -> &[InputFile] {
        &self.input_files
    }

    /// The trailer's record count.
    #[must_use]
    pub const fn record_count(&self) -> u32 {
        self.record_count
    }

    /// Iterate all records. Infallible: [`SpillReader::open`] validated
    /// every record already.
    pub fn records(&self) -> impl Iterator<Item = SpillRecordView<'a>> + '_ {
        self.iter_raw()
    }

    fn iter_raw(&self) -> impl Iterator<Item = SpillRecordView<'a>> + '_ {
        let record_len = self.record_len as usize;
        let records =
            &self.bytes[self.header_len..self.header_len + record_len * self.record_count as usize];
        let code_len = record_code_len(self.identity.dimension) as usize;
        let refine_len = record_refine_code_len(self.identity.dimension) as usize;
        let fixed = usize::try_from(RECORD_FIXED_LEN).expect("constant fits usize");
        records
            .chunks_exact(record_len)
            .map(move |row| SpillRecordView {
                global_cluster_id: GlobalClusterId::new(u32::from_le_bytes(
                    row[0..4].try_into().expect("record layout"),
                )),
                input_file_id: InputFileId::new(u32::from_le_bytes(
                    row[4..8].try_into().expect("record layout"),
                )),
                physical_row_offset: PhysicalRowOffset::new(u32::from_le_bytes(
                    row[8..12].try_into().expect("record layout"),
                )),
                bias: f32::from_le_bytes(row[12..16].try_into().expect("record layout")),
                multiplier: f32::from_le_bytes(row[16..20].try_into().expect("record layout")),
                refine_scale: f32::from_le_bytes(row[20..24].try_into().expect("record layout")),
                code: &row[fixed..fixed + code_len],
                refine_code: &row[fixed + code_len..fixed + code_len + refine_len],
            })
    }
}

/// Verify the fixed trailer: magic, reserved bytes and the checksum over
/// header + records.
fn verify_trailer(bytes: &[u8], body: usize) -> Result<(), SpillError> {
    let trailer = &bytes[body..];
    if trailer[8..12] != TRAILER_MAGIC {
        return Err(SpillError::BadMagic);
    }
    if trailer[12..16] != [0; 4] {
        return Err(SpillError::Invalid("trailer reserved field is not zero"));
    }
    let stored_crc = u32::from_le_bytes(trailer[4..8].try_into().expect("16-byte trailer"));
    let computed_crc = crc32c(&bytes[..body]);
    if stored_crc != computed_crc {
        return Err(SpillError::ChecksumMismatch {
            stored: stored_crc,
            computed: computed_crc,
        });
    }
    Ok(())
}

/// Every header identity field must equal the reader's expectation.
fn check_binding(identity: &SpillIdentity, binding: &SpillBinding) -> Result<(), SpillError> {
    for (found, expected, field) in [
        (
            identity.index_generation.as_uuid(),
            binding.index_generation.as_uuid(),
            "index_generation",
        ),
        (
            identity.training_id.as_uuid(),
            binding.training_id.as_uuid(),
            "training_id",
        ),
        (
            identity.plan_id.as_uuid(),
            binding.plan_id.as_uuid(),
            "plan_id",
        ),
    ] {
        if found != expected {
            return Err(SpillError::IdentityMismatch { field });
        }
    }
    if identity.target_ordinal != binding.target_ordinal {
        return Err(SpillError::IdentityMismatch {
            field: "target_ordinal",
        });
    }
    if identity.dimension != binding.dimension {
        return Err(SpillError::IdentityMismatch { field: "dimension" });
    }
    if identity.num_clusters != binding.num_clusters {
        return Err(SpillError::IdentityMismatch {
            field: "num_clusters",
        });
    }
    if identity.num_segments != binding.num_segments {
        return Err(SpillError::IdentityMismatch {
            field: "num_segments",
        });
    }
    Ok(())
}

/// Parse and validate the header block against the expected binding.
///
/// # Panics
/// Never: every fixed-offset slice is guarded by the header bounds
/// checked before it.
#[allow(clippy::too_many_lines)] // one fixed field table, walked once
fn parse_header(
    bytes: &[u8],
    body: usize,
    binding: &SpillBinding,
    limits: &SpillLimits,
) -> Result<(SpillIdentity, usize), SpillError> {
    if bytes[..4] != MAGIC {
        return Err(SpillError::BadMagic);
    }
    let version = u16::from_le_bytes(bytes[4..6].try_into().expect("header magic bounds"));
    if version != HEADER_VERSION {
        return Err(SpillError::UnsupportedVersion { found: version });
    }
    if bytes[6..8] != [0; 2] {
        return Err(SpillError::Invalid("header reserved field is not zero"));
    }
    let header_len = u32::from_le_bytes(bytes[8..12].try_into().expect("header_len offset"));
    let header_len = usize::try_from(header_len).map_err(|_| SpillError::Overflow("header_len"))?;
    if header_len > usize::try_from(limits.max_header_bytes).unwrap_or(usize::MAX) {
        return Err(SpillError::Limit("header exceeds max_header_bytes"));
    }
    if header_len < MIN_HEADER_LEN || header_len > body {
        return Err(SpillError::Invalid("header_len out of bounds"));
    }
    let u32_at = |offset: usize| -> Result<u32, SpillError> {
        bytes
            .get(offset..offset + 4)
            .and_then(|chunk| chunk.try_into().ok())
            .map(u32::from_le_bytes)
            .ok_or(SpillError::Truncated("header field"))
    };
    let uuid_at = |offset: usize| -> Result<[u8; 16], SpillError> {
        bytes
            .get(offset..offset + 16)
            .and_then(|chunk| chunk.try_into().ok())
            .ok_or(SpillError::Truncated("header identity"))
    };
    let identity = SpillIdentity {
        index_generation: IndexGeneration::from_bytes(uuid_at(12)?),
        training_id: TrainingId::from_bytes(uuid_at(28)?),
        plan_id: PlanId::from_bytes(uuid_at(44)?),
        task_id: u32_at(60)?,
        attempt_id: u32_at(64)?,
        part_id: u32_at(68)?,
        target_ordinal: SegmentOrdinal::new(u32_at(72)?),
        dimension: u32_at(76)?,
        num_clusters: u32_at(80)?,
        num_segments: u32_at(84)?,
    };
    check_binding(&identity, binding)?;
    if identity.dimension == 0 || identity.dimension > limits.max_dimension {
        return Err(SpillError::Limit("dimension outside the allowed range"));
    }
    let record_version = u16::from_le_bytes(bytes[88..90].try_into().expect("record_version"));
    if record_version != RECORD_VERSION {
        return Err(SpillError::UnsupportedVersion {
            found: record_version,
        });
    }
    let scalar_field_count =
        u16::from_le_bytes(bytes[90..92].try_into().expect("scalar_field_count"));
    if scalar_field_count != 0 {
        return Err(SpillError::Unsupported(
            "scalar spill records are not supported by this release",
        ));
    }
    if bytes[92] != BITS_PER_DIM {
        return Err(SpillError::Invalid("bits_per_dim is fixed to 1"));
    }
    if bytes[93] != RefineEncoding::Sq8ResidualScale.code() {
        return Err(SpillError::Invalid(
            "refine_encoding is fixed to sq8_residual_scale",
        ));
    }
    if bytes[94..96] != [0; 2] {
        return Err(SpillError::Invalid("header reserved field is not zero"));
    }
    // The frozen K/S pair must form valid routing for record checks.
    ClusterRouting::new(identity.num_clusters, identity.num_segments)
        .map_err(|_| SpillError::Invalid("num_clusters/num_segments must satisfy 1 <= S <= K"))?;
    if bytes[100..108] != [0; 8] {
        return Err(SpillError::Invalid("header reserved field is not zero"));
    }
    Ok((identity, header_len))
}

/// Parse the variable input-file mapping that ends exactly at
/// `header_len`.
fn parse_input_files(
    bytes: &[u8],
    header_len: usize,
    limits: &SpillLimits,
) -> Result<Vec<InputFile>, SpillError> {
    let input_file_count = u32::from_le_bytes(bytes[96..100].try_into().expect("input files"));
    if input_file_count > limits.max_input_files {
        return Err(SpillError::Limit("input files exceed max_input_files"));
    }
    let mut cursor = MIN_HEADER_LEN;
    let mut seen = BTreeSet::new();
    let mut input_files = Vec::with_capacity(input_file_count as usize);
    for _ in 0..input_file_count {
        let id = u32::from_le_bytes(
            bytes
                .get(cursor..cursor + 4)
                .and_then(|chunk| chunk.try_into().ok())
                .ok_or(SpillError::Truncated("input-file entry"))?,
        );
        let identity_len = u32::from_le_bytes(
            bytes
                .get(cursor + 4..cursor + 8)
                .and_then(|chunk| chunk.try_into().ok())
                .ok_or(SpillError::Truncated("input-file entry"))?,
        );
        let identity_len =
            usize::try_from(identity_len).map_err(|_| SpillError::Overflow("identity length"))?;
        let end = cursor
            .checked_add(8)
            .and_then(|pos| pos.checked_add(identity_len))
            .ok_or(SpillError::Overflow("input-file entry"))?;
        if end > header_len {
            return Err(SpillError::Invalid("input-file mapping exceeds header_len"));
        }
        let identity = std::str::from_utf8(&bytes[cursor + 8..end])
            .map_err(|_| SpillError::Invalid("input-file identity is not UTF-8"))?
            .to_owned();
        if !seen.insert(id) {
            return Err(SpillError::Invalid(
                "duplicate input_file_id in the mapping",
            ));
        }
        input_files.push(InputFile {
            id: InputFileId::new(id),
            identity,
        });
        cursor = end;
    }
    if cursor != header_len {
        return Err(SpillError::Invalid(
            "input-file mapping does not end at header_len",
        ));
    }
    Ok(input_files)
}

/// The trailer count must exactly match the record bytes between the
/// header and the trailer.
fn verify_record_boundary(
    bytes: &[u8],
    body: usize,
    header_len: usize,
    record_len: u32,
) -> Result<u32, SpillError> {
    let record_count =
        u32::from_le_bytes(bytes[body..body + 4].try_into().expect("16-byte trailer"));
    let expected_records = body
        .checked_sub(header_len)
        .ok_or(SpillError::Invalid("header longer than the body"))?;
    if expected_records % record_len as usize != 0 {
        return Err(SpillError::Invalid("incomplete trailing record"));
    }
    if expected_records / record_len as usize != record_count as usize {
        return Err(SpillError::Invalid(
            "trailer count does not match the record bytes",
        ));
    }
    Ok(record_count)
}

fn validate_record(
    reader: &SpillReader<'_>,
    record: SpillRecordView<'_>,
) -> Result<(), SpillError> {
    let routing = ClusterRouting::new(reader.identity.num_clusters, reader.identity.num_segments)
        .expect("validated at open");
    if record.global_cluster_id.get() >= reader.identity.num_clusters {
        return Err(SpillError::Invalid("record cluster id out of range"));
    }
    if routing.ordinal(record.global_cluster_id.get()) != reader.identity.target_ordinal.get() {
        return Err(SpillError::Invalid(
            "record does not route to the part's target ordinal",
        ));
    }
    if !reader.input_file_ids.contains(&record.input_file_id) {
        return Err(SpillError::Invalid("record input_file_id is not declared"));
    }
    if !record.bias.is_finite() || !record.multiplier.is_finite() {
        return Err(SpillError::Invalid("record factors must be finite"));
    }
    if record.multiplier < 0.0 {
        return Err(SpillError::Invalid("record multiplier must be nonnegative"));
    }
    if record.multiplier == 0.0 && record.code.iter().any(|&byte| byte != 0) {
        return Err(SpillError::Invalid(
            "zero multiplier requires an exactly-zero residual",
        ));
    }
    if !record.refine_scale.is_finite() || record.refine_scale < 0.0 {
        return Err(SpillError::Invalid(
            "record refine scale must be finite and nonnegative",
        ));
    }
    if record.refine_scale == 0.0 && record.refine_code.iter().any(|&byte| byte != 0) {
        return Err(SpillError::Invalid(
            "zero refine scale requires an exactly-zero residual",
        ));
    }
    if (record.multiplier == 0.0) != (record.refine_scale == 0.0) {
        return Err(SpillError::Invalid(
            "the coarse and refine zero-residual sentinels must agree",
        ));
    }
    // Code tail bits must be clear.
    if crate::bitset::code_tail_bits_set(record.code, u64::from(reader.identity.dimension % 8)) {
        return Err(SpillError::Invalid("record code tail bits are set"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity(dimension: u32) -> SpillIdentity {
        // Fixed UUIDs so canonical-output comparisons are meaningful.
        let fixed = |low: u8| {
            let mut bytes = [0u8; 16];
            bytes[0] = 0x10;
            bytes[15] = low;
            bytes
        };
        SpillIdentity {
            index_generation: IndexGeneration::from_bytes(fixed(1)),
            training_id: TrainingId::from_bytes(fixed(2)),
            plan_id: PlanId::from_bytes(fixed(3)),
            task_id: 7,
            attempt_id: 2,
            part_id: 0,
            target_ordinal: SegmentOrdinal::new(1),
            dimension,
            num_clusters: 4,
            num_segments: 2,
        }
    }

    fn binding(identity: &SpillIdentity) -> SpillBinding {
        SpillBinding {
            index_generation: identity.index_generation,
            training_id: identity.training_id,
            plan_id: identity.plan_id,
            target_ordinal: identity.target_ordinal,
            dimension: identity.dimension,
            num_clusters: identity.num_clusters,
            num_segments: identity.num_segments,
        }
    }

    fn files() -> Vec<InputFile> {
        vec![
            InputFile {
                id: InputFileId::new(0),
                identity: "data/part-0000.parquet".to_owned(),
            },
            InputFile {
                id: InputFileId::new(3),
                identity: "data/part-0003.parquet".to_owned(),
            },
        ]
    }

    fn record(cluster: u32, code: Vec<u8>) -> SpillRecord {
        SpillRecord {
            global_cluster_id: GlobalClusterId::new(cluster),
            input_file_id: InputFileId::new(0),
            physical_row_offset: PhysicalRowOffset::new(42),
            bias: 1.5,
            multiplier: 2.5,
            refine_scale: 3.5,
            // Dimension 10: one signed SQ8 byte per dimension.
            refine_code: vec![0b0101_1010; 10],
            code,
        }
    }

    /// Clusters 2..4 route to ordinal 1 for K=4, S=2.
    fn written(dimension: u32) -> (SpillIdentity, Vec<u8>) {
        let id = identity(dimension);
        let mut writer = SpillWriter::new(Vec::new(), id, &files()).unwrap();
        writer
            .push(&record(2, vec![0b0101_0101, 0b0000_0011]))
            .unwrap();
        writer.push(&record(3, vec![0, 0])).unwrap();
        let (bytes, _) = writer.finish().unwrap();
        (id, bytes)
    }

    #[test]
    fn round_trip_preserves_records_and_mapping() {
        let (id, bytes) = written(10);
        let reader = SpillReader::open(&bytes, &binding(&id), &SpillLimits::default()).unwrap();
        assert_eq!(reader.record_count(), 2);
        assert_eq!(reader.identity().task_id, 7);
        assert_eq!(reader.identity().attempt_id, 2);
        assert_eq!(reader.input_files().len(), 2);
        assert_eq!(reader.input_files()[1].identity, "data/part-0003.parquet");
        let records: Vec<_> = reader.records().collect();
        assert_eq!(records[0].global_cluster_id, GlobalClusterId::new(2));
        assert_eq!(records[0].physical_row_offset, PhysicalRowOffset::new(42));
        assert_eq!(records[0].bias, 1.5);
        assert_eq!(records[0].multiplier, 2.5);
        assert_eq!(records[0].code, &[0b0101_0101, 0b0000_0011]);
        assert_eq!(records[0].refine_scale, 3.5);
        assert_eq!(records[0].refine_code, &[0b0101_1010; 10]);
        assert_eq!(records[1].global_cluster_id, GlobalClusterId::new(3));
        assert_eq!(records[1].code, &[0; 2]);
    }

    #[test]
    fn writer_enforces_routing_and_invariants() {
        let id = identity(10);
        let mut writer = SpillWriter::new(Vec::new(), id, &files()).unwrap();
        // Cluster 0 routes to ordinal 0, not this part's ordinal 1.
        assert!(writer.push(&record(0, vec![0, 0])).is_err());
        // Undeclared input file.
        let mut bad_file = record(2, vec![0, 0]);
        bad_file.input_file_id = InputFileId::new(5);
        assert!(writer.push(&bad_file).is_err());
        // Wrong code length.
        let bad_code = record(2, vec![0; 3]);
        assert!(writer.push(&bad_code).is_err());
        // Negative multiplier.
        let mut bad_factor = record(2, vec![0, 0]);
        bad_factor.multiplier = -1.0;
        assert!(writer.push(&bad_factor).is_err());
        // Zero multiplier with a set sign bit.
        let mut zero_residual = record(2, vec![0b0000_0001, 0]);
        zero_residual.multiplier = 0.0;
        assert!(writer.push(&zero_residual).is_err());
    }

    #[test]
    fn binding_mismatches_are_reported_per_field() {
        // One arm per field check_binding makes: each binding drift names
        // its own field, so a mislabeled or dropped check goes red.
        /// One binding field's drift, applied to a fresh binding copy.
        type FieldDrift = (&'static str, fn(&mut SpillBinding));
        let (id, bytes) = written(10);
        let drifts: [FieldDrift; 7] = [
            ("index_generation", |binding: &mut SpillBinding| {
                binding.index_generation = IndexGeneration::generate();
            }),
            ("training_id", |binding: &mut SpillBinding| {
                binding.training_id = TrainingId::generate();
            }),
            ("plan_id", |binding: &mut SpillBinding| {
                binding.plan_id = PlanId::generate();
            }),
            ("target_ordinal", |binding: &mut SpillBinding| {
                binding.target_ordinal = SegmentOrdinal::new(0);
            }),
            ("dimension", |binding: &mut SpillBinding| {
                binding.dimension = 12;
            }),
            ("num_clusters", |binding: &mut SpillBinding| {
                binding.num_clusters = 5;
            }),
            ("num_segments", |binding: &mut SpillBinding| {
                binding.num_segments = 3;
            }),
        ];
        for (field, drift) in drifts {
            let mut other = binding(&id);
            drift(&mut other);
            assert_eq!(
                SpillReader::open(&bytes, &other, &SpillLimits::default()).unwrap_err(),
                SpillError::IdentityMismatch { field },
                "field {field}"
            );
        }
    }

    /// Truncation is refused before any record is exposed. Payload
    /// corruption is pinned against the committed fixture, with an
    /// independent checksum, in `tests/spill_format.rs`.
    #[test]
    fn truncated_parts_are_rejected() {
        let (id, bytes) = written(10);
        // Truncate below the header.
        assert!(matches!(
            SpillReader::open(&bytes[..50], &binding(&id), &SpillLimits::default()).unwrap_err(),
            SpillError::Truncated(_)
        ));
        // One byte short of the declared length: the trailer boundary no
        // longer closes.
        let short = &bytes[..bytes.len() - 1];
        assert!(SpillReader::open(short, &binding(&id), &SpillLimits::default()).is_err());
    }

    #[test]
    fn unsupported_features_are_explicit() {
        let (id, mut bytes) = written(10);
        // Declare one scalar field without re-signing: checksum fails
        // first, so re-sign and expect the explicit unsupported error.
        bytes[90..92].copy_from_slice(&1u16.to_le_bytes());
        resign(&mut bytes);
        assert_eq!(
            SpillReader::open(&bytes, &binding(&id), &SpillLimits::default()).unwrap_err(),
            SpillError::Unsupported("scalar spill records are not supported by this release")
        );
        // Unknown header version.
        let (id, mut bytes) = written(10);
        bytes[4..6].copy_from_slice(&9u16.to_le_bytes());
        resign(&mut bytes);
        assert_eq!(
            SpillReader::open(&bytes, &binding(&id), &SpillLimits::default()).unwrap_err(),
            SpillError::UnsupportedVersion { found: 9 }
        );
    }

    #[test]
    fn limits_bound_header_and_files() {
        let (id, bytes) = written(10);
        let limits = SpillLimits {
            max_header_bytes: 100,
            ..SpillLimits::default()
        };
        assert_eq!(
            SpillReader::open(&bytes, &binding(&id), &limits).unwrap_err(),
            SpillError::Limit("header exceeds max_header_bytes")
        );
        let limits = SpillLimits {
            max_object_bytes: bytes.len() as u64 - 1,
            ..SpillLimits::default()
        };
        assert_eq!(
            SpillReader::open(&bytes, &binding(&id), &limits).unwrap_err(),
            SpillError::Limit("part exceeds max_object_bytes")
        );
        let limits = SpillLimits {
            max_input_files: 1,
            ..SpillLimits::default()
        };
        assert_eq!(
            SpillReader::open(&bytes, &binding(&id), &limits).unwrap_err(),
            SpillError::Limit("input files exceed max_input_files")
        );
    }

    #[test]
    fn record_invariants_are_validated_on_read() {
        let (id, mut bytes) = written(10);
        // Corrupt the first record's cluster id to one routing to another
        // ordinal (cluster 2 -> 0), then re-sign. Records start right
        // after the header.
        let first_record = bytes.len() - TRAILER_LEN - 2 * record_len(10) as usize;
        bytes[first_record] = 0;
        resign(&mut bytes);
        assert!(matches!(
            SpillReader::open(&bytes, &binding(&id), &SpillLimits::default()).unwrap_err(),
            SpillError::Invalid(_)
        ));
    }

    #[test]
    fn duplicated_mapping_ids_are_rejected() {
        let id = identity(10);
        let duplicated = vec![
            InputFile {
                id: InputFileId::new(1),
                identity: "a".to_owned(),
            },
            InputFile {
                id: InputFileId::new(1),
                identity: "b".to_owned(),
            },
        ];
        let writer = SpillWriter::new(Vec::new(), id, &duplicated).unwrap();
        let (bytes, _) = writer.finish().unwrap();
        assert_eq!(
            SpillReader::open(&bytes, &binding(&id), &SpillLimits::default()).unwrap_err(),
            SpillError::Invalid("duplicate input_file_id in the mapping")
        );
    }

    #[test]
    fn writer_rejects_set_code_tail_bits() {
        let id = identity(10);
        let mut writer = SpillWriter::new(Vec::new(), id, &files()).unwrap();
        // Dimension 10 uses 2 bits of the last code byte; the high six must
        // stay clear, exactly as the reader requires.
        assert_eq!(
            writer
                .push(&record(2, vec![0b0101_0101, 0b1111_1111]))
                .unwrap_err(),
            SpillError::Invalid("record code tail bits are set")
        );
    }

    /// A sink that fails partway through: after one failed record write the
    /// writer is poisoned and `finish` refuses instead of emitting a valid
    /// trailer over the truncated object.
    #[derive(Debug)]
    struct FailingSink {
        written: usize,
        fail_at: usize,
    }

    impl std::io::Write for FailingSink {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            // Consume up to the failure point, then fail — the shape of a
            // short write into a full local file.
            let remaining = self.fail_at.saturating_sub(self.written);
            let take = buf.len().min(remaining);
            self.written += take;
            if take == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::WriteZero,
                    "sink is full",
                ));
            }
            Ok(take)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn failed_sink_poisons_the_writer() {
        let id = identity(10);
        let header_len = MIN_HEADER_LEN + files()[0].identity.len() * 2 + 8 * 2;
        // The header succeeds; the first record write fails.
        let mut writer = SpillWriter::new(
            FailingSink {
                written: 0,
                fail_at: header_len,
            },
            id,
            &files(),
        )
        .unwrap();
        let record = record(2, vec![0b0101_0101, 0b0000_0011]);
        let err = writer.push(&record).unwrap_err();
        assert!(matches!(err, SpillError::Io { .. }), "{err}");
        // Every later call fails with the recorded error — including the
        // trailer write that would otherwise report a valid count/CRC.
        let err = writer.push(&record).unwrap_err();
        assert!(matches!(err, SpillError::Io { .. }), "{err}");
        let err = writer.finish().unwrap_err();
        assert!(matches!(err, SpillError::Io { .. }), "{err}");
    }

    #[test]
    fn zero_dimension_is_rejected_by_the_writer() {
        let id = identity(0);
        let result = SpillWriter::new(Vec::new(), id, &files());
        assert!(matches!(
            result,
            Err(SpillError::Limit("dimension outside the allowed range"))
        ));
    }

    /// Recompute the trailer checksum after mutating header/record bytes.
    fn resign(bytes: &mut [u8]) {
        let body = bytes.len() - TRAILER_LEN;
        let crc = crc32c(&bytes[..body]);
        bytes[body + 4..body + 8].copy_from_slice(&crc.to_le_bytes());
    }
}
