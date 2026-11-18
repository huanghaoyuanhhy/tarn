//! Validating `.tidx` segment reader (TIDX design §3, §4.6, §8.3, §10.2).
//!
//! Opening a segment performs the full structural contract against an
//! externally fixed identity: tail anchors, envelope equations, checksums,
//! section catalog, required components, and the complete chunk topology
//! (contiguous chunk ids, cluster ranges, routing intervals, occupancy
//! disjointness). Payload checksums are verified when a section or chunk
//! is read; `verify` performs the whole pass for the publish gate.
//!
//! The reader allocates only after declared counts pass the checked
//! arithmetic and [`ReadLimits`]; a valid-but-oversized object is a
//! resource error, never a crash. Returned vectors are ordinary heap
//! allocations — on-disk alignment says nothing about the base address of
//! in-memory buffers, and this crate has no `unsafe` to claim otherwise.

use crate::identity::{ChunkId, IndexGeneration, LocalFileId, PhysicalRowOffset, SegmentId};
use crate::plan::refine_code_len_bytes;

use super::records::{
    ChunkData, ChunkDirEntry, ChunkRowRef, ClusterDirEntry, FileManifest, ManifestFile,
    RefineRowRef, SubsectionLayout, VectorConfig, decode_f32_values, refine_region_len,
    validate_row, validate_row_with_refine,
};
use super::{
    CHUNK_ALIGN, CHUNK_HEADER_LEN, FOOTER_HEADER_LEN, FORMAT_MAJOR, MAGIC, MAX_SECTIONS,
    MAX_TAIL_BYTES, MIN_FILE_LEN, PREFIX_LEN, SECTION_ALIGN, SECTION_ENTRY_LEN,
    SUBSECTION_ENTRY_LEN, SectionKind, SubsectionKind, TRAILER_LEN, TidxError, VECTOR_SUBSECTIONS,
    align_up, to_usize,
};

/// The externally fixed identity a reader checks the object against
/// (TIDX design §3.5): the meta's file length plus the two UUIDs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SegmentIdentity {
    pub file_len: u64,
    pub index_generation: IndexGeneration,
    pub segment_id: SegmentId,
}

/// Reader resource caps, checked before allocating from declared counts.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReadLimits {
    pub max_dimension: u32,
    pub max_files: u32,
    pub max_string_bytes: u64,
    pub max_clusters: u32,
    pub max_chunks: u32,
    pub max_chunk_payload_bytes: u64,
}

impl Default for ReadLimits {
    fn default() -> Self {
        Self {
            max_dimension: 1 << 20,
            max_files: 100_000,
            max_string_bytes: 64 * 1024 * 1024,
            max_clusters: 1 << 20,
            max_chunks: 1 << 22,
            max_chunk_payload_bytes: 256 * 1024 * 1024,
        }
    }
}

/// One parsed footer section entry.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
/// One parsed footer section entry: the bounded-readback view exposes the
/// same fields the whole-object reader validates.
pub(crate) struct SectionEntry {
    pub(crate) section_id: u32,
    pub(crate) kind_code: u16,
    pub(crate) version: u16,
    pub(crate) required: bool,
    pub(crate) alignment_log2: u8,
    pub(crate) offset: u64,
    pub(crate) payload_len: u64,
    pub(crate) stored_len: u64,
    pub(crate) item_count: u64,
    pub(crate) payload_crc32c: u32,
}

/// A validated segment over an in-memory object. Object-store range
/// reads arrive with the phase-3 query path; the validation contract is
/// identical because every check is expressed against the byte buffer.
#[derive(Clone, Debug)]
pub struct TidxReader<'a> {
    buf: &'a [u8],
    footer_offset: u64,
    sections: Vec<SectionEntry>,
    identity_generation: IndexGeneration,
    identity_segment: SegmentId,
    config: VectorConfig,
    manifest: FileManifest,
    clusters: Vec<ClusterDirEntry>,
    chunks: Vec<ChunkDirEntry>,
    limits: ReadLimits,
}

impl<'a> TidxReader<'a> {
    /// Open and fully validate a segment against the expected identity.
    ///
    /// # Errors
    /// Every failure mode of [`TidxError`]: identity mismatch, truncation,
    /// magic, versions, checksums, reserved fields, envelope equations,
    /// missing/unknown components, topology violations and limits.
    pub fn open(
        buf: &'a [u8],
        expected: &SegmentIdentity,
        limits: ReadLimits,
    ) -> Result<Self, TidxError> {
        let file_len = u64::try_from(buf.len()).map_err(|_| TidxError::Overflow("file length"))?;
        if file_len != expected.file_len {
            return Err(TidxError::IdentityMismatch {
                expected: expected.file_len.to_string(),
                found: file_len.to_string(),
            });
        }
        if file_len < MIN_FILE_LEN {
            return Err(TidxError::Truncated(
                "file shorter than the prefix + footer + trailer envelope".to_owned(),
            ));
        }
        validate_prefix(buf)?;
        let (footer_offset, footer_len, stored_footer_crc) = validate_trailer(buf, file_len)?;
        let footer = &buf[to_usize(footer_offset, "footer offset")?
            ..to_usize(footer_offset + footer_len, "footer end")?];
        let computed_footer_crc = crate::crc32c::crc32c(footer);
        if computed_footer_crc != stored_footer_crc {
            return Err(TidxError::Checksum {
                location: "footer",
                stored: stored_footer_crc,
                computed: computed_footer_crc,
            });
        }
        if footer[0..16] != expected.index_generation.as_bytes() {
            return Err(TidxError::IdentityMismatch {
                expected: expected.index_generation.to_string(),
                found: format_hex(&footer[0..16]),
            });
        }
        if footer[16..32] != expected.segment_id.as_bytes() {
            return Err(TidxError::IdentityMismatch {
                expected: expected.segment_id.to_string(),
                found: format_hex(&footer[16..32]),
            });
        }
        let sections = parse_section_catalog(footer, footer_offset)?;
        let payload = |kind: SectionKind| -> Result<&'a [u8], TidxError> {
            section_payload_static(buf, &sections, kind)
        };
        let config = VectorConfig::decode(payload(SectionKind::VectorConfig)?)?;
        if config.dimension > limits.max_dimension {
            return Err(TidxError::Limit(format!(
                "dimension {} exceeds the limit {}",
                config.dimension, limits.max_dimension
            )));
        }
        let manifest = FileManifest::decode(
            payload(SectionKind::FileManifest)?,
            limits.max_files,
            limits.max_string_bytes,
        )?;
        let clusters =
            parse_cluster_directory(&config, payload(SectionKind::ClusterDirectory)?, &limits)?;
        let chunks = parse_chunk_directory(payload(SectionKind::ChunkDirectory)?, &limits)?;
        validate_topology(&config, &clusters, &chunks)?;
        validate_occupancy(&sections, &chunks, config.dimension, footer_offset)?;
        Ok(Self {
            buf,
            footer_offset,
            sections,
            identity_generation: expected.index_generation,
            identity_segment: expected.segment_id,
            config,
            manifest,
            clusters,
            chunks,
            limits,
        })
    }

    /// The generation this object was validated against.
    #[must_use]
    pub const fn index_generation(&self) -> IndexGeneration {
        self.identity_generation
    }

    /// The segment id this object was validated against.
    #[must_use]
    pub const fn segment_id(&self) -> SegmentId {
        self.identity_segment
    }

    /// The validated physical configuration.
    #[must_use]
    pub const fn vector_config(&self) -> &VectorConfig {
        &self.config
    }

    /// The validated local file manifest.
    #[must_use]
    pub fn file_manifest(&self) -> &[ManifestFile] {
        &self.manifest.files
    }

    /// The validated cluster directory, in local cluster order.
    #[must_use]
    pub fn cluster_directory(&self) -> &[ClusterDirEntry] {
        &self.clusters
    }

    /// The validated chunk directory, in chunk-id order.
    #[must_use]
    pub fn chunk_directory(&self) -> &[ChunkDirEntry] {
        &self.chunks
    }

    /// The file-absolute offset of the footer, as published in the meta's
    /// `footer_offset` descriptor.
    #[must_use]
    pub const fn footer_offset(&self) -> u64 {
        self.footer_offset
    }

    /// Re-validate one chunk's payload and refine block without
    /// materializing its rows.
    ///
    /// # Errors
    /// Unknown chunk id, limits, checksum, header/directory mismatch,
    /// sub-section structural violations and row invariant violations.
    fn validate_chunk(&self, chunk_id: ChunkId) -> Result<(), TidxError> {
        let (payload, layout, entry) = self.chunk_payload(chunk_id)?;
        let refine = self.refine_block(entry)?;
        validate_chunk_rows_with_refine(payload, refine, &layout, &self.config, &self.manifest)
    }

    /// Read, checksum and decode one chunk, refine block included.
    ///
    /// # Errors
    /// Unknown chunk id, checksum failure, header/directory mismatch,
    /// sub-section structural violations, row invariant violations,
    /// limits.
    pub fn read_chunk(&self, chunk_id: ChunkId) -> Result<ChunkData, TidxError> {
        let (payload, layout, entry) = self.chunk_payload(chunk_id)?;
        let refine = self.refine_block(entry)?;
        decode_chunk_rows(
            payload,
            refine,
            &layout,
            entry,
            &self.config,
            &self.manifest,
        )
    }

    /// Locate and checksum one chunk's refine block. Its length is derived
    /// from the row count and dimension, never stored.
    ///
    /// # Errors
    /// Limits, checksum failure, or an out-of-bounds extent.
    fn refine_block(&self, entry: &ChunkDirEntry) -> Result<&'a [u8], TidxError> {
        let len = refine_region_len(entry.row_count, self.config.dimension);
        if len > self.limits.max_chunk_payload_bytes {
            return Err(TidxError::Limit(format!(
                "chunk refine block {len} exceeds the read limit {}",
                self.limits.max_chunk_payload_bytes
            )));
        }
        let base = to_usize(entry.refine_offset, "refine offset")?;
        let end = base
            .checked_add(to_usize(len, "refine length")?)
            .ok_or(TidxError::Overflow("refine end"))?;
        if end > self.buf.len() {
            return Err(TidxError::Truncated(
                "chunk refine block exceeds the object".to_owned(),
            ));
        }
        let refine = &self.buf[base..end];
        let computed = crate::crc32c::crc32c(refine);
        if computed != entry.refine_crc32c {
            return Err(TidxError::Checksum {
                location: "chunk refine block",
                stored: entry.refine_crc32c,
                computed,
            });
        }
        Ok(refine)
    }

    /// Locate, checksum and structurally validate one chunk payload.
    ///
    /// # Errors
    /// Unknown chunk id, limits, checksum failure, header/directory
    /// mismatch and sub-section structural violations.
    fn chunk_payload(
        &self,
        chunk_id: ChunkId,
    ) -> Result<(&[u8], ChunkLayout, &ChunkDirEntry), TidxError> {
        let entry = self
            .chunks
            .get(to_usize(u64::from(chunk_id.get()), "chunk id")?)
            .ok_or_else(|| {
                TidxError::Corrupt(format!("chunk {chunk_id} is outside the directory"))
            })?;
        if entry.chunk_id != chunk_id {
            return Err(TidxError::Corrupt(format!(
                "chunk directory entry {chunk_id} claims chunk id {}",
                entry.chunk_id
            )));
        }
        if entry.payload_len > self.limits.max_chunk_payload_bytes {
            return Err(TidxError::Limit(format!(
                "chunk payload {} exceeds the read limit {}",
                entry.payload_len, self.limits.max_chunk_payload_bytes
            )));
        }
        let base = to_usize(entry.offset, "chunk offset")?;
        let end = base
            .checked_add(to_usize(entry.payload_len, "chunk payload")?)
            .ok_or(TidxError::Overflow("chunk end"))?;
        let payload = &self.buf[base..end];
        let computed = crate::crc32c::crc32c(payload);
        if computed != entry.payload_crc32c {
            return Err(TidxError::Checksum {
                location: "chunk payload",
                stored: entry.payload_crc32c,
                computed,
            });
        }
        let layout = parse_chunk_layout(payload, entry, self.config.dimension)?;
        // Sub-sections must not overlap each other.
        let mut spans: Vec<(u64, u64)> = layout
            .subsections
            .iter()
            .map(|section| (section.offset, section.offset + section.length))
            .collect();
        spans.sort_unstable();
        for pair in spans.windows(2) {
            if pair[0].1 > pair[1].0 {
                return Err(TidxError::Corrupt("sub-sections overlap".to_owned()));
            }
        }
        Ok((payload, layout, entry))
    }

    /// The publish-gate pass: re-verify every required section payload and
    /// every chunk (structure was already validated at open). The
    /// centroid/rotation semantics are not the object's business — they
    /// live in the shared training artifact — so the gate covers the four
    /// required sections plus the full chunk topology (TIDX design
    /// §10.2).
    ///
    /// # Errors
    /// The first checksum, structural or semantic failure encountered.
    pub fn verify(&self) -> Result<(), TidxError> {
        for kind in [
            SectionKind::VectorConfig,
            SectionKind::FileManifest,
            SectionKind::ClusterDirectory,
            SectionKind::ChunkDirectory,
        ] {
            self.section_payload(kind)?;
        }
        // Positions, not declared ids: open enforces `chunk_id == index`,
        // and walking the directory's own claims here would let a
        // duplicate id skip a slot that the gate is meant to cover.
        for index in 0..self.chunks.len() {
            let chunk_id =
                ChunkId::new(u32::try_from(index).map_err(|_| TidxError::Overflow("chunk count"))?);
            self.validate_chunk(chunk_id)?;
        }
        Ok(())
    }

    /// Locate a section's payload and verify its CRC.
    fn section_payload(&self, kind: SectionKind) -> Result<&'a [u8], TidxError> {
        section_payload_static(self.buf, &self.sections, kind)
    }
}

/// Prefix validation: magic and format version (TIDX design §3.4).
fn validate_prefix(buf: &[u8]) -> Result<(), TidxError> {
    if buf.len() < 16 || buf[0..4] != MAGIC {
        return Err(TidxError::BadMagic);
    }
    let major = u16::from_le_bytes(buf[4..6].try_into().expect("16B prefix"));
    if major != FORMAT_MAJOR {
        return Err(TidxError::UnsupportedFormatVersion { found_major: major });
    }
    if u32::from_le_bytes(buf[8..12].try_into().expect("16B prefix")) != 16 {
        return Err(TidxError::Corrupt("prefix_len must be 16".to_owned()));
    }
    if buf[12..16] != [0; 4] {
        return Err(TidxError::Corrupt(
            "prefix reserved field is not zero".to_owned(),
        ));
    }
    Ok(())
}

/// Trailer validation and footer-envelope equations (TIDX design §3.1).
/// Returns `(footer_offset, footer_len, stored footer crc)`.
fn validate_trailer(buf: &[u8], file_len: u64) -> Result<(u64, u64, u32), TidxError> {
    let trailer = &buf[to_usize(file_len - TRAILER_LEN, "trailer offset")?..];
    validate_trailer_bytes(trailer, file_len)
}

/// The same validation over an already-extracted 64-byte trailer slice —
/// the bounded-readback path (`verify.rs`) parses the suffix without the
/// whole object resident.
pub(crate) fn validate_trailer_bytes(
    trailer: &[u8],
    file_len: u64,
) -> Result<(u64, u64, u32), TidxError> {
    if trailer.len() != usize::try_from(TRAILER_LEN).map_err(|_| TidxError::Overflow("trailer"))? {
        return Err(TidxError::Truncated("trailer".to_owned()));
    }
    if trailer[60..64] != MAGIC {
        return Err(TidxError::BadMagic);
    }
    if u64::from(u32::from_le_bytes(
        trailer[4..8].try_into().expect("64B trailer"),
    )) != TRAILER_LEN
    {
        return Err(TidxError::Corrupt("trailer_len must be 64".to_owned()));
    }
    let major = u16::from_le_bytes(trailer[0..2].try_into().expect("64B trailer"));
    if major != FORMAT_MAJOR {
        return Err(TidxError::UnsupportedFormatVersion { found_major: major });
    }
    if u64::from_le_bytes(trailer[40..48].try_into().expect("64B trailer")) != 0 {
        return Err(TidxError::Corrupt("trailer flags are not zero".to_owned()));
    }
    if trailer[48..60] != [0; 12] {
        return Err(TidxError::Corrupt(
            "trailer reserved field is not zero".to_owned(),
        ));
    }
    let declared_len = u64::from_le_bytes(trailer[24..32].try_into().expect("64B trailer"));
    if declared_len != file_len {
        return Err(TidxError::Corrupt(format!(
            "trailer file_len {declared_len} does not match the object length {file_len}"
        )));
    }
    let stored = u32::from_le_bytes(trailer[36..40].try_into().expect("64B trailer"));
    let mut zeroed = [0u8; 64];
    zeroed.copy_from_slice(trailer);
    zeroed[36..40].fill(0);
    let computed = crate::crc32c::crc32c(&zeroed);
    if stored != computed {
        return Err(TidxError::Checksum {
            location: "trailer",
            stored,
            computed,
        });
    }
    let footer_offset = u64::from_le_bytes(trailer[8..16].try_into().expect("64B trailer"));
    let footer_len = u64::from_le_bytes(trailer[16..24].try_into().expect("64B trailer"));
    validate_footer_envelope(footer_offset, footer_len, file_len)?;
    Ok((
        footer_offset,
        footer_len,
        u32::from_le_bytes(trailer[32..36].try_into().expect("64B trailer")),
    ))
}

/// The envelope equations of design §3.1.
fn validate_footer_envelope(
    footer_offset: u64,
    footer_len: u64,
    file_len: u64,
) -> Result<(), TidxError> {
    if footer_offset < PREFIX_LEN || !footer_offset.is_multiple_of(SECTION_ALIGN) {
        return Err(TidxError::Corrupt(format!(
            "footer_offset {footer_offset} is below the prefix or not 8 B aligned"
        )));
    }
    if footer_len < FOOTER_HEADER_LEN {
        return Err(TidxError::Corrupt(
            "footer_len below the fixed header".to_owned(),
        ));
    }
    let footer_end = footer_offset
        .checked_add(footer_len)
        .ok_or(TidxError::Overflow("footer end"))?;
    if footer_end != file_len - TRAILER_LEN {
        return Err(TidxError::Corrupt(
            "footer must sit flush against the trailer".to_owned(),
        ));
    }
    if footer_len
        .checked_add(TRAILER_LEN)
        .ok_or(TidxError::Overflow("tail size"))?
        > MAX_TAIL_BYTES
    {
        return Err(TidxError::Corrupt(format!(
            "footer + trailer exceed the {MAX_TAIL_BYTES}-byte tail window"
        )));
    }
    Ok(())
}

/// Parse and validate the footer header and every section entry
/// (TIDX design §3.2, §3.3, §3.5), including the required-kind check.
pub(crate) fn parse_section_catalog(
    footer: &[u8],
    footer_offset: u64,
) -> Result<Vec<SectionEntry>, TidxError> {
    let required_features = u64::from_le_bytes(footer[32..40].try_into().expect("footer"));
    if required_features != 0 {
        return Err(TidxError::UnsupportedFeature(format!(
            "unknown required features {required_features:#x}"
        )));
    }
    // optional_features is informational; unknown bits carry no required
    // semantics and cannot enable missing capabilities.
    let section_count = u32::from_le_bytes(footer[48..52].try_into().expect("footer"));
    if section_count > MAX_SECTIONS {
        return Err(TidxError::Limit(format!(
            "footer declares {section_count} sections above the {MAX_SECTIONS} limit"
        )));
    }
    if u64::from(u16::from_le_bytes(
        footer[52..54].try_into().expect("footer"),
    )) != SECTION_ENTRY_LEN
    {
        return Err(TidxError::Corrupt(
            "section_entry_size must be 64".to_owned(),
        ));
    }
    if u64::from(u16::from_le_bytes(
        footer[54..56].try_into().expect("footer"),
    )) != FOOTER_HEADER_LEN
    {
        return Err(TidxError::Corrupt(
            "footer_header_len must be 64".to_owned(),
        ));
    }
    if footer[56..64] != [0; 8] {
        return Err(TidxError::Corrupt(
            "footer header reserved field is not zero".to_owned(),
        ));
    }
    let expected_footer_len = FOOTER_HEADER_LEN
        .checked_add(
            SECTION_ENTRY_LEN
                .checked_mul(u64::from(section_count))
                .ok_or(TidxError::Overflow("footer length"))?,
        )
        .ok_or(TidxError::Overflow("footer length"))?;
    if u64::try_from(footer.len()).map_err(|_| TidxError::Overflow("footer length"))?
        != expected_footer_len
    {
        return Err(TidxError::Corrupt(format!(
            "footer_len {} does not match {section_count} sections",
            footer.len()
        )));
    }
    let mut sections = Vec::with_capacity(to_usize(u64::from(section_count), "section count")?);
    let mut seen_ids = std::collections::BTreeSet::new();
    let mut seen_kinds = std::collections::BTreeSet::new();
    for index in 0..section_count {
        let base = to_usize(
            FOOTER_HEADER_LEN + u64::from(index) * SECTION_ENTRY_LEN,
            "section entry offset",
        )?;
        let entry = parse_section_entry(&footer[base..base + 64], footer_offset)?;
        validate_entry(&entry, &mut seen_ids, &mut seen_kinds)?;
        sections.push(entry);
    }
    validate_required_kinds(&sections)?;
    Ok(sections)
}

/// Per-entry rules: ids and kinds are unique, a kind this release does not
/// implement may only be skipped, and unknown kinds are skippable only when
/// optional.
fn validate_entry(
    entry: &SectionEntry,
    seen_ids: &mut std::collections::BTreeSet<u32>,
    seen_kinds: &mut std::collections::BTreeSet<u16>,
) -> Result<(), TidxError> {
    if !seen_ids.insert(entry.section_id) {
        return Err(TidxError::Corrupt(format!(
            "duplicate section_id {}",
            entry.section_id
        )));
    }
    let Some(kind) = SectionKind::from_code(entry.kind_code) else {
        // Unknown kinds are skippable only when optional.
        if entry.required {
            return Err(TidxError::UnsupportedComponent {
                kind: u32::from(entry.kind_code),
                version: entry.version,
            });
        }
        return Ok(());
    };
    if !seen_kinds.insert(entry.kind_code) {
        return Err(TidxError::Corrupt(format!(
            "duplicate section kind {}",
            entry.kind_code
        )));
    }
    if entry.version != 1 {
        return Err(TidxError::UnsupportedComponent {
            kind: u32::from(entry.kind_code),
            version: entry.version,
        });
    }
    // This release implements exactly the required pure-vector kinds. The
    // remaining known kinds (scalar 5..=7, MinMax 8..=9, ScalarValues 10)
    // are reserved: carrying one as a required component would force the
    // reader to honour a section it does not understand, so only an
    // optional entry may be skipped — and silently dropping a required one
    // would be misreported later as a missing required kind.
    if entry.required && !kind.is_required() {
        return Err(TidxError::UnsupportedComponent {
            kind: u32::from(entry.kind_code),
            version: entry.version,
        });
    }
    Ok(())
}

fn validate_required_kinds(sections: &[SectionEntry]) -> Result<(), TidxError> {
    for kind in SectionKind::ALL {
        if !kind.is_required() {
            continue;
        }
        if !sections.iter().any(|entry| entry.kind_code == kind.code()) {
            return Err(TidxError::Corrupt(format!(
                "missing required section kind {}",
                kind.code()
            )));
        }
    }
    Ok(())
}

fn parse_section_entry(bytes: &[u8], footer_offset: u64) -> Result<SectionEntry, TidxError> {
    let u32_at = |offset: usize| {
        u32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("64B entry"))
    };
    let u16_at = |offset: usize| {
        u16::from_le_bytes(bytes[offset..offset + 2].try_into().expect("64B entry"))
    };
    let u64_at = |offset: usize| {
        u64::from_le_bytes(bytes[offset..offset + 8].try_into().expect("64B entry"))
    };
    let flags = u32_at(8);
    if flags & !1 != 0 {
        return Err(TidxError::Corrupt(
            "section entry flag bits beyond REQUIRED are not zero".to_owned(),
        ));
    }
    let alignment_log2 = bytes[14];
    if alignment_log2 != 3 && alignment_log2 != 6 {
        return Err(TidxError::Corrupt(format!(
            "alignment_log2 {alignment_log2} is neither 3 nor 6"
        )));
    }
    if bytes[15] != 0 || bytes[52..64] != [0; 12] {
        return Err(TidxError::Corrupt(
            "section entry reserved fields are not zero".to_owned(),
        ));
    }
    let codec = u16_at(12);
    if codec != 0 {
        return Err(TidxError::UnsupportedCodec { codec });
    }
    let alignment = 1u64 << alignment_log2;
    let offset = u64_at(16);
    let payload_len = u64_at(24);
    let stored_len = u64_at(32);
    if align_up(payload_len, alignment) != Some(stored_len) {
        return Err(TidxError::Corrupt(format!(
            "stored_len {stored_len} is not align_up(payload_len {payload_len}, {alignment})"
        )));
    }
    if offset < PREFIX_LEN || offset % alignment != 0 {
        return Err(TidxError::Corrupt(format!(
            "section offset {offset} is below the prefix or misaligned"
        )));
    }
    let end = offset
        .checked_add(stored_len)
        .ok_or(TidxError::Overflow("section end"))?;
    if end > footer_offset {
        return Err(TidxError::Corrupt(
            "section extends into the footer".to_owned(),
        ));
    }
    Ok(SectionEntry {
        section_id: u32_at(0),
        kind_code: u16_at(4),
        version: u16_at(6),
        required: flags & 1 == 1,
        alignment_log2,
        offset,
        payload_len,
        stored_len,
        item_count: u64_at(40),
        payload_crc32c: u32_at(48),
    })
}

/// The cluster directory: local count must equal the routing interval.
pub(crate) fn parse_cluster_directory(
    config: &VectorConfig,
    bytes: &[u8],
    limits: &ReadLimits,
) -> Result<Vec<ClusterDirEntry>, TidxError> {
    let declared = declared_count(bytes, "ClusterDirectory")?;
    if declared != config.num_clusters {
        return Err(TidxError::Corrupt(format!(
            "ClusterDirectory declares {declared} entries, the routing interval has {}",
            config.num_clusters
        )));
    }
    if declared > limits.max_clusters {
        return Err(TidxError::Limit(format!(
            "cluster count {declared} exceeds the limit {}",
            limits.max_clusters
        )));
    }
    ClusterDirEntry::decode_all(bytes, declared)
}

pub(crate) fn parse_chunk_directory(
    bytes: &[u8],
    limits: &ReadLimits,
) -> Result<Vec<ChunkDirEntry>, TidxError> {
    let declared = declared_count(bytes, "ChunkDirectory")?;
    if declared > limits.max_chunks {
        return Err(TidxError::Limit(format!(
            "chunk count {declared} exceeds the limit {}",
            limits.max_chunks
        )));
    }
    ChunkDirEntry::decode_all(bytes, declared)
}

fn declared_count(bytes: &[u8], what: &'static str) -> Result<u32, TidxError> {
    bytes
        .get(0..4)
        .and_then(|chunk| chunk.try_into().ok())
        .map(u32::from_le_bytes)
        .ok_or_else(|| TidxError::Truncated(format!("{what} header")))
}

fn section_payload_static<'a>(
    buf: &'a [u8],
    sections: &[SectionEntry],
    kind: SectionKind,
) -> Result<&'a [u8], TidxError> {
    let entry = sections
        .iter()
        .find(|entry| entry.kind_code == kind.code())
        .ok_or_else(|| TidxError::Corrupt(format!("missing section kind {}", kind.code())))?;
    let base = to_usize(entry.offset, "section offset")?;
    let end = base
        .checked_add(to_usize(entry.payload_len, "section payload")?)
        .ok_or(TidxError::Overflow("section end"))?;
    let payload = buf
        .get(base..end)
        .ok_or_else(|| TidxError::Corrupt("section payload out of bounds".to_owned()))?;
    let computed = crate::crc32c::crc32c(payload);
    if computed != entry.payload_crc32c {
        return Err(TidxError::Checksum {
            location: kind.name(),
            stored: entry.payload_crc32c,
            computed,
        });
    }
    Ok(payload)
}

/// A chunk's parsed sub-section layout, all values validated.
pub(crate) struct ChunkLayout {
    pub(crate) row_count: u32,
    pub(crate) code_len: usize,
    pub(crate) subsections: [SubsectionLayout; 4],
}

/// Parse and cross-check the chunk header and sub-section directory
/// (TIDX design §4.3, §4.4, §4.6) against the validated directory entry.
pub(crate) fn parse_chunk_layout(
    payload: &[u8],
    entry: &ChunkDirEntry,
    dimension: u32,
) -> Result<ChunkLayout, TidxError> {
    let directory_min = CHUNK_HEADER_LEN + SUBSECTION_ENTRY_LEN * 4;
    if u64::try_from(payload.len()).map_err(|_| TidxError::Overflow("payload length"))?
        < directory_min
    {
        return Err(TidxError::Truncated(
            "chunk payload shorter than header + directory".to_owned(),
        ));
    }
    validate_chunk_header(payload, entry)?;
    let row_count = entry.row_count;
    let code_len = to_usize(u64::from(dimension).div_ceil(8), "code length")?;
    let subsections = parse_subsection_directory(payload, entry)?;
    let mut layout = ChunkLayout {
        row_count,
        code_len,
        subsections: [SubsectionLayout::PLACEHOLDER; 4],
    };
    let n = u64::from(row_count);
    let expected = [
        (
            n.checked_mul(code_len as u64)
                .ok_or(TidxError::Overflow("codes length"))?,
            "codes",
        ),
        (
            n.checked_mul(4).ok_or(TidxError::Overflow("bias length"))?,
            "bias",
        ),
        (
            n.checked_mul(4)
                .ok_or(TidxError::Overflow("multiplier length"))?,
            "multiplier",
        ),
        (
            n.checked_mul(8)
                .ok_or(TidxError::Overflow("locator length"))?,
            "locators",
        ),
    ];
    for (slot, (length, what)) in expected.iter().enumerate() {
        let Some(section) = subsections[slot] else {
            return Err(TidxError::Corrupt(format!("missing {what} sub-section")));
        };
        if section.length != *length {
            return Err(TidxError::Corrupt(format!(
                "{what} sub-section holds {} bytes, expected {length}",
                section.length
            )));
        }
        if section.item_count != row_count {
            return Err(TidxError::Corrupt(format!(
                "{what} item_count {} does not match the row count {row_count}",
                section.item_count
            )));
        }
        layout.subsections[slot] = section;
    }
    Ok(layout)
}

/// The `ChunkHeader`'s repeated fields must match the directory entry.
fn validate_chunk_header(payload: &[u8], entry: &ChunkDirEntry) -> Result<(), TidxError> {
    let u32_at = |offset: usize| {
        u32::from_le_bytes(
            payload[offset..offset + 4]
                .try_into()
                .expect("bounds checked"),
        )
    };
    let u16_at = |offset: usize| {
        u16::from_le_bytes(
            payload[offset..offset + 2]
                .try_into()
                .expect("bounds checked"),
        )
    };
    if u32_at(0) != entry.chunk_id.get()
        || u32_at(4) != entry.cluster_id.get()
        || u32_at(8) != entry.row_count
        || u64::from_le_bytes(payload[16..24].try_into().expect("bounds checked"))
            != entry.cluster_row_start
        || u64::from_le_bytes(payload[24..32].try_into().expect("bounds checked"))
            != entry.payload_len
    {
        return Err(TidxError::Corrupt(
            "chunk header contradicts the chunk directory".to_owned(),
        ));
    }
    if u16_at(14) != 1 {
        return Err(TidxError::UnsupportedComponent {
            kind: u32::from(u16_at(14)),
            version: u16_at(14),
        });
    }
    let expected_subsections = u16::try_from(VECTOR_SUBSECTIONS.len())
        .map_err(|_| TidxError::Overflow("sub-section count"))?;
    if u16_at(12) != expected_subsections {
        return Err(TidxError::UnsupportedFeature(format!(
            "chunk declares {} sub-sections; this release reads exactly the {} \
             pure-vector sub-sections (a scalar LocalScalarIndex is a declared \
             capability this reader does not provide)",
            u16_at(12),
            VECTOR_SUBSECTIONS.len()
        )));
    }
    if u64::from(u32_at(32)) != CHUNK_HEADER_LEN
        || u64::from(u16_at(36)) != SUBSECTION_ENTRY_LEN
        || u64::from(u16_at(38)) != CHUNK_HEADER_LEN
        || payload[40..64] != [0; 24]
    {
        return Err(TidxError::Corrupt(
            "chunk header fields or reserved bytes are invalid".to_owned(),
        ));
    }
    Ok(())
}

type ParsedSubsections = [Option<SubsectionLayout>; 4];

/// The chunk's sub-section directory: kinds exactly the four vector
/// sub-sections, each REQUIRED, version 1, codec NONE, 64 B aligned and
/// inside the payload after the directory.
fn parse_subsection_directory(
    payload: &[u8],
    entry: &ChunkDirEntry,
) -> Result<ParsedSubsections, TidxError> {
    let directory_end = CHUNK_HEADER_LEN + SUBSECTION_ENTRY_LEN * 4;
    let mut subsections: ParsedSubsections = [None; 4];
    for index in 0..4usize {
        let base = to_usize(
            CHUNK_HEADER_LEN + SUBSECTION_ENTRY_LEN * index as u64,
            "sub-section offset",
        )?;
        let kind_code =
            u16::from_le_bytes(payload[base..base + 2].try_into().expect("bounds checked"));
        let version = u16::from_le_bytes(
            payload[base + 2..base + 4]
                .try_into()
                .expect("bounds checked"),
        );
        let flags = u32::from_le_bytes(
            payload[base + 4..base + 8]
                .try_into()
                .expect("bounds checked"),
        );
        let offset = u64::from_le_bytes(
            payload[base + 8..base + 16]
                .try_into()
                .expect("bounds checked"),
        );
        let length = u64::from_le_bytes(
            payload[base + 16..base + 24]
                .try_into()
                .expect("bounds checked"),
        );
        let item_count = u32::from_le_bytes(
            payload[base + 24..base + 28]
                .try_into()
                .expect("bounds checked"),
        );
        let codec = u16::from_le_bytes(
            payload[base + 28..base + 30]
                .try_into()
                .expect("bounds checked"),
        );
        let alignment_log2 = payload[base + 30];
        if payload[base + 31] != 0 {
            return Err(TidxError::Corrupt(
                "sub-section reserved byte is not zero".to_owned(),
            ));
        }
        if codec != 0 {
            return Err(TidxError::UnsupportedCodec { codec });
        }
        if version != 1 {
            return Err(TidxError::UnsupportedComponent {
                kind: u32::from(kind_code),
                version,
            });
        }
        if flags != 1 {
            return Err(TidxError::Corrupt(
                "sub-section flags must be exactly REQUIRED".to_owned(),
            ));
        }
        if alignment_log2 != 6 {
            return Err(TidxError::Corrupt(
                "vector sub-sections are 64 B aligned".to_owned(),
            ));
        }
        let Some(kind) = SubsectionKind::from_code(kind_code) else {
            return Err(TidxError::UnsupportedFeature(format!(
                "unknown chunk sub-section kind {kind_code}"
            )));
        };
        let Some(slot) = VECTOR_SUBSECTIONS.iter().position(|known| *known == kind) else {
            return Err(TidxError::UnsupportedFeature(format!(
                "sub-section kind {kind_code} is not part of the pure-vector format"
            )));
        };
        if subsections[slot].is_some() {
            return Err(TidxError::Corrupt(format!(
                "duplicate sub-section kind {kind_code}"
            )));
        }
        let end = offset
            .checked_add(length)
            .ok_or(TidxError::Overflow("sub-section end"))?;
        if offset < directory_end || end > entry.payload_len {
            return Err(TidxError::Corrupt(
                "sub-section outside the chunk payload".to_owned(),
            ));
        }
        subsections[slot] = Some(SubsectionLayout {
            offset,
            length,
            item_count,
        });
    }
    Ok(subsections)
}

/// The four sub-section slices, in `VECTOR_SUBSECTIONS` order. Their
/// lengths were cross-checked against the row count by
/// [`parse_chunk_layout`].
pub(crate) struct ChunkSections<'a> {
    pub(crate) codes: &'a [u8],
    pub(crate) bias: &'a [u8],
    pub(crate) multiplier: &'a [u8],
    pub(crate) locators: &'a [u8],
}

pub(crate) fn chunk_sections<'a>(
    payload: &'a [u8],
    layout: &ChunkLayout,
) -> Result<ChunkSections<'a>, TidxError> {
    let take = |slot: usize, what: &'static str| -> Result<&'a [u8], TidxError> {
        let section = layout.subsections[slot];
        let start = to_usize(section.offset, what)?;
        let end = start
            .checked_add(to_usize(section.length, what)?)
            .ok_or(TidxError::Overflow("sub-section end"))?;
        payload
            .get(start..end)
            .ok_or_else(|| TidxError::Corrupt("sub-section out of payload".to_owned()))
    };
    Ok(ChunkSections {
        codes: take(0, "codes")?,
        bias: take(1, "bias")?,
        multiplier: take(2, "multiplier")?,
        locators: take(3, "locators")?,
    })
}

/// Validate every row's coarse `RaBitQ` and locator invariants straight
/// from the payload. This is the bounded query path's per-chunk gate: the
/// refine block carries its own invariants and is validated separately
/// ([`validate_chunk_rows_with_refine`] joins both for the publish gate).
pub(crate) fn validate_chunk_rows(
    payload: &[u8],
    layout: &ChunkLayout,
    config: &VectorConfig,
    manifest: &FileManifest,
) -> Result<(), TidxError> {
    let sections = chunk_sections(payload, layout)?;
    let mut validated = 0u32;
    for (((code, bias), multiplier), locator) in sections
        .codes
        .chunks_exact(layout.code_len)
        .zip(sections.bias.as_chunks::<4>().0)
        .zip(sections.multiplier.as_chunks::<4>().0)
        .zip(sections.locators.as_chunks::<8>().0)
    {
        validate_row(
            ChunkRowRef {
                code,
                bias: f32::from_le_bytes(*bias),
                multiplier: f32::from_le_bytes(*multiplier),
                file_id: LocalFileId::new(u32::from_le_bytes(
                    locator[0..4].try_into().expect("locator layout"),
                )),
                physical_row_offset: PhysicalRowOffset::new(u32::from_le_bytes(
                    locator[4..8].try_into().expect("locator layout"),
                )),
            },
            config.dimension,
            config.metric,
            &manifest.files,
        )?;
        validated += 1;
    }
    if validated != layout.row_count {
        return Err(TidxError::Corrupt(format!(
            "chunk holds {validated} complete rows, its entry declares {}",
            layout.row_count
        )));
    }
    Ok(())
}

/// Validate every row's coarse and refine invariants together, straight
/// from the coarse payload plus the fetched refine block: the publish
/// gate's full row contract.
///
/// # Errors
/// A coarse or refine row-invariant violation, or a refine block whose
/// length does not match the derived region length.
pub(crate) fn validate_chunk_rows_with_refine(
    payload: &[u8],
    refine: &[u8],
    layout: &ChunkLayout,
    config: &VectorConfig,
    manifest: &FileManifest,
) -> Result<(), TidxError> {
    let expected_refine = refine_region_len(layout.row_count, config.dimension);
    if u64::try_from(refine.len()).map_err(|_| TidxError::Overflow("refine length"))?
        != expected_refine
    {
        return Err(TidxError::Corrupt(format!(
            "refine block holds {} bytes, expected {expected_refine}",
            refine.len()
        )));
    }
    let refine_code_len = usize::try_from(refine_code_len_bytes(config.dimension))
        .map_err(|_| TidxError::Overflow("refine code length"))?;
    // The factors sit behind the whole codes span, not beside each row's
    // code: the block is codes-then-factors, both row-major.
    let codes_span = usize::try_from(u64::from(layout.row_count))
        .map_err(|_| TidxError::Overflow("row count"))?
        .checked_mul(refine_code_len)
        .ok_or(TidxError::Overflow("refine codes length"))?;
    let sections = chunk_sections(payload, layout)?;
    let mut validated = 0u32;
    for (((code, bias), multiplier), locator) in sections
        .codes
        .chunks_exact(layout.code_len)
        .zip(sections.bias.as_chunks::<4>().0)
        .zip(sections.multiplier.as_chunks::<4>().0)
        .zip(sections.locators.as_chunks::<8>().0)
    {
        let index = validated;
        let refine_code_start = usize::try_from(u64::from(index))
            .map_err(|_| TidxError::Overflow("row index"))?
            .checked_mul(refine_code_len)
            .ok_or(TidxError::Overflow("refine code offset"))?;
        let refine_code_end = refine_code_start
            .checked_add(refine_code_len)
            .ok_or(TidxError::Overflow("refine code end"))?;
        let refine_code =
            refine
                .get(refine_code_start..refine_code_end)
                .ok_or(TidxError::Corrupt(
                    "refine code out of the refine block".to_owned(),
                ))?;
        let factor_start = usize::try_from(u64::from(index))
            .map_err(|_| TidxError::Overflow("row index"))?
            .checked_mul(4)
            .and_then(|offset| offset.checked_add(codes_span))
            .ok_or(TidxError::Overflow("refine factor offset"))?;
        let factor_end = factor_start
            .checked_add(4)
            .ok_or(TidxError::Overflow("refine factor end"))?;
        let factor_bytes = refine
            .get(factor_start..factor_end)
            .ok_or(TidxError::Corrupt(
                "refine factor out of the refine block".to_owned(),
            ))?;
        validate_row_with_refine(
            ChunkRowRef {
                code,
                bias: f32::from_le_bytes(*bias),
                multiplier: f32::from_le_bytes(*multiplier),
                file_id: LocalFileId::new(u32::from_le_bytes(
                    locator[0..4].try_into().expect("locator layout"),
                )),
                physical_row_offset: PhysicalRowOffset::new(u32::from_le_bytes(
                    locator[4..8].try_into().expect("locator layout"),
                )),
            },
            RefineRowRef {
                refine_code,
                refine_scale: f32::from_le_bytes(factor_bytes.try_into().expect("4-byte slice")),
            },
            config.dimension,
            config.metric,
            &manifest.files,
        )?;
        validated += 1;
    }
    if validated != layout.row_count {
        return Err(TidxError::Corrupt(format!(
            "chunk holds {validated} complete rows, its entry declares {}",
            layout.row_count
        )));
    }
    Ok(())
}

/// Decode the four sub-sections plus the refine block into owned row data
/// after validating every row.
fn decode_chunk_rows(
    payload: &[u8],
    refine: &[u8],
    layout: &ChunkLayout,
    entry: &ChunkDirEntry,
    config: &VectorConfig,
    manifest: &FileManifest,
) -> Result<ChunkData, TidxError> {
    validate_chunk_rows_with_refine(payload, refine, layout, config, manifest)?;
    let sections = chunk_sections(payload, layout)?;
    let refine_code_len = usize::try_from(refine_code_len_bytes(config.dimension))
        .map_err(|_| TidxError::Overflow("refine code length"))?;
    let row_count = usize::try_from(u64::from(layout.row_count))
        .map_err(|_| TidxError::Overflow("row count"))?;
    let codes_span = row_count
        .checked_mul(refine_code_len)
        .ok_or(TidxError::Overflow("refine codes length"))?;
    if refine.len() < codes_span {
        return Err(TidxError::Truncated("refine block".to_owned()));
    }
    let locators = sections
        .locators
        .as_chunks::<8>()
        .0
        .iter()
        .map(|locator| {
            (
                LocalFileId::new(u32::from_le_bytes(
                    locator[0..4].try_into().expect("locator layout"),
                )),
                PhysicalRowOffset::new(u32::from_le_bytes(
                    locator[4..8].try_into().expect("locator layout"),
                )),
            )
        })
        .collect();
    Ok(ChunkData {
        chunk_id: entry.chunk_id,
        cluster_id: entry.cluster_id,
        cluster_row_start: entry.cluster_row_start,
        row_count: layout.row_count,
        codes: sections.codes.to_vec(),
        bias: decode_f32_values(sections.bias, "bias")?,
        multiplier: decode_f32_values(sections.multiplier, "multiplier")?,
        refine_codes: refine[..codes_span].to_vec(),
        refine_scales: decode_f32_values(&refine[codes_span..], "refine factors")?,
        locators,
    })
}

/// The topology checks of TIDX design §8.3 over validated directories.
pub(crate) fn validate_topology(
    config: &VectorConfig,
    clusters: &[ClusterDirEntry],
    chunks: &[ChunkDirEntry],
) -> Result<(), TidxError> {
    // Chunk ids are directory positions, not free labels: cluster ranges
    // address chunks by position, so an entry claiming a duplicate id
    // would be read twice under that id while its own slot is never
    // visited — a publish gate walking declared ids would silently skip
    // the chunk actually stored there.
    for (index, chunk) in chunks.iter().enumerate() {
        let expected = u32::try_from(index).map_err(|_| TidxError::Overflow("chunk count"))?;
        if chunk.chunk_id.get() != expected {
            return Err(TidxError::Corrupt(format!(
                "chunk directory entry {index} claims chunk id {}",
                chunk.chunk_id
            )));
        }
    }
    let routing = config.routing;
    let interval_start = routing.interval_start(config.segment_ordinal);
    let mut next_chunk = 0u64;
    let mut vector_sum = 0u64;
    for (local_index, cluster) in clusters.iter().enumerate() {
        let local = u32::try_from(local_index).map_err(|_| TidxError::Overflow("cluster count"))?;
        let expected_global = interval_start
            .checked_add(local)
            .ok_or(TidxError::Overflow("global cluster id"))?;
        if cluster.global_cluster_id.get() != expected_global {
            return Err(TidxError::Corrupt(format!(
                "local cluster {local} claims global id {}, expected {expected_global}",
                cluster.global_cluster_id
            )));
        }
        if cluster.chunk_count == 0 {
            if cluster.first_chunk_id.get() != 0 || cluster.vector_count != 0 {
                return Err(TidxError::Corrupt(format!(
                    "empty cluster {local} must use the zero entry convention"
                )));
            }
            continue;
        }
        let first = u64::from(cluster.first_chunk_id.get());
        let count = u64::from(cluster.chunk_count);
        let end = first
            .checked_add(count)
            .ok_or(TidxError::Overflow("cluster chunk range"))?;
        if first != next_chunk || end > chunks.len() as u64 {
            return Err(TidxError::Corrupt(format!(
                "cluster {local}'s chunk range [{first}, {end}) is not contiguous"
            )));
        }
        let cluster_rows = validate_cluster_chunks(
            &chunks[to_usize(first, "chunk index")?..to_usize(end, "chunk end")?],
            local,
        )?;
        if cluster_rows != cluster.vector_count {
            return Err(TidxError::Corrupt(format!(
                "cluster {local}'s chunks hold {cluster_rows} rows, its entry claims {}",
                cluster.vector_count
            )));
        }
        vector_sum = vector_sum
            .checked_add(cluster_rows)
            .ok_or(TidxError::Overflow("vector sum"))?;
        next_chunk = end;
    }
    if next_chunk != chunks.len() as u64 {
        return Err(TidxError::Corrupt(format!(
            "{next_chunk} chunks covered by clusters, directory holds {}",
            chunks.len()
        )));
    }
    if vector_sum != config.total_vectors {
        return Err(TidxError::Corrupt(format!(
            "clusters hold {vector_sum} vectors, config claims {}",
            config.total_vectors
        )));
    }
    Ok(())
}

/// One cluster's chunk span: ownership, contiguous row starts and
/// per-chunk layout. Returns the cluster's total rows.
fn validate_cluster_chunks(chunks: &[ChunkDirEntry], local: u32) -> Result<u64, TidxError> {
    let mut cluster_rows = 0u64;
    for chunk in chunks {
        if chunk.cluster_id.get() != local {
            return Err(TidxError::Corrupt(format!(
                "chunk {} belongs to cluster {}, expected {local}",
                chunk.chunk_id, chunk.cluster_id
            )));
        }
        if chunk.row_count == 0 {
            return Err(TidxError::Corrupt(
                "chunks always hold at least one row".to_owned(),
            ));
        }
        if chunk.cluster_row_start != cluster_rows {
            return Err(TidxError::Corrupt(format!(
                "chunk {}'s cluster_row_start {} breaks the cluster's contiguous rows",
                chunk.chunk_id, chunk.cluster_row_start
            )));
        }
        cluster_rows = cluster_rows
            .checked_add(u64::from(chunk.row_count))
            .ok_or(TidxError::Overflow("cluster rows"))?;
        let stored = align_up(chunk.payload_len, CHUNK_ALIGN)
            .ok_or(TidxError::Overflow("chunk stored_len"))?;
        if chunk.stored_len != stored {
            return Err(TidxError::Corrupt(format!(
                "chunk {}'s stored_len {} is not align_up(payload_len, 4096)",
                chunk.chunk_id, chunk.stored_len
            )));
        }
        if !chunk.offset.is_multiple_of(CHUNK_ALIGN) || chunk.offset < PREFIX_LEN {
            return Err(TidxError::Corrupt(format!(
                "chunk {}'s offset {} is misaligned or below the prefix",
                chunk.chunk_id, chunk.offset
            )));
        }
        // The refine block sits directly after the coarse payload's
        // alignment padding, on its own 4 KiB boundary.
        if !chunk.refine_offset.is_multiple_of(CHUNK_ALIGN) || chunk.refine_offset == 0 {
            return Err(TidxError::Corrupt(format!(
                "chunk {}'s refine offset {} is misaligned",
                chunk.chunk_id, chunk.refine_offset
            )));
        }
        let coarse_end = chunk
            .offset
            .checked_add(chunk.stored_len)
            .ok_or(TidxError::Overflow("chunk end"))?;
        if chunk.refine_offset < coarse_end {
            return Err(TidxError::Corrupt(format!(
                "chunk {}'s refine offset {} precedes its coarse payload's end {coarse_end}",
                chunk.chunk_id, chunk.refine_offset
            )));
        }
    }
    Ok(cluster_rows)
}

/// Sections, chunk payloads and chunk refine blocks must occupy disjoint,
/// in-bounds spans.
fn validate_occupancy(
    sections: &[SectionEntry],
    chunks: &[ChunkDirEntry],
    dimension: u32,
    footer_offset: u64,
) -> Result<(), TidxError> {
    let mut spans: Vec<(u64, u64)> = Vec::with_capacity(sections.len() + chunks.len() * 2);
    for section in sections {
        spans.push((section.offset, section.offset + section.stored_len));
    }
    for chunk in chunks {
        let end = chunk
            .offset
            .checked_add(chunk.stored_len)
            .ok_or(TidxError::Overflow("chunk end"))?;
        spans.push((chunk.offset, end));
    }
    for chunk in chunks {
        let refine_len = align_up(refine_region_len(chunk.row_count, dimension), CHUNK_ALIGN)
            .ok_or(TidxError::Overflow("refine end"))?;
        let end = chunk
            .refine_offset
            .checked_add(refine_len)
            .ok_or(TidxError::Overflow("refine end"))?;
        spans.push((chunk.refine_offset, end));
    }
    spans.sort_unstable();
    for (index, span) in spans.iter().enumerate() {
        if span.1 > footer_offset {
            return Err(TidxError::Corrupt(
                "occupied span reaches into the footer".to_owned(),
            ));
        }
        if index > 0 && spans[index - 1].1 > span.0 {
            return Err(TidxError::Corrupt(format!(
                "occupied spans [{}, {}) and [{}, {}) overlap",
                spans[index - 1].0,
                spans[index - 1].1,
                span.0,
                span.1
            )));
        }
    }
    Ok(())
}

fn format_hex(bytes: &[u8]) -> String {
    // A fixed two-nibble lookup avoids per-byte formatting machinery.
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        #[allow(clippy::cast_possible_truncation)] // >> 4 and & 0x0F fit u8.
        {
            out.push(HEX[usize::from(byte >> 4)] as char);
            out.push(HEX[usize::from(byte & 0x0F)] as char);
        }
    }
    out
}
