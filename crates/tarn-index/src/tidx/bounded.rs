//! Bounded query-side segment access over range reads (search design
//! §14.3).
//!
//! Online queries read a segment through byte ranges — the tail anchors,
//! the footer catalog, the directory sections they route by, and the
//! payloads of the chunks they score — never the whole object. This module
//! owns the pure validation of that flow so the storage adapter stays
//! I/O-only and no byte-layout knowledge appears outside this crate:
//!
//! 1. [`parse_envelope`] binds the tail anchors to the externally fixed
//!    identity: trailer self-CRC, object length, the footer bytes' CRC
//!    against the trailer's stored value, and the two UUIDs.
//! 2. [`SegmentCatalog::open`] checksums and decodes the directory
//!    sections and runs the whole-object reader's topology contract.
//! 3. [`chunk_rows`] checksums one fetched chunk payload, re-checks the
//!    header/directory agreement and every row's invariants, and returns
//!    a borrowed view scoring consumes without per-row copies.
//!
//! Scoring context comes from the shared training artifact, whose identity
//! the query checks against the segment's [`VectorConfig`] before trusting
//! any payload (search design §14.2) — the segment object itself carries
//! no centroids or rotation.

use std::collections::BTreeMap;

use crate::crc32c::crc32c;
use crate::plan::refine_code_len_bytes;

use super::reader::{ReadLimits, SegmentIdentity};
use super::reader::{parse_chunk_directory, parse_cluster_directory, validate_topology};
use super::records::{
    ChunkDirEntry, ChunkRowRef, ClusterDirEntry, FileManifest, RefineRowRef, VectorConfig,
    refine_region_len, validate_refine_row,
};
use super::verify::{FooterCatalog, parse_footer, parse_tail};
use super::{SectionKind, TidxError};

/// Parse the tail envelope and the footer bytes, and bind both to the
/// expected identity: the trailer's self-CRC, its declared length against
/// the object length, the footer bytes' CRC against the trailer's stored
/// value, and the footer header's generation/segment UUIDs.
///
/// `trailer` must be exactly the last 64 bytes of the object; `footer` the
/// `footer_len` bytes at `footer_offset` the parsed trailer names.
///
/// # Errors
/// Every envelope violation of [`parse_tail`] plus a footer checksum or
/// identity mismatch.
pub fn parse_envelope(
    trailer: &[u8],
    object_len: u64,
    footer: &[u8],
    expected: &SegmentIdentity,
) -> Result<FooterCatalog, TidxError> {
    let tail = parse_tail(trailer, Some(object_len))?;
    let computed = crc32c(footer);
    if computed != tail.footer_crc32c {
        return Err(TidxError::Checksum {
            location: "footer",
            stored: tail.footer_crc32c,
            computed,
        });
    }
    let catalog = parse_footer(footer, tail.footer_offset)?;
    if catalog.index_generation.as_bytes() != expected.index_generation.as_bytes() {
        return Err(TidxError::IdentityMismatch {
            expected: expected.index_generation.to_string(),
            found: catalog.index_generation.to_string(),
        });
    }
    if catalog.segment_id.as_bytes() != expected.segment_id.as_bytes() {
        return Err(TidxError::IdentityMismatch {
            expected: expected.segment_id.to_string(),
            found: catalog.segment_id.to_string(),
        });
    }
    Ok(catalog)
}

/// The metadata sections a query consumes, decoded and topology-validated
/// against the same contract the whole-object reader enforces on open.
#[derive(Clone, Debug)]
pub struct SegmentCatalog {
    pub config: VectorConfig,
    pub manifest: FileManifest,
    pub clusters: Vec<ClusterDirEntry>,
    pub chunks: Vec<ChunkDirEntry>,
}

impl SegmentCatalog {
    /// The section kinds the query reads: the routing directories and the
    /// two identity records. Centroids and Transform are deliberately not
    /// among them (see the module docs).
    pub const QUERY_SECTION_KINDS: [SectionKind; 4] = [
        SectionKind::VectorConfig,
        SectionKind::FileManifest,
        SectionKind::ClusterDirectory,
        SectionKind::ChunkDirectory,
    ];

    /// Validate and decode the directory. `sections` maps a kind code to
    /// the bytes the adapter fetched for that section — at least the
    /// catalog entry's `payload_len` (a `stored_len` read is accepted; the
    /// trailing padding is sliced away). Every payload's CRC is checked
    /// against its footer entry before decoding.
    ///
    /// # Errors
    /// A missing or checksum-failing required section, a decode failure,
    /// a limit violation or a topology violation.
    pub fn open(
        catalog: &FooterCatalog,
        sections: &BTreeMap<u16, Vec<u8>>,
        limits: ReadLimits,
    ) -> Result<Self, TidxError> {
        let payload = |kind: SectionKind| -> Result<&[u8], TidxError> {
            section_payload(catalog, sections, kind)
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
        Ok(Self {
            config,
            manifest,
            clusters,
            chunks,
        })
    }

    /// One local cluster's directory entry; `None` when the id is outside
    /// the segment's interval (the caller routes before it asks).
    #[must_use]
    pub fn cluster(&self, local: u32) -> Option<&ClusterDirEntry> {
        let index = usize::try_from(local).ok()?;
        self.clusters.get(index)
    }

    /// One chunk's directory entry; `None` when the id is outside the
    /// directory.
    #[must_use]
    pub fn chunk(&self, chunk_id: u32) -> Option<&ChunkDirEntry> {
        let index = usize::try_from(chunk_id).ok()?;
        self.chunks
            .get(index)
            .filter(|entry| entry.chunk_id.get() == chunk_id)
    }
}

/// One section's payload from a bounded readback: the entry's CRC is
/// verified over exactly `payload_len` bytes of the fetched span.
fn section_payload<'a>(
    catalog: &FooterCatalog,
    sections: &'a BTreeMap<u16, Vec<u8>>,
    kind: SectionKind,
) -> Result<&'a [u8], TidxError> {
    let entry = catalog
        .sections
        .iter()
        .find(|entry| entry.kind_code == kind.code())
        .ok_or_else(|| {
            TidxError::Corrupt(format!("missing required section kind {}", kind.code()))
        })?;
    let fetched = sections.get(&entry.kind_code).ok_or_else(|| {
        TidxError::Corrupt(format!("section kind {} was not fetched", kind.code()))
    })?;
    let payload_len =
        usize::try_from(entry.payload_len).map_err(|_| TidxError::Overflow("payload length"))?;
    let payload = fetched.get(..payload_len).ok_or_else(|| {
        TidxError::Truncated(format!(
            "section {} fetched {} bytes, its entry declares {payload_len}",
            kind.code(),
            fetched.len()
        ))
    })?;
    let computed = crc32c(payload);
    if computed != entry.payload_crc32c {
        return Err(TidxError::Checksum {
            location: kind.name(),
            stored: entry.payload_crc32c,
            computed,
        });
    }
    Ok(payload)
}

/// A validated borrowed view of one chunk's rows. Every accessor reads
/// straight out of the fetched payload — scoring keeps no per-row copies.
#[derive(Clone, Copy, Debug)]
pub struct ChunkRows<'a> {
    codes: &'a [u8],
    bias: &'a [u8],
    multiplier: &'a [u8],
    locators: &'a [u8],
    code_len: usize,
    row_count: u32,
}

impl<'a> ChunkRows<'a> {
    /// The number of validated rows.
    #[must_use]
    pub fn row_count(&self) -> usize {
        usize::try_from(self.row_count).unwrap_or(0)
    }

    /// Row `index`'s validated record: code bytes, the two factors and the
    /// locator, borrowed from the payload. `None` past the row count.
    ///
    /// # Panics
    /// Never: every fixed-size slice is length-checked, and `None` covers
    /// an out-of-range index.
    #[must_use]
    pub fn row(&self, index: usize) -> Option<ChunkRowRef<'a>> {
        if index >= self.row_count() {
            return None;
        }
        let code_start = index.checked_mul(self.code_len)?;
        let code = self.codes.get(code_start..code_start + self.code_len)?;
        let f32_at = |bytes: &[u8], index: usize| {
            let start = index.checked_mul(4)?;
            let end = start.checked_add(4)?;
            let chunk = bytes.get(start..end)?;
            Some(f32::from_le_bytes(chunk.try_into().expect("4-byte slice")))
        };
        let bias = f32_at(self.bias, index)?;
        let multiplier = f32_at(self.multiplier, index)?;
        let locator_start = index.checked_mul(8)?;
        let locator = self.locators.get(locator_start..locator_start + 8)?;
        let file_id = u32::from_le_bytes(locator[0..4].try_into().expect("4-byte slice"));
        let physical_row_offset =
            u32::from_le_bytes(locator[4..8].try_into().expect("4-byte slice"));
        Some(ChunkRowRef {
            code,
            bias,
            multiplier,
            file_id: crate::identity::LocalFileId::new(file_id),
            physical_row_offset: crate::identity::PhysicalRowOffset::new(physical_row_offset),
        })
    }
}

/// Validate one fetched chunk payload against its directory entry and the
/// segment's validated catalog: CRC32C over the payload, header/directory
/// agreement, sub-section layout, and every row's invariants. The returned
/// view borrows `payload`.
///
/// # Errors
/// A length, checksum, layout or row-invariant violation, or a limit.
pub fn chunk_rows<'a>(
    payload: &'a [u8],
    entry: &ChunkDirEntry,
    catalog: &SegmentCatalog,
    limits: &ReadLimits,
) -> Result<ChunkRows<'a>, TidxError> {
    if entry.payload_len > limits.max_chunk_payload_bytes {
        return Err(TidxError::Limit(format!(
            "chunk payload {} exceeds the limit {}",
            entry.payload_len, limits.max_chunk_payload_bytes
        )));
    }
    let declared_len =
        usize::try_from(entry.payload_len).map_err(|_| TidxError::Overflow("payload length"))?;
    if payload.len() != declared_len {
        return Err(TidxError::Truncated(format!(
            "chunk {} fetched {} bytes, its entry declares {declared_len}",
            entry.chunk_id,
            payload.len()
        )));
    }
    let computed = crc32c(payload);
    if computed != entry.payload_crc32c {
        return Err(TidxError::Checksum {
            location: "chunk payload",
            stored: entry.payload_crc32c,
            computed,
        });
    }
    let layout = super::reader::parse_chunk_layout(payload, entry, catalog.config.dimension)?;
    super::reader::validate_chunk_rows(payload, &layout, &catalog.config, &catalog.manifest)?;
    let sections = super::reader::chunk_sections(payload, &layout)?;
    Ok(ChunkRows {
        codes: sections.codes,
        bias: sections.bias,
        multiplier: sections.multiplier,
        locators: sections.locators,
        code_len: layout.code_len,
        row_count: layout.row_count,
    })
}

/// A validated borrowed view of one chunk's refine block: the signed SQ8
/// codes and the refine scales, read straight out of the fetched bytes.
#[derive(Clone, Copy, Debug)]
pub struct RefineRows<'a> {
    codes: &'a [u8],
    factors: &'a [u8],
    code_len: usize,
    row_count: u32,
}

impl<'a> RefineRows<'a> {
    /// The number of validated rows.
    #[must_use]
    pub fn row_count(&self) -> usize {
        usize::try_from(self.row_count).unwrap_or(0)
    }

    /// Row `index`'s validated refine code bytes and factor, borrowed from
    /// the refine block. `None` past the row count.
    ///
    /// # Panics
    /// Never: every fixed-size slice is length-checked, and `None` covers
    /// an out-of-range index.
    #[must_use]
    pub fn row(&self, index: usize) -> Option<RefineRowRef<'a>> {
        if index >= self.row_count() {
            return None;
        }
        let code_start = index.checked_mul(self.code_len)?;
        let refine_code = self.codes.get(code_start..code_start + self.code_len)?;
        let factor_start = index.checked_mul(4)?;
        let factor = self.factors.get(factor_start..factor_start + 4)?;
        Some(RefineRowRef {
            refine_code,
            refine_scale: f32::from_le_bytes(factor.try_into().expect("4-byte slice")),
        })
    }
}

/// Validate one fetched refine block against its directory entry: CRC32C
/// over the derived region length and every row's refine invariants. The
/// coarse block's sentinel agreement was validated at publish; each block
/// re-checks its own invariants here.
///
/// # Panics
/// Never: the per-row validation walks indices inside the view's own
/// row count.
///
/// # Errors
/// A length, checksum, limit or row-invariant violation.
pub fn chunk_refine_rows<'a>(
    refine: &'a [u8],
    entry: &ChunkDirEntry,
    catalog: &SegmentCatalog,
    limits: &ReadLimits,
) -> Result<RefineRows<'a>, TidxError> {
    let declared = refine_region_len(entry.row_count, catalog.config.dimension);
    if declared > limits.max_chunk_payload_bytes {
        return Err(TidxError::Limit(format!(
            "chunk refine block {declared} exceeds the limit {}",
            limits.max_chunk_payload_bytes
        )));
    }
    let declared_len =
        usize::try_from(declared).map_err(|_| TidxError::Overflow("refine length"))?;
    if refine.len() != declared_len {
        return Err(TidxError::Truncated(format!(
            "chunk {} fetched a {}-byte refine block, its entry derives {declared_len}",
            entry.chunk_id,
            refine.len()
        )));
    }
    let computed = crc32c(refine);
    if computed != entry.refine_crc32c {
        return Err(TidxError::Checksum {
            location: "chunk refine block",
            stored: entry.refine_crc32c,
            computed,
        });
    }
    let code_len = usize::try_from(refine_code_len_bytes(catalog.config.dimension))
        .map_err(|_| TidxError::Overflow("refine code length"))?;
    let codes_span = usize::try_from(u64::from(entry.row_count))
        .map_err(|_| TidxError::Overflow("row count"))?
        .checked_mul(code_len)
        .ok_or(TidxError::Overflow("refine codes length"))?;
    if codes_span > refine.len() {
        return Err(TidxError::Corrupt(
            "refine block shorter than its codes span".to_owned(),
        ));
    }
    let view = RefineRows {
        codes: &refine[..codes_span],
        factors: &refine[codes_span..],
        code_len,
        row_count: entry.row_count,
    };
    for index in 0..view.row_count() {
        validate_refine_row(
            view.row(index).expect("row in range"),
            catalog.config.dimension,
        )?;
    }
    Ok(view)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::super::writer::{EncodedChunk, SegmentSpec, SegmentWriter, WriterLimits};
    use super::super::{SectionKind, TRAILER_LEN};
    use super::*;
    use crate::config::{Metric, Normalization, TransformKind, ZeroVectorPolicy};
    use crate::identity::{LocalClusterId, LocalFileId, PhysicalRowOffset, TrainingId};
    use crate::routing::ClusterRouting;
    use crate::tidx::records::{ChunkRowSpec, ManifestFile};

    fn spec() -> SegmentSpec {
        SegmentSpec {
            index_generation: crate::identity::IndexGeneration::generate(),
            segment_id: crate::identity::SegmentId::generate(),
            training_id: TrainingId::generate(),
            vector_field_id: 7,
            dimension: 10,
            metric: Metric::SquaredL2,
            normalization: Normalization::None,
            zero_vector_policy: ZeroVectorPolicy::RawScanFallback,
            transform_kind: TransformKind::DenseF32RowMajor,
            routing: ClusterRouting::new(4, 2).unwrap(),
            segment_ordinal: 1,
            files: vec![ManifestFile {
                uri: "data/part-0.parquet".to_owned(),
                object_identity: "data/part-0.parquet".to_owned(),
                byte_len: 128,
                physical_row_count: 6,
                sequence_number: 3,
            }],
        }
    }

    fn row(index: usize) -> ChunkRowSpec {
        ChunkRowSpec {
            code: vec![0b0101_0101, 0b0000_0011],
            bias: 1.5,
            multiplier: 2.5,
            // Dimension 10: one signed SQ8 byte per dimension.
            refine_code: vec![0b0101_1010; 10],
            refine_scale: 3.5,
            file_id: LocalFileId::new(0),
            physical_row_offset: PhysicalRowOffset::new(
                u32::try_from(index).expect("row count fits u32"),
            ),
        }
    }

    /// One written segment with two clusters (rows split across two
    /// chunks), plus the bounded-view inputs: identity, catalog, and the
    /// four directory sections' payload bytes.
    fn written_segment() -> (Vec<u8>, SegmentSpec) {
        let spec = spec();
        let mut sink = Vec::new();
        let mut writer =
            SegmentWriter::new(&mut sink, spec.clone(), WriterLimits::default()).unwrap();
        writer
            .write_chunk(&EncodedChunk {
                cluster: LocalClusterId::new(0),
                rows: (0..4).map(row).collect(),
            })
            .unwrap();
        writer
            .write_chunk(&EncodedChunk {
                cluster: LocalClusterId::new(1),
                rows: (0..2).map(row).collect(),
            })
            .unwrap();
        writer.finish().unwrap();
        (sink, spec)
    }

    /// Fetch the four query sections out of the in-memory object the way
    /// the adapter does: from the footer catalog's entries, `stored_len`
    /// bytes each.
    fn fetch_sections(bytes: &[u8], catalog: &FooterCatalog) -> BTreeMap<u16, Vec<u8>> {
        let mut sections = BTreeMap::new();
        for entry in &catalog.sections {
            if SectionKind::from_code(entry.kind_code)
                .is_some_and(|kind| SegmentCatalog::QUERY_SECTION_KINDS.contains(&kind))
            {
                let start = usize::try_from(entry.offset).unwrap();
                let end = usize::try_from(entry.offset + entry.stored_len).unwrap();
                sections.insert(entry.kind_code, bytes[start..end].to_vec());
            }
        }
        sections
    }

    #[test]
    fn envelope_and_catalog_round_trip_against_a_written_segment() {
        let (bytes, spec) = written_segment();
        let file_len = u64::try_from(bytes.len()).unwrap();
        let trailer = &bytes[bytes.len() - usize::try_from(TRAILER_LEN).unwrap()..];
        let expected = SegmentIdentity {
            file_len,
            index_generation: spec.index_generation,
            segment_id: spec.segment_id,
        };
        let tail = parse_tail(trailer, Some(file_len)).unwrap();
        let footer = &bytes[usize::try_from(tail.footer_offset).unwrap()
            ..usize::try_from(tail.footer_offset + tail.footer_len).unwrap()];
        let catalog = parse_envelope(trailer, file_len, footer, &expected).unwrap();

        let sections = fetch_sections(&bytes, &catalog);
        let dir = SegmentCatalog::open(&catalog, &sections, ReadLimits::default()).unwrap();
        assert_eq!(dir.config.dimension, 10);
        assert_eq!(dir.clusters.len(), 2);
        assert_eq!(dir.chunks.len(), 2);
        // The empty-cluster convention and the manifest survive decoding.
        assert_eq!(dir.manifest.files[0].physical_row_count, 6);
    }

    #[test]
    fn chunk_rows_iterate_every_validated_row() {
        let (bytes, spec) = written_segment();
        let file_len = u64::try_from(bytes.len()).unwrap();
        let trailer = &bytes[bytes.len() - usize::try_from(TRAILER_LEN).unwrap()..];
        let expected = SegmentIdentity {
            file_len,
            index_generation: spec.index_generation,
            segment_id: spec.segment_id,
        };
        let tail = parse_tail(trailer, Some(file_len)).unwrap();
        let footer = &bytes[usize::try_from(tail.footer_offset).unwrap()
            ..usize::try_from(tail.footer_offset + tail.footer_len).unwrap()];
        let catalog = parse_envelope(trailer, file_len, footer, &expected).unwrap();
        let sections = fetch_sections(&bytes, &catalog);
        let dir = SegmentCatalog::open(&catalog, &sections, ReadLimits::default()).unwrap();

        let mut seen_rows = 0usize;
        for entry in &dir.chunks {
            let start = usize::try_from(entry.offset).unwrap();
            let payload = &bytes[start..start + usize::try_from(entry.payload_len).unwrap()];
            let rows = chunk_rows(payload, entry, &dir, &ReadLimits::default()).unwrap();
            assert_eq!(rows.row_count(), usize::try_from(entry.row_count).unwrap());
            for index in 0..rows.row_count() {
                let validated = rows.row(index).expect("row in range");
                assert_eq!(validated.file_id.get(), 0);
                // The locator survives the borrowed view intact, and the
                // code bytes equal what the writer encoded.
                assert_eq!(validated.code, &row(index).code);
                seen_rows += 1;
            }
            assert!(rows.row(rows.row_count()).is_none(), "out of range");
        }
        assert_eq!(seen_rows, 6, "4 + 2 rows across the two chunks");
    }

    /// A flipped payload byte fails the chunk CRC; the envelope and the
    /// directory around it stay valid.
    #[test]
    fn corrupted_bytes_fail_their_checksums() {
        let (mut bytes, spec) = written_segment();
        let file_len = u64::try_from(bytes.len()).unwrap();
        let trailer = &bytes[bytes.len() - usize::try_from(TRAILER_LEN).unwrap()..];
        let expected = SegmentIdentity {
            file_len,
            index_generation: spec.index_generation,
            segment_id: spec.segment_id,
        };
        let tail = parse_tail(trailer, Some(file_len)).unwrap();
        let footer = &bytes[usize::try_from(tail.footer_offset).unwrap()
            ..usize::try_from(tail.footer_offset + tail.footer_len).unwrap()];
        let catalog = parse_envelope(trailer, file_len, footer, &expected).unwrap();
        let sections = fetch_sections(&bytes, &catalog);
        let dir = SegmentCatalog::open(&catalog, &sections, ReadLimits::default()).unwrap();
        let start = usize::try_from(dir.chunks[0].offset).unwrap();

        // Corrupt one chunk payload byte and re-read everything.
        bytes[start] ^= 0x01;
        let trailer = &bytes[bytes.len() - usize::try_from(TRAILER_LEN).unwrap()..];
        let tail = parse_tail(trailer, Some(file_len)).unwrap();
        let footer = &bytes[usize::try_from(tail.footer_offset).unwrap()
            ..usize::try_from(tail.footer_offset + tail.footer_len).unwrap()];
        let catalog = parse_envelope(trailer, file_len, footer, &expected).unwrap();
        let sections = fetch_sections(&bytes, &catalog);
        let dir = SegmentCatalog::open(&catalog, &sections, ReadLimits::default()).unwrap();
        let payload = &bytes[start..start + usize::try_from(dir.chunks[0].payload_len).unwrap()];
        let err = chunk_rows(payload, &dir.chunks[0], &dir, &ReadLimits::default()).unwrap_err();
        assert!(err.to_string().contains("checksum"), "{err}");
    }

    /// A truncated payload read cannot pass as a valid chunk.
    #[test]
    fn a_short_payload_read_is_rejected() {
        let (bytes, spec) = written_segment();
        let file_len = u64::try_from(bytes.len()).unwrap();
        let trailer = &bytes[bytes.len() - usize::try_from(TRAILER_LEN).unwrap()..];
        let expected = SegmentIdentity {
            file_len,
            index_generation: spec.index_generation,
            segment_id: spec.segment_id,
        };
        let tail = parse_tail(trailer, Some(file_len)).unwrap();
        let footer = &bytes[usize::try_from(tail.footer_offset).unwrap()
            ..usize::try_from(tail.footer_offset + tail.footer_len).unwrap()];
        let catalog = parse_envelope(trailer, file_len, footer, &expected).unwrap();
        let sections = fetch_sections(&bytes, &catalog);
        let dir = SegmentCatalog::open(&catalog, &sections, ReadLimits::default()).unwrap();
        let start = usize::try_from(dir.chunks[0].offset).unwrap();
        let declared = usize::try_from(dir.chunks[0].payload_len).unwrap();
        let payload = &bytes[start..start + declared - 1];
        let err = chunk_rows(payload, &dir.chunks[0], &dir, &ReadLimits::default()).unwrap_err();
        assert!(err.to_string().contains("declares"), "{err}");
    }
}
