//! Bounded remote-readback parsing for `.tidx` segments (TIDX design §10).
//!
//! The upload gate of a build must validate a segment object that is far
//! too large to hold in memory: identity, length and every required
//! section/chunk checksum are verified through bounded range reads. This
//! module exposes the two envelope parsers such a caller needs — the
//! 64-byte trailer and the footer catalog — over slices it fetched itself,
//! sharing the whole-object reader's validation logic. Everything past the
//! envelope (section payloads, chunk payloads) is plain range reads checked
//! against the catalog's CRC fields and decoded with [`super::records`]'s
//! public codecs, so no byte-level knowledge is duplicated outside this
//! crate.

use crate::identity::{IndexGeneration, SegmentId};

use super::reader::{parse_section_catalog, validate_trailer_bytes};
use super::{TRAILER_LEN, TidxError};

/// The parsed 64-byte tail of a segment object.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TailEnvelope {
    /// The declared (and, when `object_len` was given, verified) object
    /// length.
    pub file_len: u64,
    pub footer_offset: u64,
    pub footer_len: u64,
    /// The footer checksum stored in the trailer, verified against the
    /// trailer's own self-CRC.
    pub footer_crc32c: u32,
}

/// Parse and validate the last 64 bytes of a segment object.
///
/// `object_len` is the caller's observed object length (from the record or
/// the store): when given, the trailer's declared `file_len` must equal it,
/// which is what binds the envelope to the actual remote object.
///
/// # Errors
/// A trailer shorter than 64 bytes, magic/version/flag/reserved violations,
/// a failing trailer self-CRC, an object length that disagrees with the
/// declared one, or footer-envelope violations.
///
/// # Panics
/// Never: every fixed-offset slice is guarded by the length check at the
/// top and the bounds the shared trailer validator re-checks.
pub fn parse_tail(trailer: &[u8], object_len: Option<u64>) -> Result<TailEnvelope, TidxError> {
    if u64::try_from(trailer.len()).map_err(|_| TidxError::Overflow("trailer length"))?
        != TRAILER_LEN
    {
        return Err(TidxError::Truncated(
            "trailer must be exactly 64 bytes".to_owned(),
        ));
    }
    let declared = u64::from_le_bytes(trailer[24..32].try_into().expect("64B trailer"));
    // With an observed length the envelope must match it exactly; without
    // one the trailer is only checked against itself.
    let file_len = object_len.unwrap_or(declared);
    let (footer_offset, footer_len, footer_crc32c) = validate_trailer_bytes(trailer, file_len)?;
    Ok(TailEnvelope {
        file_len,
        footer_offset,
        footer_len,
        footer_crc32c,
    })
}

/// One footer catalog entry, as bounded readback sees it. `kind_code` may
/// name a kind this release does not implement (only optional entries may);
/// consumers decide what to require.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CatalogSection {
    pub section_id: u32,
    pub kind_code: u16,
    pub version: u16,
    pub required: bool,
    pub alignment_log2: u8,
    pub offset: u64,
    pub payload_len: u64,
    pub stored_len: u64,
    pub item_count: u64,
    pub payload_crc32c: u32,
}

/// The parsed footer header: the object's identities and its section
/// catalog.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FooterCatalog {
    pub index_generation: IndexGeneration,
    pub segment_id: SegmentId,
    pub sections: Vec<CatalogSection>,
}

/// Parse and validate a fetched footer (`footer_len` bytes starting at
/// `footer_offset`, both from the trailer).
///
/// # Errors
/// Header/entry violations, unknown required features, unsupported
/// versions or codecs, duplicate ids/kinds, missing required kinds, or a
/// length that disagrees with the entry count.
pub fn parse_footer(footer: &[u8], footer_offset: u64) -> Result<FooterCatalog, TidxError> {
    if footer.len() < 64 {
        return Err(TidxError::Truncated("footer header".to_owned()));
    }
    let (generation, segment) = {
        let mut id = [0u8; 16];
        id.copy_from_slice(&footer[0..16]);
        (IndexGeneration::from_bytes(id), {
            let mut id = [0u8; 16];
            id.copy_from_slice(&footer[16..32]);
            SegmentId::from_bytes(id)
        })
    };
    let sections = parse_section_catalog(footer, footer_offset)?;
    let sections = sections
        .into_iter()
        .map(|entry| CatalogSection {
            section_id: entry.section_id,
            kind_code: entry.kind_code,
            version: entry.version,
            required: entry.required,
            alignment_log2: entry.alignment_log2,
            offset: entry.offset,
            payload_len: entry.payload_len,
            stored_len: entry.stored_len,
            item_count: entry.item_count,
            payload_crc32c: entry.payload_crc32c,
        })
        .collect();
    Ok(FooterCatalog {
        index_generation: generation,
        segment_id: segment,
        sections,
    })
}

#[cfg(test)]
mod tests {
    use super::super::writer::{EncodedChunk, SegmentSpec, SegmentWriter, WriterLimits};
    use super::super::{SectionKind, TRAILER_LEN};
    use super::*;
    use crate::config::{Metric, Normalization, TransformKind, ZeroVectorPolicy};
    use crate::identity::{LocalClusterId, LocalFileId, PhysicalRowOffset, TrainingId};
    use crate::routing::ClusterRouting;
    use crate::tidx::records::{ChunkRowSpec, ManifestFile};

    fn spec() -> SegmentSpec {
        SegmentSpec {
            index_generation: IndexGeneration::generate(),
            segment_id: SegmentId::generate(),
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
                object_identity: "identity-0".to_owned(),
                byte_len: 128,
                physical_row_count: 4,
                sequence_number: 3,
            }],
        }
    }

    fn rows(count: usize) -> Vec<ChunkRowSpec> {
        (0..count)
            .map(|index| ChunkRowSpec {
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
            })
            .collect()
    }

    fn write_segment() -> (Vec<u8>, SegmentSpec) {
        let spec = spec();
        let mut sink = Vec::new();
        let mut writer =
            SegmentWriter::new(&mut sink, spec.clone(), WriterLimits::default()).unwrap();
        writer
            .write_chunk(&EncodedChunk {
                cluster: LocalClusterId::new(0),
                rows: rows(4),
            })
            .unwrap();
        writer
            .write_chunk(&EncodedChunk {
                cluster: LocalClusterId::new(1),
                rows: Vec::new(),
            })
            .unwrap();
        writer.finish().unwrap();
        (sink, spec)
    }

    #[test]
    fn tail_and_footer_round_trip_against_a_written_segment() {
        let (bytes, spec) = write_segment();
        let file_len = u64::try_from(bytes.len()).unwrap();
        let trailer: &[u8] = &bytes[bytes.len() - usize::try_from(TRAILER_LEN).unwrap()..];
        let tail = parse_tail(trailer, Some(file_len)).unwrap();
        assert_eq!(tail.file_len, file_len);
        assert_eq!(tail.footer_offset + tail.footer_len + TRAILER_LEN, file_len);

        let footer = &bytes[usize::try_from(tail.footer_offset).unwrap()
            ..usize::try_from(tail.footer_offset + tail.footer_len).unwrap()];
        let catalog = parse_footer(footer, tail.footer_offset).unwrap();
        assert_eq!(
            catalog.index_generation.as_uuid(),
            spec.index_generation.as_uuid()
        );
        assert_eq!(catalog.segment_id.as_uuid(), spec.segment_id.as_uuid());
        let kinds: Vec<SectionKind> = catalog
            .sections
            .iter()
            .filter_map(|entry| SectionKind::from_code(entry.kind_code))
            .collect();
        assert_eq!(kinds.len(), 4, "the required pure-vector sections");
        assert!(kinds.contains(&SectionKind::ChunkDirectory));
        // Every catalog offset lands inside the object.
        for entry in &catalog.sections {
            assert!(
                entry.offset + entry.stored_len <= tail.footer_offset,
                "{entry:?}"
            );
        }
    }

    #[test]
    fn an_object_length_mismatch_is_rejected() {
        let (bytes, _spec) = write_segment();
        let trailer: &[u8] = &bytes[bytes.len() - usize::try_from(TRAILER_LEN).unwrap()..];
        let err = parse_tail(trailer, Some(u64::try_from(bytes.len()).unwrap() - 1)).unwrap_err();
        assert!(
            err.to_string().contains("does not match the object length"),
            "{err}"
        );
        // A short suffix is a truncation, not a valid trailer.
        assert!(parse_tail(&trailer[..32], None).is_err());
        // Without an observed length the trailer still self-validates.
        assert!(parse_tail(trailer, None).is_ok());
    }

    #[test]
    fn a_corrupted_trailer_byte_fails_the_self_crc() {
        let (mut bytes, _spec) = write_segment();
        let last = bytes.len() - 1;
        bytes[last] ^= 0x01;
        let trailer: &[u8] = &bytes[bytes.len() - usize::try_from(TRAILER_LEN).unwrap()..];
        assert!(parse_tail(trailer, Some(u64::try_from(bytes.len()).unwrap())).is_err());
    }
}
