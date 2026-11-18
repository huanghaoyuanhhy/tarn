//! Frozen-format tests for the minimal pure-vector `.tidx` segment.
//!
//! `tests/fixtures/segment.tidx` holds committed bytes. The expectations
//! below are specified by hand from the format design (offsets, counts,
//! CRCs via the independent bitwise implementation in `common`), not
//! derived from the writer, so a layout or semantic change cannot hide
//! behind a simultaneous writer/reader update. Re-run with
//! `TARN_INDEX_WRITE_FIXTURES=1` to regenerate fixtures after a
//! *deliberate* format revision.
//!
//! Fixture-internal values are synthetic and exact in f32.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::float_cmp
)]

use std::path::PathBuf;

use common::{bitwise_crc32c, resign_chunk_crc, resign_refine_crc, resign_tidx};
use tarn_index::config::{Metric, Normalization, TransformKind, ZeroVectorPolicy};
use tarn_index::identity::{
    ChunkId, GlobalClusterId, IndexGeneration, LocalClusterId, LocalFileId, PhysicalRowOffset,
    SegmentId, TrainingId,
};
use tarn_index::plan::refine_code_len_bytes;
use tarn_index::routing::ClusterRouting;
use tarn_index::tidx::TidxError;
use tarn_index::tidx::reader::{ReadLimits, SegmentIdentity, TidxReader};
use tarn_index::tidx::records::{ChunkRowSpec, ManifestFile};
use tarn_index::tidx::writer::{EncodedChunk, SegmentSpec, SegmentWriter, WriterLimits};

mod common;

const D: u32 = 5;
const K: u32 = 8;
const S: u32 = 2;
const ORDINAL: u32 = 1;

fn fixed_uuid(low: u8) -> [u8; 16] {
    let mut bytes = [0u8; 16];
    bytes[0] = 0x77;
    bytes[15] = low;
    bytes
}

fn fixture_spec() -> SegmentSpec {
    SegmentSpec {
        index_generation: IndexGeneration::from_bytes(fixed_uuid(0xA0)),
        segment_id: SegmentId::from_bytes(fixed_uuid(0xB1)),
        training_id: TrainingId::from_bytes(fixed_uuid(0xC2)),
        vector_field_id: 4,
        dimension: D,
        metric: Metric::SquaredL2,
        normalization: Normalization::None,
        zero_vector_policy: ZeroVectorPolicy::RawScanFallback,
        transform_kind: TransformKind::Identity,
        routing: ClusterRouting::new(K, S).expect("1 <= S <= K"),
        segment_ordinal: ORDINAL,
        files: vec![ManifestFile {
            uri: "data/part-0000.parquet".to_owned(),
            object_identity: "test-identity-0000".to_owned(),
            byte_len: 123_456,
            physical_row_count: 1_000,
            sequence_number: 7,
        }],
    }
}

/// One fixture row. The refine block mirrors the coarse zero-residual
/// sentinel: a zero multiplier pairs with a zero refine scale over zero
/// refine bytes, anything else with a nonzero scale and a nonzero signed
/// code. The code length derives from the row's segment dimension.
fn row(
    dimension: u32,
    code: u8,
    bias: f32,
    multiplier: f32,
    file: u32,
    offset: u32,
) -> ChunkRowSpec {
    let refine_len =
        usize::try_from(refine_code_len_bytes(dimension)).expect("refine length fits usize");
    let (refine_code, refine_scale) = if multiplier == 0.0 {
        (vec![0; refine_len], 0.0)
    } else {
        let mut refine_code = vec![0; refine_len];
        refine_code[0] = 0b0000_0101;
        (refine_code, 3.5)
    };
    ChunkRowSpec {
        code: vec![code],
        bias,
        multiplier,
        refine_code,
        refine_scale,
        file_id: local_file(file),
        physical_row_offset: row_offset(offset),
    }
}

fn local(cluster: u32) -> LocalClusterId {
    LocalClusterId::new(cluster)
}

fn global(cluster: u32) -> GlobalClusterId {
    GlobalClusterId::new(cluster)
}

fn local_file(file: u32) -> LocalFileId {
    LocalFileId::new(file)
}

fn row_offset(offset: u32) -> PhysicalRowOffset {
    PhysicalRowOffset::new(offset)
}

fn chunk(id: u32) -> ChunkId {
    ChunkId::new(id)
}

fn fixture_chunks() -> Vec<EncodedChunk> {
    // Local cluster ids: ordinal 1 of K=8, S=2 owns global [4, 8), so
    // local 0..4 map to global 4..8.
    vec![
        // Cluster 4 (local 0), chunk 0: three rows, one of them an exact
        // zero residual (multiplier 0, clear code, zero L2 bias).
        EncodedChunk {
            cluster: local(0),
            rows: vec![
                row(D, 0b0001_0101, 1.5, 2.0, 0, 10),
                row(D, 0b0000_1010, 2.5, 3.0, 0, 11),
                row(D, 0b0000_0000, 0.0, 0.0, 0, 12),
            ],
        },
        // Cluster 4 (local 0), chunk 1.
        EncodedChunk {
            cluster: local(0),
            rows: vec![row(D, 0b0000_0001, 0.5, 1.0, 0, 13)],
        },
        // Cluster 5 (local 1), chunk 2.
        EncodedChunk {
            cluster: local(1),
            rows: vec![row(D, 0b0000_0110, 4.5, 5.0, 0, 99)],
        },
        // Clusters 6 and 7 (local 2, 3) are empty.
        EncodedChunk {
            cluster: local(2),
            rows: vec![],
        },
        EncodedChunk {
            cluster: local(3),
            rows: vec![],
        },
    ]
}

fn fixture_identity(file_len: u64) -> SegmentIdentity {
    SegmentIdentity {
        file_len,
        index_generation: IndexGeneration::from_bytes(fixed_uuid(0xA0)),
        segment_id: SegmentId::from_bytes(fixed_uuid(0xB1)),
    }
}

struct VecSink {
    buf: Vec<u8>,
}

impl std::io::Write for VecSink {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.buf.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn build_fixture() -> (Vec<u8>, u64) {
    let mut sink = VecSink { buf: Vec::new() };
    {
        let mut writer =
            SegmentWriter::new(&mut sink, fixture_spec(), WriterLimits::default()).unwrap();
        for chunk in fixture_chunks() {
            writer.write_chunk(&chunk).unwrap();
        }
        let file_len = writer.finish().unwrap();
        (sink.buf, file_len)
    }
}

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join(name)
}

fn committed_fixture() -> Vec<u8> {
    std::fs::read(fixture_path("segment.tidx")).expect("committed segment fixture")
}

#[test]
fn writer_output_matches_the_committed_fixture() {
    let (bytes, _) = build_fixture();
    if std::env::var("TARN_INDEX_WRITE_FIXTURES").is_ok() {
        let path = fixture_path("segment.tidx");
        std::fs::create_dir_all(path.parent().expect("fixtures dir")).unwrap();
        std::fs::write(&path, &bytes).unwrap();
    }
    assert_eq!(
        bytes,
        committed_fixture(),
        "canonical writer output drifted"
    );
}

/// One footer section entry's independently expected fields:
/// `(id, kind, version, flags, codec, alignment_log2, offset,
/// payload_len, stored_len, item_count)`.
type SectionExpectation = (u32, u16, u16, u32, u16, u8, u64, u64, u64, u64);

/// Independent expectations for the envelope, trailer and footer catalog.
#[test]
#[allow(clippy::too_many_lines)] // one hand-derived field table per section
fn committed_fixture_matches_trailer_and_section_values() {
    let bytes = committed_fixture();
    assert_eq!(bytes.len(), 29_512);
    // Prefix.
    assert_eq!(&bytes[0..4], b"TIDX");
    assert_eq!(&bytes[4..6], &2u16.to_le_bytes());
    assert_eq!(&bytes[6..8], &0u16.to_le_bytes());
    assert_eq!(&bytes[8..12], &16u32.to_le_bytes());
    assert_eq!(&bytes[12..16], &[0; 4]);
    // Padding to the first chunk is zero.
    assert!(bytes[16..4096].iter().all(|&byte| byte == 0));
    // Trailer fields.
    let trailer = &bytes[29_448..];
    assert_eq!(&trailer[0..2], &2u16.to_le_bytes());
    assert_eq!(&trailer[2..4], &0u16.to_le_bytes());
    assert_eq!(&trailer[4..8], &64u32.to_le_bytes());
    assert_eq!(&trailer[8..16], &29_128u64.to_le_bytes());
    assert_eq!(&trailer[16..24], &320u64.to_le_bytes());
    assert_eq!(&trailer[24..32], &29_512u64.to_le_bytes());
    let footer_crc = bitwise_crc32c(&bytes[29_128..29_448]);
    assert_eq!(&trailer[32..36], &footer_crc.to_le_bytes());
    let mut zeroed = [0u8; 64];
    zeroed.copy_from_slice(trailer);
    zeroed[36..40].fill(0);
    assert_eq!(&trailer[36..40], &bitwise_crc32c(&zeroed).to_le_bytes());
    assert_eq!(&trailer[40..48], &0u64.to_le_bytes());
    assert_eq!(&trailer[60..64], b"TIDX");
    // Footer header.
    let footer = &bytes[29_128..];
    assert_eq!(&footer[0..16], &fixed_uuid(0xA0));
    assert_eq!(&footer[16..32], &fixed_uuid(0xB1));
    assert_eq!(&footer[32..40], &0u64.to_le_bytes());
    assert_eq!(&footer[40..48], &0u64.to_le_bytes());
    assert_eq!(&footer[48..52], &4u32.to_le_bytes());
    assert_eq!(&footer[52..54], &64u16.to_le_bytes());
    assert_eq!(&footer[54..56], &64u16.to_le_bytes());
    assert_eq!(&footer[56..64], &[0; 8]);
    // Section entries: (id, kind, version, flags, codec, log2, offset,
    // payload_len, stored_len, item_count). The four sections start after
    // the three chunks' coarse payloads *and* their 4 KiB-aligned refine
    // blocks; every section uses the 8 B metadata alignment.
    let expected_sections: [SectionExpectation; 4] = [
        (1, 1, 1, 1, 0, 3, 28_672, 72, 72, 1),
        (2, 2, 1, 1, 0, 3, 28_744, 80, 80, 1),
        (3, 3, 1, 1, 0, 3, 28_824, 104, 104, 4),
        (4, 4, 1, 1, 0, 3, 28_928, 200, 200, 3),
    ];
    // The VectorConfig's refine-plane bytes are part of the frozen layout:
    // the quantizer kind byte and the refine_encoding byte.
    assert_eq!(bytes[28_672 + 27], 0);
    assert_eq!(bytes[28_672 + 39], 1);
    for (entry_index, expected) in expected_sections.iter().enumerate() {
        let base = 64 + entry_index * 64;
        assert_eq!(
            &footer[base..base + 4],
            &expected.0.to_le_bytes(),
            "section_id {entry_index}"
        );
        assert_eq!(
            &footer[base + 4..base + 6],
            &expected.1.to_le_bytes(),
            "kind {entry_index}"
        );
        assert_eq!(
            &footer[base + 6..base + 8],
            &expected.2.to_le_bytes(),
            "version {entry_index}"
        );
        assert_eq!(
            &footer[base + 8..base + 12],
            &expected.3.to_le_bytes(),
            "flags {entry_index}"
        );
        assert_eq!(
            &footer[base + 12..base + 14],
            &expected.4.to_le_bytes(),
            "codec {entry_index}"
        );
        assert_eq!(footer[base + 14], expected.5, "alignment {entry_index}");
        assert_eq!(footer[base + 15], 0, "reserved {entry_index}");
        assert_eq!(
            &footer[base + 16..base + 24],
            &expected.6.to_le_bytes(),
            "offset {entry_index}"
        );
        assert_eq!(
            &footer[base + 24..base + 32],
            &expected.7.to_le_bytes(),
            "payload_len {entry_index}"
        );
        assert_eq!(
            &footer[base + 32..base + 40],
            &expected.8.to_le_bytes(),
            "stored_len {entry_index}"
        );
        assert_eq!(
            &footer[base + 40..base + 48],
            &expected.9.to_le_bytes(),
            "item_count {entry_index}"
        );
        let payload = &bytes[expected.6 as usize..(expected.6 + expected.7) as usize];
        assert_eq!(
            &footer[base + 48..base + 52],
            &bitwise_crc32c(payload).to_le_bytes(),
            "payload crc {entry_index}"
        );
        assert_eq!(
            &footer[base + 52..base + 64],
            &[0; 12],
            "reserved {entry_index}"
        );
    }
}

/// Independent expectations for the chunk payload and cluster directory
/// layouts.
#[test]
#[allow(clippy::too_many_lines)] // one hand-derived field table per section
fn reader_accepts_the_committed_fixture_and_decodes_everything() {
    let bytes = committed_fixture();
    let reader = TidxReader::open(&bytes, &fixture_identity(29_512), ReadLimits::default())
        .expect("the committed fixture must open");
    assert_eq!(reader.footer_offset(), 29_128);
    let config = reader.vector_config();
    assert_eq!(config.training_id, TrainingId::from_bytes(fixed_uuid(0xC2)));
    assert_eq!(config.vector_field_id, 4);
    assert_eq!(config.dimension, D);
    assert_eq!(config.metric, Metric::SquaredL2);
    assert_eq!(config.normalization, Normalization::None);
    assert_eq!(config.zero_vector_policy, ZeroVectorPolicy::RawScanFallback);
    assert_eq!(config.transform_kind, TransformKind::Identity);
    assert_eq!(config.routing.num_clusters(), K);
    assert_eq!(config.routing.num_segments(), S);
    assert_eq!(config.segment_ordinal, ORDINAL);
    assert_eq!(config.num_clusters, 4);
    assert_eq!(config.total_vectors, 5);
    let manifest = reader.file_manifest();
    assert_eq!(manifest.len(), 1);
    assert_eq!(manifest[0].uri, "data/part-0000.parquet");
    assert_eq!(manifest[0].object_identity, "test-identity-0000");
    assert_eq!(manifest[0].byte_len, 123_456);
    assert_eq!(manifest[0].physical_row_count, 1_000);
    assert_eq!(manifest[0].sequence_number, 7);
    let clusters = reader.cluster_directory();
    assert_eq!(clusters.len(), 4);
    assert_eq!(clusters[0].global_cluster_id, global(4));
    assert_eq!(clusters[0].first_chunk_id, chunk(0));
    assert_eq!(clusters[0].chunk_count, 2);
    assert_eq!(clusters[0].vector_count, 4);
    assert_eq!(clusters[1].global_cluster_id, global(5));
    assert_eq!(clusters[1].chunk_count, 1);
    // Empty local clusters use the zero convention for chunk and vector
    // counts; the global cluster id stays the interval's id.
    for cluster in &clusters[2..4] {
        assert_eq!(cluster.first_chunk_id, chunk(0));
        assert_eq!(cluster.chunk_count, 0);
        assert_eq!(cluster.vector_count, 0);
    }
    // Global cluster ids continue the interval: 4, 5, 6, 7.
    for (index, cluster) in clusters.iter().enumerate() {
        assert_eq!(cluster.global_cluster_id, global(4 + index as u32));
    }
    let chunks = reader.chunk_directory();
    assert_eq!(chunks.len(), 3);
    assert_eq!(chunks[0].offset, 4_096);
    assert_eq!(chunks[0].payload_len, 408);
    assert_eq!(chunks[0].stored_len, 4_096);
    assert_eq!(chunks[1].offset, 12_288);
    assert_eq!(chunks[1].cluster_row_start, 3);
    assert_eq!(chunks[2].cluster_id, local(1)); // local id of global cluster 5
    // Each chunk's refine block sits behind the coarse payload's alignment
    // padding on its own 4 KiB boundary; the CRC covers exactly the derived
    // region length (row_count * D signed SQ8 bytes, then factors).
    let refine_spans = [(8_192u64, 27usize), (16_384, 9), (24_576, 9)];
    for (index, (refine_offset, refine_len)) in refine_spans.iter().enumerate() {
        assert_eq!(chunks[index].refine_offset, *refine_offset, "chunk {index}");
        let base = *refine_offset as usize;
        assert_eq!(
            chunks[index].refine_crc32c,
            bitwise_crc32c(&bytes[base..base + *refine_len]),
            "chunk {index}'s refine CRC"
        );
    }
    // Chunk rows round-trip: codes, factors, locators.
    let first = reader.read_chunk(chunk(0)).unwrap();
    assert_eq!(first.row_count, 3);
    assert_eq!(first.cluster_id, local(0)); // local id of global cluster 4
    assert_eq!(first.cluster_row_start, 0);
    assert_eq!(first.codes, vec![0b0001_0101, 0b0000_1010, 0b0000_0000]);
    assert_eq!(first.bias, vec![1.5, 2.5, 0.0]);
    assert_eq!(first.multiplier, vec![2.0, 3.0, 0.0]);
    assert_eq!(
        first.locators,
        vec![
            (local_file(0), row_offset(10)),
            (local_file(0), row_offset(11)),
            (local_file(0), row_offset(12)),
        ]
    );
    // The refine block rides behind the coarse payload: rows 0 and 1 carry
    // the nonzero SQ8 pattern in their first byte, row 2 the zero-residual
    // sentinel.
    assert_eq!(
        first.refine_codes,
        vec![
            0b0000_0101,
            0b0000_0000,
            0b0000_0000,
            0b0000_0000,
            0b0000_0000,
            0b0000_0101,
            0b0000_0000,
            0b0000_0000,
            0b0000_0000,
            0b0000_0000,
            0b0000_0000,
            0b0000_0000,
            0b0000_0000,
            0b0000_0000,
            0b0000_0000
        ]
    );
    assert_eq!(first.refine_scales, vec![3.5, 3.5, 0.0]);
    let second = reader.read_chunk(chunk(1)).unwrap();
    assert_eq!(second.cluster_row_start, 3);
    assert_eq!(second.locators, vec![(local_file(0), row_offset(13))]);
    let third = reader.read_chunk(chunk(2)).unwrap();
    assert_eq!(third.codes, vec![0b0000_0110]);
    // The whole-object publish gate passes.
    reader.verify().expect("pristine fixture verifies");
}

#[test]
fn payload_corruption_is_detected_per_chunk_and_section() {
    let bytes = committed_fixture();
    // Flip a code byte inside chunk 0: open still succeeds (structure is
    // intact), the chunk's CRC fails.
    let mut corrupted = bytes.clone();
    let code_index = 4_096 + 192;
    corrupted[code_index] ^= 0b0001_0000;
    let reader = TidxReader::open(
        &corrupted,
        &fixture_identity(corrupted.len() as u64),
        ReadLimits::default(),
    )
    .expect("structure intact");
    assert!(matches!(
        reader.read_chunk(chunk(0)).unwrap_err(),
        TidxError::Checksum {
            location: "chunk payload",
            ..
        }
    ));
    // Other chunks still read.
    assert!(reader.read_chunk(chunk(2)).is_ok());
    // Flip a byte inside the VectorConfig section: open fails on the
    // section checksum.
    let mut corrupted = bytes.clone();
    corrupted[28_672 + 20] ^= 0x01;
    assert!(matches!(
        TidxReader::open(
            &corrupted,
            &fixture_identity(corrupted.len() as u64),
            ReadLimits::default()
        )
        .unwrap_err(),
        TidxError::Checksum {
            location: "VectorConfig",
            ..
        }
    ));
    // Flip a trailer byte.
    let mut corrupted = bytes.clone();
    let last = corrupted.len() - 64 + 8;
    corrupted[last] ^= 0x01;
    assert!(
        TidxReader::open(
            &corrupted,
            &fixture_identity(corrupted.len() as u64),
            ReadLimits::default()
        )
        .is_err()
    );
    // Flip a footer byte.
    let mut corrupted = bytes.clone();
    corrupted[29_128 + 48] ^= 0x01;
    assert!(matches!(
        TidxReader::open(
            &corrupted,
            &fixture_identity(corrupted.len() as u64),
            ReadLimits::default()
        )
        .unwrap_err(),
        TidxError::Checksum {
            location: "footer",
            ..
        }
    ));
}

#[test]
fn truncation_and_identity_mismatch_are_rejected() {
    let bytes = committed_fixture();
    // Truncation breaks the trailer envelope: with the declared length
    // updated to match, the tail window still no longer parses as a
    // coherent trailer.
    let short = &bytes[..bytes.len() - 8];
    // The declared length still matches the bytes, so the reader's tail
    // window lands eight bytes early: the window's magic is not `PAR1` and
    // the envelope check refuses with BadMagic, not Truncated.
    assert_eq!(
        TidxReader::open(
            short,
            &fixture_identity(short.len() as u64),
            ReadLimits::default()
        )
        .unwrap_err(),
        TidxError::BadMagic
    );
    // Wrong generation.
    let mut identity = fixture_identity(bytes.len() as u64);
    identity.index_generation = IndexGeneration::from_bytes(fixed_uuid(0xFF));
    assert!(matches!(
        TidxReader::open(&bytes, &identity, ReadLimits::default()).unwrap_err(),
        TidxError::IdentityMismatch { .. }
    ));
    // Wrong segment id.
    let mut identity = fixture_identity(bytes.len() as u64);
    identity.segment_id = SegmentId::from_bytes(fixed_uuid(0xFE));
    assert!(matches!(
        TidxReader::open(&bytes, &identity, ReadLimits::default()).unwrap_err(),
        TidxError::IdentityMismatch { .. }
    ));
}

#[test]
#[allow(clippy::too_many_lines)] // one tampering case per format rule
fn structural_tampering_is_caught_after_resigning() {
    let bytes = committed_fixture();
    // Cluster 4's global id changed: the topology check must reject it
    // even with every checksum repaired.
    let mut tampered = bytes.clone();
    let entry0 = 28_824 + 8;
    tampered[entry0..entry0 + 4].copy_from_slice(&5u32.to_le_bytes());
    resign_tidx(&mut tampered);
    assert!(matches!(
        TidxReader::open(
            &tampered,
            &fixture_identity(tampered.len() as u64),
            ReadLimits::default()
        )
        .unwrap_err(),
        TidxError::Corrupt(_)
    ));
    // An empty cluster claiming chunks.
    let mut tampered = bytes.clone();
    let entry2 = 28_824 + 8 + 2 * 24;
    tampered[entry2 + 8..entry2 + 12].copy_from_slice(&1u32.to_le_bytes());
    resign_tidx(&mut tampered);
    assert!(
        TidxReader::open(
            &tampered,
            &fixture_identity(tampered.len() as u64),
            ReadLimits::default()
        )
        .is_err()
    );
    // VectorConfig version bumped: explicitly unsupported component.
    let mut tampered = bytes.clone();
    let config_entry = 29_128 + 64;
    tampered[config_entry + 6..config_entry + 8].copy_from_slice(&2u16.to_le_bytes());
    resign_tidx(&mut tampered);
    assert_eq!(
        TidxReader::open(
            &tampered,
            &fixture_identity(tampered.len() as u64),
            ReadLimits::default()
        )
        .unwrap_err(),
        TidxError::UnsupportedComponent {
            kind: 1,
            version: 2
        }
    );
    // Duplicate section id.
    let mut tampered = bytes.clone();
    let cluster_entry = 29_128 + 64 + 2 * 64;
    tampered[cluster_entry..cluster_entry + 4].copy_from_slice(&1u32.to_le_bytes());
    resign_tidx(&mut tampered);
    assert!(matches!(
        TidxReader::open(
            &tampered,
            &fixture_identity(tampered.len() as u64),
            ReadLimits::default()
        )
        .unwrap_err(),
        TidxError::Corrupt(_)
    ));
    // A required section re-labelled as a reserved *optional* kind: kind 8
    // (ClusterMinMax) is known to the code table but not implemented by this
    // release, so skipping it is legal and the required kind (3,
    // ClusterDirectory) is simply missing.
    let mut tampered = bytes.clone();
    let cluster_entry = 29_128 + 64 + 2 * 64;
    tampered[cluster_entry + 4..cluster_entry + 6].copy_from_slice(&8u16.to_le_bytes());
    tampered[cluster_entry + 8..cluster_entry + 12].copy_from_slice(&0u32.to_le_bytes());
    resign_tidx(&mut tampered);
    assert!(matches!(
        TidxReader::open(&tampered, &fixture_identity(tampered.len() as u64), ReadLimits::default())
            .unwrap_err(),
        TidxError::Corrupt(detail) if detail.contains("missing required section kind 3")
    ));
    // An unknown *required* kind (99 is outside the known kinds) is an
    // explicit unsupported component, not a skippable optimization.
    let mut tampered = bytes.clone();
    let cluster_entry = 29_128 + 64 + 2 * 64;
    tampered[cluster_entry + 4..cluster_entry + 6].copy_from_slice(&99u16.to_le_bytes());
    resign_tidx(&mut tampered);
    assert!(matches!(
        TidxReader::open(
            &tampered,
            &fixture_identity(tampered.len() as u64),
            ReadLimits::default()
        )
        .unwrap_err(),
        TidxError::UnsupportedComponent { kind: 99, .. }
    ));
    // A reserved-but-known kind required by this file is also unsupported:
    // kind 8 (ClusterMinMax) is not emitted by this release, and a required
    // component the reader cannot honour must fail loudly instead of being
    // dropped and resurfacing as a missing required kind.
    let mut tampered = bytes.clone();
    let cluster_entry = 29_128 + 64 + 2 * 64;
    tampered[cluster_entry + 4..cluster_entry + 6].copy_from_slice(&8u16.to_le_bytes());
    resign_tidx(&mut tampered);
    assert_eq!(
        TidxReader::open(
            &tampered,
            &fixture_identity(tampered.len() as u64),
            ReadLimits::default()
        )
        .unwrap_err(),
        TidxError::UnsupportedComponent {
            kind: 8,
            version: 1
        }
    );
    // Offset/length overflow in a section entry.
    let mut tampered = bytes.clone();
    let config_entry = 29_128 + 64;
    tampered[config_entry + 24..config_entry + 32].copy_from_slice(&u64::MAX.to_le_bytes());
    tampered[config_entry + 32..config_entry + 40].copy_from_slice(&u64::MAX.to_le_bytes());
    resign_tidx(&mut tampered);
    assert!(matches!(
        TidxReader::open(
            &tampered,
            &fixture_identity(tampered.len() as u64),
            ReadLimits::default()
        )
        .unwrap_err(),
        TidxError::Corrupt(_)
    ));
    // Chunk offset moved out of alignment.
    let mut tampered = bytes.clone();
    let chunk_dir = 28_928 + 8;
    tampered[chunk_dir + 24..chunk_dir + 32].copy_from_slice(&4_097u64.to_le_bytes());
    resign_tidx(&mut tampered);
    assert!(
        TidxReader::open(
            &tampered,
            &fixture_identity(tampered.len() as u64),
            ReadLimits::default()
        )
        .is_err()
    );
    // Set tail bits in a code byte: row validation after a repaired CRC.
    let mut tampered = bytes.clone();
    tampered[4_096 + 192] = 0b1110_0000;
    resign_chunk_crc(&mut tampered, 0);
    resign_tidx(&mut tampered);
    let reader = TidxReader::open(
        &tampered,
        &fixture_identity(tampered.len() as u64),
        ReadLimits::default(),
    )
    .expect("structure stays valid");
    assert!(matches!(
        reader.read_chunk(chunk(0)).unwrap_err(),
        TidxError::Corrupt(detail) if detail.contains("tail bits")
    ));
}

#[test]
fn chunk_occupancy_rejects_overflow_and_out_of_bounds_offsets() {
    let bytes = committed_fixture();
    let chunk_entry = 28_928 + 8;
    // The first chunk occupies 4096 bytes. Keep its offset aligned so
    // validation reaches the occupied-span calculation after CRC checks.
    for offset in [u64::MAX - 4095, u64::MAX - 8191, 20_480] {
        let mut tampered = bytes.clone();
        tampered[chunk_entry + 24..chunk_entry + 32].copy_from_slice(&offset.to_le_bytes());
        resign_tidx(&mut tampered);
        let error = TidxReader::open(
            &tampered,
            &fixture_identity(tampered.len() as u64),
            ReadLimits::default(),
        )
        .unwrap_err();
        if offset == u64::MAX - 4095 {
            assert_eq!(error, TidxError::Overflow("chunk end"));
        } else {
            assert!(matches!(error, TidxError::Corrupt(_)));
        }
    }
}

#[test]
fn resource_limits_reject_valid_but_oversized_objects() {
    let bytes = committed_fixture();
    let limits = ReadLimits {
        max_dimension: 4,
        ..ReadLimits::default()
    };
    assert!(matches!(
        TidxReader::open(&bytes, &fixture_identity(bytes.len() as u64), limits).unwrap_err(),
        TidxError::Limit(_)
    ));
    let limits = ReadLimits {
        max_clusters: 3,
        ..ReadLimits::default()
    };
    assert!(matches!(
        TidxReader::open(&bytes, &fixture_identity(bytes.len() as u64), limits).unwrap_err(),
        TidxError::Limit(_)
    ));
    let limits = ReadLimits {
        max_chunk_payload_bytes: 100,
        ..ReadLimits::default()
    };
    let reader = TidxReader::open(&bytes, &fixture_identity(bytes.len() as u64), limits).unwrap();
    assert!(matches!(
        reader.read_chunk(chunk(0)).unwrap_err(),
        TidxError::Limit(_)
    ));
}

#[test]
fn writer_rejects_invalid_input() {
    // Recoverable input errors (ordering, locator range, code length) are
    // covered with error-kind and writer-state assertions in
    // `recoverable_input_failures_leave_the_writer_untouched`.
    // Missing clusters at finish.
    let mut chunks = fixture_chunks();
    let mut writer =
        SegmentWriter::new(Vec::new(), fixture_spec(), WriterLimits::default()).unwrap();
    writer.write_chunk(&chunks.remove(0)).unwrap();
    assert!(matches!(
        writer.finish().unwrap_err(),
        TidxError::Corrupt(_)
    ));
    // An all-empty partition publishes no TIDX.
    let mut writer =
        SegmentWriter::new(Vec::new(), fixture_spec(), WriterLimits::default()).unwrap();
    for cluster in 0..4u32 {
        writer
            .write_chunk(&EncodedChunk {
                cluster: local(cluster),
                rows: vec![],
            })
            .unwrap();
    }
    assert!(matches!(
        writer.finish().unwrap_err(),
        TidxError::Corrupt(_)
    ));
    // A locator naming a file outside the manifest.
    let mut writer =
        SegmentWriter::new(Vec::new(), fixture_spec(), WriterLimits::default()).unwrap();
    let err = writer
        .write_chunk(&EncodedChunk {
            cluster: local(0),
            rows: vec![row(D, 1, 1.0, 1.0, 3, 0)],
        })
        .unwrap_err();
    assert!(
        matches!(err, TidxError::Corrupt(ref detail) if detail.contains("row file_id 3 exceeds the manifest")),
        "{err:?}"
    );
    // Negative L2 bias: a squared norm cannot be negative.
    let mut writer =
        SegmentWriter::new(Vec::new(), fixture_spec(), WriterLimits::default()).unwrap();
    let err = writer
        .write_chunk(&EncodedChunk {
            cluster: local(0),
            rows: vec![row(D, 1, -1.0, 1.0, 0, 0)],
        })
        .unwrap_err();
    assert!(
        matches!(err, TidxError::Corrupt(ref detail) if detail.contains("squared-L2 bias")),
        "{err:?}"
    );
    // Payload over the writer limit.
    let limits = WriterLimits {
        max_chunk_payload_bytes: 100,
    };
    let mut writer = SegmentWriter::new(Vec::new(), fixture_spec(), limits).unwrap();
    let err = writer.write_chunk(&fixture_chunks()[0]).unwrap_err();
    assert!(
        matches!(err, TidxError::Limit(ref detail) if detail.contains("chunk payload of") && detail.contains("exceeds the writer limit")),
        "{err:?}"
    );
    // Ordinal outside [0, S).
    let mut spec = fixture_spec();
    spec.segment_ordinal = 2;
    let Err(err) = SegmentWriter::new(Vec::new(), spec, WriterLimits::default()) else {
        panic!("an out-of-range ordinal must be refused")
    };
    assert_eq!(
        err,
        TidxError::Corrupt("segment_ordinal outside [0, S)".to_owned())
    );
}

/// Codes written into a segment and read back must score identically
/// through the restored training context: the format round-trip preserves
/// the quantization contract end to end.
#[test]
#[allow(clippy::too_many_lines)] // one round-trip contract, walked in order
fn scores_survive_the_write_read_cycle() {
    // A training artifact over the fixture's centroids.
    let spec = fixture_spec();
    let artifact = tarn_index::training::Training::new(tarn_index::training::TrainingSpec {
        index_generation: spec.index_generation,
        training_id: spec.training_id,
        vector_field_id: spec.vector_field_id,
        dimension: D,
        num_clusters: K,
        metric: Metric::SquaredL2,
        normalization: Normalization::None,
        zero_vector_policy: ZeroVectorPolicy::RawScanFallback,
        assignment_rule: tarn_index::config::AssignmentRule::LowestClusterId,
        selection_rule: tarn_index::config::SelectionRule::MetricSpecificV1,
        transform_kind: TransformKind::Identity,
        diagnostics: "format round-trip".to_owned(),
        // Identity rotation, 5x5 row-major.
        rotation: (0..D as usize)
            .flat_map(|i| (0..D as usize).map(move |j| if i == j { 1.0 } else { 0.0 }))
            .collect(),
        centroids: {
            // Full K centroids; the fixture's interval [4, 8) holds
            // (cluster * 10 + dim) * 0.25 for its local clusters.
            let mut all = vec![0.0_f32; K as usize * D as usize];
            for cluster in 0..4u32 {
                for dim in 0..D {
                    all[(4 + cluster) as usize * D as usize + dim as usize] =
                        (cluster * 10 + dim) as f32 * 0.25;
                }
            }
            all
        },
    })
    .unwrap();
    let artifact_bytes = artifact.write().unwrap();
    let restored_training = tarn_index::training::Training::read(
        &artifact_bytes,
        &tarn_index::training::TrainingLimits::default(),
    )
    .unwrap();
    // Encode against cluster 4 (global), apply no rotation (identity).
    let quantizer = artifact.quantizer(4).unwrap();
    let vector = [0.75_f32, -0.5, 1.25, 2.0, -3.0];
    let encoded = quantizer.encode(&vector).unwrap();
    let [bias, multiplier] = encoded.factors();
    // Write it into a segment as cluster 4's only row.
    let mut sink = VecSink { buf: Vec::new() };
    {
        let mut writer =
            SegmentWriter::new(&mut sink, fixture_spec(), WriterLimits::default()).unwrap();
        writer
            .write_chunk(&EncodedChunk {
                cluster: local(0),
                rows: vec![ChunkRowSpec {
                    code: encoded.sign_bits().to_vec(),
                    bias,
                    multiplier,
                    refine_code: encoded.refine_code().to_vec(),
                    refine_scale: encoded.refine_scale(),
                    file_id: local_file(0),
                    physical_row_offset: row_offset(5),
                }],
            })
            .unwrap();
        for cluster in 1..4u32 {
            writer
                .write_chunk(&EncodedChunk {
                    cluster: local(cluster),
                    rows: vec![],
                })
                .unwrap();
        }
        writer.finish().unwrap();
    }
    let bytes = sink.buf;
    let reader = TidxReader::open(
        &bytes,
        &fixture_identity(bytes.len() as u64),
        ReadLimits::default(),
    )
    .unwrap();
    let chunk = reader.read_chunk(chunk(0)).unwrap();
    assert_eq!(chunk.row_count, 1);
    // The stored factors must equal the encoder's output bit for bit: the
    // estimate below would agree through any drifted factor only by
    // accident, so pin the decode itself.
    assert_eq!(chunk.bias[0], bias);
    assert_eq!(chunk.multiplier[0], multiplier);
    assert_eq!(chunk.refine_codes, encoded.refine_code());
    assert_eq!(chunk.refine_scales[0], encoded.refine_scale());
    // Restore the context from the *read-back* artifact and score.
    let restored_quantizer = restored_training.quantizer(4).unwrap();
    let restored_code = restored_quantizer
        .restore_code(
            &chunk.codes,
            chunk.bias[0],
            chunk.multiplier[0],
            &chunk.refine_codes,
            chunk.refine_scales[0],
        )
        .unwrap();
    let prepared = restored_quantizer.prepare_query(&vector).unwrap();
    let through_format = prepared.estimate(&restored_code).unwrap();
    let direct = quantizer
        .prepare_query(&vector)
        .unwrap()
        .estimate(&encoded)
        .unwrap();
    assert_eq!(through_format, direct);
    // The refine plane round-trips the same way, through the raw-bytes
    // scoring path the refine stage uses.
    let through_refine_format = prepared
        .estimate_sq8_code(&chunk.refine_codes, chunk.refine_scales[0])
        .unwrap();
    let direct_refine = quantizer
        .prepare_query(&vector)
        .unwrap()
        .estimate_sq8_code(encoded.refine_code(), encoded.refine_scale())
        .unwrap();
    assert_eq!(through_refine_format, direct_refine);
}

/// Independent expectations for chunk 0's on-disk header, directory and
/// sub-section bytes.
#[test]
fn committed_fixture_matches_chunk_layout_values() {
    let bytes = committed_fixture();
    // Chunk 0 header at 4096: id 0, local cluster 0 (global 4), 3 rows,
    // 4 sub-sections, version 1, row start 0, payload 408, directory at 64.
    assert_eq!(&bytes[4096..4100], &0u32.to_le_bytes());
    assert_eq!(&bytes[4100..4104], &0u32.to_le_bytes());
    assert_eq!(&bytes[4104..4108], &3u32.to_le_bytes());
    assert_eq!(&bytes[4108..4110], &4u16.to_le_bytes());
    assert_eq!(&bytes[4110..4112], &1u16.to_le_bytes());
    assert_eq!(&bytes[4112..4120], &0u64.to_le_bytes());
    assert_eq!(&bytes[4120..4128], &408u64.to_le_bytes());
    assert_eq!(&bytes[4128..4132], &64u32.to_le_bytes());
    assert_eq!(&bytes[4132..4134], &32u16.to_le_bytes());
    assert_eq!(&bytes[4134..4136], &64u16.to_le_bytes());
    assert_eq!(&bytes[4136..4160], &[0; 24]);
    // Chunk 0's first sub-section entry: Codes, version 1, REQUIRED,
    // offset 192, length 3, item_count 3, codec 0, alignment 6.
    assert_eq!(&bytes[4160..4162], &2u16.to_le_bytes());
    assert_eq!(&bytes[4162..4164], &1u16.to_le_bytes());
    assert_eq!(&bytes[4164..4168], &1u32.to_le_bytes());
    assert_eq!(&bytes[4168..4176], &192u64.to_le_bytes());
    assert_eq!(&bytes[4176..4184], &3u64.to_le_bytes());
    assert_eq!(&bytes[4184..4188], &3u32.to_le_bytes());
    assert_eq!(&bytes[4188..4190], &0u16.to_le_bytes());
    assert_eq!(bytes[4190], 6);
    assert_eq!(bytes[4191], 0);
    // Codes of chunk 0 at 4096+192: the three sign bytes with clear tail
    // bits (D = 5 uses bits 0..4).
    assert_eq!(&bytes[4288..4291], &[0b0001_0101, 0b0000_1010, 0b0000_0000]);
    // Bias of chunk 0 at 4096+256: [1.5, 2.5, 0.0].
    let mut bias_bytes = Vec::new();
    for value in [1.5f32, 2.5, 0.0] {
        bias_bytes.extend_from_slice(&value.to_le_bytes());
    }
    assert_eq!(&bytes[4352..4364], &bias_bytes[..]);
    // Locators of chunk 0 at 4096+384: (file_id 0, physical row 10).
    assert_eq!(&bytes[4480..4484], &0u32.to_le_bytes());
    assert_eq!(&bytes[4484..4488], &10u32.to_le_bytes());
    // Chunk 0's refine block at 8192: the signed SQ8 codes of rows 0..2
    // (three rows of D bytes each; rows 0 and 1 carry the nonzero pattern
    // in the first byte, row 2 is the zero-residual sentinel), then the
    // three refine scales.
    assert_eq!(
        &bytes[8192..8207],
        &[
            0b0000_0101,
            0,
            0,
            0,
            0,
            0b0000_0101,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0
        ]
    );
    let mut factor_bytes = Vec::new();
    for value in [3.5f32, 3.5, 0.0] {
        factor_bytes.extend_from_slice(&value.to_le_bytes());
    }
    assert_eq!(&bytes[8207..8219], &factor_bytes[..]);
    // The chunk directory entry's refine fields: version 2 stores the
    // refine block's offset and its CRC over exactly the derived region
    // length.
    let chunk_dir = 28_928;
    let entry0 = chunk_dir + 8;
    assert_eq!(&bytes[entry0 + 20..entry0 + 22], &2u16.to_le_bytes());
    assert_eq!(&bytes[entry0 + 52..entry0 + 60], &8_192u64.to_le_bytes());
    assert_eq!(
        &bytes[entry0 + 60..entry0 + 64],
        &bitwise_crc32c(&bytes[8192..8219]).to_le_bytes()
    );
}

/// Independent expectations for the cluster directory's interval layout.
#[test]
fn committed_fixture_matches_cluster_directory_values() {
    let bytes = committed_fixture();
    // Cluster directory: clusters 4 (2 chunks, 4 vectors), 5 (1, 1),
    // 6 and 7 empty. The entry()/entry(1) index variables are similar by
    // construction.
    #[allow(clippy::similar_names)]
    let cluster_dir = 28_824;
    assert_eq!(&bytes[cluster_dir..cluster_dir + 4], &4u32.to_le_bytes());
    let entry = |index: usize| cluster_dir + 8 + index * 24;
    assert_eq!(&bytes[entry(0)..entry(0) + 4], &4u32.to_le_bytes());
    assert_eq!(&bytes[entry(0) + 4..entry(0) + 8], &0u32.to_le_bytes());
    assert_eq!(&bytes[entry(0) + 8..entry(0) + 12], &2u32.to_le_bytes());
    assert_eq!(&bytes[entry(0) + 16..entry(0) + 24], &4u64.to_le_bytes());
    assert_eq!(&bytes[entry(1)..entry(1) + 4], &5u32.to_le_bytes());
    assert_eq!(&bytes[entry(1) + 4..entry(1) + 8], &2u32.to_le_bytes());
    assert_eq!(&bytes[entry(1) + 8..entry(1) + 12], &1u32.to_le_bytes());
    assert_eq!(&bytes[entry(1) + 16..entry(1) + 24], &1u64.to_le_bytes());
    // Empty clusters: global id in place, zero chunk/vector fields.
    assert_eq!(&bytes[entry(2)..entry(2) + 4], &6u32.to_le_bytes());
    assert_eq!(&bytes[entry(2) + 4..entry(2) + 24], &[0; 20]);
    assert_eq!(&bytes[entry(3)..entry(3) + 4], &7u32.to_le_bytes());
    assert_eq!(&bytes[entry(3) + 4..entry(3) + 24], &[0; 20]);
}

/// The smallest possible segment: D=1, K=S=1, one file. With D=1 the chunk
/// payload is header(192) + the four 64 B-aligned sub-sections, so one row
/// occupies exactly 392 bytes and two rows 400 — the boundary the limit
/// regression uses.
fn unit_spec() -> SegmentSpec {
    SegmentSpec {
        index_generation: IndexGeneration::from_bytes(fixed_uuid(0xA0)),
        segment_id: SegmentId::from_bytes(fixed_uuid(0xB1)),
        training_id: TrainingId::from_bytes(fixed_uuid(0xC2)),
        vector_field_id: 4,
        dimension: 1,
        metric: Metric::SquaredL2,
        normalization: Normalization::None,
        zero_vector_policy: ZeroVectorPolicy::RawScanFallback,
        transform_kind: TransformKind::Identity,
        routing: ClusterRouting::new(1, 1).expect("1 <= S <= K"),
        segment_ordinal: 0,
        files: vec![ManifestFile {
            uri: "data/unit.parquet".to_owned(),
            object_identity: "test-identity-unit".to_owned(),
            byte_len: 1_000,
            physical_row_count: 1_000,
            sequence_number: 1,
        }],
    }
}

/// A sink that accepts a fixed byte budget and then fails with a partial
/// write, so the bytes already in the sink no longer form a valid prefix
/// of anything.
struct FailingSink {
    buf: Vec<u8>,
    budget: u64,
}

impl std::io::Write for FailingSink {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let room = usize::try_from(self.budget.saturating_sub(self.buf.len() as u64)).unwrap_or(0);
        if bytes.len() <= room {
            self.buf.extend_from_slice(bytes);
            Ok(bytes.len())
        } else {
            self.buf.extend_from_slice(&bytes[..room]);
            Err(std::io::Error::new(
                std::io::ErrorKind::WriteZero,
                "sink full",
            ))
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// The byte range of one section's payload, located through the footer
/// catalog independently of the reader.
fn section_payload_span(bytes: &[u8], kind_code: u16) -> (usize, usize) {
    let trailer_offset = bytes.len() - 64;
    let footer_offset = u64::from_le_bytes(
        bytes[trailer_offset + 8..trailer_offset + 16]
            .try_into()
            .expect("trailer layout"),
    ) as usize;
    let section_count = u32::from_le_bytes(
        bytes[footer_offset + 48..footer_offset + 52]
            .try_into()
            .expect("footer header"),
    ) as usize;
    for index in 0..section_count {
        let base = footer_offset + 64 + index * 64;
        if u16::from_le_bytes(bytes[base + 4..base + 6].try_into().expect("entry")) == kind_code {
            let offset =
                u64::from_le_bytes(bytes[base + 16..base + 24].try_into().expect("entry")) as usize;
            let payload_len =
                u64::from_le_bytes(bytes[base + 24..base + 32].try_into().expect("entry")) as usize;
            return (offset, payload_len);
        }
    }
    panic!("section kind {kind_code} absent");
}

/// A chunk rejected by the writer limit must not consume its chunk id or
/// disturb the cluster bookkeeping: the retried row set produces chunk 0
/// again, and the finished object reads back and verifies in full. At D=1
/// the limit must hold both extents, and the 4 KiB-aligned refine block pins
/// it at 4096: the coarse boundary then sits at 225 rows (payload 4168),
/// while the 224-row retry's payload is 4032 and both of its extents fit
/// the limit exactly.
#[test]
fn limit_rejection_keeps_the_chunk_id_for_the_retry() {
    let limits = WriterLimits {
        max_chunk_payload_bytes: 4_096,
    };
    let over_budget: Vec<_> = (0..225u32)
        .map(|index| row(1, 0b0000_0001, 1.0, 2.0, 0, index))
        .collect();
    let under_budget: Vec<_> = (0..224u32)
        .map(|index| row(1, 0b0000_0001, 1.0, 2.0, 0, index))
        .collect();
    let mut sink = VecSink { buf: Vec::new() };
    {
        let mut writer = SegmentWriter::new(&mut sink, unit_spec(), limits).unwrap();
        let error = writer
            .write_chunk(&EncodedChunk {
                cluster: local(0),
                rows: over_budget,
            })
            .unwrap_err();
        assert!(matches!(error, TidxError::Limit(_)), "{error}");
        writer
            .write_chunk(&EncodedChunk {
                cluster: local(0),
                rows: under_budget,
            })
            .expect("the retry carries the same state as a fresh writer");
        writer.finish().unwrap();
    }
    let reader = TidxReader::open(
        &sink.buf,
        &fixture_identity(sink.buf.len() as u64),
        ReadLimits::default(),
    )
    .expect("the retried object opens");
    reader
        .verify()
        .expect("the retried object verifies end to end");
    let chunk = reader
        .read_chunk(chunk(0))
        .expect("chunk 0 exists and reads");
    assert_eq!(chunk.row_count, 224);
    assert_eq!(chunk.locators.len(), 224);
    assert_eq!(chunk.locators[0], (local_file(0), row_offset(0)));
    assert_eq!(chunk.locators[223], (local_file(0), row_offset(223)));
}

/// Row-invariant and ordering rejections are recoverable: they must leave
/// the writer untouched, so the corrected retry writes a fully readable
/// segment starting at chunk 0.
#[test]
fn recoverable_input_failures_leave_the_writer_untouched() {
    let mut sink = VecSink { buf: Vec::new() };
    {
        let mut writer =
            SegmentWriter::new(&mut sink, unit_spec(), WriterLimits::default()).unwrap();
        // Cluster ids start at 0.
        let error = writer
            .write_chunk(&EncodedChunk {
                cluster: local(1),
                rows: vec![row(1, 1, 1.0, 1.0, 0, 0)],
            })
            .unwrap_err();
        assert!(matches!(error, TidxError::Corrupt(_)), "{error}");
        // A locator beyond the manifest's row range.
        let error = writer
            .write_chunk(&EncodedChunk {
                cluster: local(0),
                rows: vec![row(1, 1, 1.0, 1.0, 0, 1_000)],
            })
            .unwrap_err();
        assert!(matches!(error, TidxError::Corrupt(_)), "{error}");
        // A wrong code length.
        let error = writer
            .write_chunk(&EncodedChunk {
                cluster: local(0),
                rows: vec![ChunkRowSpec {
                    code: vec![1, 2],
                    bias: 1.0,
                    multiplier: 1.0,
                    refine_code: vec![0],
                    refine_scale: 1.0,
                    file_id: local_file(0),
                    physical_row_offset: row_offset(0),
                }],
            })
            .unwrap_err();
        assert!(matches!(error, TidxError::Corrupt(_)), "{error}");
        // The corrected retry writes chunk 0 as the first chunk.
        writer
            .write_chunk(&EncodedChunk {
                cluster: local(0),
                rows: vec![row(1, 0b0000_0001, 1.0, 2.0, 0, 0)],
            })
            .unwrap();
        writer.finish().unwrap();
    }
    let reader = TidxReader::open(
        &sink.buf,
        &fixture_identity(sink.buf.len() as u64),
        ReadLimits::default(),
    )
    .expect("the corrected object opens");
    reader
        .verify()
        .expect("the corrected object verifies end to end");
    assert_eq!(reader.read_chunk(chunk(0)).unwrap().row_count, 1);
}

/// A sink failure mid-chunk is unrecoverable: the object may be partially
/// written at an unknown position, so the writer poisons itself and every
/// later call fails instead of finishing a corrupt segment.
#[test]
fn sink_failure_poisons_the_writer() {
    // The prefix (4 KiB) fits; the first chunk's payload is cut off after
    // 100 bytes.
    let mut sink = FailingSink {
        buf: Vec::new(),
        budget: 4_096 + 100,
    };
    let mut writer = SegmentWriter::new(&mut sink, unit_spec(), WriterLimits::default()).unwrap();
    let error = writer
        .write_chunk(&EncodedChunk {
            cluster: local(0),
            rows: vec![row(1, 0b0000_0001, 1.0, 2.0, 0, 0)],
        })
        .unwrap_err();
    assert!(
        matches!(
            error,
            TidxError::Io {
                kind: std::io::ErrorKind::WriteZero,
                ..
            }
        ),
        "{error}"
    );
    // Even a trivial empty-cluster declaration is refused after the poison.
    let error = writer
        .write_chunk(&EncodedChunk {
            cluster: local(0),
            rows: vec![],
        })
        .unwrap_err();
    assert!(
        matches!(
            error,
            TidxError::Io {
                kind: std::io::ErrorKind::Other,
                ..
            }
        ),
        "{error}"
    );
    let error = writer.finish().unwrap_err();
    assert!(
        matches!(
            error,
            TidxError::Io {
                kind: std::io::ErrorKind::Other,
                ..
            }
        ),
        "{error}"
    );
    // No retry wrote further bytes into the poisoned sink.
    assert_eq!(sink.buf.len(), 4_096 + 100);
}

/// The skip that positional chunk ids exist to prevent: entry 1 relabelled
/// as chunk 0, chunk 1's payload corrupted, both the chunk CRC and the
/// envelope re-signed. Reading chunks by their declared ids, open and
/// verify would read chunk 0 twice and never look at chunk 1.
#[test]
fn duplicate_chunk_id_cannot_hide_a_corrupt_chunk() {
    let mut tampered = committed_fixture();
    let (chunk_dir, _) = section_payload_span(&tampered, 4); // ChunkDirectory
    let second = chunk_dir + 8 + 64;
    tampered[second..second + 4].copy_from_slice(&0u32.to_le_bytes());
    let payload = u64::from_le_bytes(
        tampered[second + 24..second + 32]
            .try_into()
            .expect("entry"),
    ) as usize;
    // Set tail bits in chunk 1's code sub-section, then repair the chunk
    // CRC so only the id collision stands between the object and its
    // corrupted payload.
    tampered[payload + 192] |= 0b1110_0000;
    resign_chunk_crc(&mut tampered, 1);
    resign_tidx(&mut tampered);
    assert!(matches!(
        TidxReader::open(
            &tampered,
            &fixture_identity(tampered.len() as u64),
            ReadLimits::default()
        )
        .unwrap_err(),
        TidxError::Corrupt(detail) if detail.contains("entry 1 claims chunk id 0")
    ));
}

/// The refine block is a chunk-level extent with its own CRC: flipping one
/// of its bytes fails the chunk read on the refine CRC, without touching any
/// footer section.
#[test]
fn a_flipped_refine_block_byte_fails_the_chunk_read() {
    let bytes = committed_fixture();
    let mut corrupted = bytes.clone();
    corrupted[8_192 + 1] ^= 0b0000_0001;
    let reader = TidxReader::open(
        &corrupted,
        &fixture_identity(corrupted.len() as u64),
        ReadLimits::default(),
    )
    .expect("structure intact: the refine block lives outside the sections");
    assert!(matches!(
        reader.read_chunk(chunk(0)).unwrap_err(),
        TidxError::Checksum {
            location: "chunk refine block",
            ..
        }
    ));
    // Other chunks still read.
    assert!(reader.read_chunk(chunk(2)).is_ok());
}

/// A refine scale whose sign bit is set is a row-invariant violation once
/// the refine CRC is repaired: a scale must be finite and nonnegative.
#[test]
fn refine_scale_sign_fails_row_validation_after_resigning() {
    let mut tampered = committed_fixture();
    // Row 0's refine scale sits after the codes span: 3 rows * (D + 4)
    // bytes total, scales last. The f32 sign bit is the top bit of its
    // last little-endian byte.
    let scales_start = 8_192 + 3 * usize::try_from(D).expect("dimension fits usize");
    tampered[scales_start + 3] ^= 0b1000_0000;
    resign_refine_crc(&mut tampered, 0, D);
    resign_tidx(&mut tampered);
    let reader = TidxReader::open(
        &tampered,
        &fixture_identity(tampered.len() as u64),
        ReadLimits::default(),
    )
    .expect("structure stays valid");
    assert!(matches!(
        reader.read_chunk(chunk(0)).unwrap_err(),
        TidxError::Corrupt(detail) if detail.contains("row refine scale must be finite and nonnegative")
    ));
    // The publish gate rejects the same object.
    assert!(reader.verify().is_err());
}

/// The bounded query path derives the refine block's length from the row
/// count and dimension — never from the fetch — so a short range read is
/// a truncation error naming both lengths, before any checksum runs.
#[test]
fn a_short_fetched_refine_block_is_a_derived_length_error() {
    use std::collections::BTreeMap;

    use tarn_index::tidx::bounded::{SegmentCatalog, chunk_refine_rows, parse_envelope};

    let bytes = committed_fixture();
    let trailer = &bytes[bytes.len() - 64..];
    let footer_offset = usize::try_from(u64::from_le_bytes(
        trailer[8..16].try_into().expect("trailer layout"),
    ))
    .expect("footer offset fits usize");
    let footer_len = usize::try_from(u64::from_le_bytes(
        trailer[16..24].try_into().expect("trailer layout"),
    ))
    .expect("footer length fits usize");
    let footer = &bytes[footer_offset..footer_offset + footer_len];
    let envelope = parse_envelope(
        trailer,
        bytes.len() as u64,
        footer,
        &fixture_identity(bytes.len() as u64),
    )
    .expect("the pristine fixture's envelope parses");
    let mut sections = BTreeMap::new();
    for kind in SegmentCatalog::QUERY_SECTION_KINDS {
        let (offset, len) = section_payload_span(&bytes, kind.code());
        sections.insert(kind.code(), bytes[offset..offset + len].to_vec());
    }
    let catalog = SegmentCatalog::open(&envelope, &sections, ReadLimits::default())
        .expect("the fixture's directories validate");
    let entry = *catalog.chunk(0).expect("chunk 0 exists");
    // The derived region: 3 rows * D signed code bytes, then 3 factors.
    let refine = &bytes[8_192..8_192 + 27];
    let rows = chunk_refine_rows(refine, &entry, &catalog, &ReadLimits::default())
        .expect("the exact derived length validates");
    assert_eq!(rows.row_count(), 3);
    assert_eq!(rows.row(0).unwrap().refine_code, &[0b0000_0101, 0, 0, 0, 0]);
    assert_eq!(rows.row(0).unwrap().refine_scale, 3.5);
    assert_eq!(rows.row(2).unwrap().refine_scale, 0.0);
    // One byte short of the derived length is refused with both sides
    // named.
    let error =
        chunk_refine_rows(&refine[..26], &entry, &catalog, &ReadLimits::default()).unwrap_err();
    assert!(
        matches!(&error, TidxError::Truncated(detail)
            if detail.contains("fetched a 26-byte refine block") && detail.contains("derives 27")),
        "{error}"
    );
}
