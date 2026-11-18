//! Frozen-format tests for the Map-stage spill part
//! (index build design §7.1). `tests/fixtures/part.spill` holds committed
//! bytes; the expectations are hand-derived from the frozen layout, with
//! checksums computed by the independent bitwise CRC in `common`.
//! Regenerate with `TARN_INDEX_WRITE_FIXTURES=1` after a deliberate
//! format revision only.

use common::{bitwise_crc32c, resign_spill};
use tarn_index::identity::{
    GlobalClusterId, IndexGeneration, InputFileId, PhysicalRowOffset, PlanId, SegmentOrdinal,
    TrainingId,
};
use tarn_index::spill::{
    InputFile, SpillBinding, SpillIdentity, SpillLimits, SpillReader, SpillRecord, SpillWriter,
};

mod common;

fn fixed_uuid(low: u8) -> [u8; 16] {
    let mut bytes = [0u8; 16];
    bytes[0] = 0x55;
    bytes[15] = low;
    bytes
}

fn identity() -> SpillIdentity {
    SpillIdentity {
        index_generation: IndexGeneration::from_bytes(fixed_uuid(0xA0)),
        training_id: TrainingId::from_bytes(fixed_uuid(0xB1)),
        plan_id: PlanId::from_bytes(fixed_uuid(0xC2)),
        task_id: 3,
        attempt_id: 1,
        part_id: 2,
        target_ordinal: SegmentOrdinal::new(1),
        dimension: 5,
        num_clusters: 8,
        num_segments: 2,
    }
}

fn files() -> Vec<InputFile> {
    vec![
        InputFile {
            id: InputFileId::new(0),
            identity: "data/part-0000.parquet".to_owned(),
        },
        InputFile {
            id: InputFileId::new(2),
            identity: "data/part-0002.parquet".to_owned(),
        },
    ]
}

fn record(cluster: u32, file: u32, row: u32, code: u8) -> SpillRecord {
    SpillRecord {
        global_cluster_id: GlobalClusterId::new(cluster),
        input_file_id: InputFileId::new(file),
        physical_row_offset: PhysicalRowOffset::new(row),
        bias: 1.5,
        multiplier: 2.5,
        refine_scale: 3.5,
        // D = 5: one signed SQ8 byte per dimension.
        refine_code: vec![
            0b0101_0101,
            0b0000_0001,
            0b1111_0000,
            0b1010_1100,
            0b0000_0111,
        ],
        code: vec![code],
    }
}

/// The exactly-zero residual: both sentinels zero, every code byte zero.
fn zero_residual_record(cluster: u32, file: u32, row: u32) -> SpillRecord {
    SpillRecord {
        global_cluster_id: GlobalClusterId::new(cluster),
        input_file_id: InputFileId::new(file),
        physical_row_offset: PhysicalRowOffset::new(row),
        bias: 0.0,
        multiplier: 0.0,
        refine_scale: 0.0,
        refine_code: vec![0; 5],
        code: vec![0],
    }
}

fn build_fixture() -> Vec<u8> {
    let mut writer = SpillWriter::new(Vec::new(), identity(), &files()).unwrap();
    writer.push(&record(4, 0, 10, 0b0001_0101)).unwrap();
    writer.push(&record(5, 2, 20, 0b0000_1010)).unwrap();
    writer.push(&zero_residual_record(5, 0, 30)).unwrap();
    let (bytes, _) = writer.finish().unwrap();
    bytes
}

fn committed_fixture() -> Vec<u8> {
    std::fs::read(fixture_path()).expect("committed spill fixture")
}

fn fixture_path() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("part.spill")
}

#[test]
fn writer_output_matches_the_committed_fixture() {
    let bytes = build_fixture();
    if std::env::var("TARN_INDEX_WRITE_FIXTURES").is_ok() {
        let path = fixture_path();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, &bytes).unwrap();
    }
    assert_eq!(bytes, committed_fixture(), "canonical spill output drifted");
}

/// Independent expectations, hand-derived for D=5, K=8, S=2, ordinal 1,
/// two mapped input files and three records.
#[test]
fn committed_fixture_matches_independently_specified_values() {
    let bytes = committed_fixture();
    // header_len = 108 + 2 * (8 + 22) = 168; record_len = 24 + 1 + 5 = 30
    // (fixed fields, one coarse byte, five SQ8 refine bytes); three records;
    // plus the 16-byte trailer.
    assert_eq!(bytes.len(), 168 + 3 * 30 + 16);
    assert_eq!(&bytes[0..4], b"TSPL");
    assert_eq!(&bytes[4..6], &1u16.to_le_bytes());
    assert_eq!(&bytes[6..8], &[0; 2]);
    assert_eq!(&bytes[8..12], &168u32.to_le_bytes());
    assert_eq!(&bytes[12..28], &fixed_uuid(0xA0));
    assert_eq!(&bytes[28..44], &fixed_uuid(0xB1));
    assert_eq!(&bytes[44..60], &fixed_uuid(0xC2));
    assert_eq!(&bytes[60..64], &3u32.to_le_bytes());
    assert_eq!(&bytes[64..68], &1u32.to_le_bytes());
    assert_eq!(&bytes[68..72], &2u32.to_le_bytes());
    assert_eq!(&bytes[72..76], &1u32.to_le_bytes());
    assert_eq!(&bytes[76..80], &5u32.to_le_bytes());
    assert_eq!(&bytes[80..84], &8u32.to_le_bytes());
    assert_eq!(&bytes[84..88], &2u32.to_le_bytes());
    assert_eq!(&bytes[88..90], &2u16.to_le_bytes());
    assert_eq!(&bytes[90..92], &[0; 2]);
    assert_eq!(bytes[92], 1);
    assert_eq!(bytes[93], 1);
    assert_eq!(&bytes[94..96], &[0; 2]);
    assert_eq!(&bytes[96..100], &2u32.to_le_bytes());
    assert_eq!(&bytes[100..108], &[0; 8]);
    // First mapping entry.
    assert_eq!(&bytes[108..112], &0u32.to_le_bytes());
    assert_eq!(&bytes[112..116], &22u32.to_le_bytes());
    assert_eq!(&bytes[116..138], b"data/part-0000.parquet");
    // Second mapping entry.
    assert_eq!(&bytes[138..142], &2u32.to_le_bytes());
    assert_eq!(&bytes[142..146], &22u32.to_le_bytes());
    assert_eq!(&bytes[146..168], b"data/part-0002.parquet");
    // Record 0: global cluster 4, input file 0, row 10, factors, coarse
    // code, refine code.
    let r0 = 168;
    assert_eq!(&bytes[r0..r0 + 4], &4u32.to_le_bytes());
    assert_eq!(&bytes[r0 + 4..r0 + 8], &0u32.to_le_bytes());
    assert_eq!(&bytes[r0 + 8..r0 + 12], &10u32.to_le_bytes());
    assert_eq!(&bytes[r0 + 12..r0 + 16], &1.5f32.to_le_bytes());
    assert_eq!(&bytes[r0 + 16..r0 + 20], &2.5f32.to_le_bytes());
    assert_eq!(&bytes[r0 + 20..r0 + 24], &3.5f32.to_le_bytes());
    assert_eq!(bytes[r0 + 24], 0b0001_0101);
    assert_eq!(
        &bytes[r0 + 25..r0 + 30],
        &[
            0b0101_0101,
            0b0000_0001,
            0b1111_0000,
            0b1010_1100,
            0b0000_0111
        ]
    );
    // Record 2: the exactly-zero residual record — both factors zero and
    // every code byte zero.
    let r2 = 168 + 2 * 30;
    assert_eq!(&bytes[r2..r2 + 4], &5u32.to_le_bytes());
    assert_eq!(&bytes[r2 + 12..r2 + 16], &0.0f32.to_le_bytes());
    assert_eq!(&bytes[r2 + 16..r2 + 20], &0.0f32.to_le_bytes());
    assert_eq!(&bytes[r2 + 20..r2 + 24], &0.0f32.to_le_bytes());
    assert_eq!(&bytes[r2 + 24..r2 + 30], &[0; 6]);
    // Trailer.
    let t = 168 + 3 * 30;
    assert_eq!(&bytes[t..t + 4], &3u32.to_le_bytes());
    assert_eq!(
        &bytes[t + 4..t + 8],
        &bitwise_crc32c(&bytes[..t]).to_le_bytes()
    );
    assert_eq!(&bytes[t + 8..t + 12], b"SPL0");
    assert_eq!(&bytes[t + 12..t + 16], &[0; 4]);
}

#[test]
fn reader_parses_the_committed_fixture() {
    let bytes = committed_fixture();
    let binding = SpillBinding {
        index_generation: IndexGeneration::from_bytes(fixed_uuid(0xA0)),
        training_id: TrainingId::from_bytes(fixed_uuid(0xB1)),
        plan_id: PlanId::from_bytes(fixed_uuid(0xC2)),
        target_ordinal: SegmentOrdinal::new(1),
        dimension: 5,
        num_clusters: 8,
        num_segments: 2,
    };
    let reader = SpillReader::open(&bytes, &binding, &SpillLimits::default())
        .expect("committed spill fixture opens");
    assert_eq!(reader.record_count(), 3);
    assert_eq!(reader.identity().task_id, 3);
    assert_eq!(reader.identity().part_id, 2);
    assert_eq!(reader.input_files()[1].identity, "data/part-0002.parquet");
    let records: Vec<_> = reader.records().collect();
    assert_eq!(records[0].global_cluster_id, GlobalClusterId::new(4));
    assert_eq!(records[0].input_file_id, InputFileId::new(0));
    assert_eq!(records[0].physical_row_offset, PhysicalRowOffset::new(10));
    assert_eq!(records[0].code, &[0b0001_0101]);
    assert_eq!(records[0].refine_scale, 3.5);
    assert_eq!(
        records[0].refine_code,
        &[
            0b0101_0101,
            0b0000_0001,
            0b1111_0000,
            0b1010_1100,
            0b0000_0111
        ]
    );
    assert_eq!(records[2].input_file_id, InputFileId::new(0));
    assert_eq!(records[2].code, &[0]);
    assert_eq!(records[2].refine_scale, 0.0);
    assert_eq!(records[2].refine_code, &[0; 5]);
}

#[test]
fn record_corruption_is_detected() {
    let mut bytes = committed_fixture();
    // Flip the multiplier's sign bit inside record 1.
    bytes[168 + 30 + 19] ^= 0x80;
    assert!(matches!(
        SpillReader::open(&bytes, &binding(), &SpillLimits::default()).unwrap_err(),
        tarn_index::spill::SpillError::ChecksumMismatch { .. }
    ));
    // The independent CRC agrees the mutation broke the checksum, and
    // re-signing surfaces the record-level invariant instead (negative
    // multiplier after the sign flip).
    resign_spill(&mut bytes);
    assert_eq!(
        SpillReader::open(&bytes, &binding(), &SpillLimits::default()).unwrap_err(),
        tarn_index::spill::SpillError::Invalid("record multiplier must be nonnegative")
    );

    // A second record field: record 2's cluster id 5 becomes 8, one past
    // the binding's num_clusters, so the routing invariant fires.
    let mut bytes = committed_fixture();
    let r2 = 168 + 2 * 30;
    bytes[r2..r2 + 4].copy_from_slice(&8u32.to_le_bytes());
    resign_spill(&mut bytes);
    assert_eq!(
        SpillReader::open(&bytes, &binding(), &SpillLimits::default()).unwrap_err(),
        tarn_index::spill::SpillError::Invalid("record cluster id out of range")
    );

    // A refine scale field: record 0's scale sign bit flipped (the top bit
    // of the f32's last little-endian byte), re-signed, trips the refine
    // scale invariant.
    let mut bytes = committed_fixture();
    bytes[168 + 20 + 3] ^= 0x80;
    resign_spill(&mut bytes);
    assert_eq!(
        SpillReader::open(&bytes, &binding(), &SpillLimits::default()).unwrap_err(),
        tarn_index::spill::SpillError::Invalid(
            "record refine scale must be finite and nonnegative"
        )
    );
}

/// A sink that refuses every byte with a chosen kind, standing in for a
/// store that rejected the upload (a missing bucket, a revoked key).
struct RefusingSink;

impl std::io::Write for RefusingSink {
    fn write(&mut self, _bytes: &[u8]) -> std::io::Result<usize> {
        Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "denied by the store",
        ))
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[test]
fn sink_error_kind_is_preserved() {
    // The sink's `ErrorKind` reaches the caller instead of being flattened
    // into the message, so a driver can tell a vanished object from a
    // denied one without parsing text.
    let Err(error) = SpillWriter::new(RefusingSink, identity(), &files()) else {
        panic!("a refusing sink must fail the header write");
    };
    assert!(
        matches!(
            error,
            tarn_index::spill::SpillError::Io {
                kind: std::io::ErrorKind::PermissionDenied,
                ..
            }
        ),
        "{error}"
    );
}

fn binding() -> SpillBinding {
    SpillBinding {
        index_generation: IndexGeneration::from_bytes(fixed_uuid(0xA0)),
        training_id: TrainingId::from_bytes(fixed_uuid(0xB1)),
        plan_id: PlanId::from_bytes(fixed_uuid(0xC2)),
        target_ordinal: SegmentOrdinal::new(1),
        dimension: 5,
        num_clusters: 8,
        num_segments: 2,
    }
}
