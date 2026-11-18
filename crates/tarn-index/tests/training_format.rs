//! Frozen-format tests for the training artifact (index build design §6,
//! TIDX design §1.4/§6.4). `tests/fixtures/training.bin` holds committed
//! bytes; expectations are hand-derived, checksums come from the
//! independent bitwise CRC. Regenerate with
//! `TARN_INDEX_WRITE_FIXTURES=1` after a deliberate format revision.
//!
//! Synthetic fixture values stay below 2^23 and widen exactly into f32.
#![allow(clippy::cast_precision_loss)]

use common::{bitwise_crc32c, resign_training};
use tarn_index::config::{
    AssignmentRule, Metric, Normalization, SelectionRule, TransformKind, ZeroVectorPolicy,
};
use tarn_index::identity::{IndexGeneration, TrainingId};
use tarn_index::training::{Training, TrainingLimits, TrainingSpec};

mod common;

const D: u32 = 5;
const K: u32 = 8;

fn fixed_uuid(low: u8) -> [u8; 16] {
    let mut bytes = [0u8; 16];
    bytes[0] = 0x66;
    bytes[15] = low;
    bytes
}

fn spec() -> TrainingSpec {
    TrainingSpec {
        index_generation: IndexGeneration::from_bytes(fixed_uuid(0xA0)),
        training_id: TrainingId::from_bytes(fixed_uuid(0xB1)),
        vector_field_id: 4,
        dimension: D,
        num_clusters: K,
        metric: Metric::SquaredL2,
        normalization: Normalization::None,
        zero_vector_policy: ZeroVectorPolicy::RawScanFallback,
        assignment_rule: AssignmentRule::LowestClusterId,
        selection_rule: SelectionRule::MetricSpecificV1,
        transform_kind: TransformKind::Identity,
        diagnostics: "fixture training artifact".to_owned(),
        rotation: (0..D as usize)
            .flat_map(|i| (0..D as usize).map(move |j| if i == j { 1.0 } else { 0.0 }))
            .collect(),
        centroids: (0..K * D).map(|index| (index % 11) as f32 - 5.0).collect(),
    }
}

fn fixture_path() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("training.bin")
}

fn committed_fixture() -> Vec<u8> {
    std::fs::read(fixture_path()).expect("committed training fixture")
}

#[test]
fn writer_output_matches_the_committed_fixture() {
    let bytes = Training::new(spec()).unwrap().write().unwrap();
    if std::env::var("TARN_INDEX_WRITE_FIXTURES").is_ok() {
        let path = fixture_path();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, &bytes).unwrap();
    }
    assert_eq!(
        bytes,
        committed_fixture(),
        "canonical training output drifted"
    );
}

/// Independent expectations, hand-derived for `D=5`, `K=8` and a 25-byte
/// diagnostics string: `header_len = 97`, rotation 100 bytes, centroids
/// 160 bytes, trailer 16 bytes.
#[test]
fn committed_fixture_matches_independently_specified_values() {
    let bytes = committed_fixture();
    assert_eq!(bytes.len(), 97 + 100 + 160 + 16);
    assert_eq!(&bytes[0..4], b"TTRN");
    assert_eq!(&bytes[4..6], &1u16.to_le_bytes());
    assert_eq!(&bytes[6..8], &[0; 2]);
    assert_eq!(&bytes[8..12], &97u32.to_le_bytes());
    assert_eq!(&bytes[12..28], &fixed_uuid(0xA0));
    assert_eq!(&bytes[28..44], &fixed_uuid(0xB1));
    assert_eq!(&bytes[44..48], &4i32.to_le_bytes());
    assert_eq!(&bytes[48..52], &5u32.to_le_bytes());
    assert_eq!(&bytes[52..56], &8u32.to_le_bytes());
    assert_eq!(&bytes[56..60], &[0, 0, 0, 0]);
    assert_eq!(&bytes[60..62], &1u16.to_le_bytes());
    assert_eq!(&bytes[62..64], &[1, 0]);
    assert_eq!(&bytes[64..66], &1u16.to_le_bytes());
    assert_eq!(&bytes[66..68], &[0; 2]);
    assert_eq!(&bytes[68..72], &25u32.to_le_bytes());
    assert_eq!(&bytes[72..97], b"fixture training artifact");
    // Rotation: identity, row-major, starting at header_len.
    let mut expected_rotation = Vec::new();
    for i in 0..5usize {
        for j in 0..5usize {
            let value = if i == j { 1.0_f32 } else { 0.0_f32 };
            expected_rotation.extend_from_slice(&value.to_le_bytes());
        }
    }
    assert_eq!(&bytes[97..197], &expected_rotation[..]);
    // First centroid at 197: (0 % 11) - 5 = -5.0.
    assert_eq!(&bytes[197..201], &(-5.0f32).to_le_bytes());
    // Trailer: CRC over everything before it.
    let body = bytes.len() - 16;
    assert_eq!(
        &bytes[body..body + 4],
        &bitwise_crc32c(&bytes[..body]).to_le_bytes()
    );
    assert_eq!(&bytes[body + 4..body + 8], &[0; 4]);
    assert_eq!(&bytes[body + 8..body + 12], b"TTRN");
    assert_eq!(&bytes[body + 12..body + 16], &1u32.to_le_bytes());
}

#[test]
fn reader_parses_the_committed_fixture_and_restores_contexts() {
    let bytes = committed_fixture();
    let artifact = Training::read(&bytes, &TrainingLimits::default())
        .expect("committed training fixture opens");
    assert_eq!(artifact.dimension(), D);
    assert_eq!(artifact.num_clusters(), K);
    assert_eq!(artifact.vector_field_id(), 4);
    assert_eq!(artifact.metric(), Metric::SquaredL2);
    assert_eq!(artifact.diagnostics(), "fixture training artifact");
    assert_eq!(artifact.transform_kind(), TransformKind::Identity);
    // The identity rotation survives byte-for-byte.
    let rotation = artifact.rotation();
    for (index, value) in rotation.iter().enumerate() {
        let (i, j) = (index / D as usize, index % D as usize);
        assert_eq!(*value, if i == j { 1.0 } else { 0.0 });
    }
    // Centroids in global order.
    assert_eq!(artifact.centroid(0).unwrap()[0], -5.0);
    assert_eq!(
        artifact.centroid(7).unwrap()[4],
        (7 * 5 + 4) as f32 % 11.0 - 5.0
    );
    assert!(artifact.centroid(8).is_err());
    // Cluster 3 is [-1, 0, 1, 2, 3], so the probe's residual is
    // [1.5, -1, 1, 1.5, -5.5]: positive signs 0b0000_1101, ||r||^2 = 36.75,
    // ||r||_1 = 10.5 and therefore multiplier = 3.5 * sqrt(5). These are
    // hand-derived from the definition, not copied from the encoder.
    let quantizer = artifact.quantizer(3).unwrap();
    let encoded = quantizer.encode(&[0.5, -1.0, 2.0, 3.5, -2.5]).unwrap();
    assert_eq!(encoded.sign_bits(), &[0b0000_1101]);
    assert_eq!(encoded.factors()[0], 36.75);
    // The formula is evaluated in f64, then rounded once into f32.
    #[allow(clippy::cast_possible_truncation)]
    let expected_multiplier = (3.5 * 5.0_f64.sqrt()) as f32;
    assert_eq!(encoded.factors()[1], expected_multiplier);

    // A code re-attached from its persisted bytes scores identically.
    let prepared = quantizer.prepare_query(&[0.25; 5]).unwrap();
    let direct = prepared.estimate(&encoded).unwrap();
    let restored = quantizer
        .restore_code(
            encoded.sign_bits(),
            encoded.factors()[0],
            encoded.factors()[1],
            encoded.refine_code(),
            encoded.refine_scale(),
        )
        .unwrap();
    assert_eq!(prepared.estimate(&restored).unwrap(), direct);
    // The refine plane scores identically through the same restored bytes.
    let direct_refine = prepared
        .estimate_sq8_code(encoded.refine_code(), encoded.refine_scale())
        .unwrap();
    assert_eq!(
        prepared
            .estimate_sq8_code(restored.refine_code(), restored.refine_scale())
            .unwrap(),
        direct_refine
    );

    // The same bytes attached to another context are rejected, even for the
    // same cluster of the same artifact.
    let other = artifact.quantizer(3).unwrap();
    assert_eq!(
        other
            .prepare_query(&[0.25; 5])
            .unwrap()
            .estimate(&encoded)
            .unwrap_err(),
        tarn_index::rabitq::RabitqError::ContextMismatch
    );
}

#[test]
fn corruption_and_unknown_versions_are_rejected() {
    let mut bytes = committed_fixture();
    // Flip a centroid byte: the checksum catches it before any parse.
    bytes[300] ^= 0x01;
    assert!(matches!(
        Training::read(&bytes, &TrainingLimits::default()).unwrap_err(),
        tarn_index::training::TrainingError::ChecksumMismatch { .. }
    ));
    // Re-sign and flip the version: the explicit unsupported-version
    // error surfaces once the checksum is consistent again.
    let mut bytes = committed_fixture();
    bytes[4] = 9;
    resign_training(&mut bytes);
    assert_eq!(
        Training::read(&bytes, &TrainingLimits::default()).unwrap_err(),
        tarn_index::training::TrainingError::UnsupportedVersion { found: 9 }
    );
}
