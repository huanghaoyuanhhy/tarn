//! Shared helpers for the format tests. Deliberately independent of the
//! library's CRC path: the fixture expectations use this plain bitwise
//! CRC-32C (poly 0x82F63B78, reflected, init/xorout 0xFFFFFFFF) so a bug
//! in the production implementation cannot mask itself.
//!
//! Fixture offsets/lengths are read from validated structures whose u64
//! fields always fit the test objects' in-memory slices, so the module
//! tolerates the narrowing casts.
#![allow(clippy::cast_possible_truncation, dead_code)]

/// A straightforward bitwise CRC-32C, written from the algorithm
/// definition rather than shared with `tarn_index::crc32c`.
#[must_use]
pub fn bitwise_crc32c(bytes: &[u8]) -> u32 {
    let polynomial: u32 = 0x82F6_3B78; // reflected Castagnoli
    let mut crc: u32 = 0xFFFF_FFFF;
    for &byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ polynomial
            } else {
                crc >> 1
            };
        }
    }
    crc ^ 0xFFFF_FFFF
}

/// Re-derive every footer section checksum, the footer checksum and the
/// trailer checksum after raw byte mutations, so a test can corrupt
/// *structure* without the envelope checksums masking the point under
/// test. Section payloads are untouched.
pub fn resign_tidx(bytes: &mut [u8]) {
    let file_len = bytes.len();
    let trailer_offset = file_len - 64;
    let footer_offset = u64::from_le_bytes(
        bytes[trailer_offset + 8..trailer_offset + 16]
            .try_into()
            .expect("trailer layout"),
    ) as usize;
    let footer_len = u64::from_le_bytes(
        bytes[trailer_offset + 16..trailer_offset + 24]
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
        let offset =
            u64::from_le_bytes(bytes[base + 16..base + 24].try_into().expect("entry")) as usize;
        let payload_len =
            u64::from_le_bytes(bytes[base + 24..base + 32].try_into().expect("entry")) as usize;
        // Deliberately corrupted offsets/lengths (the overflow cases)
        // cannot be re-signed; the reader must reject them on arithmetic
        // checks before any checksum comparison.
        if let Some(end) = offset.checked_add(payload_len)
            && end <= footer_offset
        {
            let crc = bitwise_crc32c(&bytes[offset..end]);
            bytes[base + 48..base + 52].copy_from_slice(&crc.to_le_bytes());
        }
    }
    let footer_crc = bitwise_crc32c(&bytes[footer_offset..footer_offset + footer_len]);
    bytes[trailer_offset + 32..trailer_offset + 36].copy_from_slice(&footer_crc.to_le_bytes());
    // Trailer CRC with its own field zeroed.
    let mut zeroed = [0u8; 64];
    zeroed.copy_from_slice(&bytes[trailer_offset..]);
    zeroed[36..40].fill(0);
    let trailer_crc = bitwise_crc32c(&zeroed);
    bytes[trailer_offset + 36..trailer_offset + 40].copy_from_slice(&trailer_crc.to_le_bytes());
}

/// Patch one chunk's payload CRC inside the chunk directory after raw
/// payload mutations, so the section/footer/trailer re-signing in
/// [`resign_tidx`] can proceed and the *chunk-level* contract stays the
/// thing under test.
pub fn resign_chunk_crc(bytes: &mut [u8], chunk_index: usize) {
    let file_len = bytes.len();
    let trailer_offset = file_len - 64;
    let footer_offset = u64::from_le_bytes(
        bytes[trailer_offset + 8..trailer_offset + 16]
            .try_into()
            .expect("trailer layout"),
    ) as usize;
    let chunk_dir_offset = {
        // Locate the ChunkDirectory section entry (kind 4) in the footer.
        let section_count = u32::from_le_bytes(
            bytes[footer_offset + 48..footer_offset + 52]
                .try_into()
                .expect("footer header"),
        ) as usize;
        (0..section_count)
            .map(|index| footer_offset + 64 + index * 64)
            .find(|&base| {
                u16::from_le_bytes(bytes[base + 4..base + 6].try_into().expect("entry")) == 4
            })
            .expect("chunk directory present")
    };
    let chunk_dir = u64::from_le_bytes(
        bytes[chunk_dir_offset + 16..chunk_dir_offset + 24]
            .try_into()
            .expect("entry"),
    ) as usize;
    let entry_base = chunk_dir + 8 + chunk_index * 64;
    let payload_offset = u64::from_le_bytes(
        bytes[entry_base + 24..entry_base + 32]
            .try_into()
            .expect("entry"),
    ) as usize;
    let payload_len = u64::from_le_bytes(
        bytes[entry_base + 32..entry_base + 40]
            .try_into()
            .expect("entry"),
    ) as usize;
    let crc = bitwise_crc32c(&bytes[payload_offset..payload_offset + payload_len]);
    bytes[entry_base + 48..entry_base + 52].copy_from_slice(&crc.to_le_bytes());
}

/// Patch one chunk's refine-block CRC inside the chunk directory after raw
/// refine-block mutations, mirroring [`resign_chunk_crc`] for the chunk's
/// second extent. The region length is never stored: it derives from the
/// entry's row count and the dimension (`rows * D` signed SQ8 code bytes,
/// then `rows` f32 scales), which the caller supplies.
pub fn resign_refine_crc(bytes: &mut [u8], chunk_index: usize, dimension: u32) {
    let file_len = bytes.len();
    let trailer_offset = file_len - 64;
    let footer_offset = u64::from_le_bytes(
        bytes[trailer_offset + 8..trailer_offset + 16]
            .try_into()
            .expect("trailer layout"),
    ) as usize;
    let chunk_dir_offset = {
        // Locate the ChunkDirectory section entry (kind 4) in the footer.
        let section_count = u32::from_le_bytes(
            bytes[footer_offset + 48..footer_offset + 52]
                .try_into()
                .expect("footer header"),
        ) as usize;
        (0..section_count)
            .map(|index| footer_offset + 64 + index * 64)
            .find(|&base| {
                u16::from_le_bytes(bytes[base + 4..base + 6].try_into().expect("entry")) == 4
            })
            .expect("chunk directory present")
    };
    let chunk_dir = u64::from_le_bytes(
        bytes[chunk_dir_offset + 16..chunk_dir_offset + 24]
            .try_into()
            .expect("entry"),
    ) as usize;
    let entry_base = chunk_dir + 8 + chunk_index * 64;
    let refine_offset = u64::from_le_bytes(
        bytes[entry_base + 52..entry_base + 60]
            .try_into()
            .expect("entry"),
    ) as usize;
    let row_count = u32::from_le_bytes(
        bytes[entry_base + 16..entry_base + 20]
            .try_into()
            .expect("entry"),
    );
    let refine_code_len = dimension;
    let region_len = usize::try_from(
        u64::from(row_count) * u64::from(refine_code_len) + u64::from(row_count) * 4,
    )
    .expect("refine length fits usize");
    let crc = bitwise_crc32c(&bytes[refine_offset..refine_offset + region_len]);
    bytes[entry_base + 60..entry_base + 64].copy_from_slice(&crc.to_le_bytes());
}

/// Recompute a spill part's trailer checksum after header/record bytes
/// were mutated.
pub fn resign_spill(bytes: &mut [u8]) {
    let body = bytes.len() - 16;
    let crc = bitwise_crc32c(&bytes[..body]);
    bytes[body + 4..body + 8].copy_from_slice(&crc.to_le_bytes());
}

/// Recompute a training artifact's trailer checksum. The training
/// trailer puts the CRC at offset 0 (spill puts it at offset 4).
pub fn resign_training(bytes: &mut [u8]) {
    let body = bytes.len() - 16;
    let crc = bitwise_crc32c(&bytes[..body]);
    bytes[body..body + 4].copy_from_slice(&crc.to_le_bytes());
}
