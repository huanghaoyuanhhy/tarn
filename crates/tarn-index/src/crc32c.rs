//! CRC-32C (Castagnoli) over little-endian byte streams.
//!
//! Thin wrapper over the `crc-fast` crate's `Crc32Iscsi` algorithm, which is
//! already in the dependency tree (S3 Flexible Checksums via opendal). Its
//! SIMD folding keeps chunk verification cheap; the plain `crc` reference
//! implementation runs at ~1/30th the throughput. The index formats use
//! CRC32C for corruption detection only: it is not a content identity and
//! not an authenticity check (TIDX design §1.3). The wrapper exists so call
//! sites stay stable if the backend swaps again, and so the crate's `u64`
//! checksum width is narrowed at this boundary rather than at each caller.

use crc_fast::{CrcAlgorithm, Digest};

/// Running CRC-32C state between [`finish`](Crc32c::finish) calls, so
/// writers can checksum a stream without holding it in memory.
pub struct Crc32c {
    state: Digest,
}

impl std::fmt::Debug for Crc32c {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Crc32c").finish_non_exhaustive()
    }
}

impl Crc32c {
    /// A fresh checksum over no bytes yet.
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: Digest::new(CrcAlgorithm::Crc32Iscsi),
        }
    }

    /// Feed more bytes into the checksum.
    pub fn update(&mut self, bytes: &[u8]) {
        self.state.update(bytes);
    }

    /// The checksum over everything fed so far.
    #[must_use]
    pub fn finish(self) -> u32 {
        narrow(self.state.finalize())
    }
}

impl Default for Crc32c {
    fn default() -> Self {
        Self::new()
    }
}

impl std::io::Write for Crc32c {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.update(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// One-shot CRC-32C of a byte slice.
#[must_use]
pub fn crc32c(bytes: &[u8]) -> u32 {
    crc_fast::crc32_iscsi(bytes)
}

/// `crc-fast` reports checksums as `u64` because one entry point serves its
/// 16-, 32- and 64-bit algorithms; CRC-32C results are 32-bit by definition.
fn narrow(checksum: u64) -> u32 {
    u32::try_from(checksum).expect("CRC-32C results fit in u32")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write as _;

    /// The standard CRC-32C check value for `"123456789"`.
    #[test]
    fn standard_check_value() {
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
    }

    #[test]
    fn empty_input() {
        assert_eq!(crc32c(b""), 0x0000_0000);
    }

    /// Incremental updates must equal the one-shot value: writers checksum
    /// streamed records, readers checksum whole buffers.
    #[test]
    fn incremental_matches_one_shot() {
        let bytes: Vec<u8> = (0..10_000u32).map(|i| (i % 251) as u8).collect();
        let mut streamed = Crc32c::new();
        for chunk in bytes.chunks(37) {
            streamed.update(chunk);
        }
        assert_eq!(streamed.finish(), crc32c(&bytes));
    }

    #[test]
    fn write_adapter_counts_all_bytes() {
        let mut sink = Crc32c::new();
        sink.write_all(b"12345").unwrap();
        sink.write_all(b"6789").unwrap();
        assert_eq!(sink.finish(), crc32c(b"123456789"));
    }

    #[test]
    fn different_inputs_differ() {
        assert_ne!(crc32c(b"tarn"), crc32c(b"tarn!"));
    }
}
