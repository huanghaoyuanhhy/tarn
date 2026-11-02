//! Object-read accounting: the cost vocabulary of one request's reads
//! against a data Source. The storage adapter counts; search responses
//! report (search design §11). A plain snapshot — no client, no runtime —
//! so every layer from storage to HTTP can carry it.

use serde::Serialize;

/// One request's object-store read traffic, counted at the storage adapter
/// boundary. Request counts cover issued requests whether or not they
/// succeeded — a missing object still costs a round trip — while
/// `bytes_read` accumulates only returned bytes. The full GET count of a
/// request is `object_gets + range_gets`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ObjectReads {
    /// Whole-object GETs: table metadata, manifest files, delete files.
    pub object_gets: usize,
    /// Byte-range GETs: Parquet footers and column chunks.
    pub range_gets: usize,
    /// HEAD requests: explicit size stats, plus the ETag-pinning stat a
    /// native (S3) full read issues before its GET.
    pub head_stats: usize,
    /// Bytes returned by successful gets and range gets.
    pub bytes_read: u64,
}
