//! Streaming `.tidx` segment writer (TIDX design §2, §4, §8, §10).
//!
//! The writer emits one immutable segment in the design's physical order:
//! Prefix, data chunks, metadata sections, Footer, Trailer — never
//! requiring the whole segment in memory. Exactly one chunk payload is
//! buffered at a time; metadata sections are bounded by the segment's
//! frozen `K_local * D` parameters. Object-store streaming upload is a
//! phase-2 concern; any `io::Write` sink works here.
//!
//! Canonical output: chunk ids are assigned in write order, clusters are
//! written in ascending local order (empty clusters appear as empty
//! [`EncodedChunk`]s), and sections follow the design's recommended
//! order. Two writers fed the same spec and chunks produce identical
//! bytes.

use crate::config::{Metric, Normalization, TransformKind, ZeroVectorPolicy};
use crate::crc32c::Crc32c;
use crate::identity::{
    ChunkId, GlobalClusterId, IndexGeneration, LocalClusterId, SegmentId, TrainingId,
};
use crate::routing::ClusterRouting;

use super::records::{
    ChunkDirEntry, ChunkRowSpec, ClusterDirEntry, FileManifest, ManifestFile, VectorConfig,
    build_chunk_payload, chunk_payload_len, encode_f32_section, validate_identity, validate_row,
};
use super::{
    CHUNK_ALIGN, FOOTER_HEADER_LEN, FORMAT_MAJOR, FORMAT_MINOR, MAGIC, SECTION_ALIGN,
    SECTION_ENTRY_LEN, SectionKind, TRAILER_LEN, TidxError, align_up,
};

/// Logical identity and physical parameters of one segment.
#[derive(Clone, Debug)]
pub struct SegmentSpec {
    pub index_generation: IndexGeneration,
    pub segment_id: SegmentId,
    pub training_id: TrainingId,
    pub vector_field_id: i32,
    pub dimension: u32,
    pub metric: Metric,
    pub normalization: Normalization,
    pub zero_vector_policy: ZeroVectorPolicy,
    pub transform_kind: TransformKind,
    /// The frozen generation routing.
    pub routing: ClusterRouting,
    /// This object's ordinal.
    pub segment_ordinal: u32,
    /// The segment's local `FileManifest` table; locators index into it.
    pub files: Vec<ManifestFile>,
    /// Row-major `D*D` rotation, authoritative for this segment.
    pub rotation: Vec<f32>,
    /// `K_local * D` centroids in local cluster order, empty clusters
    /// included.
    pub centroids: Vec<f32>,
}

/// Writer-side resource caps.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WriterLimits {
    /// One chunk payload's maximum size; a row set exceeding it is an
    /// error, not a silent oversize write (design §9).
    pub max_chunk_payload_bytes: u64,
}

impl Default for WriterLimits {
    fn default() -> Self {
        Self {
            max_chunk_payload_bytes: 64 * 1024 * 1024,
        }
    }
}

/// One cluster's rows for a single chunk. An empty `rows` declares an
/// empty cluster and emits no chunk.
#[derive(Clone, Debug, PartialEq)]
pub struct EncodedChunk {
    /// Local cluster id in `[0, K_local)`.
    pub cluster: LocalClusterId,
    pub rows: Vec<ChunkRowSpec>,
}

/// A written section's footer description.
struct StoredSection {
    kind: SectionKind,
    section_id: u32,
    alignment_log2: u8,
    offset: u64,
    payload_len: u64,
    stored_len: u64,
    item_count: u64,
    payload_crc32c: u32,
}

/// Streaming segment writer over any byte sink.
pub struct SegmentWriter<W: std::io::Write> {
    sink: W,
    position: u64,
    spec: SegmentSpec,
    interval_start: u32,
    interval_len: u32,
    limits: WriterLimits,
    chunks: Vec<ChunkDirEntry>,
    current_cluster: Option<LocalClusterId>,
    cluster_row_start: u64,
    total_vectors: u64,
    next_chunk_id: u32,
    /// Set once a sink write has failed mid-chunk: the sink may then hold a
    /// partially written payload at an unknown position, so no further
    /// progress can produce a readable object.
    poisoned: bool,
}

impl<W: std::io::Write> SegmentWriter<W> {
    /// Validate the spec and write the Prefix plus its alignment padding.
    ///
    /// # Errors
    /// Invalid parameters (dimension, routing, factor pairing), shape
    /// mismatches between the spec's arrays and the routing interval,
    /// non-finite parameters, and sink I/O errors.
    pub fn new(mut sink: W, spec: SegmentSpec, limits: WriterLimits) -> Result<Self, TidxError> {
        if spec.dimension == 0 {
            return Err(TidxError::Corrupt("dimension must be positive".to_owned()));
        }
        if spec.segment_ordinal >= spec.routing.num_segments() {
            return Err(TidxError::Corrupt(
                "segment_ordinal outside [0, S)".to_owned(),
            ));
        }
        if spec.metric == Metric::SquaredL2 && spec.normalization != Normalization::None {
            return Err(TidxError::Corrupt(
                "squared L2 requires normalization none".to_owned(),
            ));
        }
        if spec.files.is_empty() {
            return Err(TidxError::Corrupt(
                "a segment references at least one source file".to_owned(),
            ));
        }
        for file in &spec.files {
            if file.physical_row_count > u64::from(u32::MAX) {
                return Err(TidxError::UnsupportedFeature(format!(
                    "source file {:?} has more than 2^32 physical rows and cannot be \
                     referenced by the FILE_U32_ROW_U32 locator codec",
                    file.uri
                )));
            }
        }
        let interval_start = spec.routing.interval_start(spec.segment_ordinal);
        let interval_len = spec.routing.interval_len(spec.segment_ordinal);
        let d = usize::try_from(spec.dimension).map_err(|_| TidxError::Overflow("dimension"))?;
        let rotation_len = d
            .checked_mul(d)
            .ok_or(TidxError::Overflow("rotation size"))?;
        if spec.rotation.len() != rotation_len {
            return Err(TidxError::Corrupt(format!(
                "rotation must hold D*D = {rotation_len} values, found {}",
                spec.rotation.len()
            )));
        }
        let centroid_len = usize::try_from(interval_len)
            .map_err(|_| TidxError::Overflow("interval length"))?
            .checked_mul(d)
            .ok_or(TidxError::Overflow("centroid size"))?;
        if spec.centroids.len() != centroid_len {
            return Err(TidxError::Corrupt(format!(
                "centroids must hold K_local*D = {centroid_len} values, found {}",
                spec.centroids.len()
            )));
        }
        if !spec.rotation.iter().all(|value: &f32| value.is_finite())
            || !spec.centroids.iter().all(|value: &f32| value.is_finite())
        {
            return Err(TidxError::Corrupt(
                "rotation and centroids must be finite".to_owned(),
            ));
        }
        if spec.transform_kind == TransformKind::Identity {
            validate_identity(&spec.rotation, spec.dimension)?;
        }
        // Prefix, then zero padding up to the first chunk's 4 KiB boundary.
        let mut prefix = vec![
            0u8;
            usize::try_from(CHUNK_ALIGN)
                .map_err(|_| TidxError::Overflow("chunk alignment"))?
        ];
        prefix[0..4].copy_from_slice(&MAGIC);
        prefix[4..6].copy_from_slice(&FORMAT_MAJOR.to_le_bytes());
        prefix[6..8].copy_from_slice(&FORMAT_MINOR.to_le_bytes());
        prefix[8..12].copy_from_slice(&16u32.to_le_bytes());
        // 12..16 reserved zeros from the initialization.
        sink.write_all(&prefix)?;
        Ok(Self {
            position: CHUNK_ALIGN,
            sink,
            spec,
            interval_start,
            interval_len,
            limits,
            chunks: Vec::new(),
            current_cluster: None,
            cluster_row_start: 0,
            total_vectors: 0,
            next_chunk_id: 0,
            poisoned: false,
        })
    }

    /// Write one cluster's chunk. A cluster may span several chunks: they
    /// arrive consecutively under the same local id, and clusters advance
    /// in ascending order. Each chunk's `cluster_row_start` is computed
    /// from the running row count of its cluster. An empty `rows` vector
    /// declares the cluster empty and must be its only chunk.
    ///
    /// Recoverable failures — out-of-order clusters, row invariant
    /// violations, a payload over the writer limit, arithmetic overflow —
    /// are all checked before any logical state changes or any byte is
    /// written, so the writer is exactly as it was before the call and a
    /// retry with corrected input reuses the same chunk id and cluster
    /// state. Sink I/O failures are unrecoverable: a partial payload may
    /// already sit in the sink, so the writer is poisoned and every later
    /// call on it fails rather than continuing onto a corrupt object.
    ///
    /// # Errors
    /// Out-of-order clusters, row invariant violations, payload size over
    /// the writer limit, arithmetic overflow, sink I/O errors (poisoning).
    pub fn write_chunk(&mut self, chunk: &EncodedChunk) -> Result<(), TidxError> {
        if self.poisoned {
            return Err(TidxError::Io {
                kind: std::io::ErrorKind::Other,
                message: "a previous sink write failed; the segment object is \
                          unfinished and this writer cannot continue"
                    .to_owned(),
            });
        }
        // Ordering validation reads the state without mutating it.
        let advancing = match self.current_cluster {
            None => {
                if chunk.cluster.get() != 0 {
                    return Err(TidxError::Corrupt(format!(
                        "clusters start at local id 0, found {}",
                        chunk.cluster
                    )));
                }
                true
            }
            Some(current) if chunk.cluster == current => false,
            Some(current) => {
                if chunk.cluster.get() != current.get() + 1 {
                    return Err(TidxError::Corrupt(format!(
                        "clusters advance by one: {} -> {}",
                        current, chunk.cluster
                    )));
                }
                true
            }
        };
        let row_start = if advancing { 0 } else { self.cluster_row_start };
        // An empty declaration commits only the ordering state.
        if chunk.rows.is_empty() {
            self.current_cluster = Some(chunk.cluster);
            if advancing {
                self.cluster_row_start = 0;
            }
            return Ok(());
        }
        for row in &chunk.rows {
            validate_row(
                row.row_ref(),
                self.spec.dimension,
                self.spec.metric,
                &self.spec.files,
            )?;
        }
        // Compute the payload layout and check every limit and overflow
        // before allocating the payload: a failure here must not consume a
        // chunk id or disturb the cluster bookkeeping.
        let row_count = u32::try_from(chunk.rows.len())
            .map_err(|_| TidxError::Overflow("row_count exceeds u32"))?;
        let payload_len = chunk_payload_len(row_count, self.spec.dimension)?;
        if payload_len > self.limits.max_chunk_payload_bytes {
            return Err(TidxError::Limit(format!(
                "chunk payload of {payload_len} bytes exceeds the writer limit {}",
                self.limits.max_chunk_payload_bytes
            )));
        }
        let chunk_id = self.next_chunk_id;
        let next_chunk_id = chunk_id
            .checked_add(1)
            .ok_or(TidxError::Overflow("chunk ids exhausted the u32 range"))?;
        let stored_len =
            align_up(payload_len, CHUNK_ALIGN).ok_or(TidxError::Overflow("stored_len"))?;
        let total_vectors = self
            .total_vectors
            .checked_add(u64::from(row_count))
            .ok_or(TidxError::Overflow("total vectors"))?;
        let row_end = row_start
            .checked_add(u64::from(row_count))
            .ok_or(TidxError::Overflow("cluster rows"))?;

        let (mut payload, _) =
            build_chunk_payload(chunk.cluster, row_start, &chunk.rows, self.spec.dimension)?;
        payload[0..4].copy_from_slice(&chunk_id.to_le_bytes());
        debug_assert_eq!(self.position % CHUNK_ALIGN, 0, "chunks are 4 KiB aligned");
        let mut crc = Crc32c::new();
        crc.update(&payload);
        // The first sink byte opens the unrecoverable window: from here a
        // failure poisons the writer instead of leaving a half-written
        // payload behind a directory entry.
        let written = self
            .sink
            .write_all(&payload)
            .map_err(TidxError::from)
            .and_then(|()| write_padding(&mut self.sink, stored_len - payload_len));
        if let Err(err) = written {
            self.poisoned = true;
            return Err(err);
        }
        let offset = self.position;
        self.position += stored_len;
        self.current_cluster = Some(chunk.cluster);
        self.cluster_row_start = row_end;
        self.next_chunk_id = next_chunk_id;
        self.total_vectors = total_vectors;
        self.chunks.push(ChunkDirEntry {
            chunk_id: ChunkId::new(chunk_id),
            cluster_id: chunk.cluster,
            cluster_row_start: row_start,
            row_count,
            offset,
            payload_len,
            stored_len,
            payload_crc32c: crc.finish(),
        });
        Ok(())
    }

    /// Write the metadata sections, Footer and Trailer. All clusters of
    /// the routing interval must have been written (possibly as empty).
    /// Returns the file length including the trailer.
    ///
    /// # Errors
    /// Missing clusters, an empty partition (an empty partition publishes
    /// no TIDX at all), a poisoned writer (an earlier sink write failed),
    /// arithmetic overflow, sink I/O errors.
    pub fn finish(mut self) -> Result<u64, TidxError> {
        if self.poisoned {
            return Err(TidxError::Io {
                kind: std::io::ErrorKind::Other,
                message: "a previous sink write failed; the segment object is \
                          unfinished and cannot be completed"
                    .to_owned(),
            });
        }
        if self.current_cluster != Some(LocalClusterId::new(self.interval_len - 1)) {
            return Err(TidxError::Corrupt(format!(
                "clusters not fully written: {:?}/{}",
                self.current_cluster, self.interval_len
            )));
        }
        if self.total_vectors == 0 {
            return Err(TidxError::Corrupt(
                "an empty partition publishes no TIDX; use the null \
                 training/routing generation contract instead"
                    .to_owned(),
            ));
        }
        let stored = self.write_sections()?;
        let footer = self.write_footer(&stored)?;
        let (footer_offset, footer_len, footer_crc) = footer;
        let mut trailer = [0u8; 64];
        trailer[0..2].copy_from_slice(&FORMAT_MAJOR.to_le_bytes());
        trailer[2..4].copy_from_slice(&FORMAT_MINOR.to_le_bytes());
        trailer[4..8].copy_from_slice(&64u32.to_le_bytes());
        trailer[8..16].copy_from_slice(&footer_offset.to_le_bytes());
        trailer[16..24].copy_from_slice(&footer_len.to_le_bytes());
        let file_len = self.position + TRAILER_LEN;
        trailer[24..32].copy_from_slice(&file_len.to_le_bytes());
        trailer[32..36].copy_from_slice(&footer_crc.to_le_bytes());
        // 40..48 flags (zero), 48..60 reserved (zero).
        trailer[60..64].copy_from_slice(&MAGIC);
        // The trailer CRC covers the finished trailer with only its own
        // checksum field zeroed (design §3.1).
        let mut crc = Crc32c::new();
        crc.update(&trailer);
        trailer[36..40].copy_from_slice(&crc.finish().to_le_bytes());
        self.sink.write_all(&trailer)?;
        Ok(file_len)
    }

    fn write_sections(&mut self) -> Result<Vec<StoredSection>, TidxError> {
        let payloads = self.section_payloads()?;
        let mut stored = Vec::with_capacity(payloads.len());
        for (index, (kind, item_count, payload)) in payloads.iter().enumerate() {
            // Centroids and rotation are the hot 64 B sections; everything
            // else uses the 8 B metadata alignment.
            let alignment = match kind {
                SectionKind::Centroids | SectionKind::Transform => super::HOT_SECTION_ALIGN,
                _ => SECTION_ALIGN,
            };
            let offset = super::align_up(self.position, alignment)
                .ok_or(TidxError::Overflow("section offset"))?;
            write_padding(&mut self.sink, offset - self.position)?;
            self.position = offset;
            let payload_len = payload.len() as u64;
            let stored_len =
                super::align_up(payload_len, alignment).ok_or(TidxError::Overflow("stored_len"))?;
            let mut crc = Crc32c::new();
            crc.update(payload);
            self.sink.write_all(payload)?;
            write_padding(&mut self.sink, stored_len - payload_len)?;
            self.position += stored_len;
            stored.push(StoredSection {
                kind: *kind,
                section_id: u32::try_from(index)
                    .map_err(|_| TidxError::Overflow("section index"))?
                    + 1,
                alignment_log2: u8::try_from(alignment.trailing_zeros())
                    .map_err(|_| TidxError::Overflow("alignment log2"))?,
                offset,
                payload_len,
                stored_len,
                item_count: *item_count,
                payload_crc32c: crc.finish(),
            });
        }
        Ok(stored)
    }

    /// Encode every metadata section payload in canonical order, with its
    /// `item_count`.
    fn section_payloads(&self) -> Result<Vec<(SectionKind, u64, Vec<u8>)>, TidxError> {
        let config = VectorConfig {
            training_id: self.spec.training_id,
            vector_field_id: self.spec.vector_field_id,
            dimension: self.spec.dimension,
            metric: self.spec.metric,
            normalization: self.spec.normalization,
            zero_vector_policy: self.spec.zero_vector_policy,
            transform_kind: self.spec.transform_kind,
            routing: self.spec.routing,
            segment_ordinal: self.spec.segment_ordinal,
            num_clusters: self.interval_len,
            total_vectors: self.total_vectors,
        };
        let cluster_entries = self.cluster_entries()?;
        let payloads: Vec<(SectionKind, u64, Vec<u8>)> = vec![
            (SectionKind::VectorConfig, 1, config.encode()),
            (
                SectionKind::FileManifest,
                u64::try_from(self.spec.files.len())
                    .map_err(|_| TidxError::Overflow("file count"))?,
                FileManifest {
                    files: self.spec.files.clone(),
                }
                .encode()?,
            ),
            (
                SectionKind::Centroids,
                u64::from(self.interval_len),
                encode_f32_section(&self.spec.centroids),
            ),
            (
                SectionKind::Transform,
                u64::from(self.spec.dimension),
                encode_f32_section(&self.spec.rotation),
            ),
            (
                SectionKind::ClusterDirectory,
                u64::from(self.interval_len),
                ClusterDirEntry::encode_all(&cluster_entries)?,
            ),
            (
                SectionKind::ChunkDirectory,
                u64::try_from(self.chunks.len()).map_err(|_| TidxError::Overflow("chunk count"))?,
                ChunkDirEntry::encode_all(&self.chunks)?,
            ),
        ];
        Ok(payloads)
    }

    /// The cluster directory entries, empty clusters using the zero
    /// convention. Chunks arrive cluster by cluster, so one cursor walks
    /// the directory once; a leftover chunk means the grouping invariant
    /// was broken.
    fn cluster_entries(&self) -> Result<Vec<ClusterDirEntry>, TidxError> {
        let mut cluster_entries = Vec::with_capacity(self.interval_len as usize);
        let mut cursor = 0usize;
        for local in 0..self.interval_len {
            let first = cursor;
            let mut vector_count = 0u64;
            while let Some(entry) = self.chunks.get(cursor) {
                if entry.cluster_id.get() != local {
                    break;
                }
                vector_count = vector_count
                    .checked_add(u64::from(entry.row_count))
                    .ok_or(TidxError::Overflow("cluster vector count"))?;
                cursor += 1;
            }
            let global_cluster_id = GlobalClusterId::new(
                self.interval_start
                    .checked_add(local)
                    .ok_or(TidxError::Overflow("global cluster id"))?,
            );
            let chunk_count = u32::try_from(cursor - first)
                .map_err(|_| TidxError::Overflow("cluster chunk count"))?;
            if chunk_count == 0 {
                cluster_entries.push(ClusterDirEntry {
                    global_cluster_id,
                    ..ClusterDirEntry::EMPTY
                });
            } else {
                let first_chunk_id =
                    u32::try_from(first).map_err(|_| TidxError::Overflow("first chunk id"))?;
                cluster_entries.push(ClusterDirEntry {
                    global_cluster_id,
                    first_chunk_id: ChunkId::new(first_chunk_id),
                    chunk_count,
                    vector_count,
                });
            }
        }
        if cursor != self.chunks.len() {
            return Err(TidxError::Corrupt(
                "chunk directory is not grouped by ascending local cluster".to_owned(),
            ));
        }
        Ok(cluster_entries)
    }

    /// Write the 8 B-aligned Footer and return `(offset, len, crc)`.
    fn write_footer(&mut self, stored: &[StoredSection]) -> Result<(u64, u64, u32), TidxError> {
        let footer_offset =
            align_up(self.position, SECTION_ALIGN).ok_or(TidxError::Overflow("footer offset"))?;
        write_padding(&mut self.sink, footer_offset - self.position)?;
        self.position = footer_offset;
        let entry_bytes = u64::try_from(stored.len())
            .map_err(|_| TidxError::Overflow("section count"))?
            .checked_mul(SECTION_ENTRY_LEN)
            .ok_or(TidxError::Overflow("footer length"))?;
        let footer_len = FOOTER_HEADER_LEN
            .checked_add(entry_bytes)
            .ok_or(TidxError::Overflow("footer length"))?;
        let mut footer = Vec::with_capacity(
            usize::try_from(footer_len).map_err(|_| TidxError::Overflow("footer length"))?,
        );
        footer.extend_from_slice(&self.spec.index_generation.as_bytes());
        footer.extend_from_slice(&self.spec.segment_id.as_bytes());
        footer.extend_from_slice(&0u64.to_le_bytes()); // required_features
        footer.extend_from_slice(&0u64.to_le_bytes()); // optional_features
        footer.extend_from_slice(
            &u32::try_from(stored.len())
                .map_err(|_| TidxError::Overflow("section count"))?
                .to_le_bytes(),
        );
        footer.extend_from_slice(
            &u16::try_from(SECTION_ENTRY_LEN)
                .map_err(|_| TidxError::Overflow("entry size"))?
                .to_le_bytes(),
        );
        footer.extend_from_slice(
            &u16::try_from(FOOTER_HEADER_LEN)
                .map_err(|_| TidxError::Overflow("footer header"))?
                .to_le_bytes(),
        );
        footer.extend_from_slice(&[0u8; 8]);
        for section in stored {
            footer.extend_from_slice(&section.section_id.to_le_bytes());
            footer.extend_from_slice(&section.kind.code().to_le_bytes());
            footer.extend_from_slice(&1u16.to_le_bytes()); // version
            footer.extend_from_slice(&1u32.to_le_bytes()); // REQUIRED flag
            footer.extend_from_slice(&0u16.to_le_bytes()); // codec NONE
            footer.push(section.alignment_log2);
            footer.push(0);
            footer.extend_from_slice(&section.offset.to_le_bytes());
            footer.extend_from_slice(&section.payload_len.to_le_bytes());
            footer.extend_from_slice(&section.stored_len.to_le_bytes());
            footer.extend_from_slice(&section.item_count.to_le_bytes());
            footer.extend_from_slice(&section.payload_crc32c.to_le_bytes());
            footer.extend_from_slice(&[0u8; 12]);
        }
        debug_assert_eq!(
            footer.len() as u64,
            FOOTER_HEADER_LEN + SECTION_ENTRY_LEN * stored.len() as u64
        );
        let footer_len = footer.len() as u64;
        let mut crc = Crc32c::new();
        crc.update(&footer);
        self.sink.write_all(&footer)?;
        self.position += footer_len;
        Ok((footer_offset, footer_len, crc.finish()))
    }
}

fn write_padding(sink: &mut impl std::io::Write, bytes: u64) -> Result<(), TidxError> {
    const ZEROES: [u8; 4096] = [0u8; 4096];
    let mut remaining = bytes;
    while remaining > 0 {
        let take = usize::try_from(remaining.min(ZEROES.len() as u64)).expect("capped at 4096");
        sink.write_all(&ZEROES[..take])?;
        remaining -= take as u64;
    }
    Ok(())
}
