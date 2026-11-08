# TIDX Sidecar Index Format Design

[简体中文](tidx.zh-CN.md)

The file extension is .tidx and the magic signature is ASCII
TIDX. TIDX is Tarn's immutable sidecar index in object storage, independent of its
source Parquet files. It provides IVF and RaBitQ vector search using physical row
locators, with exact scalar filtering before scoring. NVMe holds disposable
caches; object storage holds the authoritative index.

This document defines TIDX's persistent format and reading contract. Fixed
structures have exact byte layouts; variable-length components have logical fields
and encoding constraints. Concrete record encodings are fixed by component version
and verified with compatibility fixtures. The existing
[tarn-index](../crates/tarn-index/README.md) implements only quantization primitives.
The persistent readers, writers, and cache integration described here remain a
design. Build scheduling, training, resource management, and recovery are designed
separately.

## 1 Core design principles and specification boundaries

### 1.1 Core boundaries

| Dimension | Decisions and constraints |
| --- | --- |
| File lookup | Self-describing tail: 16 B Prefix, 64 B Trailer, root entry point in the Footer |
| Immutability | No in-place changes to published .tidx files; snapshot changes, compaction, retraining, or layout changes receive a new index_generation and object key |
| Publication entry point | An independent index meta JSON atomically switches the complete index generation through CAS |
| Read and cache unit | Chunk is the I/O, CRC32C, and Foyer data-cache unit; a nonempty Cluster may contain multiple Chunks |
| Alignment | Chunk absolute offsets align to 4 KiB; hot arrays align to 64 B relative to the Chunk start; memory-base alignment is guaranteed separately |
| Scalar filter semantics | Preserve the query layer's three-valued logic; exact support for =, !=, and AND/OR/NOT, retaining NULL and NaN masks |
| Unsupported predicates | Fall back to a complete scan of the corresponding coverage; evaluate the complete predicate before Top-K |
| Vector quantization | RaBitQ 1-bit, two f32 factors b and m per vector, SoA within each chunk |
| Correctness | Exact scalar filtering; cluster-level coarse pruning may have false positives; vector Top-K is approximate, and refinement cannot recover candidates that were not retrieved |

Chunk size and compute tile size are separate tuning parameters with explicit
units. A 128 KiB payload and a 32-vector tile are experimental starting points, not
format constants that readers depend on. Exact global Top-K queries retain the
existing scan path. Execution interfaces follow the [Search design](search.md).

### 1.2 Identity and snapshot coverage

Each build receives a new index_generation, and each .tidx object receives a new
segment_id, both 16-byte UUIDv4 values. Retraining on the same snapshot or changing
row order, quantization parameters, or chunking also requires new identities.
chunk_id, cluster_id, and file_id are valid only within the current segment;
term_id is further scoped to its field.

The independent index meta JSON records source and table identities, schema, target
snapshot, vector field, and search configuration, plus each segment's UUID, object
key, byte length, covered file set, and optional footer-range hint. Indexed coverage
and supplemental scan coverage together form a complete, nonoverlapping set of
source files. The first version uses whole source files as the coverage unit;
multiple segments must not claim coverage of the same file.

The builder applies the target snapshot's position deletes before indexing
searchable rows. Locators retain the original files' physical row numbers. A file
that cannot be encoded correctly, or whose complete coverage cannot be proven,
enters the scan set in its entirety; rows must not be silently dropped. Unsupported
delete semantics retain the source format's existing error behavior, including
equality deletes and v3 deletion vectors currently rejected by the Iceberg reader.

The authoritative record of these bindings is the binding field in index meta JSON.
It contains source identity, table format and identity, snapshot, schema, field IDs
and types, coverage rules, and the delete semantics already applied. The logical
type of an Iceberg snapshot is i64; other formats use typed version identifiers.
Queries pin one request snapshot and verify these constraints. The first version
does not reuse old segments across snapshots. On a snapshot mismatch, it scans the
request snapshot instead of applying old locators to new files after compaction.

Object size is not a content identity. Iceberg relies on immutable files and
snapshot binding; plain Parquet requires immutable keys or verifiable object
versions. Overwriting a path invalidates its old index. CAS of the publication
reference and supplemental scanning after coverage failures are described in
sections 9 and 10.

### 1.3 Global encoding rules

- Fixed-width integers use little-endian encoding. f32 values use their IEEE 754
  bit representation in little-endian order.
- Do not directly serialize the memory layout of repr(C), usize, pointers, or Rust
  enums.
- Byte ranges are half-open. Check lengths, multiplications, and offset additions
  for overflow.
- Write reserved bytes and padding as zero. Reserved bits undefined in the first
  version do not represent new functionality that readers may interpret freely.
- The first version uses NONE as the .tidx outer codec. Component types and versions
  define internal encodings such as Roaring. Future compression requires a new
  codec, an explicit decompressed length, and a memory limit.
- CRC32C detects corruption; it is not a content identity or cryptographic
  authenticator. Padding inside the complete payload participates in the checksum;
  trailing padding after the payload does not.

### 1.4 Responsibilities of index meta JSON and TIDX

Each logical index has a stable index-meta.json object key. This JSON stores both
the published manifest and the current-generation reference; one CAS atomically
replaces its complete contents. A mount only needs to reference the stable index_id
or meta key. Rebuilds switch generations by updating this JSON with CAS.
An incomplete segment list from an in-progress
build must not be published as currently queryable state.

| Information | Authoritative location | Reason |
| --- | --- | --- |
| index_id, current index_generation, and published segment list | index meta JSON | Describe the entire generation's publication state and switch it atomically |
| Source, table, snapshot, schema, delete semantics, complete coverage, and supplemental scan set | index meta JSON | Query planning and visibility are generation-wide contracts |
| Segment object key, byte length, and optional footer-range hint | index meta JSON | Locate the immutable object and perform the initial tail read |
| Logical configuration such as vector field, metric, dimension, and scalar index fields | index meta JSON | Describe the logical index the user requested |
| Current file's index_generation and segment_id | .tidx Footer, also registered in JSON | Verify that the expected object was loaded and constrain cache identity |
| Physical VectorConfig, actual centroids, transform, and codec/layout | .tidx | Decoding a segment requires its actual build parameters |
| Local mapping from file_id to file identity/path, dictionaries, cluster and chunk directories, and CRCs | .tidx | Make file-local IDs and byte interpretation self-describing |

The JSON logical configuration must agree with repeated field IDs, metric,
dimension, and preprocessing rules in .tidx. JSON cannot override the file's
physical decoding parameters. Each segment may store its own centroids and
dictionaries. FileManifest is stored in .tidx to avoid introducing a cross-segment
file_id protocol. Its source-file set must match the covered_files declared for
that segment in JSON, and file identities must also match.

Index meta JSON holds generation-wide bindings.
A .tidx file can have its structure checked and its data decoded independently.
Querying a table through it requires validation of the external index meta
snapshot and coverage bindings.

The logical JSON structure is shown below. Strings in angle brackets are example
placeholders:

~~~json
{
  "meta_version": 1,
  "index_id": "<uuid>",
  "index_generation": "<uuid>",
  "binding": {
    "source_identity": "<source identity>",
    "table_identity": "<table identity>",
    "snapshot": { "format": "iceberg", "id": "<decimal i64>" },
    "schema_identity": "<schema identity>",
    "delete_policy": "position_deletes_applied"
  },
  "query_config": {
    "vector_field_id": 4,
    "dimension": 768,
    "metric": "cosine",
    "normalization": "unit_l2",
    "zero_vector_policy": "RAW_SCAN_FALLBACK",
    "scalar_field_ids": [7, 8]
  },
  "segments": [
    {
      "segment_id": "<uuid>",
      "object_key": "<immutable object key>",
      "file_len": "<decimal u64>",
      "footer_offset": "<decimal u64>",
      "footer_len": "<decimal u64>",
      "covered_files": [
        { "uri": "<source file URI>", "object_identity": "<immutable identity>" }
      ]
    }
  ],
  "scan_files": []
}
~~~

schema_identity must bind and allow validation of field IDs and types. The snapshot
also binds delete visibility. This cosine example explicitly declares unit-length
normalization and zero-vector fallback. Ordinary L2/IP must use none for
normalization rather than inheriting cosine preprocessing. u64 values such as
object lengths and offsets, and
the snapshot's i64, are represented as decimal strings in JSON to avoid precision
loss through JSON consumers that support only exact 53-bit integers. scan_files
uses the same source-file identity records as covered_files. meta_version defines
the JSON schema; an unknown version disables this index path.

The JSON may be CAS-updated only after every segment has been written and
validated. Each query reads and pins one complete JSON record to determine all
segments and the supplemental scan set. The CAS expected version comes from the
storage service's ETag or an equivalent conditional-write token; JSON fields cannot
replace conditional writes. Publication, conflicts, and retention of old
generations are described in section 9.4.

## 2 Overall physical file layout

The builder sequentially writes Data Chunks, Metadata Sections, and the Footer,
then the fixed Trailer, without rewriting the beginning of the file. Given
file_len, a single read of the final min(file_len, 64 KiB) retrieves the complete
root directory. Centroids, dictionaries, and large directories are still loaded
separately through their references.

~~~text
offset 0
Prefix 16 B                           TIDX + version
Zero Padding                          To the first Chunk's 4 KiB boundary
Data Chunks Region                    Each Chunk starts independently aligned
  Cluster 0 / Chunk 0                  payload + trailing padding
  Cluster 0 / Chunk 1                  payload + trailing padding
  Cluster 1 / Chunk ...
Metadata Sections Region              Independent addressing and checksums
  VectorConfig             kind=1     Dimension, metric, quantization config
  FileManifest             kind=2     Segment-local file_id → Parquet path
  Centroids                kind=3     Rotated-space f32 centroids [K, D]
  Transform                kind=4     f32 rotation matrix [D, D]
  ScalarFieldDir           kind=5     Field and scalar-component directory
  ScalarDicts              kind=6     Sorted dictionaries per field in segment
  ClusterEquality          kind=7     Cluster-level equality-presence bitmaps
  ClusterDirectory         kind=8     Cluster → Chunks
  ChunkDirectory           kind=9     Chunk → offset / lengths / CRC
  ClusterMinMax            kind=10    Reserved, optional
  ChunkMinMax              kind=11    Reserved, optional
  ScalarValues             kind=12    Reserved future exact-filtering component
Footer                                64 B header + SectionEntry[N]
Trailer 64 B                          Footer range, CRC, final TIDX
EOF
~~~

The diagram shows the recommended physical order. Readers use directories to
locate data and do not depend on metadata section order. The Footer is the entry
point to the current .tidx file's complete byte directory; large tables reside in
independent sections. Centroids and Transform use 64 B alignment. Other metadata
sections use 8 B alignment, and the Footer start is also aligned to 8 B.

File-level section and chunk directories use absolute file offsets. Chunk
subsection directories use offsets relative to the Chunk start. Each component
explicitly defines the offset base for its other nested directories. “Global
metadata” means shared within one segment file; it does not mean IDs are shared
across segments.

## 3 Two-anchor tail protocol

### 3.1 Trailer binary specification

The Trailer occupies exactly the final 64 bytes of the file. The normal opening
path reads a tail window, parses the Trailer at the end of that window, and
validates the Footer. A strategy that reads only the final 64 B usually requires a
second request for the Footer and must not be described as retrieving the root
directory in one tail read.

| Offset | Field | Type | Description |
| ---: | --- | --- | --- |
| 0 | format_major | u16 | 1 in the first version |
| 2 | format_minor | u16 | 0 in the first version |
| 4 | trailer_len | u32 | Fixed at 64 |
| 8 | footer_offset | u64 | Absolute file offset of the Footer |
| 16 | footer_len | u64 | Footer byte length |
| 24 | file_len | u64 | Total byte length, including the Trailer |
| 32 | footer_crc32c | u32 | CRC32C of all valid Footer bytes |
| 36 | trailer_crc32c | u32 | Trailer CRC32C, with this field zeroed during calculation |
| 40 | flags | u64 | 0 in the first version |
| 48 | reserved | u8[12] | Written as zero |
| 60 | magic | u8[4] | TIDX: 0x54 0x49 0x44 0x58 |

~~~text
file_len >= 144
footer_offset >= 16
footer_offset % 8 == 0
footer_offset + footer_len == file_len - 64
footer_len == 64 + 64 * section_count
footer_len + 64 <= 65536
~~~

The Trailer CRC covers all 64 bytes; the Footer CRC covers exactly footer_len
bytes. There is no gap between the Footer and Trailer and no additional data after
the Trailer. The actual required sections make valid files larger than the minimum
144-byte envelope. A minimum-length check does not replace component validation.

### 3.2 Footer Header binary specification

The fixed header is 64 bytes, immediately followed by section_count SectionEntry
records of 64 bytes each.

| Offset | Field | Type | Description |
| ---: | --- | --- | --- |
| 0 | index_generation | u8[16] | Build-generation UUIDv4 |
| 16 | segment_id | u8[16] | UUIDv4 of the current .tidx object |
| 32 | required_features | u64 | 0 in the first version |
| 40 | optional_features | u64 | 0 in the first version |
| 48 | section_count | u32 | At most 1022 |
| 52 | section_entry_size | u16 | Fixed at 64 |
| 54 | footer_header_len | u16 | Fixed at 64 |
| 56 | reserved | u8[8] | Written as zero |

Large per-field, per-cluster, and per-chunk directories reside in their respective
independent sections. They must not enlarge the Footer beyond the 64 KiB tail-read
window.

### 3.3 SectionEntry binary specification

| Offset | Field | Type | Description |
| ---: | --- | --- | --- |
| 0 | section_id | u32 | Unique within the file |
| 4 | kind | u16 | Component type |
| 6 | version | u16 | Component format version |
| 8 | flags | u32 | Bit 0 is REQUIRED; all other bits are zero in the first version |
| 12 | codec | u16 | 0, or NONE, in the first version |
| 14 | alignment_log2 | u8 | Only 3 or 6 in the first version |
| 15 | reserved_0 | u8 | Written as zero |
| 16 | offset | u64 | Absolute file offset |
| 24 | payload_len | u64 | Valid byte count |
| 32 | stored_len | u64 | Occupied span including trailing padding |
| 40 | item_count | u64 | Meaning defined by the component |
| 48 | payload_crc32c | u32 | Excludes trailing padding |
| 52 | reserved_1 | u8[12] | Written as zero |

The fixed length is 64 bytes. Validate alignment_log2 before computing alignment:

~~~text
alignment = 2^alignment_log2
offset % alignment == 0
stored_len = align_up(payload_len, alignment)
~~~

The first version allows at most one section per kind. VectorConfig, FileManifest,
Centroids, Transform, ClusterDirectory, and ChunkDirectory are
required. ScalarFieldDir and ScalarDicts are also required when scalar indexing is
declared. ClusterEquality provides optional coarse pruning. Kinds 10, 11, and 12
are reserved and are not written in the first version. Future use follows the
corresponding version and capability declarations.

### 3.4 Prefix binary specification

| Offset | Field | Type | Description |
| ---: | --- | --- | --- |
| 0 | magic | u8[4] | ASCII TIDX |
| 4 | format_major | u16 | 1 in the first version |
| 6 | format_minor | u16 | 0 in the first version |
| 8 | prefix_len | u32 | Fixed at 16 |
| 12 | reserved | u32 | Written as zero |

The Prefix identifies the format. The normal tail-read path does not issue an
additional request for it. Full-file validation checks that its version matches
the Trailer. Internal components are identified by kind and version.

### 3.5 Opening validation and version compatibility

Obtain object identity and file_len from the request's pinned index meta JSON to
avoid a stat before every open. A stat or a storage interface supporting suffix
ranges is needed only for a standalone file without length information. The current
ObjectStore::read_range uses known start/end offsets, so tail reads with an unknown
length must not be treated as an existing interface capability.

On opening, Trailer.file_len must equal the externally known length, and the
Footer's index_generation and segment_id must equal the expected index meta values.
All ranges are bounded by the external length. Complete validation before filling
caches or restoring quantization contexts: a valid CRC can still belong to a
different complete file.

The occupied ranges [offset, offset + stored_len) of Sections and Chunks must lie
after the Prefix and before the Footer, without overlapping one another. Validate
checked arithmetic, directory lengths, duplicate IDs, alignment values, and
resource limits before allocating and parsing. Subsection and array checks are
covered in sections 4 and 8.

An unknown major version, required feature, required component version, or
necessary codec makes the corresponding index unusable. Unknown optional
optimization components may be skipped; missing statistics provide no pruning
evidence. A higher minor version does not replace component-by-component capability
checks. Components required for future exact filtering must not bypass capability
checks by being marked optional. Predicates that cannot be evaluated completely
still require scan fallback.

Every complete metadata section read independently must have its own CRC verified.
The first version may read large tables in full. Future paging requires independent
directories and checksums for each page; a whole-section CRC cannot validate an
arbitrary slice.

## 4 Chunk Internals and Physical Layout

### 4.1 Why Split Data into Chunks

- Separate responsibilities: a Cluster is the IVF selection unit, a Chunk is the
  read, checksum, and cache unit, and a CPU compute tile is a scoring batch. These
  must not share an unqualified block_size setting.
- Bound the impact of skew: split large clusters into bounded Chunks instead of
  loading tens of MiB of cluster data at once.
- Fit the cache: the writer's maximum Chunk size should fit the deployed Foyer
  per-entry budget, including key and encoding overhead. A reader may bypass the
  cache for a valid Chunk that exceeds its local cache policy. Rejection from the
  disk cache does not imply index corruption.
- Isolate cache corruption: each payload has its own CRC32C. If an NVMe cache entry
  is corrupt, discard and refetch only that Chunk. Errors or complete scan fallback
  for a corrupt source .tidx are covered in section 10.
- Enable chunk pruning: the reserved ChunkMinMax component can reject an entire
  Chunk before an object-storage GET is issued.

A valid payload of about 128 KiB is an experimental starting point to compare with
64, 128, and 256 KiB chunks and whole-cluster reads, not a format constant. The
target size includes the local scalar index, codes, both factors, and locators.
Small clusters may use small chunks; do not add invalid rows to reach the target.
The directory always determines the actual Chunk length.

### 4.2 Physical Layout Within a Chunk

Let N = row_count and D = dimension. The valid payload occupies [0, payload_len),
and the physical span is stored_len = align_up(payload_len, 4096). The file offset
is aligned to 4 KiB. Internal padding belongs to the payload and is covered by its
CRC. Trailing padding after the payload is excluded from both the CRC and the
Foyer value.

~~~text
Chunk file offset aligned to 4 KiB
+------------------------------------------------------------------------+
| ChunkHeader                         Fixed 64 B                         |
+------------------------------------------------------------------------+
| SubsectionDirectory                 subsection_count × 32 B           |
+------------------------------------------------------------------------+
| 1. LocalScalarIndex                 Local postings, NULL/NaN masks     |
+------------------------------------------------------------------------+
| Zero padding                        Align next subsection to 64 B     |
+------------------------------------------------------------------------+
| 2. Codes                            N × ceil(D / 8) B, 64 B aligned    |
+------------------------------------------------------------------------+
| Zero padding                        Align next subsection to 64 B     |
+------------------------------------------------------------------------+
| 3. Bias                             N × 4 B, 64 B aligned              |
+------------------------------------------------------------------------+
| Zero padding                        Align next subsection to 64 B     |
+------------------------------------------------------------------------+
| 4. Multiplier                       N × 4 B, 64 B aligned              |
+------------------------------------------------------------------------+
| Zero padding                        Align next subsection to 64 B     |
+------------------------------------------------------------------------+
| 5. Locators                         N × 8 B, 64 B aligned              |
+------------------------------------------------------------------------+
| Optional extension subsections                                        |
+------------------------------------------------------------------------+ payload_len
| Zero padding                        Round span up to a multiple of 4 KiB|
+------------------------------------------------------------------------+ stored_len
~~~

This is the recommended write order; readers locate subsections through the
directory. LocalScalarIndex is required when scalar coverage is declared and may
otherwise be absent. Alignment of offsets to 64 bytes and alignment of the loaded
buffer's memory address are handled separately, as described in section 6.

### 4.3 ChunkHeader Structure

ChunkHeader is fixed at 64 bytes.

| Offset | Field | Type | Description |
| ---: | --- | --- | --- |
| 0 | chunk_id | u32 | Chunk ID allocated consecutively within the current segment |
| 4 | cluster_id | u32 | Owning IVF Cluster ID |
| 8 | row_count | u32 | Number of vectors N in the chunk; must be greater than 0 |
| 12 | subsection_count | u16 | Number of subsections; 5 when the local scalar index is present without extensions |
| 14 | header_version | u16 | 1 in the first version |
| 16 | cluster_row_start | u64 | Logical row number of this chunk's first row within its cluster |
| 24 | payload_len | u64 | Valid payload length, excluding trailing padding to 4 KiB |
| 32 | directory_offset | u32 | Subsection directory offset relative to the Chunk start; 64 in the first version |
| 36 | directory_entry_size | u16 | 32 in the first version |
| 38 | header_len | u16 | 64 in the first version |
| 40 | reserved | u8[24] | Reserved bytes, written as zero |

chunk_id, cluster_id, row_count, cluster_row_start, and payload_len must match the
validated ChunkDirectoryEntry. header_version must match chunk_version in that
directory entry.

### 4.4 SubsectionEntry Structure

SubsectionEntry is fixed at 32 bytes.

| Offset | Field | Type | Description |
| ---: | --- | --- | --- |
| 0 | kind | u16 | Subsection type, listed below |
| 2 | version | u16 | The subsection's own format version |
| 4 | flags | u32 | Bit 0 is REQUIRED; all other bits are zero in the first version |
| 8 | offset | u64 | Offset relative to the start of the current Chunk |
| 16 | length | u64 | Subsection payload length in bytes |
| 24 | item_count | u32 | Meaning defined by kind; N for Codes, Bias, Multiplier, and Locators |
| 28 | codec | u16 | Outer codec; 0 = NONE in the first version |
| 30 | alignment_log2 | u8 | Only 3 or 6 in the first version; fixed at 6, or 64 B, for hot vector subsections |
| 31 | reserved | u8 | Reserved byte, written as zero |

| kind | Subsection | Requirement |
| ---: | --- | --- |
| 1 | LocalScalarIndex | Required when scalar coverage is declared |
| 2 | Codes | Required |
| 3 | Bias | Required |
| 4 | Multiplier | Required |
| 5 | Locators | Required |
| 6 | LocalMinMax | Reserved, optional |
| 7 | ScalarValues | Reserved, future exact-filtering component |

Each kind may appear at most once. Subsection kinds and file-level SectionEntry
kinds belong to different directories; their IDs must not be interchanged. Handling
of unknown required components, versions, or codecs follows section 3.5. Unknown
optional optimization components may be skipped; missing exact filtering capability
must not be interpreted as an empty result.

### 4.5 Definitions of the Five Chunk Subsections

All subsections share the row-ID domain local_id ∈ [0, N). Codes, Bias, Multiplier,
and Locators each have N entries that correspond one-to-one by local_id. The local
scalar index represents sets over that row-ID domain; its field count, term count,
and individual bitmap cardinalities need not equal N. The row number within the
cluster is cluster_row_start + local_id. It must not be used directly as an index
into a chunk-local array.

1. **LocalScalarIndex.** Stores local postings for indexed fields in this chunk,
   plus each field's null_bitmap and nan_bitmap. Bitmaps use portable Roaring
   32-bit serialization with explicit codec/version identifiers and contain the
   local_id values matching a term. Field and posting directories record each
   bitmap's offset and length. Complete coverage, absent terms, and three-valued
   logic are specified in section 7.
2. **Codes.** RaBitQ 1-bit sign codes in compact ROW_MAJOR_LSB layout. Each row
   occupies ceil(D / 8) bytes, or 96 bytes for 768 dimensions. Positive residuals
   set a bit to 1; zero and negative residuals set it to 0. Bits run from least
   significant to most significant within each byte. Unused bits in the final
   byte must be zero.
3. **Bias.** A contiguous f32 array of N × 4 bytes. Let the residual in rotated
   space be r = x_rot - c_rot. L2 stores b = ||r||², while IP stores
   b = ||r||² - ||x_rot||². The metric and normalization contract is specified
   in section 6.1.
4. **Multiplier.** A contiguous f32 array of N × 4 bytes. Nonzero residuals store
   m = ||r||² × sqrt(D) / ||r||₁. Zero residuals use m = 0 without evaluating 0/0.
   The dedicated IP scoring path for m = 0 and the numerical conventions are
   specified in section 6.1.
5. **Locators.** A fixed-width array of N × 8 bytes. Each entry contains two
   little-endian u32 values:

~~~text
ParquetLocator = { file_id: u32, physical_row_offset: u32 }
~~~

Codes, Bias, Multiplier, and Locators each begin at a 64-byte-aligned offset relative
to the Chunk start. Array alignment does not require every 96-byte code to be
aligned; do not pad each vector independently to 128 bytes.

### 4.6 Chunk Validation

The reader first validates the metadata section containing ChunkDirectory, then
uses its entries to read and verify the CRC32C of the complete payload. A valid CRC
does not replace the following structural checks:

- Check all length multiplications, offset additions, and alignment calculations
  for overflow. Validate alignment_log2 before shifting.
- The header, subsection directory, and every subsection must lie entirely within
  [0, payload_len). Subsections must not overlap the header, directory, or other
  subsections. row_count must be greater than 0, and repeated fields must match
  the validated directory.
- Codes.length = N × ceil(D / 8), Bias.length = Multiplier.length = N × 4, and
  Locators.length = N × 8. Their item_count values must all equal N. Validate
  dimensions and lengths before allocating memory.
- Every bitmap local_id must be less than N. Each locator's file_id and
  physical_row_offset must be within the file manifest and its physical row
  counts. Quantized bit patterns, finite factors, and context must satisfy the
  contract in section 6.1.

Implementations follow the endianness and byte-encoding rules in section 1.3.
Unvalidated bytes must not be directly reinterpreted as Rust structures or numeric
slices. Read resource limits and failure fallback follow section 10.

## 5 Global FileManifest Versus Chunk Locators

Here, “global” means only the current segment, which is the current .tidx file.
FileManifest resolves file identity; Locators identify each vector's physical row.
Their responsibilities are:

| Property | Global FileManifest | Chunk Locators |
| --- | --- | --- |
| Directory | File-level SectionEntry, kind = 2 | Chunk SubsectionEntry, kind = 5 |
| Copies | One per segment | One per Chunk |
| Contents | Canonical URI or source-relative key, object identity, file byte length, physical row count, and required sequence numbers | Each row's file_id and physical_row_offset |
| Lookup | file_id is a zero-based index into the file table | local_id is a vector index within the current Chunk |
| Strings | The file path is stored once in the file table | No strings; exactly 8 bytes per vector |
| Loading and caching | Loaded and cached after opening the segment, subject to the metadata memory budget | Read and cached with the corresponding Chunk payload |

The published index meta JSON stores query-planning information such as source-file
coverage. FileManifest remains inside each segment to decode local file_id values
into source paths and object identities. This permits independent numbering in
each segment. A file's position in the index meta file set must not be substituted
for that segment's file_id.

FileManifest is an independent metadata section near the file end, referenced by
the footer. Strings are UTF-8 with a u32 length prefix; the file count and file_id
are also u32. Paths or keys are resolved through the source identity in the request's
pinned index meta. The object's identity must satisfy the snapshot and version
constraints in sections 1.2 and 1.4. A path or file size alone cannot establish that
an old locator remains valid.

For example, one segment may contain this mapping:

| file_id | Source-relative file key |
| ---: | --- |
| 0 | data/part-0000.parquet |
| 1 | data/part-0001.parquet |

If a matching local_id has locator (1, 123), first resolve FileManifest[1] to
data/part-0001.parquet, then locate physical row 123, numbered from zero. With the
file table cached, path resolution is an in-memory array access and does not query
object storage separately for each hit. file_id = 1 in another segment may name a
different file, so the query must retain each hit's segment context.

physical_row_offset is the physical row number in the original file. Delete
filtering and cluster reordering do not change it. Each file_id must be less than
the file count, and physical_row_offset must be less than that file's physical row
count. The first version allows at most 2^32 physical rows per source file, with
valid row numbers from 0 through 2^32 - 1. A file above that limit falls back to a
complete scan; row numbers must not be truncated. A future locator_codec may add
support for u64 row numbers.

A physical row number is not a byte offset. Fetching a source row first uses
Parquet metadata to locate its row group, then uses an available page index to
locate pages. Without a page index, reads fall back to row-group or column-chunk
granularity. The Parquet reader still handles page compression, dictionary pages,
and nested columns. Reads for multiple hits can be combined by file and page; an
in-memory FileManifest lookup does not make the entire source-row fetch free of I/O.

## 6 SIMD Integration and RaBitQ Batch Scoring

### 6.1 Formulas and Coordinate Spaces

For an original vector v, first apply preprocessing P as defined by the metric,
then apply rotation matrix R:

~~~text
P(v) = v                    for L2 / IP
P(v) = v / ||v||             for cosine, when ||v|| > 0

x_rot = R * P(x)
q_rot = R * P(q)
c_rot = Centroids[cluster_id]
r = x_rot - c_rot
u = q_rot - c_rot

s[j] = +1 if r[j] > 0 else -1
z = dot(s, u) / sqrt(D)
m = ||r||² * sqrt(D) / ||r||₁       if r != 0
m = 0                              if r == 0

L2:
  b = ||r||²
  Dist ~= max(0, b + ||u||² - 2 * m * z)

IP / cosine:
  b = ||r||² - ||x_rot||²
  Sim ~= -0.5 * (b + ||u||² - 2 * m * z - ||q_rot||²)
  if m == 0: Sim = dot(q_rot, c_rot)
~~~

Ordinary L2/IP does not normalize vectors to unit length, which would change the
target distance or inner product. Centroids are already in the rotated space;
c_rot read from storage must not be multiplied by R again. Factors, query norms,
and dot products all use the same coordinate convention above. Cosine uses the
IP path after normalization.

The first version's cosine zero_vector_policy is RAW_SCAN_FALLBACK: source files
containing vectors that cannot be encoded under this rule are scanned in full.
Zero-norm queries fall back entirely, preserving the existing cosine zero-score
semantics. Other values that quantization cannot handle but source scanning can
handle must likewise not be addressed by silently dropping rows.

Each vector stores its own b and m, both as f32. Query terms are shared within
the same query and cluster. The kernel preserves the existing f32 main path,
f64 summation and final scoring, extreme-value fallback, and overflow checks.
For a zero residual, IP uses dot(q_rot, c_rot) directly to avoid cancellation
errors in the general formula.
[Quantization semantics](../crates/tarn-index/README.md)

### 6.2 Batch Computation Pipeline

A compute tile is a CPU batch, for example 32 vectors; a chunk is the read and
cache unit. One chunk read brings in codes, both factors, the scalar index, and
locators. Factors are used once per candidate score, not repeatedly loaded inside
the per-dimension loop, and do not cause per-vector I/O.

~~~text
query_state = prepare_once_per_cluster(q_rot, c_rot)
SelectedMask = evaluate_complete_scalar_filter(chunk)
for tile in chunk:
    selected = SelectedMask restricted to tile
    if selected is empty:
        continue
    Z = score_codes_for_tile_or_selected_rows(query_state, codes)
    B = load_biases()
    M = load_multipliers()
    scores = finalize_for_metric(query_state, B, M, Z)
    offer_only_selected_rows_to_candidates(scores, candidate_limit)
~~~

Dense matches may process an entire tile sequentially, then mask out unselected
results. For sparse matches, compare the costs of local_id access, gathers, and
whole-tile scans. 32 is neither a fixed protocol parameter nor the SIMD lane count.
When the tail is shorter than a tile or load width, use a bounded tail path or a
safe temporary buffer. Loading out of bounds and masking the result afterward is
forbidden. Invalid rows must not enter the candidate heap.

On dense paths, provisional nonfinite values or score overflows in unselected
rows must neither fail the query nor affect selected rows' scores. Apply the
selection mask before propagating numeric scoring errors. Kernels that cannot
isolate these errors must score only selected rows. This rule does not skip CRC
or structural validation of the complete payload.

The existing kernel accumulates across multiple dimensions of one vector using
SIMD. A batch interface can additionally process factors and final scores across
multiple vectors in parallel. The L2 batch expression is max(0, B + A - 2*M*Z),
where A is the broadcast query term. IP uses the different formula and zero-residual
branch in §6.1.

8/16 are the AVX2/AVX-512 f32 lane counts, not the execution width of an entire
32-vector batch. Preserving f64 finalization gives corresponding computation
widths of 4/8. Adopting FMA requires validation of its numerical behavior. This
design neither guarantees that a whole batch is scored in one cycle nor treats
permission to reorder arithmetic as the default precision contract.

The candidate heap limit candidate_limit is separate from the final output k;
see §9.2. Current approximate scores have no error bound that can safely exclude
true nearest neighbors, so they cannot alone justify a claim of exact global Top-K.

### 6.3 Memory Alignment Considerations

| Layer | Constraint | Implementation Responsibility |
| --- | --- | --- |
| File chunk | Start and stored_len are multiples of 4 KiB | writer |
| Hot subsections | Offsets relative to the chunk are multiples of 64 B | writer |
| In-memory payload | Kernels using aligned accesses also require a 64 B aligned base | Safe buffer and kernel adapter |

A 768-dimensional code has a 96 B row length. Aligning the array base does not
align every vector to 64 B. The first version does not require padding to 128 B;
it uses valid unaligned accesses or tile packing defined by a future version.
The cost of unaligned accesses depends on the processor and actual memory access
pattern and must be assessed through benchmarks.

S3 Vec/Bytes values and Foyer decode results do not automatically guarantee a
64 B aligned base. A safe buffer adapter supplies alignment for fast paths that
require it; otherwise, use a safe kernel that accepts unaligned input. The
repository forbids unsafe_code. Pointer conversions requiring unsafe cannot be
called directly, and &[u8] must not be cast directly to structs or f32 slices.
Bounds, endianness, bit-pattern, and context checks remain mandatory.

### 6.4 Recoverable Vector Configuration

VectorConfig records at least the following fields; they must not be inferred
implicitly from reader compilation options:

| Field | Meaning |
| --- | --- |
| vector_field_id, dimension | Stable field ID and nonzero original dimension |
| metric, normalization, zero_vector_policy | Metric and preprocessing rules |
| quantizer_kind, quantizer_version | Quantization algorithm and semantic version |
| bits_per_dim | 1 in the first version |
| code_layout, code_layout_version | ROW_MAJOR_LSB in the first version |
| factor_codec | F32_BIAS_MULTIPLIER_SOA in the first version |
| locator_codec | FILE_U32_ROW_U32 in the first version |
| transform_kind, transform_version | Rotation representation and application convention |
| num_clusters, total_vectors | u32 cluster count and u64 segment row count |

These fields describe the file's actual physical representation. Repeated field
IDs, metric, dimension, and preprocessing rules must match the logical configuration
in the pinned index meta; local parameters cannot override the external source
binding. In particular, the local metric must remain present because b has
different meanings for L2 and IP.

Centroids is a separate kind=3 section storing the c_rot values actually used
during construction. It stores contiguous f32 values in row-major order with
shape [num_clusters, dimension], occupying num_clusters × dimension × 4 B.
For 4096 clusters and 768 dimensions, this is 12 MiB. Queries load and cache this
table for cluster selection and q_rot-c_rot; chunks only reference cluster_id.
Centroids must not be reduced to f16 after encoding. Lower-precision centroids
require fixing the final values first, then using those same values for encoding
and queries.

Transform is a separate kind=4 section. The first version stores a row-major f32
matrix, applies P before R, and fixes the numerical implementation convention for
y[i] = sum_j R[i,j]*v[j]. A seed alone is insufficient to recover the same transform
across random number generators and library versions. Tests may use an explicit
IDENTITY type, but that does not justify claims about the statistical properties
of random rotation. Structured rotations, FastScan tile rearrangement, query
quantization, and factor compression each require new component versions or
code_layout/codec extensions and precision validation.

The reader restores a shared quantization context for each cluster. Queries and
codes must use the same context. The existing EncodedVector Arc identity check
cannot be bypassed by directly deserializing Rust objects. A batch interface may
check context at the validated batch entry point to avoid per-vector allocations.
Faiss also supports storing sign codes and factors separately; see the
[RaBitQUtils definitions](https://raw.githubusercontent.com/facebookresearch/faiss/v1.15.1/faiss/impl/RaBitQUtils.h).

## 7 Scalar Filtering Semantics (Three-Valued Logic)

For a comparable constant v compiled according to the field's type, define the
following within the current field and chunk:

~~~text
R = [0, row_count)
X = null_bitmap ∪ nan_bitmap
V = R \ X
E = posting(field_id, term_id(v))
~~~

A missing lookup entry may be interpreted as empty E only when the dictionary or
local directory is complete. Missing components required for filtering trigger
the fallback in §7.4. Comparisons with a NULL constant follow the existing query
compiler's rejection rules. Other incomparable constants follow its rejection
or UNKNOWN rules, rather than the
formulas for comparable constants. NULL and NaN are recorded separately so that
IS NULL is not mistaken for IS NULL OR NaN. Predicates unsupported by the first
version still use the scan path in §9.

### 7.1 Predicate Evaluation Table

| Predicate | Rows Evaluating to TRUE | Rows Evaluating to FALSE | Rows Evaluating to UNKNOWN |
| --- | --- | --- | --- |
| field = v | E | V \ E | X |
| field != v | V \ E | E | X |

### 7.2 Compound Predicate Rules

- NOT swaps the TRUE and FALSE sets, preserving UNKNOWN.
- AND intersects TRUE sets and unions FALSE sets.
- OR unions TRUE sets and intersects FALSE sets.
- UNKNOWN is the remainder of R after removing TRUE and FALSE.

The complete scalar predicate mask is determined before vector scoring. Only rows
whose final result is TRUE enter Top-K as valid candidates. This matches the
three-valued logic in the existing [filter.rs](../crates/tarn-query/src/filter.rs).
Unevaluated scalar conditions must not be applied only after selecting Top-K.

### 7.3 Pruning Constraints

ClusterEquality (kind=7) maps field_id and term_id within the current segment to a
bitmap of cluster_id values, meaning that a cluster contains at least one row
equal to that value. It provides only a superset of matching candidates: AND may
intersect the sets, and OR may union them. Several conditions occurring within
the same cluster do not guarantee that they match the same row; exact filtering
within the chunk is still required.

The existence bitmap must never be complemented to implement != or NOT. A cluster
may contain both red and blue, and != red must retain blue. The first version
conservatively retains all clusters for != or general NOT expressions, then
filters exactly within each chunk. Optional future singleton statistics may
exclude clusters with no comparable rows or whose comparable values are all v.
Missing pruning components must retain candidates and must not introduce false
negatives.

### 7.4 Typed Dictionaries, Local Directories, and Completeness

ScalarFieldDir (kind=5) identifies fields by stable field_id:i32 and records the
logical type, comparison semantics version, coverage status, and each component's
offset, length, and version within its section. Renaming a field does not change
its identity. String names are for display only; concatenated keys such as
category:electronics are not used.

Local field types and comparison semantics versions must match the schema and
query contract in the pinned index meta. A segment's local field records cannot
override the external binding.

Each indexed field has a complete ScalarDicts (kind=6) dictionary within the
current segment. term_id:u32 is scoped to segment_id + field_id; its meaning must
not be reused across segments or fields. Queries first compile to a typed AST
that preserves the operator structure, then look up each segment's dictionary to
bind term_id values. A term_id from one segment must not be passed directly to
another segment.

A dictionary records term_count:u32 and values sorted by their logical type's
comparison order; term_id is their zero-based ordinal. Fixed-width values use a
contiguous array. Variable-length strings use u64 offsets[term_count + 1] and a
UTF-8 payload. The first version supports Boolean, Int32, Int64, Float32, Float64,
and String. Integer comparisons remain exact; integers must not all be converted
to f64. The byte order of little-endian encodings is not a numeric sort key.
Strings follow the query layer's comparison rules. Floating-point +0 and -0 are
canonicalized to the same term; NaN is excluded from the dictionary. Positive and
negative infinity retain the existing scalar comparison semantics.

LocalScalarIndex contains a per-field directory and bitmap payloads. Each field
records field_id, a complete-coverage flag, posting_count:u32, and the offset and
length of null_bitmap and nan_bitmap. The NaN set is empty for non-floating-point
fields. The posting directory is sorted by term_id, with each entry recording:

~~~text
{ term_id: u32, reserved: u32, offset: u64, length: u64 }
~~~

These bitmap offsets are all relative to the start of the LocalScalarIndex
subsection. Each range must lie entirely within that subsection and must not
overlap its field or posting directories. Every variable-length bitmap has an
explicit length, allowing readers to look up a term directly without scanning
all preceding bitmaps. Bitmaps use portable Roaring 32-bit serialization with an
explicit codec/version. An empty bitmap may use a zero length; every other bitmap
must be fully decoded according to its codec. All bitmap elements are local_id
values within the current chunk and must be less than row_count.

A completely covered field satisfies the following: every comparable row belongs
to exactly one term posting; postings are pairwise disjoint, and their union is V.
The NULL and NaN masks are mutually disjoint and do not intersect any posting.
Postings, NULL, and NaN therefore form a complete, disjoint partition of R. Every
term_id referenced by a posting must exist in the current segment and field's
dictionary.

Missing entries and missing capabilities must be distinguished. A complete
dictionary without v, or a complete local directory without the corresponding
term, means E is empty: = v matches no rows, while != v matches V. An unindexed
field, a missing component required for filtering, an unknown required version,
or incomplete coverage must not be interpreted as an empty posting. Disable the affected index path
under §§3.5 and 10 and scan the corresponding coverage with the complete predicate.
The index covers only configured fields. High-cardinality dictionaries must not
be truncated while still claiming complete coverage; index support for that
field may instead be disabled. Memory residency for dictionaries and directories
is subject to a budget.

### 7.5 MinMax Extension Contract

MinMax uses separate optional components. The first version only reserves their
types; it does not write empty placeholder tables:

| Component | Statistics Scope | Purpose |
| --- | --- | --- |
| ClusterMinMax, section kind=10 | field_id, cluster_id | Prune before cluster selection |
| ChunkMinMax, section kind=11 | field_id, chunk_id | Prune before reading chunks |
| LocalMinMax, subsection kind=6 | field_id, local_id_start, row_count | Finer-grained pruning after a chunk is read |

These IDs are interpreted within the current segment; LocalMinMax row ranges must
also lie within the current chunk. Each statistics entry records min and max of
the field's type, row_count, null_count, nan_count, and bounds_valid. Only
comparable values contribute to bounds. min/max must not be fabricated when all
values are NULL or NaN. Missing, incomparable, or unreliable bounds provide no
evidence for pruning; integer bounds must not be stored through a lossy f64
conversion.

For example, price < 100 can exclude an entire statistics scope on this basis
only when its valid min >= 100. Other cases still require exact row-level
filtering. MinMax does not directly produce an exact row bitmap. Future range
filtering may binary-search the sorted dictionary for a term interval and union
its postings, or read optional ScalarValues (section kind=12, local subsection
kind=7) to evaluate comparisons. Without exact filtering support, a complete scan
is required even when MinMax exists; filtering must not be deferred until after
Top-K.

Components declare their own version and codec and follow the required/optional
rules in §3.5. New readers with MinMax support can read old files without that
pruning capability. Old readers may skip optional MinMax in new files but still
scan for range predicates they do not support. Adding statistics requires a new
object or generation; published immutable files must not be appended to or
modified in place.

## 8 Topological Metadata Sections

### 8.1 ClusterDirectory

ClusterDirectory (kind=8) is indexed by consecutive cluster_id:u32 values within
the current segment. Each entry records:

- first_chunk_id:u32, the index of the cluster's first chunk in the current
  segment's ChunkDir.
- chunk_count:u32, the number of consecutive chunks belonging to the cluster.
- vector_count:u64, the total number of vectors in the cluster.

chunk_id values are allocated consecutively within the current segment; chunks
from the same cluster are contiguous. Their cluster_row_start values cover the
cluster's rows without gaps, starting at 0. The sum of all cluster row counts
equals total_vectors. Empty clusters have both chunk_count and vector_count
equal to 0; no empty chunks are written.

### 8.2 ChunkDirectoryEntry

Each ChunkDir (kind=9) entry is exactly 64 bytes:

| Offset | Field | Type | Description |
| ---: | --- | --- | --- |
| 0 | chunk_id | u32 | Chunk ID within the current segment |
| 4 | cluster_id | u32 | Owning cluster ID within the current segment |
| 8 | cluster_row_start | u64 | Cumulative row offset within the cluster |
| 16 | row_count | u32 | Number of vectors in the chunk |
| 20 | chunk_version | u16 | 1 in the first version |
| 22 | flags | u16 | 0 in the first version |
| 24 | offset | u64 | Absolute file offset; offset % 4096 == 0 |
| 32 | payload_len | u64 | Effective chunk payload length |
| 40 | stored_len | u64 | Occupied span; align_up(payload_len, 4096) |
| 48 | payload_crc32c | u32 | Effective payload CRC32C |
| 52 | reserved | u8[12] | Reserved; write zero |

Reading payload_len bytes starting at offset is sufficient for exact filtering,
scoring, and row location within the chunk. The CRC covers the effective payload,
including internal padding but excluding trailing padding. stored_len is used
only to determine occupied ranges and validate the layout. ChunkDirectory itself
is verified as a metadata section; verification of its referenced chunk payloads
cannot replace directory verification.

### 8.3 Topology and Capacity Validation

In addition to the range, overflow, and version checks in §3.5, readers must verify:

- cluster_id and chunk_id values are unique and in bounds; each chunk_id matches
  its directory index.
- The local FileManifest file set and object identities match the segment's
  covered_files in index meta. Cross-segment coverage and scan_files satisfy §1.2.
- Every chunk belongs to exactly one cluster. All first_chunk_id/chunk_count
  ranges are complete, nonoverlapping, and together cover every chunk in the
  current segment.
- Each chunk has row_count > 0. cluster_row_start values within a cluster have no
  gaps or overlaps; row_count sums to that cluster's vector_count, and all cluster
  counts sum to total_vectors.
- Repeated chunk_id, cluster_id, cluster_row_start, row_count, and payload_len
  fields in ChunkHeader agree with the directory. All local bitmaps and arrays
  use the same [0, row_count) row domain.
- offset is aligned to 4096 bytes, stored_len = align_up(payload_len, 4096), and
  occupied chunk ranges do not overlap other chunks, metadata sections, the
  prefix, or the footer/trailer.

The u32 capacities of cluster_id, chunk_id, and chunk_count, and the u64 capacity
of cluster row counts, must not wrap around. If capacity is insufficient, the
writer splits into new segments at complete source-file boundaries under §1.2.
A source file must not appear in multiple segments' coverage sets; if a single
file cannot fit, that entire file falls back to scanning.

## 9 Foyer caching and end-to-end search flow

### 9.1 Cache keys and boundaries

Each value in the data cache corresponds to one Chunk's valid Payload and stores
only payload_len bytes. Omit the trailing padding after each Chunk's Payload;
internal SoA padding belongs to the Payload and must be retained.

~~~text
CacheKey = (
    storage_namespace: u64,
    index_generation:  u8[16],
    segment_id:        u8[16],
    chunk_id:          u32,
    cache_repr_version:u16
)
~~~

storage_namespace uniquely identifies a canonical storage identity within the
shared cache. Its assignment must be stable and recoverable across processes
and restarts. A 64-bit hash of a path or configuration without collision
detection cannot substitute for that identity. index_generation and segment_id
bind immutable objects; rebuilding for the same snapshot also uses new
identities. chunk_id is valid only within the current segment, and
cache_repr_version distinguishes cache adapter representations. The persistent
format records neither NVMe addresses nor Foyer's internal locations. Older
generations can be evicted naturally; losing the cache must not lose
authoritative data.

Metadata and data have separate memory budgets. Prioritize the Footer,
directories, and frequently used centroids for caching. Small dictionaries and
cluster summaries can be prewarmed; load and retain large dictionaries and
FileManifest within their budgets. Version 1 may read and validate large tables
as whole sections. If paging is introduced later, each page must have its own
directory entry and checksum. A whole-section CRC cannot validate an arbitrary
slice.

Use get_or_fetch as the common lookup path through memory, NVMe, and the source
object. Concurrent requests for the same key use Foyer's request deduplication.
A bounded upper-layer scheduler merges S3 ranges for adjacent missing Chunks;
after a merged read, each Chunk is still validated and cached individually.
Request deduplication does not merge requests for multiple keys.
[Foyer API notes](https://github.com/foyer-rs/foyer/releases/tag/v0.21.0)

### 9.2 End-to-end search pipeline

1. **Pin index meta, open the index, and compile the complete predicate.** Before
   reading TIDX, read and pin one complete index-meta.json. Pin the request
   snapshot under the coverage rules in chapter 1. Check the source, table,
   snapshot, schema, delete semantics, and logical query configuration in meta,
   then determine index coverage and supplemental scan coverage. Open the
   required TIDX objects under section 3.5, verify UUIDs and external object
   lengths, and load and validate root directories and required metadata.
   Compile the scalar AST into expressions that retain field types and typed
   constants. Resolve term_id through each segment's field dictionary; a term_id
   from one segment cannot be used directly in another. The complete predicate
   must be executable. Unindexed fields, predicates unsupported by the index, or
   missing required components fall back under chapter 10; conditions must never
   be silently dropped. Invalid queries remain compiler errors. Do not reread
   current meta during the query to replace a subset of segments.
2. **Apply IVF coarse filtering and select clusters.** Process the query using
   the normalization, rotation, and numeric conventions for its metric in
   section 6.1. Select nprobe clusters after any available ClusterEquality
   filtering; ClusterMinMax can be added later. Highly selective filters may
   increase nprobe, but that policy does not guarantee globally exact recall.
3. **Locate Chunks.** Consult ClusterDirectory and ChunkDirectory for the
   selected clusters' block ranges. Future ChunkMinMax support can skip some
   Chunks before reading them. Always retain the segment context.
4. **Schedule and load.** Obtain Payloads through Foyer. On a miss, fetch from
   the source concurrently within configured bounds. Limit concurrent tasks,
   in-flight bytes, and cache write bandwidth separately. Handle range merging
   separately from single-key deduplication.
5. **Validate and apply complete scalar filtering.** Check the Payload CRC32C
   and the structural constraints in chapter 10. Evaluate the complete
   predicate using the three-valued logic in chapter 7; only final TRUE rows
   enter the candidate set. Scalar filtering must precede candidate Top-K
   truncation, rather than fetching some neighbors and discarding nonmatching
   rows afterward.
6. **Score in batches and maintain candidates.** Use the bounded Tile paths in
   chapter 6 and skip Tiles with no matches. Each segment independently keeps
   at most candidate_limit candidates from all its selected rows that match the
   filter. Do not truncate globally using estimated scores from different
   segments. The output count k and candidate_limit are separate parameters,
   with candidate_limit >= k. Normally use a value greater than k, chosen using
   recall and latency benchmarks; the format fixes no multiplier. Candidates
   retain segment, chunk, local_id, and the estimated score.
7. **Rerank from source data and merge.** Extract each candidate's
   ParquetLocator by local_id, resolve its path through that segment's
   FileManifest, and coalesce reads of original vectors and required projection
   columns by file, RowGroup, and Page. Recompute each segment's candidate scores
   using the same metric and numeric rules as the scan path. Then merge across
   segments and with exact candidates from supplemental scan coverage, and
   return the final k results.

The version 1 hybrid path reranks ANN candidates using original vectors so that
their scores are comparable with scan results. Increasing candidate_limit or
nprobe only changes candidate recall. Rows that never enter the candidate set
may still be missed; reranking does not turn approximate search into globally
exact Top-K. The existing RaBitQ kernel has no error bound suitable for safe
pruning. An assumption that the estimated error should be small cannot justify
skipping required source-data reads. Exact queries continue to use the existing
scan path. Omitting reranking when only approximate scores are required needs
a separately defined API contract.

Network rounds depend on metadata prewarming, cache hits, nprobe, range merging,
and source-data read requirements. They are not fixed at 2 RTT. Multiple
concurrent S3 GETs are not a single request either.

### 9.3 Foyer alignment and memory ownership

Using Foyer 0.22.6 as the reference, BlockEngineConfig rounds disk cache entries
up to 4 KiB. Its default 16 MiB block is the reclamation unit and also limits the
size of a single entry. This block is neither a TIDX Chunk nor a Compute Tile,
and its configuration is not part of the TIDX protocol.
[BlockEngineConfig](https://docs.rs/foyer/latest/foyer/struct.BlockEngineConfig.html)

Foyer re-encodes and places entries itself. A source file offset's 4 KiB
alignment does not become an on-disk address constraint for the cache value.
TIDX retains this layout for independent range reads and future access to
unmodified local files. Actual direct I/O must also satisfy device and
filesystem requirements for addresses, lengths, and offsets.

A Foyer entry includes its own header, encoded key/value, and alignment
overhead, so a 4096-byte Payload may occupy 8192 bytes. Cache only the valid
Payload, retain internal SoA padding, and omit Chunk trailing padding. Do not
adjust the persistent format to match the internal header size of a particular
Foyer version.
[Entry encoding](https://github.com/foyer-rs/foyer/blob/v0.22.6/foyer-storage/src/engine/block/serde.rs),
[alignment logic](https://github.com/foyer-rs/foyer/blob/v0.22.6/foyer-storage/src/engine/block/buffer.rs#L222-L235)

The writer's configured maximum Chunk size should fit the deployed single-entry
cache limit, accounting for key and encoding overhead. A valid Chunk that
exceeds the cache policy limit can bypass the cache; rejection from disk cache
is not index corruption. 128 KiB is only an initial chunking experiment target,
not a fixed length or a guaranteed read size when recovering from corruption.

File alignment does not guarantee the returned buffer's memory alignment.
Vec/Bytes returned by S3 or decoded by Foyer do not automatically satisfy a
64-byte base-address constraint. A safe buffer adapter must provide that
guarantee for kernels requiring alignment, or the implementation must use a safe
kernel that accepts unaligned input. The repository forbids unsafe_code; byte
slices must not be directly cast.

Foyer's Code::decode constructs a value that owns its memory from Read. The
interface does not promise to lend its internal I/O buffer to the caller.
Default Bytes decoding allocates and reads into memory, so a disk hit cannot be
described as end-to-end zero-copy. A custom Code implementation can read into a
safe aligned Payload container. Subsequent memory hits share that container,
avoiding allocation for every scan or splitting it into per-vector objects.
[Code interface](https://docs.rs/foyer/latest/foyer/trait.Code.html),
[Bytes decoding](https://github.com/foyer-rs/foyer/blob/v0.22.6/foyer-common/src/code.rs)

If local .tidx files are accessed directly with O_DIRECT in the future, the
64-byte Trailer must also be obtained by reading a surrounding range that
satisfies device requirements and then slicing it. Its logical length of
64 bytes does not permit submitting a 64-byte direct read.

### 9.4 Artifact completion and atomic publication contract

This section defines when format artifacts become visible to readers. Build-task
training, sorting, resource allocation, and recovery are outside the format protocol.

1. The publication target pins the source snapshot, schema, delete visibility,
   index configuration, and complete file coverage. Publication uses the
   index-meta.json ETag/revision read before building; initial creation establishes
   that the object does not exist.
2. Each TIDX object completes its Prefix, Chunks, Metadata Sections, Footer, and
   Trailer and passes validation of counts, coverage, identities, lengths, CRCs,
   and structure. Incomplete or unpublished objects do not constitute a queryable
   index.
3. After all referenced objects are complete and validated, construct the complete
   index-meta.json under section 1.4, including generation-wide bindings, logical
   configuration, the complete segments list, and scan_files. Publishing a partial
   list or a building state is forbidden.
4. Conditionally replace the complete JSON using the expected ETag/revision;
   initial publication uses a create-only-if-absent condition. Successful CAS is
   the visibility boundary for the new generation. On CAS failure, retain the
   current published generation and recheck configuration, snapshot, and coverage
   before deciding whether to retry. Never overwrite it blindly.

Atomic JSON replacement is not a multi-object transaction, so all referenced
objects must be complete beforehand. Old objects may still be protected by retained
snapshots or referenced by in-flight readers or cached old meta; reclamation cannot
rely only on the current meta list. Queries pin one complete meta and perform
fallback scans on the same request snapshot, without mixing old and new index
generations.

## 10 Failure handling matrix and acceptance criteria

### 10.1 Failure handling matrix

| Failure condition | Behavior |
| --- | --- |
| The scalar predicate contains an unindexed field, an unsupported operation, or a missing required component | Run a source scan with the complete predicate for the corresponding coverage |
| An optional MinMax or coarse-filtering component is missing | Skip that pruning step, retain candidates, and continue exact local filtering |
| The snapshot, source file identity, schema, or quantization parameters are incompatible | Disable the affected index and scan the snapshot already pinned by the request |
| The major version, a required feature, or a required component version is unknown | Do not use that index; choose an available scan path |
| index-meta.json is missing or invalid, or its coverage validation fails | Do not use that index; run a full scan if the request snapshot can be pinned independently, otherwise return an explicit error |
| The NVMe cache is corrupt or its Payload CRC fails | Discard the cache entry, fetch from the source, and validate again; if the source data is still invalid, handle it as source index corruption |
| A valid Chunk exceeds the cache policy limit or is rejected from disk cache | Bypass the cache and read within executor resource limits; do not treat it as index corruption |
| The remote .tidx is missing, corrupt, or truncated | Return an explicit error, or discard index candidates already produced for that coverage and fully scan the corresponding source file set |
| Conditional publication of index-meta.json fails | Retain the current published generation without a blind overwrite; recheck configuration, snapshot, and coverage before deciding whether to retry |
| Source Parquet cannot be read or delete semantics are unsupported | Return an explicit error, not a successful empty result |

Failure fallback must preserve complete coverage without double counting. It
cannot ignore a bad Chunk and continue returning partial results. All reads and
fallbacks retain the query's pinned meta and request snapshot; error handling
must not substitute part of a new generation. Record cache hits, source fetches,
validation failures, disk cache rejections, and scan
fallbacks as separate metrics so that performance degradation remains visible.

### 10.2 Read validation

Complete the external-length and identity checks during opening under section
3.5. Every complete Section or Chunk read independently has its own CRC. After
CRC validation, still perform these structural and semantic checks:

- Use checked arithmetic for all lengths, offsets, multiplications, and
  align_up calculations. Validate allowed alignment_log2 values before
  computing alignment. Bound reads by the externally known object length,
  rather than trusting the file's self-reported length.
- Occupied Section and Chunk ranges [offset, offset + stored_len) must not
  extend into the Prefix or Footer or overlap one another. Subsections stay
  within the valid Payload and do not cover the Header, directory, or other
  subsections.
- Fixed header and directory entry lengths and versions are correct. IDs are
  unique, required components exist, and counts match the actual content.
  Fields repeated in ChunkHeader and ChunkDirectory must agree.
- Row ranges within each cluster are complete and nonoverlapping. Bitmap IDs
  are below row_count, and array lengths agree with dimensions, row counts, and
  codecs. Unused bits in the last code byte, reserved bytes, and padding comply
  with the format.
- field_id, term_id, cluster_id, file_id, and locator row numbers fall within
  their valid ranges in the corresponding segment. Quantization parameters,
  contexts, and coverage relationships satisfy their respective constraints.

Readers enforce configurable resource limits and validate dimensions and
lengths before allocating memory. A valid format does not justify unbounded
allocation beyond executor resource budgets; use an available scan fallback or
return an explicit resource error.

### 10.3 Correctness acceptance

Format and semantic acceptance must cover:

- Fixed structure lengths and offsets, older and newer versions, endianness,
  CRCs, truncation, overflow, overlapping ranges, unknown required and optional
  components, and mismatches in external lengths and identities.
- != within a cluster containing red/blue, terms absent from dictionaries,
  all-NULL data, NaN, positive and negative zero, positive and negative infinity,
  large integers, typed constants, and compound NOT/AND/OR, with row-for-row
  agreement with existing scan filtering.
- Multiple Chunks per cluster, empty clusters, tails shorter than one Tile,
  dimensions not divisible by 8, locator physical row numbers and position
  deletes, rebuilding for the same snapshot, snapshot changes, partial coverage,
  and fallback scans after failures.
- Initial conditional creation of index meta, update CAS conflicts, atomic
  switching of complete generations, and object retention while in-flight
  queries or cached meta still reference an old generation. Fallback scans
  after failures must not mix old and new generations.
- Restoring the same quantization context per cluster; L2/IP factor semantics,
  cosine fallback, zero residuals, and extreme numeric values.
- Score overflows in filtered-out rows of a dense tile must not affect matching
  rows or whether the query succeeds.
- Separate each segment's candidate_limit from output k, rerank before merging
  across segments and with supplemental scans, and ensure missed rows outside
  the approximate candidate set are not described as exact results.
- Memory hits, NVMe hits, source fetches, concurrent deduplication for the same
  key, range merging, cache identity isolation, and consistent results after
  discarding the cache.

### 10.4 Performance acceptance

Performance benchmarks compare whole clusters with 64/128/256 KiB Chunks,
different Compute Tiles, sparse and dense filters, and different nprobe and
candidate_limit values. Measure cold starts and prewarmed queries separately.
Record p50/p95/p99, candidate recall, rows actually scanned, S3 request counts
and bytes, actual NVMe read and write volume, cache hit rates, padding ratios,
copied bytes, and CPU time.

Before measuring on datasets and hardware, do not describe a fixed Chunk or
Tile size, unaligned loads, or an FMA path as the highest-performance
configuration, or promise to score an entire batch in one cycle.
