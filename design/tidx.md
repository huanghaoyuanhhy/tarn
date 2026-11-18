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
and verified with fixed-format test fixtures. Phase 1 of the
[index build plan](index-build.md) (§15) implemented the pure-vector slice of
this format in [tarn-index](../crates/tarn-index/README.md): the tail anchors
(§3), the pure-vector chunk layout (§4), `VectorConfig`, `FileManifest`,
`ClusterDirectory` and `ChunkDirectory` (§6.4, §5, §8), a streaming segment
writer and a fully validating reader, pinned by committed fixed-format
fixtures. The scalar sections (§7), the cache integration (§9) remain a
design; the query path landed in 2026-11 (bounded range reads over the shared
validation logic — see the [search design](search.md) §14.3 and
`tarn-index::tidx::bounded`). Format major 2 deletes the per-segment
Centroids/Transform sections — the shared training artifact becomes the sole
authority for centroids and rotation — renumbers the section kinds densely,
and gives every chunk an SQ8 refine extent (§6.5, §8.2). No TIDX files were
ever deployed, so there is nothing to migrate.

## 1 Core design principles and specification boundaries

### 1.1 Core boundaries

| Dimension | Decisions and constraints |
| --- | --- |
| File lookup | Self-describing tail: 16 B Prefix, 64 B Trailer, root entry point in the Footer |
| Immutability | No in-place changes to published .tidx files; snapshot changes, compaction, retraining, or layout changes receive a new index_generation and object key |
| Publication entry point | An independent index meta JSON atomically switches the complete index generation through CAS |
| Read and cache unit | Chunk is the I/O, CRC32C, and Foyer data-cache unit; a nonempty Cluster may contain multiple Chunks |
| Cluster ownership | Each nonempty global cluster belongs wholly to one segment; a segment may contain several complete clusters |
| Alignment | Chunk absolute offsets align to 4 KiB; hot arrays align to 64 B relative to the Chunk start; each chunk's SQ8 refine extent starts on its own 4 KiB boundary; memory-base alignment is guaranteed separately |
| Scalar filter semantics | Preserve the query layer's three-valued logic; exact support for =, !=, and AND/OR/NOT, retaining NULL and NaN masks |
| Unsupported predicates | Discard this request's ANN candidates and scan its complete pinned snapshot; evaluate the complete predicate before Top-K |
| Vector quantization | RaBitQ 1-bit, two f32 factors b and m per vector, SoA within each chunk; a second per-chunk SQ8 refine extent (one signed 8-bit residual code per dimension plus a per-vector scale) rescores candidates against the dequantized reconstruction |
| Correctness | Exact scalar filtering; cluster-level coarse pruning may have false positives; vector Top-K is approximate, and refinement cannot recover candidates that were not retrieved |

Chunk size and compute tile size are separate tuning parameters with explicit
units. The default Chunk payload target is 2 MiB; a 32-vector tile remains an
experimental starting point. Neither is a format constant readers depend on.
Exact global Top-K queries retain the
existing scan path. Execution interfaces follow the [Search design](search.md).

### 1.2 Identity and snapshot coverage

Each build receives a new index_generation, each frozen set of shared training
parameters a training_id, and each .tidx object a segment_id, all 16-byte UUIDv4
values. Retraining or changing row order, quantization parameters, or chunking
requires new artifact identities. A global_cluster_id:u32 identifies a centroid
within training_id. cluster_id, chunk_id, and file_id remain segment-local;
term_id is further scoped to its field. Section 8 maps each global cluster to its
owning segment and local cluster ID.

All scan tasks use the same frozen centroids, rotation, metric, preprocessing,
and assignment rules. Each searchable source row is assigned to exactly one
global cluster. Source Parquet files determine scan-task and whole-file eligibility
boundaries. Before encoding, freeze K global clusters and S logical segment
partitions, with 1 <= S <= K. Cluster c belongs to segment_ordinal = floor(c*S/K).
The ordinal identifies a partition, while segment_id identifies its immutable
output object. A cluster must never span segments, even at a Chunk boundary.
Static assignment balances centroid counts, not rows or bytes. The segment byte
target is only a planning estimate: an oversized cluster stays with the other
clusters assigned to its partition, streaming through bounded Chunks. No later
bin packing moves clusters between partitions. Bounded external merging, spill,
and backpressure limit the working set, not the segment's total size. No source
row is copied into multiple clusters or segments.

Index meta records the generation-wide indexed_files and scan_files sets. These
sets are disjoint and together equal the pinned snapshot's complete data-file set.
Every searchable row of an indexed file occurs exactly once across all segments.
The builder applies the target snapshot's position deletes; locators retain
original physical row numbers. NULL vectors follow the scan path's existing
exclusion semantics. Counting rows alone cannot prove uniqueness or completeness.

A segment records referenced_files, which may overlap other segments' references.
These are file references, not claims of complete file coverage. A source file's
rows may be spread across many segments, while every individual row still occurs
once. Files with no searchable rows may be in indexed_files without a segment
reference. A file that cannot be encoded correctly, or whose complete contribution
cannot be proven, enters scan_files in its entirety. Its provisional records must
be withdrawn before final merging; silently dropping rows is forbidden.
Unreadable/corrupt source data and unsupported delete semantics retain explicit
errors, including equality deletes and v3 deletion vectors currently rejected by
the Iceberg reader.

The authoritative binding in index meta contains source_name, source_revision,
mount_path, and mount_revision captured by the build, as well as source and table
identities, table format, snapshot, schema, field IDs/types, coverage rules, and
applied delete semantics. The four configuration fields must match the Source and
Mount freshly resolved and pinned for the request. Configuration revisions are
not physical data identities: unchanged revisions do not replace snapshot, schema,
or file-identity validation. Iceberg snapshot IDs are i64; other formats use typed
versions. The first version does not reuse segments across snapshots; a mismatch
scans the request snapshot rather than applying old locators to files rewritten
by compaction.

Any actual Source or Mount revision change, including credentials or cache policy,
invalidates a build using the old binding and makes its published index ineligible
for newly resolved configurations. A no-op PUT preserves the revision; deletion
and recreation do not. No historical Source/Mount records or MVCC are required.
Queries already pinned to the old configuration may finish with their pinned view.

Object size is not a content identity. Iceberg relies on immutable files and
snapshot binding; plain Parquet requires immutable keys or verifiable object
versions. Overwriting a path invalidates its old index. On required-artifact or
filter-capability failure, the first version abandons the whole request's ANN
path and scans the pinned snapshot (§10). A failed segment's referenced files
cannot be scanned independently while retaining their candidates from other
segments.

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

Each logical index publishes through an **immutable meta version chain**: one
complete index-meta JSON snapshot per version, committed by atomically creating
the next version object (the same protocol the catalog runs per tenant; version
object names are `u64::MAX - version` in Lance V2 naming, so the first key of an
ascending listing is the head). The `index_id` comes from the write-once identity
minted by the system at the Mount's first creation (`MountEntity.index_id`, a
UUIDv7; delete-and-recreate mints a new one). The publication prefix in
Tarn-owned storage is
`_tarn/v1/tenants/<tenant>/indexes/<index_id>/meta/versions/`, and the keys are
derived through the shared helpers in `tarn-index::meta` — no index reference is
added to the Mount. Publication switches generations by committing the chain's
next version, leaving the captured Mount revision unchanged; a delete-and-recreate
takes a new `index_id` and its own chain. An incomplete segment list from an
in-progress build must not be published as currently queryable state. (The early
"stable index-meta.json + overwrite CAS" layout description is stale; both the
build-side `tarn-index-build::publish` and the query side implement the version
chain.)

| Information | Authoritative location | Reason |
| --- | --- | --- |
| index_id, current index_generation, and published segment list | index meta JSON | Describe the entire generation's publication state and switch it atomically |
| Source, table, snapshot, schema, delete semantics, complete coverage, and supplemental scan set | index meta JSON | Query planning and visibility are generation-wide contracts |
| Shared training descriptor and inline cluster_routing | index meta JSON | Bind frozen parameters and the deterministic cluster-to-partition mapping |
| segment_ordinal, segment_id, object key, byte length, referenced_files, and optional footer-range hint | index meta JSON | Map each nonempty partition to its immutable object and validate local file references |
| Logical configuration such as vector field, metric, dimension, and scalar index fields | index meta JSON | Describe the logical index the user requested |
| Current file's index_generation and segment_id | .tidx Footer, also registered in JSON | Verify that the expected object was loaded and constrain cache identity |
| Physical VectorConfig and codec/layout | .tidx | Decoding a segment requires its actual build parameters; centroids and rotation are not among them (see below) |
| Local mapping from file_id to file identity/path, dictionaries, cluster and chunk directories, and CRCs | .tidx | Make file-local IDs and byte interpretation self-describing |

The JSON logical configuration must agree with repeated field IDs, metric,
dimension, and preprocessing rules in .tidx. JSON cannot override physical decoding
parameters. The immutable training artifact — referenced by
VectorConfig.training_id and by the published meta's training descriptor — is
the sole authority for the global centroid table C[K,D] and the rotation
R[D,D]: since format major 2 the .tidx carries no centroid or rotation bytes.
A segment decodes against the training rows its cluster interval selects,
bound by training_id, so the parameters it needs are still frozen and
recoverable. Scalar dictionaries and file_id numbering remain local to each
segment. FileManifest's source-file set and identities must equal that
segment's referenced_files; every reference belongs to indexed_files.
References may overlap between segments without duplicating rows.

The training descriptor contains version, object_key, file_len, crc32c, and
training_id. crc32c is eight hexadecimal digits over the complete artifact bytes.
The versioned payload repeats index_generation and training_id, checked against
meta before use. The training payload includes
the logical vector configuration, assignment/numeric conventions, global centroid
count, actual centroid values, and rotation (§6.4). The inline cluster_routing
contract is defined in §8.4; there is no separate routing artifact. Bounds and
resource limits apply before parsing either metadata or the training artifact.
CRC is an integrity check, not its identity. Versioned byte encodings and fixtures
must be fixed with their first writer/reader implementation.

Index meta holds generation-wide bindings. An isolated .tidx can be checked and
decoded, but table queries also validate the external source binding, shared
training parameters, route, and coverage. The record itself is written by the
index build's publication stage (`tarn-index-build::meta`, `meta_version` 1:
the layout below, with `u64` lengths and the snapshot id as decimal strings,
deterministic bytes, and the segment descriptors' footer hints taken from the
validated trailers); the query side that consumes it is the remaining ANN
integration (§15 phase 3), so these descriptors still are not a claim of
existing reader support beyond what the build validates.

The logical JSON structure is shown below. Strings in angle brackets are example
placeholders:

~~~json
{
  "meta_version": 1,
  "index_id": "<mount path key component>",
  "index_generation": "<uuid>",
  "binding": {
    "source_name": "<source name>",
    "source_revision": "<source revision>",
    "mount_path": "<mount path>",
    "mount_revision": "<mount revision>",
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
  "training": {
    "training_id": "<uuid>",
    "version": 1,
    "object_key": "<immutable training artifact key>",
    "file_len": "<decimal u64>",
    "crc32c": "<8 hex digits>"
  },
  "cluster_routing": {
    "version": 1,
    "strategy": "RANGE_UNIFORM",
    "num_clusters": 4096,
    "num_segments": 1,
    "empty_segment_ordinals": []
  },
  "indexed_files": [
    {
      "uri": "<source file URI>",
      "object_identity": "<immutable identity>",
      "indexed_row_count": "<decimal u64>"
    }
  ],
  "segments": [
    {
      "segment_ordinal": 0,
      "segment_id": "<uuid>",
      "object_key": "<immutable object key>",
      "file_len": "<decimal u64>",
      "footer_offset": "<decimal u64>",
      "footer_len": "<decimal u64>",
      "referenced_files": [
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
loss through JSON consumers that support only exact 53-bit integers. indexed_files,
scan_files, and referenced_files use the same source-file identity records. Each
indexed_files entry additionally records indexed_row_count as a decimal u64: the
number of searchable rows actually encoded after delete and NULL handling.
Referenced files do not repeat that whole-file count.
meta_version defines the JSON schema; an unknown version disables this index path.
A generation with no indexed searchable rows has segments = [], training = null,
and cluster_routing = null; its file coverage remains explicit and queries perform
only the declared supplemental scan. Nonempty generations require the training
descriptor and inline routing. segments lists only nonempty partitions; their
unique ordinals and empty_segment_ordinals must form a disjoint partition of [0,S).

The JSON may be CAS-updated only after every referenced training and segment
artifact has been written and validated and inline routing has passed validation;
a zero-row generation follows
the null-artifact rule above. Each query reads and pins one complete JSON
record to determine all segments and the supplemental scan set. The CAS expected
version comes from the
storage service's ETag or an equivalent conditional-write token; JSON fields cannot
replace conditional writes. Publication, conflicts, and retention of old
generations are described in section 9.4.

### 1.5 Parameterized planning and payload budgets

D is the nonzero vector dimension, B = 1 is the first-version bit width, K is the
global centroid count, and S is the frozen logical partition count. Readers obtain
actual values from validated metadata, never from compile-time profile constants.

~~~text
code_len(D) = ceil(D*B/8) = ceil(D/8)
refine_code_len(D) = D                        // SQ8 refine plane, §6.5
row_base_bytes(D) = code_len(D) + refine_code_len(D) + 4 + 4 + 4 + 8
K_recommended = clamp(next_power_of_two(ceil(4*sqrt(N_plan))), 256, 16384)
K = min(K_recommended, floor_power_of_two(N_sample_accepted))
S = clamp(ceil(N_plan*row_base_bytes(D)/T_seg), 1, min(S_max,K))
~~~

N_plan is a metadata-derived planning estimate, not an exact count of encodable
visible vectors. Deletes, NULLs, and later whole-file fallback can change the final
count. These formulas are the default builder heuristic for positive planning
input and accepted sample counts, subject to trainer constraints. Small samples
can reduce K below 256 while preserving a power of two. Readers do not require
powers of two for other supported explicit configurations; they validate actual K
and routing. Freeze actual K and S before encoding. Empty inputs/samples require
the handling in the build design; never evaluate log2(0) or invent centroids.
T_seg is typically 256–512 MiB, while the Chunk payload target is tunable,
typically 512 KiB–2 MiB. Neither is a
physical size guarantee. The centroid table costs K*D*4 bytes; a K cap does not
guarantee that it fits a particular processor's cache.

For a Chunk of n rows, field f with t_f stored term postings costs
(t_f+2)*ceil(n/8) bitmap bytes, including its fixed NULL and NaN masks, before
directories, dictionary storage, and padding. Thus one scalar field does not
generally cost 1/8 byte per row. An 8192-row unique-value field needs 8 MiB for
postings alone. Estimate row capacity from row_base_bytes plus measured scalar
costs, then cut Chunks by actual complete payload size, accounting for headers,
directories, masks, all arrays, and internal alignment. Segment budgets also
include dictionaries and shared metadata. High-cardinality fields may explicitly
disable their index capability under §7.4; never truncate complete coverage.
stored_len = align_up(payload_len,4096); trailing padding is outside the CRC and
cache value. All arithmetic is checked, and working sets remain bounded.

## 2 Overall physical file layout

The builder sequentially writes Data Chunks, Metadata Sections, and the Footer,
then the fixed Trailer, without rewriting the beginning of the file. Given
file_len, a single read of the final min(file_len, 64 KiB) retrieves the complete
root directory. The shared training artifact's centroid table, dictionaries, and
large directories are still loaded separately through their references.

~~~text
offset 0
Prefix 16 B                           TIDX + version
Zero Padding                          To the first Chunk's 4 KiB boundary
Data Chunks Region                    Each Chunk starts independently aligned
  Cluster 0 / Chunk 0                  coarse payload + refine extent + padding
  Cluster 0 / Chunk 1                  coarse payload + refine extent + padding
  Cluster 1 / Chunk ...
Metadata Sections Region              Independent addressing and checksums
  VectorConfig             kind=1     Dimension, metric, quantization config
  FileManifest             kind=2     Segment-local file_id → Parquet path
  ClusterDirectory         kind=3     Cluster → Chunks
  ChunkDirectory           kind=4     Chunk → offsets / lengths / CRCs (v2)
  ScalarFieldDir           kind=5     Reserved, not written
  ScalarDicts              kind=6     Reserved, not written
  ClusterEquality          kind=7     Reserved, optional coarse pruning
  ClusterMinMax            kind=8     Reserved, optional
  ChunkMinMax              kind=9     Reserved, optional
  ScalarValues             kind=10    Reserved future exact-filtering component
Footer                                64 B header + SectionEntry[N]
Trailer 64 B                          Footer range, CRC, final TIDX
EOF
~~~

The diagram shows the recommended physical order. Readers use directories to
locate data and do not depend on metadata section order. The Footer is the entry
point to the current .tidx file's complete byte directory; large tables reside in
independent sections. All metadata sections use 8 B alignment, and the Footer
start is also aligned to 8 B; the former 64 B hot-section alignment existed only
for the deleted Centroids/Transform sections. Chunk-internal hot subsections
keep their 64 B alignment (§4).

File-level section and chunk directories use absolute file offsets. Chunk
subsection directories use offsets relative to the Chunk start. Each component
explicitly defines the offset base for its other nested directories. “Global
metadata” means shared within one segment file. Global cluster IDs are explicit
bindings to training_id; local directory indices are not shared across segments.

## 3 Two-anchor tail protocol

### 3.1 Trailer binary specification

The Trailer occupies exactly the final 64 bytes of the file. The normal opening
path reads a tail window, parses the Trailer at the end of that window, and
validates the Footer. A strategy that reads only the final 64 B usually requires a
second request for the Footer and must not be described as retrieving the root
directory in one tail read.

| Offset | Field | Type | Description |
| ---: | --- | --- | --- |
| 0 | format_major | u16 | 2 in this version; major 1 was never published |
| 2 | format_minor | u16 | 0 in this version |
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
| 14 | alignment_log2 | u8 | Only 3 (8 B) in this version; the 64 B value belonged to the deleted Centroids/Transform sections |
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

The first version allows at most one section per kind, and the kind codes are
dense: `ALL[i].code() == i + 1`, from VectorConfig = 1 through ScalarValues = 10.
VectorConfig, FileManifest,
ClusterDirectory, and ChunkDirectory are
required. ScalarFieldDir and ScalarDicts are also required when scalar indexing is
declared. ClusterEquality provides optional coarse pruning. Kinds 5 through 10
carry the numbering above but are not written in this release: the scalar
sections and coarse-pruning components remain design-only, and ClusterMinMax,
ChunkMinMax, and ScalarValues are reserved outright. Future use follows the
corresponding version and capability declarations.

Format major 2 renumbered these codes after deleting the per-segment
Centroids/Transform sections. Without the bump, an old file's kind-3 section
(the old Centroids) would silently decode as the new ClusterDirectory; the
major version makes that epoch loud, and major-1 files are rejected at the
envelope.

### 3.4 Prefix binary specification

| Offset | Field | Type | Description |
| ---: | --- | --- | --- |
| 0 | magic | u8[4] | ASCII TIDX |
| 4 | format_major | u16 | 2 in this version; major 1 was never published |
| 6 | format_minor | u16 | 0 in this version |
| 8 | prefix_len | u32 | Fixed at 16 |
| 12 | reserved | u32 | Written as zero |

The Prefix identifies the format. The normal tail-read path does not issue an
additional request for it. Full-file validation checks that its version matches
the Trailer. An unknown major version is an envelope-level rejection: files
written under major 1 are never reinterpreted under the new kind numbering.
Internal components are identified by kind and version.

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

The occupied ranges [offset, offset + stored_len) of Sections, the coarse
payloads of Chunks, and each Chunk's SQ8 refine extent (§8.2) must lie after
the Prefix and before the Footer, without overlapping one another. Validate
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
  loading the entire cluster at once; all its Chunks stay in the same segment.
- Fit the cache: the writer's maximum Chunk size should fit the deployed Foyer
  per-entry budget, including key and encoding overhead. A reader may bypass the
  cache for a valid Chunk that exceeds its local cache policy. Rejection from the
  disk cache does not imply index corruption.
- Isolate cache corruption: each payload has its own CRC32C. If an NVMe cache entry
  is corrupt, discard and refetch only that Chunk. Errors or complete scan fallback
  for a corrupt source .tidx are covered in section 10.
- Enable chunk pruning: the reserved ChunkMinMax component can reject an entire
  Chunk before an object-storage GET is issued.

A valid payload target of 2 MiB (2,097,152 bytes) is the default, not a format
constant. Compare 1, 2, and 4 MiB chunks with whole-cluster reads in benchmarks.
The target includes the header, subsection directory, local scalar index, codes,
both factors, locators, and internal padding, excluding trailing alignment
padding and the separate SQ8 refine extent, which is budgeted by its own derived
length (§8.2).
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

Since format major 2 each chunk also carries a second extent outside
`payload_len`: the SQ8 refine block (§6.5, §8.2). It is not a subsection and has
no directory entry; its absolute offset and CRC32C live in the v2
ChunkDirectoryEntry, its length derives from row_count and dimension, and its
trailing 4 KiB padding sits outside its CRC. The chunk's cached value remains
the valid coarse payload; the refine block is addressed and fetched as its own
range.

### 4.3 ChunkHeader Structure

ChunkHeader is fixed at 64 bytes.

| Offset | Field | Type | Description |
| ---: | --- | --- | --- |
| 0 | chunk_id | u32 | Chunk ID allocated consecutively within the current segment |
| 4 | cluster_id | u32 | Owning segment-local cluster ID |
| 8 | row_count | u32 | Number of vectors N in the chunk; must be greater than 0 |
| 12 | subsection_count | u16 | Number of subsections; 5 when the local scalar index is present without extensions |
| 14 | header_version | u16 | 1 in the first version |
| 16 | cluster_row_start | u64 | First-row offset within the complete owning cluster |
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
complete cluster is cluster_row_start + local_id. It must not be used directly
as an index into a chunk-local array.

1. **LocalScalarIndex.** Stores local postings for indexed fields in this chunk,
   plus each field's null_bitmap and nan_bitmap. Every bitmap uses the versioned
   PLAIN_DENSE_LSB codec and occupies exactly ceil(N/8) bytes, including an empty
   mask. Bit local_id%8 in byte floor(local_id/8) identifies a matching row;
   unused high bits of the last byte are zero. Field and posting directories
   record each bitmap's offset and length. Complete coverage, absent terms, and
   three-valued logic are specified in section 7.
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
- The chunk's SQ8 refine extent (§8.2) is 4 KiB aligned, starts at or after the
  coarse span's end, holds exactly row_count × (D + 4) bytes in codes-then-factors
  SoA order, and passes its own CRC32C; its occupied span takes part in the
  file-level disjointness checks.

Implementations follow the endianness and byte-encoding rules in section 1.3.
Unvalidated bytes must not be directly reinterpreted as Rust structures or numeric
slices. Read resource limits and failure fallback follow section 10.

## 5 FileManifest Versus Chunk Locators

FileManifest is shared within one .tidx file; it is not the generation-wide
coverage manifest. It resolves file identity, while Locators identify each
vector's physical row. Their responsibilities are:

| Property | FileManifest | Chunk Locators |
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
for that segment's file_id. The same source file may appear in several local
FileManifests; each describes references from its own segment, not full file
coverage. Generation-wide indexed_files and per-row uniqueness govern coverage.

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
c_rot = C[global_cluster_id]    // from the shared training artifact (§6.4)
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
target distance or inner product. Centroids are already stored in the rotated
space; the c_rot taken from the training artifact must not be multiplied by R
again. Factors, query norms,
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
locators; the chunk's SQ8 refine extent is a separate bounded range (§8.2).
Factors are used once per candidate score, not repeatedly loaded inside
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
| training_id | UUIDv4 of the generation's frozen shared training parameters |
| vector_field_id, dimension | Stable field ID and nonzero original dimension |
| metric, normalization, zero_vector_policy | Metric and preprocessing rules |
| quantizer_kind, quantizer_version | Quantization algorithm and semantic version |
| bits_per_dim | 1 in the first version |
| code_layout, code_layout_version | ROW_MAJOR_LSB in the first version |
| factor_codec | F32_BIAS_MULTIPLIER_SOA in the first version |
| locator_codec | FILE_U32_ROW_U32 in the first version |
| refine_encoding | 1 = Sq8ResidualScale: the chunk's SQ8 refine extent carries one signed 8-bit residual code per dimension plus a per-vector scale; 0 is invalid |
| transform_kind, transform_version | Rotation representation and application convention |
| global_num_clusters, num_segments, segment_ordinal | Frozen K, S, and this object's logical partition; must match meta |
| num_clusters, total_vectors | u32 assigned cluster count including empty clusters, and u64 segment row count |

These fields describe the file's actual physical representation. Repeated field
IDs, metric, dimension, and preprocessing rules must match the logical configuration
in the pinned index meta; local parameters cannot override the external source
binding. In particular, the local metric must remain present because b has
different meanings for L2 and IP.

Centroids are not stored in the segment. Format major 2 deleted the kind=3
Centroids section: the shared training artifact named by training_id is the
sole authority for the c_rot values used during construction. A segment's local
cluster_id j decodes against training row start(j) + j (§8.4), including empty
clusters, so the effective table has shape [num_clusters, dimension] with
num_clusters = end(j)-start(j), never the generation's K. ClusterDirectory maps
each local row to its
global_cluster_id. Independently retraining a segment is forbidden. The full global
table is in the shared training artifact and is used for query cluster selection
and per-cluster context restore; a segment reads its interval slice of that one
table. A full
4096 × 768 f32 table occupies 12 MiB. Centroids must not be reduced to f16 after
encoding; final parameter values are fixed before encoding and reused by queries.

The rotation is likewise not stored in the segment; the kind=4 Transform
section is deleted. The training artifact's row-major f32 matrix R is the sole
authority. Preprocessing P is applied before R, and the numerical
implementation convention for
y[i] = sum_j R[i,j]*v[j] is fixed by the shared kernels in `tarn-index`. A seed
alone is insufficient to recover the same transform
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

Phase 1 froze `VectorConfig` (kind=1, version=1) as a fixed 72-byte
little-endian layout:

~~~text
  0  training_id u8[16]
 16  vector_field_id i32
 20  dimension u32
 24  metric u8                     // 0=SquaredL2 1=InnerProduct
 25  normalization u8              // 0=none 1=unit_l2
 26  zero_vector_policy u8         // 0=RAW_SCAN_FALLBACK
 27  quantizer_kind u8             // 0=RaBitQ 1-bit
 28  quantizer_version u16         // 1
 30  code_layout u8                // 0=ROW_MAJOR_LSB
 31  bits_per_dim u8               // 1
 32  code_layout_version u16       // 1
 34  factor_codec u16              // 0=F32_BIAS_MULTIPLIER_SOA
 36  locator_codec u16             // 0=FILE_U32_ROW_U32
 38  transform_kind u8             // 0=IDENTITY 1=DENSE_F32_ROW_MAJOR
 39  refine_encoding u8            // 1=Sq8ResidualScale; 0 is invalid
 40  transform_version u16         // 1
 42  reserved_1 u16 = 0
 44  global_num_clusters u32
 48  num_segments u32
 52  segment_ordinal u32
 56  num_clusters u32              // local count = end(j)-start(j)
 60  reserved_2 u32 = 0
 64  total_vectors u64
~~~

`FileManifest` (kind=2, version=1) froze as `file_count u32`,
`reserved u32=0`, then one entry per file: `uri_len u32` + UTF-8 bytes,
`object_identity_len u32` + UTF-8 bytes, `byte_len u64`,
`physical_row_count u64`, `sequence_number i64`. A `ClusterDirectory`
entry is `global_cluster_id u32`, `first_chunk_id u32`, `chunk_count u32`,
`reserved u32=0`, `vector_count u64` (24 B, section 8.1); directory
sections open with `count u32` + `reserved u32=0`. `ChunkDirectory`
entries moved to version 2 (section 8.2): the former 12 reserved bytes now
hold `refine_offset` and `refine_crc32c` for the SQ8 refine extent. The
`tarn-index` fixed-format fixtures pin all of these layouts.

### 6.5 The SQ8 refine plane

Beyond the 1-bit code and the two factors b and m, every encoded vector
carries an SQ8 refine row: one signed 8-bit code per dimension of the rotated
residual r = x_rot − c_rot (two's-complement bytes) plus one f32 scale
s = max|residual_d| / 127. The maximum-magnitude dimension quantizes to
exactly ±127 by construction, so no clamping ever fires. A zero residual
degrades to a sentinel: s = 0 with all-zero code bytes, agreeing with the
coarse zero-residual multiplier m = 0.

The format does not store Σq8². The query side derives it from the code bytes
in f64 at scoring time; a stored s²·Σq8² factor could underflow f32 at
subnormal scales, so no second refine factor exists.

The refine stage scores the exact metric against the dequantized
reconstruction x̂ = c + s·q8. For squared L2, ‖r̂‖² + ‖u‖² − 2·s·⟨q8, u⟩ is
that true squared distance; for IP and cosine it is ⟨q_rot, c_rot⟩ +
s·(⟨q8, u⟩ + ⟨q8, c_rot⟩). Ranking noise is therefore only ‖x̂ − x‖: the
returned ANN score is an estimate of the true metric, not an exact f32
distance to the source vector. The coarse 1-bit scores remain
candidate-generation-only estimates and are never returned. The refine stage
re-scores the retained candidate pool (§9.2 step 7); the on-disk layout of the
per-chunk refine extent is specified in §8.2.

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
within the chunk is still required. Each local cluster ID identifies a complete
global cluster owned by this segment, so a complete presence bitmap can exclude
that whole cluster for an equality predicate. The first version loads this
segment-local metadata after global cluster selection and routing; it is not a
separate global preselection summary.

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
overlap its field or posting directories or another bitmap. Every bitmap uses
PLAIN_DENSE_LSB with an explicit codec/version and length exactly ceil(row_count/8).
Bit local_id%8 in byte floor(local_id/8) represents the row; unused high bits in
the last byte are zero. Empty NULL/NaN masks and stored empty postings retain this
fixed length and contain zeros; zero-length encodings are invalid. A complete
posting directory may omit an absent term, which represents the empty set without
storing a bitmap. Readers can locate each bitmap directly and evaluate bounded
bit operations without Roaring decoding. NOT and other complements mask off bits
outside [0,row_count); SIMD tails must not read beyond the bitmap. This codec
change applies only to LocalScalarIndex. ClusterEquality keeps its independently
versioned cluster-domain bitmap codec.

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
under §§3.5 and 10, discard this request's ANN candidates, and scan the complete
pinned snapshot with the full predicate.
The index covers only configured fields. High-cardinality dictionaries must not
be truncated while still claiming complete coverage; index support for that
field may instead be disabled. Memory residency for dictionaries and directories
is subject to a budget.

### 7.5 MinMax Extension Contract

MinMax uses separate optional components. The first version only reserves their
types; it does not write empty placeholder tables:

| Component | Statistics Scope | Purpose |
| --- | --- | --- |
| ClusterMinMax, section kind=8 | field_id, local cluster_id | Prune a complete routed cluster |
| ChunkMinMax, section kind=9 | field_id, chunk_id | Prune before reading chunks |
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
its postings, or read optional ScalarValues (section kind=10, local subsection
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

ClusterDirectory (kind=3) is indexed by consecutive segment-local cluster_id:u32
values. It contains every cluster in the partition's assigned interval, including
empty clusters. Each entry represents one complete global cluster and records:

- global_cluster_id:u32, the centroid index in the frozen training artifact.
- first_chunk_id:u32, the first ChunkDir entry belonging to this cluster.
- chunk_count:u32, its number of consecutive Chunks.
- vector_count:u64, the complete global cluster's number of vectors.

Each nonempty global_cluster_id has exactly one local entry across the entire
generation. chunk_id values are consecutive within the segment; Chunks of one
cluster are contiguous. Their cluster_row_start values start at 0 without gaps
and cover the complete cluster. A row's position in the cluster's deterministic
merged order is cluster_row_start + local_id; this reordered position does not
replace the source physical-row locator. Cluster vector counts sum to the
segment's total_vectors. An empty local cluster has vector_count = chunk_count =
first_chunk_id = 0 and emits no Chunk. If the entire partition is empty, no TIDX
is emitted; its ordinal is recorded in meta instead (§8.4).

### 8.2 ChunkDirectoryEntry

Each ChunkDir (kind=4) entry is version 2 and exactly 64 bytes:

| Offset | Field | Type | Description |
| ---: | --- | --- | --- |
| 0 | chunk_id | u32 | Chunk ID within the current segment |
| 4 | cluster_id | u32 | Owning cluster ID within the current segment |
| 8 | cluster_row_start | u64 | Row offset within the complete owning cluster |
| 16 | row_count | u32 | Number of vectors in the chunk |
| 20 | chunk_version | u16 | 2; the v1 layout is gone with format major 1 |
| 22 | flags | u16 | 0 in the first version |
| 24 | offset | u64 | Absolute file offset; offset % 4096 == 0 |
| 32 | payload_len | u64 | Effective coarse payload length, excluding the refine extent |
| 40 | stored_len | u64 | Occupied coarse span; align_up(payload_len, 4096) |
| 48 | payload_crc32c | u32 | Effective payload CRC32C |
| 52 | refine_offset | u64 | Absolute offset of the SQ8 refine extent; 4096-aligned, at or after offset + stored_len |
| 60 | refine_crc32c | u32 | CRC32C over the refine extent's derived length |

The coarse block keeps the version-1 fields; the writer places the refine
extent directly after the coarse block's alignment padding, on its own 4 KiB
boundary. The SQ8 refine extent (§6.5) is headerless, and its length is
derived, never stored:

~~~text
refine_region_len = row_count * (D + 4)
~~~

The region holds codes-then-factors SoA over the chunk's rows: first all
row_count signed SQ8 code blocks (one i8 two's-complement byte per dimension,
rows × D bytes), then row_count little-endian f32 refine scales. The CRC covers
exactly the derived length; the trailing padding to 4 KiB is outside it.
Reading payload_len bytes at offset serves exact filtering, coarse scoring, and
row location; refine rescoring (§9.2 step 7) additionally reads the refine
extent as its own bounded range. The extent's occupied span
[refine_offset, refine_offset + align_up(refine_region_len, 4096)) participates
in the same disjointness and footer-bound checks as sections and coarse
payloads (§3.5, §10.2). ChunkDirectory itself
is verified as a metadata section; verification of its referenced chunk payloads
cannot replace directory verification.

### 8.3 Topology and Capacity Validation

Publication validation checks every segment and proves generation-wide source-row
uniqueness and completeness. Query readers validate the pinned meta's file-set
partition and the complete route, then apply the following checks to segment
metadata and payloads as they are loaded, in addition to §3.5. They rely on the
validated immutable generation for the full source-row audit; a query does not
read unselected segments or source rows merely to repeat that audit.

- cluster_id and chunk_id values are unique and in bounds; each chunk_id matches
  its directory index.
- The local FileManifest file set and object identities match the segment's
  referenced_files in index meta. All references belong to indexed_files, whose
  partition with scan_files satisfies §1.2.
- Each local cluster's global_cluster_id is exactly interval_start + cluster_id;
  the segment stores no centroid or rotation bytes, and the frozen values bind
  through the validated training artifact (§6.4). The directory contains the
  complete assigned interval under §8.4; empty entries have the specified zero
  fields. Cross-segment file references may overlap, row records may not.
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
  occupied chunk ranges — each chunk's coarse span and its refine extent (§8.2) —
  do not overlap other chunks, metadata sections, the
  prefix, or the footer/trailer.

The u32 capacities of cluster_id, chunk_id, chunk_count, and file_id, and the u64
capacity of row ranges, must not wrap around. Writers retain the frozen arithmetic
partition assignment. Large clusters remain with all other clusters assigned to
their partition; their Chunks stream within the same object. No repacking changes
cluster ownership after freezing K and S. Working-set budgets
control batching, spill, and backpressure rather than impose a segment-size cap.
Actual format representability or storage-backend failures must be reported
explicitly, never worked around by splitting a cluster. Source-file boundaries
do not determine segment boundaries. The existing
FILE_U32_ROW_U32 codec still sends a source file with more than 2^32 physical rows
to the whole-file scan set; moving its rows to several segments cannot widen its
physical row offsets.

### 8.4 Generation-wide static cluster routing

Index meta embeds cluster_routing with version = 1, strategy = RANGE_UNIFORM,
num_clusters = K, num_segments = S, and empty_segment_ordinals. K must match
training and 1 <= S <= K. K and S are frozen before Map encoding and do not change
with skew or whole-file fallback. Unknown routing versions/strategies disable the
index path. There is no independent cluster-routing object.

~~~text
segment_ordinal(c) = floor(c*S/K), 0 <= c < K
start(j) = ceil(j*K/S)
end(j) = ceil((j+1)*K/S)
cluster_id(c) = c-start(segment_ordinal(c))
~~~

Use checked widened integer arithmetic, including ceiling divisions. Partition j
owns exactly [start(j),end(j)). Its TIDX has num_clusters = end(j)-start(j), and
ClusterDirectory contains this entire interval in order, including
empty clusters. Centroid values are not stored in the segment: readers slice the
shared training artifact's table by [start(j), end(j)) (§6.4). Every nonempty
cluster has positive vector_count and chunk_count;
all its Chunks cover [0,vector_count) contiguously without overlap. Empty local
entries have vector_count = chunk_count = first_chunk_id = 0 and emit no Chunk.

segments lists only partitions with positive total_vectors. Each descriptor binds
a unique segment_ordinal to one unique segment_id UUID, immutable key, length,
and references. The unique, in-range empty_segment_ordinals and listed segment
ordinals form a disjoint, complete partition of [0,S). An empty partition emits no
TIDX. Reject missing or duplicate ordinals, overlap with the empty list, directory
gaps or extra clusters, and assignment mismatches. A wholly zero-row generation
instead uses the null training/routing contract in §1.4.

Publication proves empty partitions have no accepted rows and verifies all
segment counts equal the sum of indexed_files indexed_row_count, alongside the
separate per-row coverage audit. Queries validate the complete inline partition
manifest and check local directories only for objects actually opened (§8.3).

nprobe counts global clusters independently of S or Chunk counts. Compute each
selected cluster's ordinal; skip a declared empty partition without opening an
object. For a nonempty partition, open its object once and inspect the local
directory to discover empty selected clusters; these need no Chunk reads. Search
all Chunks of a selected nonempty cluster unless sound pruning excludes them.
Large clusters or segments do not justify dropping rows.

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
directories, and the shared training artifact's centroid table for caching.
Small dictionaries and
cluster summaries can be prewarmed; load and retain large dictionaries and
FileManifest within their budgets. The SQ8 refine extent is a second range of
its chunk (§8.2); if it is cached at all, cache it under that chunk's identity,
never as part of the payload value. Version 1 may read and validate large tables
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

The [Search design](search.md) §5 owns the rule-based planner; §14 owns ANN
execution and request-level fallback. The default `auto` mode selects `Scan` or
`Ann` from binding and capability checks, without a cost model. Explicit `exact`
mode uses `Scan` without loading index artifacts. An `Ann` plan owns its `scan_files`
supplement for coverage within the same pinned snapshot; there is no separate
`Hybrid` plan or request mode. The pure-vector first implementation sends filtered
queries to `Scan` until complete pre-truncation scalar filtering is available.
The pipeline below describes the ANN path and its later scalar/cache extensions.

1. **Bind the query and pin meta.** Freshly resolve and pin the request's
   Source/Mount records and source snapshot. Bind and validate the request,
   including the complete typed scalar AST, before reading one complete
   index-meta.json. Compare source_name/source_revision and mount_path/mount_revision
   with that request view before trusting any index coverage. Stale catalog cache
   entries must not hide configuration changes. A mismatch disables ANN and scans
   the request's pinned snapshot if independently available; resolution failures
   retain their existing errors. Also verify source/table identities, schema,
   delete semantics, vector configuration, and generation-wide coverage.
   A verified zero-indexed-row generation skips ANN stages 2–6 and executes only
   its declared supplemental scan. For a nonempty generation, a predicate that
   the index cannot evaluate exactly takes the full-snapshot fallback in chapter
   10. Otherwise, read and validate the immutable
   training artifact against its descriptor and identity, and validate the inline
   routing and complete ordinal partition. Do not
   reread current meta to replace any part of the pinned generation.
2. **Select global IVF clusters once.** Apply the metric's preprocessing,
   rotation, and numeric conventions from section 6.1 using the frozen shared
   parameters. Select nprobe global_cluster_id values from the full centroid
   table using the frozen metric-specific selection rule. L2 minimizes squared
   distance, equivalently maximizes 2*dot(q,c)-dot(c,c); maximizing dot(q,c) alone
   is not generally equivalent. IP and cosine use their declared training and
   selection rules. nprobe counts global clusters independently of partition count.
   The first version keeps the planned probe count fixed, even when candidates
   are insufficient. Adaptive probing for selective filters is a later policy
   and cannot guarantee exact global recall. Local ClusterEquality is not a
   global preselection summary.
3. **Route clusters to their owning segments.** Compute each selected cluster's
   ordinal through §8.4, skip declared empty partitions, and group by ordinal.
   Open each remaining TIDX once under §3.5; check UUIDs, lengths, training_id,
   and the arithmetic directory mapping. Skip empty
   selected clusters after checking their local entries.
   Bind typed constants through each segment's own scalar dictionary; never move
   term IDs between segments. Apply available ClusterEquality to complete clusters,
   then locate their Chunks through ClusterDirectory and ChunkDirectory. Future
   local MinMax may prune clusters or Chunks. Every non-pruned selected cluster
   must be searched; a missing cluster location, segment, or required filtering
   component triggers chapter 10 fallback.
4. **Schedule and load.** Obtain Payloads through Foyer. On a miss, fetch from
   the source concurrently within configured bounds. Limit concurrent tasks,
   in-flight bytes, and cache write bandwidth separately. Handle range merging
   separately from single-key deduplication. A bounded merged read for adjacent
   missing Chunks spans [first.offset,last.offset+last.payload_len), including any
   intervening padding and refine extents. Slice, validate, and cache each payload independently;
   trailing alignment padding is not cached.
5. **Validate and apply complete scalar filtering.** Check Payload CRC32C and
   chapter 10 structural constraints. Evaluate the full predicate with chapter 7
   three-valued logic; only final TRUE rows enter the candidate set. Filtering
   precedes candidate Top-K truncation.
6. **Score in batches and maintain candidates.** Use chapter 6 bounded Tiles and
   skip Tiles with no matches. Initially each segment keeps at most candidate_limit
   candidates over all its selected clusters and matching rows. This is a candidate
   budget, not independent segment training. Do not globally truncate by estimated
   scores before rescoring. candidate_limit >= k, normally larger and chosen by
   recall/latency measurements; no multiplier is a format constant. Changing
   the frozen partition count can change this candidate budget's effective recall and must be
   benchmarked. Candidates retain segment, chunk, local_id, the estimated score,
   and their refine row (code and scale, §6.5) captured at heap admission.
7. **Refine-rescore and merge.** Rescore each segment's retained candidates
   against their captured SQ8 refine rows under the owning cluster's prepared
   query (§6.5); the score is the exact metric against the dequantized
   reconstruction, so ranking noise is only ‖x̂−x‖. Merge across segments and
   with the exact scan_files
   results. Fetch IDs and projection fields only for the final k results. On a
   full-snapshot fallback, abandon the ANN execution and all its candidates,
   including any supplemental results that would otherwise be counted a second time.

The ANN path's returned scores are exact only against each candidate's SQ8
reconstruction x̂ (§6.5): they are estimates of the true metric whose ranking
noise is ‖x̂−x‖, not exact f32 distances to the source vectors. The
supplemental scan keeps exact scores. Increasing candidate_limit or
nprobe only changes candidate recall. Rows that never enter the candidate set
may still be missed; rescoring does not turn approximate search into globally
exact Top-K. The existing RaBitQ kernel has no error bound suitable for safe
pruning. An assumption that the estimated error should be small cannot justify
skipping required source-data reads. Exact queries continue to use the existing
scan path.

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
is not index corruption. 2 MiB is the default Chunk payload target,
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
training, sorting, resource allocation, and recovery follow the
[Index build design](index-build.md).

1. The publication target pins source_name/source_revision,
   mount_path/mount_revision, source snapshot, schema, delete visibility, index
   configuration, and complete file coverage. The publication condition is an
   atomic create on the chain's slot: the first publication creates version 1
   (the slot must be empty), and a replacement publication targets the slot
   after the chain head recorded at plan time; the condition is never
   refreshed.
2. Each TIDX object completes its Prefix, Chunks, Metadata Sections, Footer, and
   Trailer and passes validation of counts, coverage, identities, lengths, CRCs,
   and structure. The referenced shared training artifact also finishes uploading
   and validation; zero-row generations omit it under §1.4. Validate inline routing
   and the complete nonempty/empty ordinal partition.
   Validate per-row uniqueness/completeness, the whole-file
   indexed_files/scan_files partition, and unique segment ownership and route
   coverage of all nonempty global clusters.
   Incomplete or unpublished objects do not constitute a queryable index.
3. After all referenced objects are complete and validated, construct the complete
   index-meta.json under section 1.4, including generation-wide bindings, logical
   configuration, the shared training descriptor and inline cluster_routing, the complete segments
   list, indexed_files, and scan_files. Publishing a partial
   list or a building state is forbidden.
4. Before publication, reread both current catalog records and compare their
   names/paths and revisions with the captured binding. A changed revision,
   deletion, or deletion/recreation ends the build as invalidated; do not publish
   a known invalidated plan. A catalog read failure requires retry/error handling,
   not a successful match or proof of invalidation. The same checks apply at build
   phase boundaries and resume; a valid resume retains the original pinned source
   snapshot rather than following its latest snapshot.
5. Conditionally replace the complete JSON using the expected ETag/revision;
   initial publication uses a create-only-if-absent condition. Successful CAS is
   the visibility boundary for the new generation's complete artifact set, not
   proof that its Source/Mount revisions are still current. On a CAS conflict,
   retain the current published generation and end this publication attempt as
   conflict.
   Any new publication plan must recheck configuration, snapshot, and coverage;
   do not refresh the token and continue an automatic overwrite loop.

   Implemented in `tarn-index-build::publish` (2026-11) with the order intent →
   gate → CAS → result: the immutable publish intent binds the candidate's
   length/CRC32C and the original condition before the write; the result record
   lands after a definitive success; an ambiguous CAS reconciles against the
   current meta (candidate bytes confirm success, another generation leaves the
   outcome unprovable, an absent meta is a provable retryable failure under a
   create condition and a dead-token conflict under a replace one), and a
   resume re-attempt that still loses reports unknown — the crash window
   prevents proving the original attempt's history.

Source and Mount checks and index-meta CAS touch separate objects. A configuration
change between the final check and CAS may still allow old meta to be written
late; single-object CAS cannot close that window. The old binding remains in that
meta, so a query resolved against the new configuration rejects it. Cancellation
is observed at checks, not an instantaneous stop of every worker. Atomic JSON
replacement is not a multi-object transaction, so all referenced objects must be
complete beforehand. Old objects may still be protected by retained snapshots or
referenced by in-flight readers or cached old meta; reclamation cannot
rely only on the current meta list. Queries pin one complete meta and perform
fallback scans on the same request snapshot, without mixing old and new index
generations.

## 10 Failure handling matrix and acceptance criteria

### 10.1 Failure handling matrix

| Failure condition | Behavior |
| --- | --- |
| The scalar predicate contains an unindexed field, an unsupported operation, or a missing required component | Discard this request's ANN candidates and scan the complete pinned snapshot with the full predicate |
| An optional MinMax or coarse-filtering component is missing | Skip that pruning step, retain candidates, and continue exact local filtering |
| Source/Mount names, paths, or revisions differ from the request's freshly resolved view; or snapshot, source file identity, schema, or quantization parameters are incompatible | Disable the index and scan the snapshot already pinned independently by the request |
| Request resolution finds a missing Source/Mount or cannot read the catalog | Preserve the resolution error; do not invent a successful scan fallback |
| The major version, a required feature, or a required component version is unknown | Do not use that index; choose an available scan path |
| index-meta.json is missing or invalid, or its coverage validation fails | Do not use that index; run a full scan if the request snapshot can be pinned independently, otherwise return an explicit error |
| The NVMe cache is corrupt or its Payload CRC fails | Discard the cache entry, fetch from the source, and validate again; if the source data is still invalid, handle it as source index corruption |
| A valid Chunk exceeds the cache policy limit or is rejected from disk cache | Bypass the cache and read within executor resource limits; do not treat it as index corruption |
| Required training, inline routing, a selected cluster entry, a chunk's SQ8 refine extent, or remote .tidx is missing, corrupt, truncated, or inconsistent | Discard all candidates from this request's mixed index/scan path and scan the complete pinned snapshot; return an explicit error if that scan is unavailable |
| The chain slot's conditional create fails (someone else committed) | Retain the current published generation without a blind overwrite; recheck configuration, snapshot, and coverage before deciding whether to retry |
| A build check observes a changed Source/Mount revision or a missing/deleted/recreated record | End the build as invalidated; discard its unpublished work from reuse and publication, and reclaim it under the build cleanup rules |
| A build cannot read the current Source/Mount records | Retry or fail the check; do not treat unavailable state as a match or as confirmed invalidation |
| Source Parquet cannot be read or delete semantics are unsupported | Return an explicit error, not a successful empty result |
| The request is cancelled, its deadline expires, or its resource budget is exhausted | Stop execution; do not start a fallback scan |

Failure fallback must preserve complete coverage without double counting. It
cannot ignore a bad Chunk and continue returning partial results. Since a source
file may contribute to healthy and failed segments, scanning only the failed
segment's referenced_files while retaining the other candidates is invalid. The
first version restarts as a complete source scan. A future partial fallback must
exclude each fallback file's contributions across every segment before scanning
that file in full. Stop outstanding ANN and supplemental-scan tasks before the
restart. Reuse the bound query and pinned source view without resolving the catalog
again; elapsed time, I/O and any remaining deadline or resource budget carry over.
All reads and fallbacks retain the query's pinned meta and request snapshot;
error handling must not substitute part of a new generation. Record cache hits,
source fetches, validation failures, disk cache rejections, and scan fallbacks as
separate metrics so that performance degradation remains visible.

### 10.2 Read validation

Complete the external-length and identity checks during opening under section
3.5. Every complete Section or Chunk read independently has its own CRC. After
CRC validation, still perform these structural and semantic checks on loaded
objects. Generation-wide publication audits and lazy query checks have the
separate scopes defined in §8.3:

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
- Shared training version, identity, length, and CRC match meta. Inline routing
  validates the complete ordinal partition; local configuration and directories
  match its arithmetic mapping, including canonical empty entries. The segment
  carries no centroid or rotation bytes; the frozen parameters bind through the
  validated training artifact (§6.4). Each chunk's refine extent matches its
  derived length and CRC, with matching Chunk ranges and
  vector counts for every nonempty cluster.
- field_id, term_id, cluster_id, file_id, and locator row numbers fall within
  their valid ranges in the corresponding segment. Quantization parameters,
  contexts, and coverage relationships satisfy their respective constraints.

Readers enforce configurable resource limits and validate dimensions and
lengths before allocating memory. A valid format does not justify unbounded
allocation beyond executor resource budgets; use an available scan fallback or
return an explicit resource error.

### 10.3 Correctness acceptance

Format and semantic acceptance must cover:

- Source/Mount changes between build phases, at resume, and before publication
  invalidate the old plan, including credentials and cache-policy changes and
  deletion/recreation. No-op PUTs preserve validity. With matching revisions,
  resume retains the original source snapshot and still verifies data identities.
- A change after the final configuration check but before index-meta CAS may
  produce late old meta; a query freshly resolved against new revisions must reject
  it and scan its own pinned snapshot. An in-flight query pinned to old revisions
  may finish. Test that catalog-cache staleness cannot hide changes, and that catalog
  failures neither validate a build nor produce successful partial query results.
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
- Shared training across scan tasks; one source file referenced by several
  segments without duplicate rows; multiple clusters statically assigned to one
  partition, including an oversized cluster that stays with its assigned peers.
  Reject split clusters, duplicate/missing ordinals, incorrect empty declarations,
  directory interval gaps, and inconsistent counts. S <= K, nondivisible K/S,
  empty local clusters with zero fields, and whole empty partitions are covered.
  nprobe counts global clusters. Zero-row generations have null training/routing
  and may retain zero-row indexed files.
- Dense bitmap fixed lengths, LSB ordering, zero tail bits, empty masks, absent
  terms, and high-cardinality sizing; exact filtering and bounded Chunk formation
  remain valid when scalar payloads dominate vector bytes.
- Complete local ClusterEquality can exclude a whole cluster after routing;
  a required-artifact failure after partial candidates triggers a full-snapshot
  restart without duplicate supplemental results.
- Initial conditional creation of index meta, update CAS conflicts, atomic
  switching of complete generations, and object retention while in-flight
  queries or cached meta still reference an old generation. Fallback scans
  after failures must not mix old and new generations.
- Restoring the same quantization context per cluster; L2/IP factor semantics,
  cosine fallback, zero residuals, and extreme numeric values.
- Refine extent alignment, derived length, CRC, and codes-then-factors SoA
  layout; per-vector scales from the rotated residual with the ±127 argmax
  coordinate, the zero-residual sentinel, and the query-side f64 Σq8²;
  refine faults take the full-scan fallback under §10.1.
- Score overflows in filtered-out rows of a dense tile must not affect matching
  rows or whether the query succeeds.
- Separate each segment's candidate_limit from output k, refine-rescore before
  merging across segments and with supplemental scans, and ensure missed rows outside
  the approximate candidate set are not described as exact results.
- Memory hits, NVMe hits, source fetches, concurrent deduplication for the same
  key, range merging, cache identity isolation, and consistent results after
  discarding the cache.

### 10.4 Performance acceptance

Performance benchmarks compare whole clusters with 1/2/4 MiB Chunks,
different Compute Tiles, sparse and dense filters, and different nprobe and
candidate_limit values. Also vary segment size, clusters per segment, Chunks per
cluster, skewed partitions containing oversized clusters, and static S choices
under the same frozen training parameters. Measure
cold starts and prewarmed queries separately.
Record p50/p95/p99, candidate recall, rows actually scanned, S3 request counts
and bytes, actual NVMe read and write volume, cache hit rates, padding ratios,
copied bytes, and CPU time.

Before measuring on datasets and hardware, do not describe a fixed Chunk or
Tile size, unaligned loads, or an FMA path as the highest-performance
configuration, or promise to score an entire batch in one cycle.
