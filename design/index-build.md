# Index Construction Design

[简体中文](index-build.zh-CN.md)

This document defines how Tarn constructs an index generation from a fixed source
snapshot. [TIDX](tidx.md) defines the persistent objects and reader checks;
[Search](search.md) defines the existing scan path and its index integration.
These are design contracts. Phase 1 of §15 is implemented in
`tarn-index`: capacity planning (`N_plan`/`N_indexed`, `K`/`S`),
`RANGE_UNIFORM` routing, immutable identities, the frozen training-artifact
and spill encodings, and the minimal pure-vector TIDX writer/reader with
fixed-format fixtures and the phase-1 feasibility experiment. Phase 2 has
landed four slices in `tarn-index-build` — the durable build plan with the
§4.1 revision gate (plan capture, immutable persistence, load validation,
recovery), the first real execution chain from plan capture to training
completion (budgeted sampling over the pinned snapshot, the deterministic
trainer behind §5/§6, frozen training artifacts plus per-attempt completion
records), the Map stage (§7): the frozen whole-file task assignment, the
one full scan with bounded spill persistence, per-task attempt selection,
and the immutable accepted manifest Reduce consumes, and the Reduce stage
(§8–§10): one bounded merge task per ordinal over the accepted manifest,
streaming immutable TIDX assembly with explicit empty results, the bounded
upload and remote readback, per-ordinal completion records, and the frozen
output list. The single-process Driver advances all of it with revision
gates, cooperative cancellation and record-driven recovery, exposed through
`tarn index-build` / `tarn index-resume`. Stage 4 (2026-11) landed the
generation-wide validation and the version-chain publication: the exact per-row
source identity audit (`audit`), the published index-meta record with the
publish intent/result pair (`meta`), and the atomically-create-the-next-version
publication protocol with its reconciliation rules (`publish`). Stage 5
(2026-11) landed the ANN query integration ([search design](search.md) §14):
the query side discovers and pins the chain head under
`_tarn/v1/tenants/<tenant>/indexes/<index_id>/meta/versions/`, and binding
validation, bounded TIDX range reads, RaBitQ candidates, original-vector
rerank, the supplement merge and request-level fallback all run through the
query crate's own seams, reading no `completed-outputs.json` or other build
records. The phase table below marks what landed.

## 1. Scope and decisions

The first construction path reads an Iceberg snapshot backed by Parquet, applies
supported position deletes, and builds IVF, one-bit RaBitQ, and configured scalar
indexes. A lightweight sample freezes shared parameters; parallel Map tasks scan
and encode source files once, persist partitioned spills, and independent Reduce
tasks assemble immutable TIDX objects. One CAS publishes the complete generation.

- Source Parquet files define Map inputs and whole-file eligibility, not segment
  boundaries. Every indexed source row belongs to exactly one global cluster.
- Before Map starts, freeze the cluster count `K` and logical segment count `S`.
  Cluster `c` belongs to ordinal `floor(c*S/K)`. Clusters never span segments and
  are never moved to rebalance outputs after encoding.
- `S` counts logical partitions, not necessarily physical files. Nonempty
  partitions each produce one segment; empty partitions are explicitly declared.
  The byte target estimates capacity, not a hard segment-size or memory limit.
- Whole-file coverage belongs to the generation. A source file may be referenced
  by several segments, but each indexed row occurs exactly once.
- The failure-free path has one full sequential scan of projected source columns,
  in addition to bounded sampling. Retries may repeat source reads and report that
  I/O separately. Reduce reads durable staging, never source Parquet.
- Workers use bounded memory, local temporary disk, and persistent object-store
  spills. An on-demand Driver advances durable stage boundaries; no continuously
  running coordinator is required. Stateless workers do not mean missing recovery
  manifests or missing selection of successful attempts.
- Rebuilds create a new generation. Cross-snapshot reuse and incremental cluster
  maintenance are outside the first version.
- A build remains valid only while captured Source and Mount revisions match
  current records. A detected change ends it as `invalidated`; restart uses a new
  plan and generation without requiring Source/Mount history or MVCC.

The resolver does not yet expose bare-Parquet table discovery. Such a future input
must supply immutable file identities or verifiable object versions; path-plus-size
is not a content identity. This entire builder remains a design, not implemented
behavior of the existing RaBitQ primitive.

## 2. Units and identities

| Unit | Purpose and identity |
| --- | --- |
| Logical index | Write-once `index_id` (minted at the Mount's first creation) and its meta version chain |
| Build | Saved plan, accepted manifests, completion records, and progress |
| Generation | `index_generation`: one fixed input, configuration, and publication |
| Index parameters | `training_id`: immutable actual centroids, rotation, preprocessing, and algorithm contracts |
| Global cluster | `global_cluster_id:u32` in the frozen training artifact |
| Source row | Immutable source-file identity plus original physical row offset |
| Map task | A disjoint set of whole source files; `task_id` with distinct retry `attempt_id` |
| Input file | Build-local `input_file_id:u32` mapped to a pinned source-file descriptor |
| Segment partition | `segment_ordinal:u32` in `[0,S)`, fixed before Map |
| Segment object | One immutable `.tidx` with UUID `segment_id`, assigned to a nonempty ordinal |
| Chunk | A bounded I/O and checksum unit containing rows from one cluster |

An ordinal is a routing coordinate, not an immutable object identity. Reduce retries
allocate different segment UUIDs and keys; completion records select one output per
nonempty ordinal. Source-file IDs in spills are not the final segment-local
`file_id`, and scalar values are not final segment-local `term_id` values.

Training organizes existing vectors; it does not train an embedding neural network.
Centroids are learned, the orthogonal rotation is generated, and metric/preprocessing
come from configuration. Workers use identical frozen parameter bytes. Equal vector
values in different source rows remain distinct records; uniqueness uses source-row
identity, not vector equality.

## 3. Pipeline and artifacts

```text
Stage 0  pin input; estimate capacity; partition source files into M Map tasks
Stage 1  sample selected pages; train; freeze actual parameters and K/S
Stage 2  scan/project/encode once; spill by static segment ordinal
         -> accept complete files and exactly one attempt per Map task
         -> freeze accepted manifest
Stage 3  S logical Reduce tasks read accepted spills
         -> bounded merge by cluster; build dictionaries and Chunks
         -> validate/upload one immutable TIDX per nonempty partition
Stage 4  validate complete coverage and outputs; commit the meta chain's next version
         -> reclaim staging only after consumers no longer need it
```

Illustrative object layout; these paths are not a frozen key API:

```text
indexes/<index_id>/
  index-meta.json
  builds/<build_id>/
    plan.json
    status.json
    map-results/<task_id>/<attempt_id>.json
    accepted/<manifest_id>.json
    completed-outputs.json
  generations/<index_generation>/
    training/<training_id>
    segments/<segment_id>.tidx
tidx_staging/<index_generation>/
  seg_<segment_ordinal>/from_task_<task_id>_<attempt_id>_<part_id>.spill
```

Each attempt owns immutable output keys; `part_id` supports bounded spill objects.
The Driver freezes an accepted manifest after all file decisions and successful
attempt selections. Reducers consume its exact descriptors, including explicit
empty contributions, without listing prefixes or guessing retry keys. They do not
need `M*S` empty objects. A completed task without a descriptor or explicit empty
result is incomplete, not implicitly empty.

Plan and manifests support restart without a daemon. Status is not a second
publication authority. Local samples, sorting runs, and temporary TIDX files are
disposable; accepted object-store spills are durable until safe reclamation. No
separate binary cluster-route artifact is produced.

The single-process coordination protocol (implemented for the Stage 0→1
chain in `tarn-index-build`) fixes the worker/driver contract the later
stages reuse:

- Worker persistence order: a worker persists its artifacts first (atomic
  `create_new` under attempt-unique keys), then its completion record (a
  second atomic `create_new`), and only then reports success. A crash
  before the record leaves an orphaned artifact and no record — the stage
  did not complete, and recovery retries it.
- Task execution success, artifact acceptance and stage completion are
  three distinct milestones. The driver accepts a result only after an
  independent verification of the durable truth (identity, length and
  checksum for every artifact, read fresh from the store) plus a fresh
  §4.1 revision gate; a result arriving after invalidation is refused.
- Dispatch: stage tasks run through a `JoinSet` under a concurrency
  budget; a stop aborts everything still running and reads nothing that
  already finished. Long stages poll a `StageCheckpoint` — a cheap
  cancellation probe per item plus one authoritative revision read per
  bounded cadence.
- Recovery: the highest attempt whose completion record validates against
  its artifacts is accepted without re-running the stage; anything else
  retries with a fresh attempt and artifact identity. One process drives
  one instance of one build; no distributed lease is claimed. `status.json`
  is informational only.
- Map extends this with: exactly one accepted attempt per task selected
  after all task results, a frozen accepted manifest reducers consume by
  descriptor (never by prefix listing), and coverage-filtered acceptance.
  Reduce adds: one selected completion per ordinal including explicit
  empties, and outputs identified by the accepted manifest they consumed.
  Neither stage re-opens the worker persistence order or the acceptance
  rule. The Map stage implements its side of this contract in
  `tarn-index-build::map` (assignment freeze, worker, task records) and
  `tarn-index-build::manifest` (the accepted manifest); Reduce implements
  its side in `tarn-index-build::reduce` (worker, bounded merge, completion
  records, output list).

## 4. Resolve once and save the plan

`index_id` comes from the write-once identity minted by the system at the
Mount's first creation (`MountEntity.index_id`, a UUIDv7); the publication
entry is that index's immutable meta version chain
`_tarn/v1/tenants/<tenant>/indexes/<index_id>/meta/versions/`, derived through
the shared helpers in `tarn-index::meta`. Build and query consume the same key
vocabulary. No Mount update is needed to attach the index. Until a version is
published, queries use the scan path. Building and publishing leave the Mount
unchanged so that attaching or switching generations cannot invalidate the saved
`mount_revision`; delete-and-recreate mints a new `index_id` whose chain the new
requests consult (the binding's four revision fields stay the first gate).

Resolve Mount, Source, table metadata, and the target snapshot once for the input
plan. Save:

- `mount_path`, `mount_revision`, `source_name`, and `source_revision` from the
  resolved live catalog records;
- source storage identity and table identity, metadata/snapshot identity, schema
  identity, stable field IDs and types;
- the exact data-file and delete-file lists, immutable file identities, physical
  row counts, and sequence information needed to apply deletes;
- vector dimension, metric, preprocessing, zero-vector policy, scalar fields,
  algorithm versions, training inputs, seeds, and resource limits;
- the generation identity and the index meta's storage precondition captured
  before construction, or an explicit first-publication absence condition.

Store no credentials in build manifests. A running task retains its resolved
storage handle. A resumed task reads the current catalog records, requires both
saved revisions to match, and reacquires access from those records. It does not
retrieve historical configuration or continue under replacement credentials after
a Source revision change. The catalog only needs its current-record protocol.
Reacquisition goes through the process-wide data plane the mount already reads
through, so a resumed task addresses the same physical store as the capture. A
`ram` Source is process-local memory, so a plan captured against one can only be
resumed inside that process; durable Sources (`s3`, `fs`) are the only ones whose
plans survive a restart.

Configuration revisions are eligibility checks, not physical data identities.
Keep the source/table, snapshot, schema, and file identity checks independently:
lake updates do not necessarily change either catalog record. Independent catalog
reads also do not provide an atomic snapshot across Mount, Source, and the table.

Do not resolve `current_snapshot` again to resume a saved plan. Pinning is a
logical read contract, not a lease preventing the lake from expiring source
objects. Missing pinned data fails construction. Unsupported equality deletes or
deletion vectors retain the reader's explicit error behavior.

The build resolution (`MountService::resolve_build`) supplies the once-only
resolution pattern and retains both catalog revisions plus the
metadata/snapshot, schema, and file identities a durable plan pins. The
server adapts that resolution to `tarn-index-build::BuildResolver`. Plan
persistence and the §4.1 gate live in `tarn-index-build`; Map task
assignment, sampling, and the training parameter freeze land with their own
stages.

### 4.1. Revision validation and invalidation

Read the current Source and Mount from authoritative catalog storage when starting
or resuming work, at stage boundaries, before accepting worker output, and
immediately before publication. Long-running stages also need bounded periodic
checks or equivalent change notification backed by authoritative validation.
Neither a saved spec nor a stale catalog cache proves that revisions still match.

| Current catalog observation | Build action |
| --- | --- |
| Both live records match the saved names/path and revisions | Continue with the original plan |
| Either revision differs, either record is missing/deleted, or a name/path was deleted and recreated | End as `invalidated` |
| A read fails or its result is uncertain | Retry under the error policy or fail; do not advance past the gate |

Every actual revision change counts, including Source credential rotation and
Mount cache-policy changes. A same-spec no-op PUT retains its revision and does
not invalidate work. Changing a spec and then restoring it still changes its
revision. Iceberg snapshot advancement alone is not a catalog revision change;
the saved snapshot remains fixed.

`invalidated` is terminal for this build. Stop scheduling work and accepting late
results, request cancellation of running tasks, and do not initiate publication.
It is not a per-file eligibility failure and must not turn into `scan_files`.
In-flight computation, I/O, or publication may finish before invalidation is
observed; this is cooperative cancellation, not an instantaneous stop guarantee.
Discard the build logically and leave its artifacts for safe reclamation. A new
build gets a new plan and generation; never rewrite saved revisions to resume it.
The publication race and query guard are defined in §11.

### 4.2. Parameterized capacity planning

`N_plan` is the checked sum of planned data-file physical row counts, used as a
conservative capacity input. It is not a promise about visible or encodable rows.
`N_indexed` is audited after complete-file acceptance. Nulls, deletes and late
fallback may make these counts very different. Dimension `D>0` comes from the
resolved schema/configuration and is checked against vectors during reads.

```text
B = 1
code_len(D) = ceil(D*B/8)
row_base_bytes(D) = ceil(D/8) + 4 + 4 + 8
K_recommended = clamp(next_power_of_two(ceil(4*sqrt(N_plan))), 256, 16384)
K = min(K_recommended, floor_power_of_two(N_sample_accepted))
S = clamp(ceil(N_plan*row_base_bytes(D)/T_seg), 1, min(S_max,K))
target_segment_ordinal(c) = floor(c*S/K), 0 <= c < K
```

This default `K` heuristic preserves powers of two; the reader does not require
that property for other supported explicit configurations. The formula applies only
with a positive accepted sample and positive planning input. An explicit incompatible `K` may instead be rejected; record the actual
choice. Handle empty input/sample under §5, never evaluate `log2(0)`. Stage 0 can
estimate `K/S`, but Stage 1 freezes their actual values after sample eligibility is
known. Bounds, multiplication and alignment use checked arithmetic; all budgets
and `S_max` must be positive. Each nonempty plan satisfies `1<=S<=K`.

`T_seg` has a recommended tuning range of 256–512 MiB; the baseline estimate omits
scalar payload, directories, repeated transforms and alignment. It cannot promise
a byte bound or balanced partitions. `P_target` is a separate Chunk payload target
(512 KiB–2 MiB, initially 2 MiB). Vector-only row capacity is roughly
`floor(P_target/row_base_bytes(D))`; actual formation uses scalar cardinalities and
all payload overhead (§9). Readers derive lengths from VectorConfig and directories,
never compiler constants. The centroid table occupies `K*D*4` bytes, and a dense
rotation adds `D*D*4`; `K_max` does not imply a hardware-cache residency guarantee.

At 10 million planned rows and `T_seg=256 MiB`, ignoring the `S_max/K` cap and all
non-base overhead:

| D | Code bytes/row | Base bytes/row | Estimated S |
| --- | --- | --- | --- |
| 384 | 48 | 64 | 3 |
| 768 | 96 | 112 | 5 |
| 1024 | 128 | 144 | 6 |
| 1536 | 192 | 208 | 8 |

Save `N_plan`, budgets, actual `K/S`, `RANGE_UNIFORM` routing version, `M` task
assignments and the input-ID mapping in the finalized plan. File assignments are
disjoint and exhaustive; Map workers may not change this plan independently.

## 5. Stage 1: lightweight sampling and early eligibility

Use Parquet metadata to choose a bounded sample of files, row groups, or pages and
read only their required vector data. Sampling must use decodable page boundaries,
account for nested vector representation and dictionaries, and measure physical
bytes read rather than equate selected rows with I/O. If a reader cannot perform
bounded page sampling, use explicitly budgeted row-group sampling or fail the
sampling policy; do not silently replace it with a first full scan.

Apply the same position-delete URI matching, sequence rules, and physical-row
semantics as search. Preserve row weights across differently sized files and record
the selection algorithm, seed, probabilities/weights, sample size, and reproducible
input order. A 256K–1M-vector sample and under 5% source I/O are tuning goals for
large inputs, not universal guarantees; small inputs and page granularity require
explicit limits and reporting. Budget decoded sample bytes as well as row counts.

NULL vectors are non-searchable as in the scan path. Wrong dimensions, corrupt
files, and unsupported source semantics fail explicitly. Unencodable vectors that
the scan path can still handle require whole-file fallback, including cosine zero
vectors under TIDX policy. Equality deletes and unsupported deletion vectors remain
errors because the current scan reader cannot apply them either. The locator codec
permits at most `2^32` physical rows per file; the largest zero-based offset is
`2^32-1`, independent of deletes.

Sampling is not a complete eligibility proof. Exclude known fallback files from
training where possible, but a later failure may remove a file's entire output
without retraining. This changes representativeness, not coverage correctness.

An empty sample does not prove zero searchable rows. Retry sampling within an
explicit budget, fail with a diagnostic, or publish a declared scan-only generation
with all unproven files in `scan_files`. Never invent centroids or claim indexed
coverage from an empty sample. A final generation with no indexed vectors uses
`segments=[]`, `training=null`, and `cluster_routing=null`; files actually proven
to contain no indexable rows may appear in `indexed_files` with count zero. Build
artifacts may retain a training result even when the published generation omits it.

The implemented sampler (Stage 1, `tarn-index-build::sampling`) adopts §5's
explicitly budgeted row-group policy because the reader cannot decode below a
column chunk. `ROW_GROUP_PRIORITY_V1` gives every row group of every pinned
file a seeded priority, takes groups greedily while they fit the row /
decoded-byte / physical-read budgets, and may trim the final group to a
seeded random subset of its rows; physical byte accounting stays at the
chunk level regardless of trimming. Position deletes reuse the scan path's
URI-match and sequence rule verbatim; NULL vectors follow the scanner's
validity semantics; wrong-dimension vectors fail the stage explicitly;
valid vectors with non-finite coordinates are excluded as unencodable and
counted (their files need whole-file fallback once Map lands). An empty
usable sample over a nonempty pinned input fails the stage with a
diagnostic and spends the retry budget; only a zero-`N_plan` input declares
the scan-only outcome. Sampling budgets are driver-level runtime knobs with
documented defaults, not plan fields: the plan pins inputs, not the
resources one run spends reading them, and a resumed run may use different
budgets (the training artifact, not the sample, is the durable contract).

## 6. Train and freeze index parameters

The immutable training artifact records at least:

```text
training_id, artifact_version, index_generation
vector_field_id, dimension D, metric, bit width B=1
normalization, zero_vector_policy
training/assignment/query-selection algorithm versions and settings
actual f32 rotation R and its application convention
actual f32 centroids indexed by global_cluster_id; actual K
quantizer version, bit ordering, tie-breaking and numerical conventions
sampling provenance and training diagnostics
```

A mini-batch K-Means trainer is a candidate, not a frozen library dependency. For
L2, assignment and query selection minimize `||x-c||^2`, equivalently maximize
`2*dot(x,c)-||c||^2`; a dot product alone is not nearest-centroid selection. Cosine
normalizes vectors before rotation and specifies its centroid/training convention;
normalizing inputs does not make ordinary mean centroids equal-length. Ordinary
IP retains vector norms and requires its own evaluated assignment/selection rules.

Generate the orthogonal rotation and train in a consistently defined coordinate
space; do not describe the RaBitQ rotation as an embedding model being trained.
Freeze actual f32 parameters before encoding, with deterministic tie-breaking such
as smallest cluster ID. Saving only a seed cannot reconstruct the same transform
across library versions. Reduce `K` for insufficient accepted samples under §4.2
or reject an explicit incompatible configuration. Empty clusters remain legal:
the trainer refills them by splitting the largest cluster, and only an empty
cluster no donor can spare keeps its previous centroid.

The implemented trainer (Stage 1, `tarn-index-build::train`) freezes its
choices into every artifact's diagnostics JSON: `LLOYDS_V1` — full-batch
Lloyds k-means over the rotated sample, at most 10 iterations, seeded
distinct random init from the sample, metric-specific assignment with the
lowest-cluster-id tie-break, f64 accumulation throughout, with every dot
product summed in eight independent f64 lanes so the backend can vectorize
without a target-feature gate, plus FAISS-style empty-cluster splitting
(`FAISS_SPLIT_V1`): after every mean update each empty cluster takes a
copy of the largest cluster's centroid, the pair is scaled symmetrically
by ±1/1024 with the sign alternating by coordinate index, and the
donor's booked count is halved, so the next assignment sees two distinct
centroids (for L2 the bisection plane passes through the donor centroid);
the donor is the
largest count with the lowest id on ties — FAISS draws it proportionally
from an RNG seeded 1234 — and an empty cluster no donor can spare (no
cluster owns two points) keeps its previous centroid; and
`GAUSS_GRAM_SCHMIDT_V1` — a seeded `f64`
Gaussian matrix orthonormalized by Gram–Schmidt, stored row-major `f32`
(`TransformKind::DenseF32RowMajor`) and applied as `y[i] = Σ_j R[i][j]·v[j]`
after metric preprocessing. Metric conventions: L2 assigns by maximizing
`2·dot(x,c) − ||c||²`; plain IP maximizes `dot(x,c)` and keeps vector norms;
cosine unit-normalizes every vector before the rotation and trains as IP
over unit vectors (`Normalization::UnitL2`). Zero-norm vectors cannot be
normalized and leave the sample as unencodable; all-unencodable samples
fail explicitly. Insufficient samples reduce the frozen parameters per
§4.2 (`K = min(plan K, floor_power_of_two(sample))`, `S = min(plan S, K)`);
the immutable plan record is never rewritten — the completion record
carries the actual routing, and the finalized-plan object Map consumes is
a later stage's artifact.

Training is observable while it runs and after it is frozen. Each Lloyds
iteration reports its convergence telemetry — changed rows, the metric's
objective, empty clusters, splits and the largest centroid movement — at
`info`; the final summary (converged versus the iteration cap, the last
objective with its direction, and the cluster-size distribution: min,
median, p90, max, empty) is frozen into the artifact's diagnostics JSON
alongside the sampling provenance. The cluster-size distribution is §10's
build-report fact. Observing the run never changes the frozen parameters.

Persist the training artifact and finalized build plan, including actual `K`, `S`
and routing version, before Map starts. Workers verify these bindings and use the
same bytes.

Phase 1 froze the immutable training artifact (version 1, little-endian;
the `crc32c` trailer covers all preceding bytes and the object length is
exactly `header_len + (D*D + K*D)*4 + 16`):

```text
Header
  0  magic u8[4] = "TTRN"
  4  artifact_version u16 = 1
  6  reserved u16 = 0
  8  header_len u32               // offset of the rotation matrix
 12  index_generation u8[16]
 28  training_id u8[16]
 44  vector_field_id i32
 48  dimension u32
 52  global_num_clusters u32
 56  metric u8                    // 0=SquaredL2 1=InnerProduct
 57  normalization u8             // 0=none 1=unit_l2
 58  zero_vector_policy u8        // 0=RAW_SCAN_FALLBACK
 59  assignment_rule u8           // 0=LOWEST_CLUSTER_ID
 60  selection_rule u16           // 1=METRIC_SPECIFIC_V1
 62  bits_per_dim u8              // 1
 63  transform_kind u8            // 0=IDENTITY 1=DENSE_F32_ROW_MAJOR
 64  quantizer_version u16        // 1
 66  reserved u16 = 0
 68  diagnostics_len u32
 72  diagnostics UTF-8 bytes      // ends exactly at header_len
Rotation  f32[D * D] row-major, y[i] = sum_j R[i][j] * v[j]
Centroids f32[K * D] in global_cluster_id order
Trailer (16 B): crc32c u32 | reserved u32=0 | magic "TTRN" | version u32=1
```

Restored parameters rebuild validated RaBitQ contexts per centroid; the
encoder's `Arc` identity is never serialized, and codes restored from
storage re-attach through the validated `RaBitQ::restore_code` constructor.
The layout is pinned by `tarn-index` fixtures. Each TIDX retains the actual rotation and its assigned centroid range,
including empty clusters, for independent decoding. Replacing parameters or static
partitioning after encoding begins requires a new generation and re-encoding.

## 7. Stage 2: one full scan, Spill, and file acceptance

Each of `M` Map tasks owns a disjoint set of whole files. Read vector and configured
scalar columns under the pinned schema and visibility. For each indexable row:

```text
original vector -> preprocessing -> rotation -> one global cluster
  -> residual -> RaBitQ codes, bias, multiplier
  -> segment_ordinal = floor(global_cluster_id*S/K)
  -> bounded spill buffer for that ordinal
```

Temporary records logically contain `global_cluster_id:u32`, `input_file_id:u32`,
`physical_row_offset:u32`, `bias:f32`, `multiplier:f32`, `ceil(D/8)` code bytes, and
typed scalar values with NULL/NaN state. Input IDs resolve through the saved plan;
Reduce later assigns segment-local file and term IDs. Strings use versioned lengths
or offsets/value areas, so the complete record is not assumed fixed-width. A fixed
vector portion does not make scalar payloads free or bounded by vector dimensions.
Full raw vector columns need not be retained after encoding.

The implemented Map stage (`tarn-index-build::map`, 2026-11) makes these choices:
the assignment rule `WHOLE_FILE_CONTIGUOUS_V1` packs `input_file_id`-ordered
whole files into contiguous tasks of at most `files_per_task`, frozen as a
versioned `map-assignment.json` record that recovery reuses verbatim (never
re-partitions); each attempt owns spill keys
`indexes/<index_id>/staging/<generation>/seg_<ordinal>/from_task_<task>_<attempt>_<part>.spill`,
immutable through `create_new`; encoding reuses the trainer's exact
preprocessing/rotation/assignment conventions over the frozen artifact
(`Encoder` in `map.rs`, with the L2 centroid norms hoisted but bit-identical);
records buffer under a global cap (`max_buffered_records`) and drain into
per-ordinal parts that rotate at `max_part_bytes`, with semaphore-bounded
immutable uploads applying backpressure to the scan; MapBudget knobs are
driver-level, not plan fields. A task result is one `MapTaskRecord` per
attempt under `builds/<plan>/map-results/<task>/<attempt>.json`, persisted
after every part it names; a value-level unencodable row (non-finite
coordinates, zero/non-finite norm under cosine) stops its file's scan and
falls the whole file back, while read/corruption/schema failures fail the
attempt. Spill parts carry only vector records (`scalar_field_count = 0`);
scalar payloads stay a future record-layout version.

### 7.1. Spill framing and manifests

Each spill has a versioned header identifying generation, training, task, attempt,
part, target ordinal, dimension/bit width, record layout, scalar schema, and input
file mapping/plan identity. Header/record lengths must be checked before allocation;
versioned records must be independently parseable with their declared scalar
encoding. Freeze exact header/record byte layouts with reader/writer fixtures in
the first implementation, rather than serializing native Rust structures.

The fixed 16-byte little-endian trailer is:

```text
record_count:u32 | crc32c:u32 | magic:"SPL0" (4 B) | reserved:u32=0
```

Phase 1 froze the header (version 1, little-endian; `crc32c` covers header +
records but not the trailer):

```text
  0  magic u8[4] = "TSPL"
  4  header_version u16 = 1
  6  reserved u16 = 0
  8  header_len u32               // through the input-file mapping
 12  index_generation u8[16]
 28  training_id u8[16]
 44  plan_id u8[16]
 60  task_id u32
 64  attempt_id u32
 68  part_id u32
 72  target_ordinal u32
 76  dimension u32
 80  global_num_clusters u32
 84  num_segments u32
 88  record_version u16 = 1
 90  scalar_field_count u16       // 0 in phase 1; nonzero is rejected
 92  bits_per_dim u8              // 1
 93  reserved u8[3] = 0
 96  input_file_count u32
100  reserved u64 = 0
108  input-file entries, each { input_file_id u32, identity_len u32, identity }
```

The phase-1 record layout (version 1, pure vector, fixed length
`20 + ceil(D/8)`) is `{ global_cluster_id u32, input_file_id u32,
physical_row_offset u32, bias f32, multiplier f32, code bytes }`. The object
length is exactly `header_len + record_count * record_len + 16`. These
layouts are pinned by `tarn-index` fixtures.

CRC32C covers every preceding header/record byte, excluding the trailer. Readers
validate magic, reserved bytes, supported version, object length, complete record
boundaries, parsed count, parameter bindings, and CRC. The accepted manifest records
object key, length, checksum and record count, so it also binds trailer values.
Rotate parts before byte budgets or the u32 count would overflow; part IDs and byte
arithmetic must not wrap. Finish immutable upload before publishing its descriptor.

### 7.2. Whole-file and attempt acceptance

Keep records in bounded per-file staging or runs tagged by `input_file_id`. Only a
fully processed file can be accepted. If its last row requires fallback, exclude
all earlier contributions across all segment spills before Reduce emits output.
A mixed spill may be retained only with an explicit accepted-file filter applied
before merging. Continue processing other files owned by that task; one rejected
file must not silently omit the rest. Read/corruption failures fail the attempt or
build rather than masquerade as a successful empty file.

A Map result reports every assigned file's outcome, indexed row count and fallback
reason, plus spill descriptors or explicit empty contributions. After all task
results, the Driver selects exactly one complete successful attempt per task and
freezes the accepted-file/attempt manifest. Its coverage must equal the planned
inputs. Retries have different keys, and a valid CRC is not proof an attempt won.
A future row-group task split must retain file-level acceptance across all ranges.

Reducers consume only the selected objects and accepted files. An accepted manifest
is immutable and identified in every Reduce result. Replacing any accepted input
requires a new manifest identity and invalidates dependent Reduce results; do not
mix outputs produced from different accepted manifests.

The implemented acceptance (`tarn-index-build::manifest`, 2026-11): after every
task has one accepted record, the Driver derives the manifest content from those
records alone (`AcceptedManifest::derive` — winning task/attempt pairs, indexed
and scan file lists, spill descriptors, explicit empty ordinals), persists it once
under `builds/<plan>/accepted/<manifest_id>.json`, and on every recovery verifies
a frozen manifest end to end — each selected task record re-read and re-verified
against durable parts, the content re-derived and compared. A frozen manifest is
reused as a whole, never replaced: a record that no longer derives the manifest's
content fails validation instead of re-freezing, so a Reduce consumer can bind to
`manifest_id` safely.

Late file fallback does not change frozen centroids or routing. A large cluster is
not a reason to drop rows, reassign it, or classify its files for supplemental
scanning. Format representation errors and underlying write failures remain explicit.

## 8. Stage 3: bounded Reduce by static partition

There are `S` logical Reduce tasks, each responsible for one ordinal. Scheduling
concurrency is independent of `S`; tasks may run in one process or on temporary
workers without changing identities. Each reads its accepted spill descriptors,
validates §7.1, and filters out all rejected-file contributions.

Sort by `(global_cluster_id, input_file_id, physical_row_offset)` using bounded local
runs and limited fan-in multiway merging. Detect repeated source-row identities;
identical values from distinct rows are not duplicates. Stream each complete cluster
through consecutive Chunks without holding the whole partition or cluster in memory.
Reduce reads only staging plus the frozen plan/training, never source Parquet.

Static routing balances cluster IDs, not row counts or bytes. Even a single cluster
may contain nearly all accepted rows. `T_seg` therefore cannot bound reducer memory
or final object size. Spill, backpressure, and bounded multipart upload limit the
working set. An oversized cluster remains with every other cluster assigned to its
ordinal; there is no dedicated-segment exception or post-Map rebalancing.

Merge neither retrains nor requantizes. Verify that every record's global cluster
belongs to the assigned range and that its input file was accepted. Empty partitions
produce a validated empty result instead of a TIDX file. Every ordinal still needs
one selected successful completion, including empties.

The implemented Reduce stage (`tarn-index-build::reduce`, 2026-11) freezes these
choices: the worker consumes only the accepted manifest's descriptors (its struct
holds no Source store, so a source-Parquet read is unrepresentable) and re-validates
every part against the frozen bindings before its records are admitted; the mixed-
spill exclusion filters records down to the manifest's indexed files before run
formation. Sorting forms bounded local runs on disposable temporary disk (a
fixed-width `TRUN` run format, one record budget) and merges them through a limited
fan-in with per-run read buffers, merging in multiple passes when runs exceed the
fan-in. Records stream cluster by cluster into consecutive Chunks under the plan's
`P_target` payload target (at least one row per chunk), with every cluster of the
routing interval — empty ones included — written in ascending local order, and a
repeated source-row identity failing the attempt. The segment's `FileManifest` is
exactly the ordinal's contributing plan files in ascending `input_file_id` order; a
locator's segment-local `file_id` is that rank, deterministic across retries, and
the plan's canonical URI doubles as the file's immutable content identity (pinned
Iceberg data files are immutable; a future hash scheme extends the opaque field
without a format change). Empty ordinals — no accepted parts, or every record
excluded by fallback — persist an explicit empty result and produce no TIDX.

## 9. Assemble dictionaries, Chunks, and segments

Segment membership is frozen. Replay accepted encoded records from local temporary
storage or durable spills to build complete typed sorted dictionaries, assign final
`term_id` and segment-local `file_id`, and then encode Chunks. These passes do not
read source Parquet. FileManifest binds each local ID to the original immutable
source identity. Cross-segment refinement groups locators by that identity, never
by unqualified segment-local file IDs.

Every Chunk contains rows from one cluster in a shared local order for codes,
factors, locators and scalar postings. LocalScalarIndex uses plain dense bitsets,
with length `ceil(n/8)` for each present term posting and each NULL/NaN mask at
`n=chunk.row_count`; bits are LSB-first, unused final bits are zero. Empty stored
masks still have this length. An absent term in a complete posting directory denotes
an empty set. Three-valued logic is unchanged. ClusterEquality is a separate
cluster-domain component and retains its separately versioned bitmap encoding.

Dense scalar payload depends on distinct terms, not only field count:

```text
scalar_bitmap_bytes(n) = ceil(n/8) * sum_f(t_f + 2)
```

Here `t_f` is the number of terms present in the Chunk and the two masks are NULL
and NaN (all zero for inapplicable cases). Add directories, segment dictionaries,
and alignment separately. At 8192 rows, a field with a distinct value in each row
needs 8 MiB just for term postings. A fixed per-field `1/8 B/row` estimate or a
constant safety factor cannot cover this growth.

Form Chunks using actual encoded byte accounting under the `P_target` soft target,
including header, subsection directory, all arrays/masks and internal padding.
Keep memory bounded while evaluating candidate sizes. High-cardinality dictionaries
may spill; a configured policy may explicitly disable a field's index capability,
requiring query fallback for predicates that need it. Never truncate dictionaries
or postings while claiming completeness. A single-row payload larger than the soft
target is allowed only within explicit reader/writer resource limits; unrepresentable
rows or metadata cause explicit failure or a supported capability fallback.

Chunk starts are 4096-byte aligned; hot arrays start at 64-byte relative offsets.
`stored_len=align_up(payload_len,4096)`. CRC and cache values include internal
padding but exclude trailing alignment padding. Memory-base alignment still needs
an aligned buffer or an unaligned-safe execution path. The tuning range is
512 KiB–2 MiB per payload, retaining 2 MiB as the initial default; it is not a
reader format constant. Empty clusters write no Chunks and small clusters add no
fake rows. Array lengths derive from stored dimension and row counts.

For ordinal `j`, let `start=ceil(j*K/S)` and `end=ceil((j+1)*K/S)`. A nonempty
segment's Centroids and ClusterDirectory contain every global cluster in this
range, including empty ones, in order. Local `cluster_id=c-start`. Empty clusters
have `vector_count=0`, `first_chunk_id=0`, `chunk_count=0`; nonempty ones own one
consecutive Chunk range covering `[0,vector_count)` without gaps or overlap.
`nprobe` counts selected global centroids, including any that turn out empty.

The final meta carries:

```json
{
  "cluster_routing": {
    "version": 1,
    "strategy": "RANGE_UNIFORM",
    "num_clusters": 4096,
    "num_segments": 8,
    "empty_segment_ordinals": [3]
  }
}
```

`segments[]` maps every nonempty ordinal to one immutable segment UUID, key, length,
and metadata descriptor. Its ordinals and explicit empty ordinals form an exact
disjoint partition of `[0,S)`. Missing entries are corruption, not implicit empties.
No separate `cluster_routes` object is read or written. A zero-indexed-vector
generation instead uses the null routing/training contract in §5.

## 10. Finish and validate immutable artifacts

Write each TIDX sequentially as Prefix, Chunks, metadata sections, Footer, Trailer.
Compute offsets, alignments and CRCs, then validate with the reader independently
of writer accounting. Check local/global cluster bindings, file references, row
counts, array/bitmap domains, dictionary completeness, locators, and all byte ranges.

Upload through a bounded immutable-object writer, not the existing whole-`&[u8]`
catalog write interface. Finalize the upload before recording completion. The
baseline publication gate verifies remote object identity/length and all required
section/Chunk checksums by bounded readback; account for this extra index read.
A future verified end-to-end upload checksum contract may replace redundant reads,
but a successful tail read alone does not validate every payload.

The implemented upload path (2026-11) encodes the segment to a disposable local
file and streams it through the storage layer's bounded streaming writer
(`ObjectStore::create_new_streaming`, `if_not_exists` semantics on both single
puts and multipart completes; guarded `fs`/`ram` backends hold their exclusive
write lock for the upload and commit by atomic rename), computing a streaming
object CRC while uploading — the whole object is never a byte array in memory.
The worker's readback walks the trailer, footer catalog, every required section
payload and every chunk payload through bounded range reads, checking identity,
length, checksums, directory semantics and locator bounds before the completion
record persists. The driver's acceptance and recovery re-verify the envelope —
identity, length and footer checksum read fresh from the store — independently.

The publication meta references immutable training through its versioned descriptor
with object key, length, CRC32C and `training_id`. It inlines the frozen routing
parameters and explicit empty ordinals, and binds each nonempty ordinal to its
selected completed object. Validate that every Reduce result used the same accepted
manifest, training and finalized plan. TIDX defines the matching rules; exact new
record encodings need reader/writer fixtures before compatibility is claimed.

Validate generation coverage, not only segment-local counts:

```text
indexed_files intersect scan_files = empty
indexed_files union scan_files = pinned data-file set
each required indexed source row -> exactly one output locator
each output row -> exactly one routed global cluster
each nonempty global cluster -> exactly one segment location
each local cluster -> its unique ordinal and exact global ID
nonempty segment ordinals + explicit empty ordinals = exactly [0,S)
sum(indexed_row_count) = N_indexed = sum(segment vector counts)
```

The meta's `indexed_files` entries include `indexed_row_count` as a decimal u64
string. This is the successful encoded count after visibility and permitted row
exclusions, not the source's physical row count. Segment `referenced_files` entries
identify files without asserting their entire coverage. Counts alone cannot detect
a duplicate row paired with an omission: disjoint input ownership, attempt
selection, per-file accounting, and locator uniqueness/coverage checks must agree.

This full row audit is a publication gate. Queries validate the pinned meta and
complete ordinal mapping plus the local metadata and payloads they actually load; they do
not read every unselected segment to repeat the builder's source-row audit.

The implemented audit (`tarn-index-build::audit`, 2026-11) makes the
per-row identity comparison exact: for every ordinal it streams the
accepted spill records (the manifest's descriptors, re-verified — length,
CRC32C, header binding, record count — before their identities are
trusted) through a bounded external sort of fixed-width `TAUD` v1 identity
records, streams the segment's chunk payloads the same way (every payload
checksum re-verified; the cluster directory's global ids, the file
manifest's plan agreement and every locator bound checked before use), and
merge-compares the two streams on `(input_file_id, physical_row_offset)`
with the global cluster id as payload: an exact match, no duplicates on
either side, identical cluster assignment. The audit reads no source
Parquet — its worker holds no Source store, the same contract Reduce runs
under — and a fallback-excluded row enters neither side, exactly the filter
Reduce merged with. Memory is bounded by the `AuditBudget` runs (the same
driver-level shape as the Map and Reduce budgets); a skewed ordinal audits
with the same working set as an empty one. Empty ordinals must audit to
zero accepted records. The validation stage dispatches the audits under the
concurrency budget with per-ordinal retries; failure, cancellation,
invalidation or an artifact that cannot be re-verified stops the build
before publication.

Produce a report with coverage, fallback reasons, cluster-size distribution, output
sizes, I/O, resource peaks, and training diagnostics. Compare sampled ANN queries
against the exact scan oracle to assess recall separately from structural
correctness. A mandatory per-build quality threshold is a policy decision, not an
implicit guarantee provided by RaBitQ or a fixed `nprobe`.

## 11. Publish and query

Only after every referenced immutable object passes validation, construct the
complete index meta with the plan's `mount_path`, `mount_revision`, `source_name`,
and `source_revision` in its binding. Revalidate both current catalog revisions
immediately before CAS; a change ends the build as `invalidated`, and a read error
does not authorize publication. Use the original index-meta precondition. Initial
publication uses conditional creation. A CAS conflict ends this publication
attempt; do not copy the catalog's read/retry/upsert loop and overwrite a newer
generation.
For an ambiguous response, reconcile against the published generation and durable
completion records; a different current generation alone cannot prove whether an
earlier publication succeeded before being superseded.

Source, Mount, and index meta are separate objects. Their individual conditional
writes cannot make revision validation and publication one atomic operation:

```text
validate Source S1 and Mount M1
  -> Source changes to S2
  -> the old build's index-meta CAS may still succeed
```

A successful CAS makes a complete generation visible, but does not prove it is
usable with the current configuration. Queries must compare all four binding
fields with the Source/Mount records freshly read and pinned for that request.
If they differ, discard ANN and scan the request's pinned source snapshot. An
already pinned request may finish with its old configuration; this design does
not revoke in-flight requests. A catalog read failure follows request resolution's
error policy, rather than silently using an old binding or storage handle.

This guard prevents a query resolved under the new configuration from using late
old metadata. The original index-meta token also prevents an old build from
overwriting a newer generation that has already won publication. An old build
that wins first can cause the newer build's CAS to conflict. Preventing all such
late writes would require a shared commit point or additional coordination and
is outside this design. Do not blindly delete visible metadata when detecting
invalidation: it may be read by an older pinned request or already superseded.

The build remains bound to its original snapshot even if the lake advances. Queries
must verify their own pinned snapshot against the published binding. Whether the
scheduler cancels work for an older table snapshot or queues a newer build is a
separate freshness policy; neither choice permits relabeling old artifacts with
a new snapshot. Source/Mount revision invalidation is mandatory, not this optional
snapshot policy.

The [Search design](search.md) §5 defines rule-based access planning and §14
defines ANN execution. Default `auto` requests may select `Ann` when binding and
capabilities allow it; explicit `exact` requests use `Scan`. There is no
cost model or separate `Hybrid` plan: `Ann` owns the `scan_files` supplement for
coverage within the same snapshot. Queries consume only published meta, never
`completed-outputs.json` or other build records.

ANN queries pin the complete meta, load the shared parameters, choose global
clusters, and compute each owning ordinal. Skip only explicitly empty partitions
or clusters validated empty in a loaded directory; missing mappings are errors. Segment-local
ClusterEquality summarizes each whole resident cluster and can prune it using
sound predicate rules after loading the owning segment's metadata. It is not a
global summary available before opening those segments; earlier pruning requires
an explicitly available complete summary.

Evaluate the complete scalar predicate before candidate truncation; the current
pure-vector outputs send filtered queries to a full scan. The first candidate
policy retains a bounded `candidate_limit >= k` per participating segment, then
refines with original vectors and merges with `scan_files` results.
Do not globally truncate by estimated scores before refinement.
This is a candidate-budget policy, not independent training per segment, and its
recall effects must be measured when routing or layout changes. Refinement does not recover
unvisited clusters or candidates already omitted.

For this first version, a required index artifact or exact-filter capability that
is unavailable makes the request discard all ANN candidates and supplemental-scan
results and scan the complete pinned source snapshot. A failed segment may share
source files with healthy segments, so independently scanning its referenced files would overlap their
contributions. Local fallback requires explicit cross-segment exclusion by source
file identity and is deferred. Optional coarse statistics can simply be skipped.
Cancellation, deadline expiry, request resource exhaustion and source-data read
failures retain their error or stop behavior rather than initiating another scan.
Fallback reuses the bound query and fixed source view; it does not refresh the
catalog, snapshot, or query budget.

Old generations and orphaned uploads are not deleted at publication. Reclamation
must account for active builds, in-flight readers and cached old meta; retention and
GC require a separate policy before automatic deletion is enabled.

The implemented publication (`tarn-index-build::publish` + `meta`, 2026-11)
freezes the remaining choices. The candidate is a deterministic JSON record
(`meta_version` 1, TIDX §1.4's layout with u64 lengths and the snapshot id
as decimal strings; `object_identity` repeats the canonical URI, the same
content-identity convention the segment `FileManifest` uses) — no
timestamps, so a resumed build re-derives byte-identical candidates and
reconciliation can compare content. Publication order is intent → gate →
CAS → result: the publish intent (`builds/<plan>/publish-intent.json`,
immutable `create_new`) binds the candidate's length and CRC32C plus the
original condition verbatim; the driver re-runs the §4.1 gate immediately
before the write; the CAS is `create_new` for a first publication and
`compare_and_swap` with the captured token for a replacement; the result
(`publish-result.json`) lands after a definitive success. Verdicts are
explicit and never repaired by refreshing: `ConditionNotMatch` under an
intent minted in the same call is a conflict (the verdict is
authoritative), while a resume re-attempt under a pre-existing intent that
still loses reports unknown — the crash window means the current
generation cannot prove the original attempt's history. An ambiguous
backend fault reconciles against the current meta: the candidate's exact
bytes confirm success, another generation leaves the outcome unprovable,
an absent meta under a create condition is a provable retryable failure
and under a replace condition a dead-token conflict, and a reconciliation
read that cannot answer stays unknown. A build superseded by a newer
generation keeps its own history through its result record and never
overwrites the winner; repeating a resume re-derives the same candidate
and changes nothing.

## 12. Recovery, reclamation, and resource accounting

Every recovery or reuse requires both saved Source/Mount revisions to match current
live records. Preserved artifacts do not authorize cross-revision reuse.

| Boundary | Recovery contract |
| --- | --- |
| Source/Mount changed, deleted, or recreated | Mark `invalidated`; a replacement build uses a new plan/generation |
| Catalog validation read fails | Retry or fail; do not assume unchanged or proven invalidation |
| Parameters not frozen | Re-sample/retrain the same pinned input under its budgets |
| Parameters/plan frozen, Map incomplete | Retry missing tasks with new attempt keys and unchanged parameters |
| Accepted durable spills present | Validate binding, length, checksum and selected attempt, then reuse |
| Reduce local runs lost | Rebuild from accepted spills, without reading source Parquet |
| Accepted spill missing or corrupt | Fail, or rerun affected Maps and freeze a replacement accepted manifest; invalidate dependent Reduce results |
| Reduce incomplete | Retry from its accepted manifest with a fresh segment UUID/key |
| Final objects uploaded and recorded | Revalidate bindings and reuse without retraining |
| CAS conflict | Preserve published state and report conflict; do not refresh the token and overwrite |
| Publication outcome unprovable after an ambiguous CAS or a lost response | Reconcile intent + current meta on resume; report unknown rather than success or failure; never overwrite to resolve it |

Progress can record planned, sampling, training, mapping, reducing, validating and
publishing, with published/invalidated/failed/conflict/cancelled outcomes. Reconcile
progress against actual artifacts and publication after restart. This design does
not claim distributed leases, work stealing, or fine-grained training checkpoints.

Budget CPU concurrency, decoded vectors, samples, centroids/rotation, per-partition
Map buffers, open uploads, sorting fan-in, dense bitsets/dictionaries, delete maps,
metadata, temporary disk and staging bytes. Do not allocate one unbounded buffer
per `M*S` pair. The existing read-byte limiter alone cannot bound this work; apply
backpressure before admitting it.

Report sampling reads, the normal full scan, retry reads, staging writes/reads,
local spill, final uploads and index-validation readback separately. The successful
path projects vector/scalar columns once after sampling, then replays encoded
staging as needed. It saves a source pass but adds durable shuffle I/O; measure the
tradeoff rather than assuming every workload becomes cheaper.

After publication or terminal abandonment, staging can be reclaimed only when no
active or resumable task still consumes it. A 1–2 day bucket TTL is an optional
operational policy, not a correctness guarantee: it must exceed the permitted
build/recovery window or explicitly make older builds non-resumable. Generation
prefix isolation does not authorize deleting still-active inputs. Old published
segments/training have separate retention for in-flight readers and cached meta;
never apply staging TTL to those objects. Cleanup may retry independently of CAS.

## 13. Implementation seams and acceptance

- Extend once-only Mount/Source resolution with both catalog revisions and durable
  table, snapshot, schema, and file identities. Add authoritative revision gates
  and the query binding check. Reuse Parquet field-ID reading and row locations.
- Share position-delete visibility and row eligibility with search; do not fork a
  second interpretation of deleted, NULL, malformed, or extreme-valued vectors.
- Add training/rotation, frozen-parameter restoration, and batch encoding around
  the existing `tarn-index` primitive. TIDX writing/reading must restore the right
  quantization context rather than deserialize Rust `Arc` identity.
- Add bounded immutable uploads, durable spill readers/writers and accepted
  manifests. Keep publication records separate from transfer and build progress.
- Add budgeted Parquet page/row-group sampling; existing scan support alone does
  not imply random vector-page sampling is implemented.
- Create orchestration modules with their first implementation; do not create
  placeholder crates merely to mirror this pipeline.

Acceptance covers shared parameters across workers, exhaustive file assignments,
one source file contributing to several segments, exact arithmetic routing and
ordinal/UUID separation, oversized/skewed partitions streamed with bounded memory,
empty input/sample/clusters/partitions, late whole-file fallback, duplicate attempts,
missing/truncated/corrupt spills, overflow and variable scalar framing, immutable
Reduce retries, lost local runs, accepted-manifest replacement and dependent output
invalidation. Verify dense bit ordering/tails, high-cardinality byte accounting,
scalar capability fallback, exact locator coverage and metric-specific selection.
Exercise crashes at each durable boundary and source/CAS races. Reduce must perform
zero source-Parquet reads; the no-retry path has only one full source scan beyond
sampling. Query fallback must not duplicate source rows. Measure recall against the
scan oracle, throughput, peak memory/disk, staging amplification, segment/Chunk sizes
and query fan-out.

Exercise Source/Mount changes during sampling, encoding, merge, upload, recovery,
and the final validation-to-CAS window. Include credential/cache-policy changes,
same-spec no-ops, change-and-restore, delete/recreate, and catalog read failures.
Verify terminal invalidation and rejection of late worker results; new-configuration
queries must reject late old meta, while already pinned queries may complete.
Snapshot advancement without a catalog change must keep its separate semantics.

## 14. Decisions to freeze with the first implementation

The static ownership, whole-file acceptance, durable shuffle, bounded reduction,
coverage and publication invariants are fixed. Implementation and measurement must
still choose:

- trainer and rotation libraries, metric-specific rules, initialization, stopping
  criteria, sampling probabilities/budgets, seeds and small-sample policy;
- durable source identity and exact versioned encodings of the build plan,
  training, spill headers/records and task/accepted/completion manifests;
- `S_max`, resource limits, segment/Chunk target tuning, scalar capability policy,
  candidate budgets and bounded upload implementation;
- source-snapshot freshness policy, revision-check intervals, quality gates,
  retention/recovery windows and the user-facing build API.

These choices preserve one frozen parameter set and routing plan, exactly one
cluster and segment per indexed row, complete file coverage and atomic publication.

The Stage 0→1 implementation froze its share of these choices with tests
pinning the behavior: the trainer (`LLOYDS_V1`), the rotation generator
(`GAUSS_GRAM_SCHMIDT_V1`), the metric-specific assignment rules, the
sampling policy (`ROW_GROUP_PRIORITY_V1`) with driver-level budget knobs
(documented defaults), the attempt/artifact identity scheme (per-attempt
completion records and generation-scoped training keys), and the
user-facing entry points (`tarn index-build` / `tarn index-resume`).
The Map implementation froze its share: the assignment rule
(`WHOLE_FILE_CONTIGUOUS_V1`, packed from a driver knob and persisted as
its own record), the spill key layout
(`indexes/<index_id>/staging/<generation>/seg_<ordinal>/from_task_<task>_<attempt>_<part>.spill`),
the task-record and accepted-manifest JSON schemas (version 1), and the
MapBudget knobs (`max_buffered_records`, `max_part_bytes`,
`max_inflight_uploads`, `max_inflight_decode_bytes`, `check_every_row_groups`
— documented defaults, driver-level). The Reduce implementation froze its
share: the per-ordinal task/record/output identity scheme
(`reduce-results/<ordinal>/<attempt>.json`, `completed-outputs.json`,
`generations/<generation>/segments/<segment_id>.tidx`), the reduce-record
and output-list JSON schemas (version 1), the sorted-run format
(`TRUN` v1, fixed-width records, disposable local disk), the
segment-local file-id rule (contributing plan files ascending, rank = local
id, URI as content identity), and the ReduceBudget knobs (`max_run_bytes`,
`merge_read_buffer_bytes`, `max_fan_in`, `upload_chunk_bytes`,
`upload_concurrency`, `temp_dir`, `check_every_parts` — documented
defaults, driver-level). The Stage-4 implementation froze its share: the
audit-run format (`TAUD` v1, 12-byte fixed-width identity records,
disposable local disk) and the `AuditBudget` knobs (`max_run_bytes`,
`run_buffer_bytes`, `max_fan_in`, `temp_dir`, `check_every_objects`), the
index-meta JSON schema (`meta_version` 1, deterministic bytes), the
publish-intent/result record schemas (version 1) and their object keys, the
verdict taxonomy (`published`/`conflict`/`unknown`, with the
fresh-intent-versus-resume distinction), and the reconciliation rules of
§11. Still open: measured budget defaults beyond the documented ones,
quality gates, retention windows, and the ANN query path that consumes the
published meta.

## 15. Implementation phases and exit criteria

Deliver five reviewable milestones. The early implementation can restrict supported
configuration, but must declare capabilities truthfully and retain the final identity,
coverage and publication contracts. A single-process Driver is the first execution
model, not a weaker file-acceptance or durability model.

| Phase | Deliverable | Exit criteria |
| --- | --- | --- |
| 1. Planning and format (implemented 2026-11) | Parameter planner, immutable identities, static routing, training/spill framing and minimal vector-only TIDX writer/reader — delivered in `tarn-index` (`plan`, `routing`, `identity`, `training`, `spill`, `tidx` modules) with committed fixtures under `tests/fixtures/` and the phase-1 experiment results in `crates/tarn-index/docs/feasibility.md` | Round-trip fixtures and corrupted/truncated input checks; arbitrary supported dimensions, overflow, empty generation/partition/cluster cases; explicit scalar capability and unknown-version behavior |
| 2. Single-process construction | Budgeted sampling/training, Map to durable spills, accepted manifests, bounded Reduce, validation and CAS; basic restart from durable boundaries — implemented in `tarn-index-build` through the frozen output list and beyond (2026-11): budgeted row-group sampling, the seeded trainer, frozen training artifacts + per-attempt completion records, the frozen whole-file Map assignment, the one full scan with bounded spill persistence, per-task attempt selection over durable records, the immutable accepted manifest, Reduce — one bounded merge per ordinal over the accepted manifest, streaming immutable TIDX assembly with explicit empty results, the bounded upload with worker-side bounded readback, per-ordinal completion records and the frozen output list — and Stage 4: the generation-wide validation (artifact re-verification, the exact per-row spill↔locator identity audit) and the CAS publication of the index meta with the publish intent/result records and their reconciliation rules — all under the single-process Driver (revision gates, bounded periodic checks, cooperative cancellation, record-driven recovery) with the root binary's `tarn index-build`/`tarn index-resume` | A pinned small snapshot has exactly one locator per eligible row; late file fallback, duplicate attempts, process restart, revision changes, CAS conflicts and unprovable publication outcomes are correct; skewed segments larger than memory still finish with bounded working sets |
| 3. ANN query integration | Meta binding, centroid selection, arithmetic routing, Chunk loading/cache, RaBitQ candidate generation, Parquet refinement and supplemental scan merge | Compare row identities, exact refinement and fallback with the scan oracle; report recall separately; corruption/stale bindings/unsupported predicates discard all ANN contributions and scan the complete pinned snapshot |
| 4. Scalar filtering | Complete dictionaries, dense postings, NULL/NaN masks, three-valued predicate execution and optional cluster pruning | Differential tests for full predicates before candidate truncation; high-cardinality workloads respect actual payload and memory budgets, with explicit capability fallback |
| 5. Multiple workers and performance | Run existing task contracts across hosts, improve bounded scheduling/transfer and measured hot paths | Cross-host retries/crashes preserve unique coverage and immutable outputs; measure throughput, request counts, I/O amplification, tail latency and resource peaks |

In phase 1, also perform small feasibility experiments for page-sampling physical
I/O, metric/rotation/centroid correctness, training quality and dense bitmap size
growth. Use offline exact-query comparisons before a production ANN service exists;
these results can change tuning or implementation choices before the writer hardens.
Exact header/record fixtures should land with their working reader/writer, not as
placeholder crates or an unsupported compatibility promise.

Fixed-format test fixtures pair stored bytes with independently specified expected
values. They catch same-version layout or semantic changes that a new writer and
reader might otherwise share. There are no deployed TIDX files to migrate today;
phase 1 does not require a multi-version compatibility layer. Persisted published
formats retain their declared version's meaning. Spill/build recovery may reject
software-version changes unless that compatibility is explicitly supported.

Phase 2 must already include file-level atomic acceptance, unique attempt selection,
immutable Reduce outputs, bounded memory and revision/CAS guards. Waiting for the
multi-host phase to add them would change the core protocol. Stage recovery may
rerun a whole task; distributed leases and fine-grained checkpoints are unnecessary
for this milestone. Durable staging should use the storage abstraction from the
start, with a local backend for small tests and an object-store integration check.

Phases 2–3 may initially support vector-only builds with a stated metric set. Any
query requiring an unavailable scalar index executes the complete scan path; do
not truncate ANN candidates and then apply the unsupported predicate. Phase 4 adds
filter acceleration under the existing query semantics. Hardware-specific SIMD,
more aggressive range coalescing, cache tuning and multi-host scheduling follow
measured bottlenecks; they do not weaken earlier correctness/resource gates.
