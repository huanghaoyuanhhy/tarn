# Tarn Search Execution Design

[简体中文](search.zh-CN.md)

Status: draft. This document designs the search data plane — the `tarn-query` and
`tarn-format-parquet` crates — taking DuckDB's execution model as the reference
point. The API contract is the [MVP design](en.md) §3.3/§4; the crate sketch it
fills in is the [architecture](arch.md) §4.

## 1. Scope and shape of the problem

Inputs that already exist:

- `SearchQuery { vector, top_k, filter, columns }` and the `Filter` AST
  (`tarn-core/query.rs`), plus `SearchHit { id, score, fields }`.
- `MountSpec.vector_schema` (`VectorSchema { column, metric, dimension }`,
  metric = cosine default, l2, ip) and `CachePolicy` (`tarn-core/mount.rs`).
- `IcebergReader::current_snapshot` → `TableSnapshot { schema, data_files }`
  with per-file `FileStatistics` (min/max bounds, null counts) — the pruning
  substrate.

The engine is a **brute-force vector scan**: prune what statistics can prune,
fetch only the columns a query needs, compute distances vectorized, keep a
bounded Top-K, and fetch payload columns only for the surviving k rows. This is
deliberately the same role DuckDB gives a plain scan: the execution model, not
an ANN index, is the correctness and performance baseline. The planned index
plane (immutable artifacts and a stable index-meta.json) plugs in later as an
additional scan source behind the same seam (§14).

The cost model makes the pipeline's priorities concrete. One million 768-dim
f32 vectors are ~2.9 GB of raw vector data; Parquet compresses float payloads
poorly (~1.2–1.5×), so a full unfiltered scan over object storage is
seconds-to-tens-of-seconds of I/O regardless of how fast the kernels are.
Everything in this design serves three goals, in order: fetch fewer bytes
(pruning, column projection, late materialization), overlap the bytes in
flight (bounded parallel pump), and make the CPU side auto-vectorized and
cache-friendly so it never becomes the bottleneck.

## 2. What we take from DuckDB — and what we don't

| DuckDB concept | Tarn decision |
| --- | --- |
| Vectorized engine: `DataChunk` of fixed-size `Vector`s (2048) | `RowBatch`: one row-group slice — flat `f32` values + per-row offsets for the vector column, typed arrays for filter columns |
| Selection vectors after filters | Per-batch row mask (`u64` bitset) composed by AND/OR/NOT, compacted to a selection before the distance kernel runs |
| Morsel-driven parallelism (data-parallel within a pipeline) | Per-file async task walking row groups; each row group is processed in fixed row-range slices ("morsels"); fan-out bounded by task count and in-flight bytes |
| Pipelines with pipeline-breaking sinks | Each morsel runs one mini-pipeline: fetch → filter → distance → sink into a local bounded Top-K heap; global merge at the end |
| Top-N bound tightening | Heap threshold prunes heap churn within a morsel; a shared atomic threshold is a measured follow-up (it cannot skip distance work, §8) |
| Zone maps (row-group min/max) | Two levels with one evaluator: Iceberg manifest bounds (file level, JSON-typed) and Parquet footer min/max (row-group level, typed); page index is a third level, later |
| Late materialization | Payload columns and the hit id are fetched only for the final k rows (§9) |
| Baseline SIMD, no runtime dispatch (auto-vectorization; speed comes from the execution model) | Distance kernels are multi-accumulator chunk loops — no `unsafe`, no `target_feature`, no nightly (§7) |

Deliberately **not** taken: the pull-based volcano loop (latency-dominated
object storage wants an async push pump with fan-out, not a synchronous pull
chain), a general expression engine (the `Filter` AST is the whole grammar),
joins/aggregations/spilling (Top-K is k-bounded and tiny), and code
generation. One engine, one query shape — done well.

## 3. Crate placement and dependency rules

```text
tarn-core        + FileStatistics, DataFileInfo (moved from tarn-format-iceberg),
                   MountSpec.id_column (§9) — pure vocabulary, no new deps
tarn-query (new) | plan / prune / filter / batch / source / scan /
                 | distance / topk / project / search
                 └─ depends on: tarn-core
tarn-format-parquet (new)
                 | footer + column-chunk reader over the object store,
                 | implements tarn-query's scan seam
                 └─ depends on: tarn-query, tarn-storage, tarn-core
tarn-storage     + ObjectStore::read_range (HTTP byte-range reads)
tarn-format-iceberg  unchanged behavior; re-exports core types it moved to core
root crate       + SearchService (composition beside MountService), POST /v1/search
```

The dependency direction follows the architecture doc's rule that a format
adapter "expose[s] a query-facing planning/scanning interface": the execution
contract (`RowBatch`, the scanner seam) is owned by its consumer `tarn-query`;
the Parquet adapter implements it. Dispatch is static — the executor is
generic over the seam — so no `dyn`/`async-trait` and no `Arc<dyn Trait>`
per the architecture rules. Composition (which scanner for which mount)
stays in the root crate until `tarn-namespace` lands.

Two consequences worth stating:

- `FileStatistics` and `DataFileEntry` are format-neutral data consumed by
  planning in another crate, so they move to `tarn-core` (renamed
  `DataFileInfo`). `TableSnapshot` stays in `tarn-format-iceberg` — it carries
  Iceberg snapshot semantics — and the query layer receives only
  `schema + Vec<DataFileInfo>`.
- The executor never sees credentials: the view carries the `ObjectStore`
  built by `DataPlane` for the resolved Source (§4.1).

## 4. The request-scoped view and the two reader seams

Search sits on two readers with clean boundaries. This is the "reader
abstraction" of this design: metadata readers decide *which files are
visible*, data readers decide *how bytes become typed rows*. Between them
stands one contract that shapes both: the request-scoped view.

### 4.1 The request-scoped view (`ResolvedMount`)

A request resolves the mount exactly once, at entry: catalog mount record →
Source record → format reader → snapshot. The result is a self-contained view
that owns everything execution needs and nothing else. Index integration adds
the two revision fields below to the view; they are proposed design fields, not
fields already present in the current implementation:

```rust
/// Resolved once per request; immutable afterwards; lives and dies with it.
pub struct ResolvedMount {
    pub spec: MountSpec,           // cloned at resolve time: vector column, metric, id column
    pub mount_revision: String,   // proposed: revision of the resolved Mount record
    pub source_revision: String,  // proposed: revision of the resolved Source record
    pub snapshot_id: Option<i64>,
    pub schema: Schema,
    pub files: Vec<DataFileInfo>,  // this snapshot's alive data files + statistics
    pub store: ObjectStore,        // data-plane operator of the resolved Source
}
```

Resolution must freshly establish the current Mount and Source records; stale
catalog cache entries cannot hide a revision change. The request mount path and
`spec.source`, together with these revisions, identify the configuration that an
index binding must match (§14). This is a request-local copy of resolved records,
not Source/Mount MVCC or retained catalog history. Revisions describe configuration;
they do not replace snapshot, schema, or physical file-identity validation.

Its lifetime is the request's, and two properties follow.

**Immutable for the duration of the request.** The view holds cloned plain
data — a spec, a schema, a resolved file list. The Iceberg snapshot behind it
is immutable (writers commit new snapshots; they never mutate files a
resolved snapshot references), and the view's `ObjectStore` handle keeps the
data-plane operator alive even if the Source is re-registered and the
`DataPlane` cache evicts the old entry mid-flight. Concurrent unmounts,
Source updates, and table commits therefore cannot change what an in-flight
request reads — the same contract the Mount DELETE documents ("a query that
already resolved the mount may finish with its in-memory mapping"). The one
residual exposure is outside Tarn's control: an external engine expiring old
snapshots can delete a data file mid-read; Iceberg's min-snapshot-age is the
lakehouse-side guard.

**Execution never re-resolves.** From the view on, no code path touches the
catalog, the Source record, or the `DataPlane`: readers open files through
`view.store`, planning consumes `view.files` and `view.schema`, and the
Top-K/projection phases see nothing else. This is what makes the executor
testable without a catalog, and it is the seam the index plane later replaces
wholesale (§14).

All resolution failures — request-level (missing mount, catalog store down)
and observed (missing Source, missing table, invalid vector column, corrupt
metadata, unreachable store) — surface at construction. Afterwards,
execution can only fail on scan/store errors (§10).

The view is metadata-sized (KBs even for thousands of files), so resolving
per request without a cache is viable; the `CachePolicy` TTL cache (§15) is
a latency optimization shared with Mount GET, and the contract is unchanged
whether the snapshot was freshly read or served from a cache. Snapshot metadata
caching is distinct from configuration resolution: use the freshly resolved
revisions to choose the appropriate cache entry and never reuse a snapshot view
from another configuration revision.

### 4.2 Metadata reader (exists)

`IcebergReader::current_snapshot` already produces the schema, the alive
data files of the current snapshot, and their statistics; view construction
(§4.1) is exactly this call plus the Source/store resolution behind it. A
raw-`parquet` Mount later produces the same `Vec<DataFileInfo>` by listing
keys and reading footers — the scan layer never learns which format produced
the view's file list.

### 4.3 Data reader (new: `tarn-format-parquet`)

One concrete reader, because every scanned file is Parquet regardless of table
format (Iceberg data files are Parquet; `milvus_backup` writes Parquet too).
Readers are opened through the view's `ObjectStore` (§4.1) and take no other
context. Contract:

```rust
/// Metadata pass: footer → row-group layout, per-column chunk
/// byte ranges (offset/len) and typed min/max for row-group pruning.
pub fn metadata(&mut self) -> Result<FileLayout, ScanError>;

/// Scan pass: one row-group slice as a RowBatch — the vector field
/// plus the filter fields the plan resolved. Dictionary encoding is
/// resolved into plain values; nullability is explicit.
pub fn scan_batch(&mut self, row_group: usize, rows: Range<usize>,
                  columns: &ScanColumns) -> impl Future<Output = Result<RowBatch, ScanError>>;

/// Projection pass: k surviving rows' values for the id and payload fields.
pub fn fetch_rows(&mut self, row_group: usize, rows: &[usize],
                  fields: &[Field]) -> impl Future<Output = Result<ProjectionBatch, ScanError>>;
```

(the exact async-trait shape — AFIT over a generic executor — is settled at
implementation; the seam stays static-dispatch.)

**Projection by field id.** The read contract's column identity is the
field's stable id, carried on the domain `Field` (`tarn-core`): the plan
resolves the query's names against the snapshot schema, and every request the
scanner sees — filter fields, vector field, projection — travels with its id,
current name, type and nullability. This is the Iceberg projection rule: ids
are assigned when a field is added and never reused, so files resolve columns
by the ids embedded in their footers. Renames keep identity in files written
under old names; a field deleted and re-added under the same name gets a
fresh id that old files cannot answer — they serve all-null rows for it when
the field is nullable (and fail the scan for required fields, since
added-required columns with defaults are unsupported). Manifest and footer
statistics stay keyed by field id end to end. Files whose schema carries no
embedded ids are refused rather than name-matched. The one exception is
position-delete files: their two-column schema is pinned by name in the
Iceberg spec and carries no evolution.

Implementation notes that matter:

- **Byte ranges, not streaming.** Footer = last KB of the object; column
  chunks are fetched as `ObjectStore::read_range` GETs and handed to the
  `parquet` crate as in-memory `Bytes` (`ChunkReader` is implemented for
  `Bytes`), which decodes pages, dictionary/RLE, and levels. No Arrow in the
  MVP: the pipeline needs exactly two column shapes — `list<float32>` and the
  scalar filter/projection types — and `RowBatch` is our own vocabulary.
  Escape hatch: if scalar variety or list handling grows, reconsider the
  crate's `arrow` feature for decoding.
- **`list<float32>` decode** walks the standard 3-level LIST structure from
  def/rep levels: row boundaries are `rep == 0` marks, definition levels mark
  null vectors (row excluded from scoring) and null elements. Legacy 2-level
  lists are rejected as `Unsupported`.
- **Page index (offset index), when present, gives sub-chunk granularity:**
  fetch only the pages covering the requested row range (§6), and skip
  all-empty vector pages after filtering. Absent index → chunk granularity;
  correctness never depends on it.

### 4.4 `RowBatch` — the Vector analog

```rust
pub struct RowBatch {
    pub rows: Range<usize>,                // file-local row ids (memory indices)
    pub vector: VectorColumn,              // values: Vec<f32> (flat), offsets per row, validity
    pub scalars: BTreeMap<FieldId, ScalarColumn>, // typed arrays: Bool/I32/I64/F32/F64/Str
}
pub struct Selection(pub Vec<usize>);      // compacted from a row mask
```

Row ids, element offsets and selections are `usize`: a batch is
memory-bounded, so the scan vocabulary uses the memory index type; only
object-store offsets and byte sizes stay `u64`. Parquet's `i64` metadata
counts convert once at the scanner boundary, where a negative count is
corrupt metadata.

Filter evaluation produces a row mask (bitset) per batch; AND/OR/NOT are bit
operations over SQL TRUE/UNKNOWN state, and the final mask retains only TRUE
rows. It compacts to a `Selection` that drives gathering rows' vector slices
for the kernel. Nulls require explicit `is_null` / `is_not_null` predicates.

## 5. Planning

`plan(&ResolvedMount, query)` validates and reduces before any byte is fetched;
every failure here is request-level (400):

- **Schema checks:** every `filter` field and `columns` entry must name a
  field of the snapshot schema; the literal in each comparison must coerce to
  the field's `DataType` (JSON number → i64/f64 per type; `null` literals are
  rejected). `is_null` / `is_not_null` take no value and also work on list
  fields. The vector column was
  already validated as `list<float32>` at mount observation. Resolved fields
  travel through the plan by stable field id (§4.3) — the schema's names are
  for the API, the ids are for the files.
- **Id column** resolution (§9).
- **File pruning:** the bounds evaluator (§5.1) runs the filter against each
  file's `FileStatistics`; certainly-false files are dropped before the pump.
- **Row-group pruning:** the same evaluator over footer min/max inside the
  per-file task.
- **Dimension check:** the query's length is checked against the mount's
  declared `vector_schema.dimension` at resolution time, before any table
  metadata is read (§4.1). The scan additionally checks each decoded row
  against the same declaration (an Iceberg `list<float32>` carries no length):
  query length ≠ declared dimension → 400, row dimension ≠ declared → 400.

### 5.1 Bounds evaluator (one evaluator, two granularities)

Each predicate conservatively derives whether it may be TRUE, FALSE, or UNKNOWN
over a file's/row-group's value domain, using min/max bounds and null counts.
`AND`/`OR` combine those possibilities; `NOT` exchanges TRUE/FALSE and preserves
UNKNOWN. Missing or out-of-vocabulary statistics preserve all possibilities. A block is pruned
only when it cannot contain a TRUE row; the public result is just `Prune` or
`Scan`, never a SQL truth value for the caller to negate. Null counts give
`is_null` / `is_not_null` precise pruning, and all-null blocks cannot satisfy
ordinary comparisons even beneath `NOT`, because SQL UNKNOWN never becomes
TRUE. This is DuckDB's zone-map logic applied to manifest statistics, and it is
exactly why `FileStatistics` is JSON-typed: the same evaluator runs over typed
footer min/max via one small trait.

## 6. Execution: the morsel pump

```text
             ┌─ per-file task (bounded: min(files, max_tasks)) ──────────────┐
 ScanPlan ──►│ for each row group (footer-pruned):                           │
             │   fetch filter-column chunks (range reads)                    │
             │   for each row-range slice (~8k rows) as morsel:              │
             │     evaluate filter → mask → selection                        │
             │     fetch vector pages for the slice (skip empty pages)       │
             │     distance kernel over selected rows                        │
             │     local Top-K heap (bounded, threshold-checked)             │
             └───────────────────────────────────────────────────────────────┘
 global merge of per-task heaps → k locators (file, row_group, row)
 late projection (§9) → hits
```

- **Concurrency model:** DuckDB schedules morsels to a fixed thread pool;
  Tarn's scarce resource is object-storage latency, so the pump is async:
  one task per file (sequential row groups within a file — footer locality,
  no seeks), files in parallel, bounded by a task limit and a process-wide
  in-flight-bytes semaphore (default 64 MiB) so N concurrent queries cannot
  exhaust memory. File skew (one huge file) is accepted for the MVP; page-index
  sub-sharding of wide row groups is the follow-up.
- **Filter-then-fetch ordering:** filter columns are narrow; the vector
  column is ~D×4 B/row. Reading filters first and fetching vector pages only
  for slices whose mask is non-empty is the single biggest I/O lever when
  filters are selective. Without a page index the vector chunk is fetched
  whole — still correct, just coarser.
- **Compute placement:** kernels per morsel are ~1–10 ms; they run inline on
  the async task first. If tail latency shows under concurrent queries, move
  the kernel+heap section to `spawn_blocking` (or rayon) behind the same
  seam — a contained change because morsels are self-contained.
- **Failure semantics:** any per-file failure fails the whole query (no
  partial results for the MVP). Cancellation = dropping the pump (client
  disconnect, deadline); in-flight range reads drop with their tasks.

The facade ties the phases together and is the only type the transport sees:

```rust
pub struct SearchExecutor<S: FileScannerFactory> { /* scanner factory, limits */ }
impl SearchExecutor<_> {
    pub async fn search(&self, mount: &ResolvedMount, query: SearchQuery)
        -> Result<SearchResponse, SearchError>;
}
// SearchResponse { took_ms, returned_hits, hits: Vec<SearchHit> }
```

## 7. Distance kernels

One internal convention: **the score the heap sees is always higher-is-better**
— cosine similarity and inner product as-is, L2 as negative squared distance.
The response reports each metric's native value (L2 = distance, lower is
better); ordering semantics belong to the metric, not to the engine.

- **One kernel per metric.** L2 uses the direct difference `Σ(q−v)²` (three
  flops per element, no cancellation); inner product uses the dot product only
  (two flops); cosine is the only metric that also needs `Σv²`, so it keeps
  the fused dot + squared-norm pass with `Σq²` computed once per query. The
  expansion `Σq² + Σv² − 2·dot` is deliberately not used for L2: it subtracts
  O(|v|²) terms to produce an O(|q−v|²) result, so f32 loses every significant
  digit once the vectors are close (measured on near-duplicate trials:
  relative error up to ~2.8×, 1–4 % negative distances, up to 19 % collapsing
  to exactly 0). Zero-norm rows score 0 for cosine; NaN guards follow the
  manifest-statistics precedent (drop rather than propagate).
- **Metric dispatch per row group, not per row.** The executor matches on the
  metric once per row group and calls a generic scoring loop, so each metric
  gets its own monomorphized loop with its kernel inlined; no branch on the
  metric survives in the hot path.
- **Auto-vectorization without dispatch.** Single-output kernels use
  `as_chunks::<8>()` with a fixed inner loop updating an `[f32; 8]`
  accumulator array; cosine keeps the 4-accumulator slice form, because the
  vectorizer packs that two-output loop 4 lanes wide and scalarizes the
  8-lane variants. Two measured pitfalls dictate these shapes (benchmarked on
  this dev machine's Zen 2, harness in `.zcode/bench/`): floating-point
  reductions never auto-vectorize (exact FP semantics forbid reassociation, so
  `iter().zip().map().sum()` stays scalar), and a hand-written
  `while i + 8 <= n` unrolled loop does not vectorize either (per-element
  bounds checks survive and block the vectorizer). The same measurements
  confirm the DuckDB stance: **shape beats width**. At 768 dimensions the
  single-output kernels reach 75 ns/row (L2) and 83 ns/row (dot), i.e.
  ~18–22 GB/s per core of streaming; the fused cosine kernel is latency-bound
  at 143 ns/row (~10–12 GB/s) because its two outputs share one 4-lane chain,
  and `target-cpu=native` (AVX2 on Zen 2, which decodes 256-bit ops as two
  128-bit µops) adds only ~13%. No `unsafe`/`target_feature`/nightly enters
  the workspace (`unsafe_code = forbid`). If profiling ever demands more,
  explicit `f32::mul_add` unlocks FMA (this CPU class carries `+fma`), and
  `pulp`-style runtime dispatch is an isolated kernel-internal change.
- **Complexity:** O(selected_rows × D) flops. At 768 dimensions the
  single-output kernels run at the per-core streaming ceiling and the fused
  cosine kernel is compute-bound, so the lever is per-metric kernels rather
  than wider vectors. With the I/O numbers of §1 the kernel is still rarely
  the bottleneck for MVP scale; filtered queries get proportionally cheaper
  because only selected rows reach the kernel.

## 8. Top-K

- Per-file task keeps a bounded min-heap (capacity `top_k`) of
  `(internal_score, file_idx, row_idx)`; a full heap's worst entry is the
  local threshold — candidates below it never enter. Deterministic tie-break
  by `(file_idx, row_idx)` so identical queries return stable results.
- The global result merges the per-task heaps: at most `files × top_k`
  entries, trivially small.
- A **shared** cross-task atomic threshold (DuckDB-style Top-N tightening)
  only reduces heap churn — distance work still runs — so it is a measured
  follow-up, not MVP.

## 9. Late projection and the hit id

- The heap stores locators, never payloads. After the merge, the projection
  pass fetches the id and the requested `columns` for exactly k rows
  (`fetch_rows`, re-reading the row group's column chunks; page-index
  targeted reads later). Columns that were also filter columns are re-read
  rather than retained — retention would couple the pump's memory to the
  projection width for no MVP benefit.
- **Hit id:** `SearchHit.id` needs a source. Proposal: `MountSpec` gains an
  optional `id_column` (validated like the vector column: must name a String
  field). Default: the first non-nullable `String` field of the schema; if
  none exists, the id is the locator `"{file}#{row}"`. Flagged as a decision
  in §15 — the alternative is making it required.

## 10. HTTP surface and error mapping

The handler: resolve the mount (`MountService::view` path), execute, map.

Request-level failures follow the established categories:

| Failure | Category | HTTP |
| --- | --- | --- |
| Mount path not in catalog | `NotFound` | 404 |
| No table metadata under an Iceberg mount (`auto` with no table yet) | `NotFound` | 404 |
| Dimension mismatch, unknown filter field / column, bad literal, bad AST | `InvalidInput` | 400 |
| Source deleted; object store unreachable | `Unavailable` | 503 |
| Vector column invalid at observation, corrupt or unsupported metadata | `Internal` | 500 |

One deliberate divergence from the Mount GET status-semantics decision: Mount
GET returns 200 + `status.phase` for observed table failures because
inspection is its purpose; **search fails the request** instead, because an
empty 200 is indistinguishable from "no matches" to a search client and would
corrupt recall metrics. The error body keeps the `{"error", "message"}`
shape. Flagged in §15 in case the monitoring argument should win here too.

## 11. Observability

One `tracing` span per query with counters: `files_total/files_scanned`,
`row_groups_scanned`, `rows_scanned/rows_selected`, phase timings
(plan/scan/merge/project). No per-request cache state is authoritative, per
the architecture doc — counters only.

The response carries the request's loss vector, the input a future
cost-based optimizer reads back: `counters` (the pruning and scan work
above) and `io` — the object reads the request issued against its Source.
The meter lives at the storage adapter boundary (`ObjectStore::with_meter`):
one meter per request covers both the resolution's table-metadata reads and
the scan's data reads; catalog record reads are fixed per-request overhead
and stay unmetered. `io` splits whole-object GETs (`object_gets`) and
byte-range GETs (`range_gets`) and carries the returned `bytes_read`. No
HEAD requests are issued: pure reads take plain GETs, and the Parquet footer
probe is a suffix range. Request
counts cover issued requests whether or not they succeeded — a missing
object still costs a round trip — while bytes accumulate only for returned
data. `took_ms` rides along.

## 12. Testing

- **Kernel oracle:** each kernel vs. a naive scalar reference (exact-order
  summation) with tolerance-based comparison.
- **Pipeline oracle:** a brute-force reference executor in tests (single
  thread, no pruning, no late materialization) compared against the real
  engine on randomized fixtures — the property "filtered Top-K equals
  brute-force Top-K" is the correctness contract.
- **Fixtures:** Parquet files written with the `parquet` crate writer in
  dev-deps (dictionary/RLE variants, nulls, page index on/off), seeded
  through the existing `ram`/fs store fixtures.
- **Live suite:** the RustFS/S3 conditional-write suite gets a range-read
  sibling (byte-range correctness, page-index presence), since
  `read_range` becomes load-bearing.

## 13. Implementation order

1. `tarn-storage`: `read_range` (+ tests).
2. `tarn-core`: move `FileStatistics`/`DataFileInfo`; `MountSpec.id_column`.
3. `tarn-format-parquet`: footer/`FileLayout`, chunk reads, `list<f32>` +
   scalar decode into `RowBatch` (start: batch types land in `tarn-query`).
4. `tarn-query`: filter/plan/prune + single-file, single-thread scan → Top-K
   correctness against the oracle.
5. `tarn-query`: pump (multi-file, bounded), merge, projection, facade.
6. Root: `SearchService`, route, DTOs, error mapping, tests.
7. Perf follow-ups, each measured: page-index sub-ranges and empty-page skip,
   row-group sharding, shared threshold, kernel tuning.

## 14. Index plane integration

The index plane plugs into candidate generation and reuses filter semantics,
exact distance kernels, Top-K and late projection. `FileScanner` continues to
serve Parquet scans and source-row fetching. The mount references a stable index
meta key. If establishing that reference requires a Mount update, it must finish
before the build captures BuildPlan.mount_revision; build and publication do not
later mutate the Mount to attach the index or switch generations. The reference's
API representation is not yet fixed. Each generation shares frozen index training
parameters and global cluster identities. Lightweight page sampling precedes one
full Map scan on the normal, failure-free path; retry reads are counted separately.
Map tasks encode rows into durable S3 spill objects. A frozen acceptance manifest
selects one successful attempt per input range and accepts only complete files;
a late file fallback withdraws all of that file's contributions. Reducers consume
only the accepted spill objects, without reading source files again.

Before Map begins, the build freezes K global clusters and S logical segment
partitions, with `1 <= S <= K`. Cluster c belongs to partition `floor(c*S/K)`;
each nonempty partition produces one immutable segment. This assignment is fixed
even when a cluster or partition exceeds the soft byte target, and does not
promise balanced sizes. Bounded sort runs, merging and Chunks keep working memory
bounded while preserving each cluster's contiguous Chunks in its owning segment.
A segment is a storage object, not a source-file boundary or an independently
trained index.

Each query pins the freshly resolved Source/Mount revisions, a source snapshot,
and one complete index meta JSON. Before trusting any indexed or scan-only
coverage, compare the meta binding's `source_name`, `source_revision`, `mount_path`,
and `mount_revision` with the request view (§4.1). A mismatch disables ANN and
scans the request's independently pinned snapshot. Missing Source/Mount records
or failed catalog reads retain the existing resolution errors. Any actual
configuration revision change, including credentials and cache policies, makes
an old index ineligible for that new configuration; no-op PUTs preserve revisions,
while deletion/recreation generates new ones. An in-flight query already pinned
to the old configuration may finish. Unchanged revisions still require snapshot,
schema, file identities, and the other index bindings to match.

After binding validation, select global clusters using the shared parameters.
For a nonempty indexed generation, index meta inlines `cluster_routing` with
`version: 1`, `strategy: "RANGE_UNIFORM"`, `num_clusters: K`, `num_segments: S`
and `empty_segment_ordinals`. Compute `segment_ordinal = floor(c*S/K)`;
`segments[]` maps each nonempty ordinal to its segment UUID and object key.
An explicitly empty partition has no segment object. In a nonempty segment,
ClusterDirectory contains every cluster in its assigned range, including empty
clusters with zero rows and zero Chunks. The local cluster ID is
`c - ceil(segment_ordinal*K/S)`; its directory entry supplies the Chunk range.
There is no separate global route artifact. `nprobe` counts global clusters,
regardless of the segment count or Chunk count.

Once the owning segment's scalar metadata is loaded, ClusterEquality can prune
the entire cluster because that segment holds all its rows. Its codec remains
independent of LocalScalarIndex, which uses a dense bitset per term over the
Chunk's row domain; sizing accounts for every stored term and NULL/NaN mask.
Whole-file coverage belongs to the generation:
`indexed_files` and `scan_files` partition the snapshot's files, while one indexed
file's rows may appear in several segments. ANN candidates are refined against
the source vectors before being merged with exact results from `scan_files`.
Refinement does not recover candidates omitted by ANN, so exact global Top-K
continues to use the scan path.

In the first version, an unusable required index artifact or missing index support
for the complete scalar predicate abandons the request's ANN path: discard all ANN
candidates and scan the pinned source snapshot. Scanning only a damaged segment's
referenced files would overlap rows in healthy segments. Source read failures
retain their existing error behavior; they must not become successful partial
results. Invalid queries are still rejected by the existing query compiler.

After all immutable artifacts are written and validated, CAS replaces
index-meta.json to publish the complete generation; rebuilds do not update the
mount to switch generations. Builds capture the same configuration binding and
check the current revisions at phase boundaries, resume, and before publication;
an observed change ends the build as `invalidated`. A resume with matching revisions
retains its original pinned source snapshot instead of following the latest one.
Source/Mount checks and index-meta CAS are separate operations: a change between
them may still let old meta be written late. CAS makes the complete artifact set
visible, while the query's binding check prevents using it under new configuration.
This does not require Source/Mount history or guarantee immediate worker shutdown.
Old objects remain until in-flight readers and cached older meta records no longer
need them. Brute force remains the fallback
and correctness oracle. See the [TIDX design](tidx.md) for publication, file layout,
and reading contracts, and the [Index build design](index-build.md) for sampled
training, static routing, durable spill, resource limits, and recovery. Training,
the builder and TIDX persistence remain planned; `tarn-index` currently provides
RaBitQ quantization primitives only.

## 15. Open questions

1. **Observed-failure status for search** — fail the request (recommended
   here) vs. 200 + `status.phase` for consistency with Mount GET.
2. **`id_column`** — optional with default-first-string (proposed) vs.
   required on the Mount.
3. **Freshness/TTL** — snapshot cache semantics (`metadata_ttl_seconds`, `-1`
   pinning) shared by Mount GET and search; interacts with how stale a
   "current" snapshot may be served.
4. **Config surface** — concurrency knobs (max tasks, in-flight bytes,
   deadline) as a `[search]` TOML section vs. internal constants for the MVP.
5. **Scale ceiling** — at what corpus size brute-force over object storage
   stops being acceptable, which sets the index plane's priority.
