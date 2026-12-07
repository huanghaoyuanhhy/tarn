# Tarn Search Execution Design

[简体中文](search.zh-CN.md)

Status: the brute-force scan path and the first ANN query chain are both
implemented (2026-11). The build side runs sampling, training, Map, Reduce,
whole-generation validation and publication through the immutable index-meta
version chain; the query side lands the rule planner (Scan/Ann), bounded TIDX
range reads, RaBitQ candidate generation, in-index SQ8 refine rescoring of the
candidate pool, the
`scan_files` supplement merge, request-level fallback, and the mode/ann HTTP
vocabulary. Cache integration, page-index reads and adaptive
probing remain future work (§13, §15). The scan model takes DuckDB as its
reference. See the [MVP design](en.md) §3.3/§4 and [architecture](arch.md) §4
for the original API and crate layout.

## 1. Scope and shape of the problem

Inputs that already exist:

- `SearchQuery { vector, top_k, filter, columns }` and the `Filter` AST
  (`tarn-core/query.rs`), plus `SearchHit { id, score, fields }`.
- `MountSpec.vector_schema` (`VectorSchema { column, metric, dimension }`,
  metric = cosine default, l2, ip) and `CachePolicy` (`tarn-core/mount.rs`).
- `IcebergReader::current_snapshot` → `TableSnapshot { schema, data_files }`
  with per-file `FileStatistics` (min/max bounds, null counts) — the pruning
  substrate.

The baseline is a **brute-force vector scan**: prune what statistics can prune,
fetch only the columns a query needs, compute distances vectorized, keep a
bounded Top-K, and fetch payload columns only for the surviving k rows. This is
deliberately the same role DuckDB gives a plain scan: the execution model, not
an ANN index, is the correctness and performance baseline. The ANN path adds
global IVF cluster selection, TIDX candidate generation, in-index SQ8 refine
rescoring of the candidate pool,
and exact scanning of uncovered files (§14). Both paths share exact distance
kernels, final Top-K and late projection.

A rule-based planner chooses `Scan` or `Ann` from the request mode, fixed source
view and available index capabilities (§5). There is no cost-based optimizer
(CBO), cost estimation or separate `Hybrid` plan. An `Ann` plan carries its
`scan_files`: these are the same snapshot's files deliberately left unindexed by
the build. The first version serves unfiltered ANN, requires the same source
snapshot as the index, and falls back to the complete pinned snapshot when an
index cannot be used. The default mode is `auto`; callers explicitly request
`exact` when they require global exact Top-K (§10).

The workload explains the pipeline's priorities. One million 768-dim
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
tarn-core        | request/response vocabulary, schema, file identity, MountSpec
tarn-index       | pure index algorithms and persistent codecs;
                 | proposed shared IndexMeta/binding and query preprocessing
tarn-query       | binding / rule planning / scan / ANN / SQ8 refine rescoring /
                 | filter / distance / topk / projection / search
                 └─ depends on: tarn-core, tarn-index (proposed)
tarn-format-parquet
                 | footer + column-chunk reader;
                 | implements tarn-query's scanner seam
                 └─ depends on: tarn-query, tarn-storage, tarn-core
tarn-storage     | object/range reads, metering and byte limits
tarn-format-iceberg  resolves the source snapshot and its visibility
root crate       | SearchService, source/index-store adapters, HTTP composition
```

The dependency direction follows the architecture doc's rule that a format
adapter "expose[s] a query-facing planning/scanning interface": the execution
contract (`RowBatch`, the scanner seam) is owned by its consumer `tarn-query`;
the Parquet adapter implements it. Dispatch is static — the executor is
generic over the seam — so no `dyn`/`async-trait` and no `Arc<dyn Trait>`
per the architecture rules. Composition (which scanner for which mount)
stays in the root crate until `tarn-namespace` lands.

`tarn-query` also owns the statically dispatched index-reading seam; the root
composition supplies its storage adapter. The pure `tarn-index` crate owns TIDX
decoding and validation, published meta vocabulary, and shared normalization,
rotation and centroid-ranking kernels. Neither planning nor query execution
depends on `tarn-index-build` or consumes its intermediate records. Source data
and Tarn-owned index artifacts have distinct store handles. The executor receives
reader capabilities, never credentials or catalog access.

Two consequences worth stating:

- `FileStatistics` and `DataFileInfo` are format-neutral vocabulary in
  `tarn-core`. `TableSnapshot` stays in `tarn-format-iceberg`, which owns Iceberg
  snapshot semantics. Query planning receives the resolved schema, files,
  position deletes and binding identities through the fixed source view.
- The executor never sees credentials: the view carries the `ObjectStore`
  built by `ObjectStoreCache` for the resolved Source (§4.1).

## 4. The request-scoped view and the two reader seams

Search sits on two readers with clean boundaries. This is the "reader
abstraction" of this design: metadata readers decide *which files are
visible*, data readers decide *how bytes become typed rows*. Between them
stands one contract that shapes both: the request-scoped view.

### 4.1 The request-scoped view (`ResolvedMount`)

A request resolves the mount exactly once, at entry: catalog mount record →
Source record → format reader → snapshot. The result is a self-contained view
that owns everything execution needs and nothing else. Index integration must
retain the revisions and table identity that search currently drops. The
following is the proposed view; `SourceIdentity` and `TableIdentity` stand for
validated identities shared with the publication contract, not new runtime APIs:

```rust
/// Resolved once per request; immutable afterwards; lives and dies with it.
pub struct ResolvedMount {
    pub spec: MountSpec,           // cloned at resolve time: vector column, metric, id column
    pub mount_path: MountPath,
    pub mount_revision: String,
    pub source_revision: String,
    pub source_identity: SourceIdentity,
    pub table_identity: TableIdentity,
    pub metadata_location: String,
    pub snapshot_id: Option<i64>,
    pub schema: Schema,
    pub files: Vec<DataFileInfo>,  // this snapshot's alive data files + statistics
    pub position_deletes: Vec<DeleteFileInfo>,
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
`ObjectStoreCache` evicts the old entry mid-flight. Concurrent unmounts,
Source updates, and table commits therefore cannot change what an in-flight
request reads — the same contract the Mount DELETE documents ("a query that
already resolved the mount may finish with its in-memory mapping"). The one
residual exposure is outside Tarn's control: an external engine expiring old
snapshots can delete a data file mid-read; Iceberg's min-snapshot-age is the
lakehouse-side guard.

**Execution never re-resolves.** From the view on, no code path touches the
catalog, the Source record, or the `ObjectStoreCache`: readers open files through
`view.store`, planning consumes `view.files` and `view.schema`, and the
Top-K/projection phases see nothing else. This is what makes the executor
testable without a catalog. ANN reuses this same fixed view (§14); execution
does not replace it by loading a newer source snapshot or index meta.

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

### 4.3 Data reader (`tarn-format-parquet`)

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

These signatures illustrate the contract; the implemented `FileScanner` uses
async methods with static dispatch. The ANN path does not fetch source vectors:
candidates are rescored in-index from their captured SQ8 refine blocks (§14.5),
so `fetch_rows` serves only scalar projection.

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
- **Page index (offset index) gives sub-chunk granularity for late
  projection:** the footer's offset index (read once per file on the first
  projection, one ranged GET) maps the requested rows onto the pages covering
  them, and only that byte window is fetched and decoded; a dictionary page
  forces the window to start at the chunk start. Absent index → chunk
  granularity; correctness never depends on it. Still a follow-up: skipping
  all-empty vector pages after filtering (§6), and page-level min/max
  pruning via the column index.

### 4.4 `RowBatch` — the Vector analog

```rust
pub struct RowBatch {
    pub rows: Range<usize>,                // file-local row ids (memory indices)
    pub vector: VectorColumn,              // values: Vec<f32> (flat), offsets per row, validity
    pub scalars: Vec<ScalarColumn>,        // slot n == ScanColumns.scalars[n]
}
pub struct Selection(pub Vec<usize>);      // compacted from a row mask
```

`CompiledFilter` leaves address scalar columns by these dense, plan-local
slots. `SearchPlan.filter_fields` maps each slot back to its stable field id
for file resolution and statistics pruning. Every scanner emits scalar columns
in `ScanColumns.scalars` request order, including all-null columns synthesized
for absent nullable fields; it never sorts them by field id.

Row ids, element offsets and selections are `usize`: a batch is
memory-bounded, so the scan vocabulary uses the memory index type; only
object-store offsets and byte sizes stay `u64`. Parquet's `i64` metadata
counts convert once at the scanner boundary, where a negative count is
corrupt metadata.

Each scalar column is a typed values buffer plus separate validity
(`enum Validity { AllValid, AllNull, Bits(Vec<u64>) }`): the filter hot path
compares raw values with no per-row `Option` unwrapping, null slots hold the
element default (readable, never meaningful), and a fully valid or fully null
column skips the bitmap entirely. Strings live in one UTF-8 arena addressed by
`u32` offsets, where a null row is a zero-length span — validity, not the
arena, separates null from `""`. The decoder produces this layout directly
(required and null-free numeric chunks move the decoded buffer wholesale;
strings append into the arena as they decode), and row-group slicing trims the
decoded buffers in place.

Filter evaluation keeps the compiled tree's shape and walks it per batch;
the leaves are typed kernels that dispatch once on (column type, literal
type, operator) and compare raw values one pass per 64-value chunk, packing
hits into the same `u64` word layout as the row mask. Validity (and, for
floats, a NaN mask) composes word-wise afterwards, so nulls never enter the
comparison loop. AND/OR/NOT compose a (TRUE, FALSE) mask pair in place —
TRUE-intersect/FALSE-union, the mirror image, and a swap; UNKNOWN is the
complement of their union — and the final mask retains only TRUE rows. It
compacts to a `Selection` that drives gathering rows' vector slices for the
kernel. Nulls require explicit `is_null` / `is_not_null` predicates, which
read validity directly.

## 5. Rule-based planning

Planning has two steps: bind and validate the query against the fixed source
view, then choose an access path from known conditions. The current `plan.rs`
`SearchPlan` primarily supplies binding, type checks, filter compilation and
projection resolution. Here it is conceptually called `BoundQuery`; the new
`SearchPlan` combines that binding with an access path. These are proposed types,
not a requirement to perform a naming-only refactor first.

```text
SearchQuery + fixed source view → bind → BoundQuery
BoundQuery + optional index assessment → choose_access → SearchPlan
```

Binding precedes optional index reads and data scanning; source metadata needed
to obtain the schema has already been read during resolution. An absent index,
unsupported predicate or empty input never bypasses request validation.

Binding failures are request errors (400), including:

- **Schema checks:** every `filter` field and `columns` entry must name a
  field of the snapshot schema; the literal in each comparison must coerce to
  the field's `DataType` (JSON number → i64/f64 per type; `null` literals are
  rejected). `is_null` / `is_not_null` take no value and also work on list
  fields. The vector column was
  already validated as `list<float32>` at mount observation. Resolved fields
  travel through the plan by stable field id (§4.3) — the schema's names are
  for the API, the ids are for the files.
- **Id column** resolution (§9).
- **Dimension check:** the query's length is checked against the mount's
  declared `vector_schema.dimension` at resolution time, before any table
  metadata is read (§4.1). The scan additionally checks each decoded row
  against the same declaration (an Iceberg `list<float32>` carries no length):
  a query dimension mismatch is a 400; source-row dimension errors retain the
  existing scan error behavior.

`BoundQuery` owns the validated vector, metric, Top-K, typed predicate and
resolved vector/filter/id/projection fields. File statistics prune the files
selected for scanning after binding; row-group statistics prune after execution
loads the footer. These are semantically safe skip rules, independent of
selectivity estimates or a cost model.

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

### 5.2 Access plan

```rust
// Conceptual types: FileRef preserves the original source-view file_idx.
struct SearchPlan {
    bound: BoundQuery,
    access: AccessPlan,
    reason: PlanReason,
}

enum AccessPlan {
    Scan { files: Vec<FileRef> },
    Ann {
        index: ValidatedIndex,
        nprobe: usize,
        candidate_limit: usize,
        scan_files: Vec<FileRef>,
    },
}
```

`FileRef` refers to the original fixed source view, preserving file identities
and ordering when a plan scans a subset. `ValidatedIndex` pins a complete meta
whose binding and coverage have passed the checks in §14.1. It does not imply
that every segment payload has already been read and validated. These are
design types; exact Rust ownership and signatures land with implementation.

The planner performs no catalog or object-store I/O. The composition layer
resolves the source, binds the query, and, only for `auto`, obtains the index
assessment needed by access selection. Invalid requests fail before optional
index reads. Training/segment loading and selected Chunk discovery belong to
execution; a later failure does not retroactively make the input query invalid.

`Scan.files` normally covers the full fixed snapshot; only a verified generation
with zero indexed searchable rows may reduce it directly to `scan_files`.
`Ann.scan_files` contains the same snapshot's unindexed files, not an additional
`Hybrid` branch or an old index combined with new files. Both paths share exact
Top-K and final projection.

### 5.3 Access-path rules

An omitted `mode` means `auto`. Apply these rules in order after binding;
a full scan means the request's fixed source snapshot, subject to the same safe
predicate pruning as today:

| Condition | Plan or result |
| --- | --- |
| Invalid request, mode or ANN controls | Request error; do not use fallback to hide it |
| `mode = exact` | `Scan` over the source files; do not read index meta |
| Index absent, unreadable, unsupported, invalid, or binding/coverage mismatch | `Scan` over the source files with a reason |
| Validated generation has zero indexed searchable rows | `Scan` over its `scan_files`; an empty list gives no hits |
| Index cannot evaluate the complete predicate before candidate truncation | `Scan` over the source files; first-version pure-vector indexes take this branch for every non-null filter |
| Query cannot use the frozen preprocessing, such as a zero-norm cosine query | `Scan` over the source files |
| All eligibility conditions pass | `Ann` with the fixed index, effective controls and declared `scan_files` |

The zero-indexed-row shortcut requires verified full coverage and row eligibility
under the same snapshot; a missing training object or segment is not proof that
an index is empty. Source/Mount resolution failures remain request failures.
`Ann.scan_files` supplies same-snapshot coverage; it is not a third plan or mode.

These rules ask whether the index can execute the query correctly under ANN's
contract, not whether it is cheaper than scanning. Small tables, large `nprobe`,
many supplement files and cache state do not select a different path through an
implicit cost heuristic. File and row-group statistics still perform safe
predicate pruning (§5.1); pruning is independent of cost-based planning.

Keep the `BoundQuery` and original source view alive for execution fallback
(§14.6), which does not bind the query or resolve catalog records again.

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
The response reports each metric's native value (L2 = squared distance, lower is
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
  8-lane variants. Two measured pitfalls dictate these shapes (measured in
  local microbenchmarks on an AMD Zen 2 CPU): floating-point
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
  pass fetches the id and the requested `columns` for the final at-most-k rows
  (`fetch_rows`, re-reading the row group's column chunks; page-index
  targeted reads later). Columns that were also filter columns are re-read
  rather than retained — retention would couple the pump's memory to the
  projection width for no MVP benefit.
- **Hit id:** `MountSpec.id_column` optionally names a String field. Otherwise
  use the first non-nullable `String` field of the schema; if none exists, the
  id is the locator `"{file}#{row}"`. Scan and ANN use the same selection and
  projection behavior.

## 10. HTTP surface and error mapping

Keep `POST /v1/search/{*path}`. The handler resolves through
`MountService::resolve_search`, binds the query, obtains eligible index metadata
when requested, and executes the selected plan. The proposed request additions
are `mode` and an optional `ann` object; existing fields retain their meanings:

```json
{
  "vector": [0.1, 0.2],
  "top_k": 20,
  "filter": null,
  "columns": ["title"],
  "mode": "auto",
  "ann": { "nprobe": 16, "candidate_limit": 200 }
}
```

The vector and control values illustrate syntax, not production defaults.

| Mode | Contract |
| --- | --- |
| `auto` (default) | Use ANN when eligible, otherwise scan the pinned source snapshot |
| `exact` | Explicitly require global exact Top-K through the scan path |

There is no separate `ann` or `hybrid` mode in the first release. `ann` controls
are permitted with explicit or default `auto`, including when `mode` is omitted;
explicit `exact` plus an `ann` object is a request error.
Both controls must be positive and within configured server limits, and
`candidate_limit >= top_k`. Omitted controls use bounded server policy defaults;
the default candidate budget must also be at least `top_k`. If resource caps
cannot satisfy that contract, return an explicit error rather than silently
reducing R. Their initial numeric values are an evaluation decision (§15), not
persistent-format constants. For an eligible nonempty generation, effective
`nprobe = min(requested_or_default_nprobe, K)`; expose the effective value.
Invalid explicitly supplied controls are errors even if no index is available.

The first release uses a fixed probe count and may return fewer than k hits;
it does not silently increase probes to fill the response. `nprobe = K` still
does not guarantee exact Top-K when candidates are truncated by estimated
scores. Every returned ANN score is the exact metric against the candidate's
SQ8 reconstruction `x̂ = c + s·q8` (§14.5) — an estimate whose only ranking
noise is ‖x̂ − x‖, not an exact f32 distance to the source vector; supplement
hits keep the scan path's exact scores. Estimate scores do not imply exact
recall.

Request-level failures follow the established categories:

| Failure | Category | HTTP |
| --- | --- | --- |
| Mount path not in catalog | `NotFound` | 404 |
| No table metadata under an Iceberg mount (`auto` with no table yet) | `NotFound` | 404 |
| Dimension mismatch, unknown field, bad literal/AST, invalid mode or controls | `InvalidInput` | 400 |
| Source deleted; source object store unreachable | `Unavailable` | 503 |
| Vector column invalid at observation, corrupt or unsupported source metadata | `Internal` | 500 |

Mount GET reports observed table failures in status because inspection is its
purpose. Search fails the request: an empty successful response cannot stand in
for unreadable source data. The error body retains `{"error", "message"}`.
An unusable optional index selects scan or triggers the execution fallback in
§14.6; it does not hide invalid requests or source-data errors.

## 11. Observability

Retain the scan counters and phase timings, then add enough information to
identify which path actually ran. A benchmark must not count fallback scans as
successful ANN executions. Proposed response/tracing fields include:

- Actual `execution = scan | ann`, requested mode, source snapshot and the
  generation used. Record a failed ANN attempt's generation separately; do not
  label a fallback scan as an ANN success. Supplement files do not create a third
  execution value. A zero-indexed-row plan reports scan and also records the
  generation whose validated coverage justified scanning only `scan_files`.
- Selection/fallback reason, such as absent index, binding or snapshot mismatch,
  unsupported filter, unencodable query, or invalid required artifact.
- Effective `nprobe` and per-segment `candidate_limit`; probed clusters, opened
  segments, read Chunks, scored rows, retained candidates and supplemented files.
- Refine-rescored rows and touched row groups, and timings for binding, index
  preparation, probing, candidate generation, refine rescoring, supplement
  scanning, merge and projection.
- Source and index I/O separately, plus metadata/Chunk cache hits and misses.
  Cached bytes are not reported as object-store bytes read.

Meters live at storage adapter boundaries (`ObjectStore::with_meter`) and cover
issued whole-object GETs, range GETs and bytes actually returned. Existing source
`io` accounting remains separate from the added index reads; catalog reads remain
fixed resolution overhead. No HEAD is needed on pure read paths: Parquet uses a
suffix footer probe, and immutable index descriptors supply object lengths.
Failed requests count as requests; only returned bytes count toward byte totals.

A fallback retains the original start time and all attempted ANN, supplement and
subsequent scan work. Cancellation/deadline and resource limits are not reset.
These counters support evaluation and future optimization; no CBO consumes them
to select first-version plans. Cache state is never authoritative.

## 12. Testing

Keep the existing scan kernel and pipeline oracles, Parquet fixtures, and live
object-store range-read checks. Add ANN acceptance at distinct levels:

- **Planner matrix:** omitted mode and explicit auto behave identically, accept
  ANN controls, and select ANN when eligible; explicit exact bypasses index reads.
  Unavailable or incompatible meta, unsupported predicates and
  unencodable queries select scan with the right reason. Invalid requests remain
  errors. Verify positive controls, caps, `R >= k`, `nprobe` clamping and the
  validated zero-indexed-row shortcut.
- **Identity and visibility:** configuration changes, delete/recreate, table or
  schema mismatch, snapshot advance and deletes cannot admit an old index.
  `indexed_files`/`scan_files` cover the snapshot exactly. Physical locators
  survive multiple segments, local file-ID differences and row-group boundaries.
- **Execution correctness:** restored preprocessing/quantizer contexts match the
  build, every selected cluster's Chunks are searched, candidates obey budgets
  and capture their refine blocks, and final hit ids/ties/projection agree with
  exact execution over those candidates
  plus supplement files; returned ANN scores are SQ8-reconstruction estimates,
  so oracles compare hit id sets rather than exact score equality.
  Null/deleted rows and same-snapshot whole-file fallback
  preserve the scan contract. An exhaustive candidate fixture can match the
  exact oracle's id set; ordinary ANN is not required to do so.
- **Fallback:** missing/truncated/corrupt required artifacts, version/CRC failures,
  refine-block validation faults and late errors discard all ANN and supplement
  results before scanning the
  original snapshot. Do not resolve new metadata or mix generations. Source
  errors, cancellation and deadlines fail rather than restarting work. Include
  attempted work in accounting and prove no duplicate results.
- **Quality and performance:** measure recall against the scan oracle separately
  from the correctness checks. Sweep `nprobe` and per-segment R, reporting latency,
  GETs, bytes, candidate/refine-rescored counts, touched row groups and peak memory under
  cold and warm cache conditions. Cover skewed clusters, empty probes and
  candidates spread over many source row groups. Compare global and per-segment
  budgets only as a separate experiment at comparable rescoring cost.

## 13. Implementation order

The existing scan milestone delivered storage range reads, core file vocabulary,
Parquet scanning, query binding/filtering/pruning, exact distance kernels, bounded
execution, Top-K/projection and the HTTP service. ANN builds on those pieces:

1. Freeze the shared published `IndexMeta` and validation contract with the
   publisher. Retain complete source identity in resolution; share preprocessing,
   rotation and centroid scoring in `tarn-index`.
2. Split binding from rule-based access selection and add `Scan`/`Ann` plans,
   reasons and mode/control validation, using test readers for the index seam.
3. Implement bounded TIDX range reads using the existing pure codecs and
   validation. Load shared training, select global clusters and read their
   Chunks; establish immutable metadata/Chunk cache boundaries.
4. Add candidate scoring and per-segment heaps that capture each candidate's
   refine block, in-index SQ8 refine rescoring, supplement scan and shared
   final merge/projection.
5. Wire HTTP/service composition, request-level fallback, resource accounting
   and observability. Exercise published artifacts end to end.
6. Run correctness, recall and I/O evaluations before choosing default budgets.
   Page-index reads, more aggressive range coalescing, cache tuning and alternative
   candidate budgets follow measured bottlenecks.

These are proposed implementation steps; writing this document does not imply
that the ANN interfaces, publication or execution already exist.

## 14. ANN execution

ANN joins at candidate generation and reuses binding, exact distance kernels,
Top-K and late projection:

```text
Fixed source view → bind query → rule planner
  Scan ─────────────────────→ exact scan ────────────────────────┐
  Ann → training/global probes → TIDX Chunks → candidates → refine rescore ├→ Top-K → projection
      └─────────────────────→ scan_files exact scan ─────────────┘
```

Candidate scores become exact only against each candidate's SQ8
reconstruction; the supplement scan keeps exact scores. The two access branches
are alternatives, while supplement scanning
belongs to the selected ANN branch.

### 14.1 Discover and validate a published generation

Every mount is minted a system-assigned, write-once logical index identity at
first creation — `index_id` on `MountEntity`, a UUIDv7 so index-plane listings
sort by creation time; delete-and-recreate mints a new one. The publication
entry is that index's **immutable meta version chain**:
`_tarn/v1/tenants/<tenant>/indexes/<index_id>/meta/versions/`, one complete
`IndexMeta` JSON snapshot per version, committed by atomically creating the
next version object (the same protocol the catalog chain runs per tenant).
Discovery = one listing of the chain prefix plus taking the newest version
(version object names are `u64::MAX - version` in Lance V2 naming, so the
first key of an ascending listing is the head). A query reads the head once
and fixes it; it never tracks heads published mid-execution and never mixes
generations. The shared key helpers and published-meta types are usable
without a dependency on the build driver. Multiple indexes per mount would
need a separate discovery/API design.

Queries consume only a complete published meta version. `completed-outputs.json`,
accepted manifests, spills and orphan uploaded segments are build records, not a
query publication. A committed version exposes a complete generation after the
build's coverage audit; publication and garbage-collection details belong to the
[TIDX design](tidx.md) and [index build design](index-build.md).

For `auto`, read one complete meta after fixing the source view and binding the
request. Before trusting any coverage, validate:

- `source_name/source_revision` and `mount_path/mount_revision` against the
  freshly resolved records, including changes to credentials or cache policy.
- Source/table identity, source snapshot, schema field identities and types,
  vector configuration, and the position-delete visibility contract.
- Disjoint `indexed_files` and `scan_files` whose union is exactly the pinned
  source file set, with matching physical file identities and declared counts.
- Supported meta/training/routing vocabulary, valid descriptors, and exactly one
  nonempty segment or explicit empty declaration for every ordinal.

First-version reuse requires the same snapshot. A table advance cannot be handled
by merely scanning newly added files: removals and changed delete visibility need
an independent cross-snapshot design. Configuration revisions alone do not prove
snapshot or file identity. Any mismatch selects full scan of the request's own
fixed snapshot, never the build's older snapshot.

A valid generation with no indexed searchable rows declares no segments,
training or routing. Only after validating its coverage can planning scan just
`scan_files`, possibly none. Empty or missing artifacts without that declaration
are not an empty result. A nonempty generation requires its training descriptor
and complete ordinal mapping.

Version-chain publication cannot make Source/Mount checks and publication atomic
(a committed version is visible whole or not at all, but the revision check and
the commit are still two objects). A late old publication may therefore become
visible, but its binding cannot pass a query resolved under new revisions. A
query already pinned to old records may finish. Nothing in execution rereads
current meta to replace part of the pinned generation.

### 14.2 Prepare the query and select global clusters

Load and validate the frozen shared training artifact. The preprocessing must be
the build's preprocessing: cosine normalizes in `f64`, applies the frozen rotation
with that precision and stores the rotated query as `f32`; plain L2/IP do not
normalize. Move these common kernels into `tarn-index` instead of copying Map
logic into query code or importing `tarn-index-build`. A zero-norm cosine query
uses the declared raw-scan fallback policy.

Choose the effective `nprobe` global cluster IDs from the complete centroid table.
L2 maximizes `2*dot(q,c) - dot(c,c)`; IP/cosine follow the frozen dot-product
selection convention. Ties go to the lowest global cluster ID. Selecting by dot
product alone is not the L2 rule.

Route cluster c to `ordinal = floor(c*S/K)` and group probes by ordinal. A
nonempty partition has one immutable segment; local cluster ID is
`c - ceil(ordinal*K/S)`. Skip only explicitly empty ordinals or clusters proven
empty by a validated directory. Missing mappings are failures. Every unpruned
Chunk of every selected nonempty cluster must be searched. Fixed probes do not
promise k hits and are not silently expanded.

### 14.3 Read TIDX ranges and cache immutable data

The current `TidxReader` validates an in-memory whole object. The query adapter
must instead read the tail/footer, required metadata sections and directories,
then selected Chunk payload ranges. Existing tail/footer parsers and section/
Chunk codecs provide the validation logic; do not duplicate binary parsing in
`tarn-query` or download each entire segment for an online query.

Validate lengths, generation/segment/training identities, vector configuration,
local training values, file-manifest references and directory topology before
using the corresponding ranges. Validate metadata and each fetched payload using
its prescribed checksum and structural rules. A whole-section checksum cannot
validate an arbitrary metadata slice: read complete bounded sections until the
format provides independently verifiable pages. Optional optimization metadata
may be skipped; required components must succeed.

Cache shared training and segment metadata separately from Chunk payloads, with
separate byte budgets. Follow the TIDX cache identity: stable storage namespace,
generation, segment, Chunk and representation version; training entries also bind
their immutable training identity. Cached objects remain tied to the pinned
index. Neither cache absence nor a cache hit changes visibility or coverage.
Concurrent same-key fetches may be deduplicated. Adjacent range coalescing is
bounded independently, and each extracted Chunk must still pass validation.

Bound metadata allocations, in-flight reads, decoded payloads, candidate heaps
and Parquet decode buffers before admitting work. Task counts alone do not bound
bytes. Cache misses can bypass cache admission within the execution budget;
reaching a work limit cannot silently stop probing and return partial results.

### 14.4 Generate bounded candidates

For each participating segment, prepare the query's RaBitQ context per selected
cluster, score its validated Chunks, and retain at most
`R = candidate_limit >= top_k` across all of that segment's selected clusters.
Use the persisted code and correction terms; a borrowed or batched scoring seam
should avoid allocating and copying an encoded vector for every row.

Keep the existing per-segment budget contract: **do not truncate globally by
estimated score before rescoring**. Across P participating segments, at most
`P * R` candidates survive. The product must be overflow-checked and covered by
the configured candidate/work budget; execution may process bounded batches but
must not silently drop a segment's retained candidates to fit memory. A global R
would be a different recall policy, to compare in a separate evaluation.

Resolve candidate identity through the segment's FileManifest into the original
source view's file identity and physical row offset. Candidate ties and exact
Top-K ties share the fixed source-file order plus physical row offset; neither
segment-local IDs, Chunk boundaries nor task completion order may decide them.

Current TIDX outputs have no complete scalar index, so a query with a filter
selects scan before ANN starts. A future scalar-capable path must apply the whole
typed predicate, with existing SQL three-valued semantics, before candidate
truncation. Fetching only the retained candidates to filter them later is not an
implementation of that contract. Optional cluster summaries cannot replace exact
row filtering.

### 14.5 Rescore candidates in-index, scan the supplement and merge

Phase B re-scores the candidate pool with in-index SQ8 refine distances while
the supplement files scan exactly; no candidate touches the source data files.

Each candidate admitted by a per-segment heap captures its refine block row —
the signed SQ8 code bytes and the per-vector scale of its chunk's refine extent
(TIDX design §6.5, §8.2). Rescoring therefore never reads source vectors: the
captured block is everything the scorer needs. Group the candidates by source
file only to resolve each locator's row group from the file's footer for the
late projection — one metadata read per candidate file, no vector decoding.
Sort, dedupe, and drop position-deleted rows before scoring. Never use
segment-local `file_id` alone as the cross-segment grouping key.

Rescore through `PreparedQuery::estimate_sq8_code(refine_code, refine_scale)`
under the candidate's own global cluster's prepared query, cached per cluster
across the phase so the rotated query and centroid context are rebuilt once.
The score is the exact metric against the dequantized reconstruction
`x̂ = c + s·q8`: the true squared distance for L2, the inner-product analog for
IP/cosine — ranking noise is only ‖x̂ − x‖. A numeric overflow drops that one
row from the candidate set; any other refine fault is an index fault and takes
the §14.6 fallback.

Scan `Ann.scan_files` with the same bound predicate and pinned position deletes,
exactly as before. Merge its exact Top-K with the rescored candidates into one
global Top-K. The generation's disjoint
whole-file coverage prevents overlap. Supplement files are part of this ANN plan,
not a separate `Hybrid` plan or cross-snapshot update mechanism.

Only after the merge, fetch ID and projection fields for the
surviving at-most-k rows. There is no need to materialize payloads for any
candidate. Rescoring cannot recover rows in unvisited clusters or candidates
already discarded by the approximate heaps, and the returned ANN scores are
quantized-reconstruction estimates — correctness oracles therefore compare hit
id sets, not exact scores (§12).

### 14.6 Runtime fallback and failure boundaries

Planning handles conditions known before execution; execution handles later
index failures. If a required index artifact is missing, corrupt, unsupported or
fails an object-store read — including a chunk's refine block failing
validation or rescoring — stop ANN and supplement tasks,
discard all their candidates/results, release their scratch resources, and run
one full scan over the original fixed source view with the same `BoundQuery`.
The scan still performs valid predicate pruning. Do not resolve catalog records,
load a newer snapshot, reread current meta, or retry ANN with a different
published generation inside this request.

Scanning only the damaged segment's referenced files is unsafe: healthy segments
may contain other rows from those same files. The first version therefore uses
whole-request fallback. Even already completed supplement results are discarded
to avoid double counting during the full scan.

Invalid requests and source-data failures retain their existing errors. A bad
index locator is an index failure; an unreadable source Parquet object is a source
failure. Cancellation, an expired deadline or an exhausted request resource cap
ends the request rather than starting fallback. The fallback inherits the
original deadline and remaining resource/work budget, and every attempted I/O
and phase remains in accounting.
If full scan cannot complete within that budget, fail explicitly; never return a
successful partial result or loop between ANN and scan.

## 15. Remaining implementation choices

1. **Defaults and configuration:** choose `nprobe`, per-segment R, resource caps,
   cache budgets and their server configuration surface from evaluation. Defaults
   must satisfy `R >= k` or reject an unserviceable request explicitly.
2. **Read performance:** page-index reads, bounded adjacent
   range coalescing, metadata/Chunk/refine-block caching and shared fetch
   behavior.
3. **Freshness/TTL:** source snapshot-cache semantics shared with Mount GET;
   catalog revision checks must remain fresh. Cross-snapshot index reuse needs
   an explicit later visibility and coverage design.
4. **Alternative candidate budgets:** compare a global R against per-segment R
   at comparable rescoring cost before changing the first-version policy.
5. **Filtered ANN:** add exact predicate capabilities and optional cluster
   pruning without changing the predicate-before-truncation requirement.

The first planner intentionally has no CBO. Statistics and execution telemetry
remain useful for pruning and evaluation without committing to a future optimizer.
