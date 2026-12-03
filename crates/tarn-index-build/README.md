# tarn-index-build

Durable, resumable index construction for Tarn. This crate owns fixed-input
build planning, revision-gated recovery, sampling and deterministic IVF +
orthogonal rotation training, single-scan parallel Map with bounded spill,
streaming `.tidx` Reduce (1-bit `RaBitQ` + `SQ8` refine), generation-wide
source-row identity auditing, and atomic version-chain publication as described
in the [index build design](../../design/index-build.md)
([简体中文](../../design/index-build.zh-CN.md)).

The server adapts its once-only Mount/Source/table resolution to
`BuildResolver`. Credentials and provider configuration stay at that
composition boundary; plan objects never contain them. This crate depends on
catalog, table-reader, query, index, and storage protocols — never on the
server binary.

`tarn-index` remains the pure, I/O-free algorithm and persistent-format crate.
`tarn-index-build` coordinates those primitives with source data and durable
object-storage state; `tarn-query` consumes published generations via
`tarn-index` directly and does not depend on `tarn-index-build`.

## Pipeline stages

The `BuildDriver` (`driver`) advances durable stage boundaries end to end with
§4.1 catalog revision gates, cooperative cancellation, and record-driven
recovery (`stage`):

- **Stage 0 — Plan capture & recovery (`plan`)**: Resolves the mount once,
  pins the snapshot, schema, `input_file_id` ordering, position-delete files,
  routing parameters, the mount's write-once UUIDv7 `index_id`, and the
  index-meta chain's `PublishCondition` (`CreateNew` or
  `Replace { base_version }`), then persists immutable `plan.json` (schema v3).
- **Stage 1 — Sampling & training (`sampling`, `train`)**: Runs budgeted
  row-group sampling over the pinned snapshot and deterministically trains the
  orthogonal rotation matrix and `K` IVF centroids, publishing the immutable
  `TTRN` training artifact and per-attempt completion record.
- **Stage 2 — Map & accepted manifest (`map`, `manifest`)**: Freezes
  `map-assignment.json` (`WHOLE_FILE_CONTIGUOUS_V1`), scans pinned Parquet
  files once with Iceberg position-delete subtraction, encodes 1-bit `RaBitQ` +
  `SQ8` refine spill records (`TSPL`/`SPL0` v2) under bounded memory, records
  per-task attempts, and freezes one immutable `accepted/<manifest_id>.json`
  binding indexed files vs. whole-file `scan_files` fallbacks.
- **Stage 3 — Reduce (`reduce`)**: Runs one bounded external-sort merge per
  segment ordinal over the accepted manifest (holding no Source store handle),
  streams immutable `.tidx` format v2 segments (1-bit coarse chunks + 4 KiB-aligned
  per-chunk `SQ8` refine extents) or explicit empty results, verifies each
  uploaded segment by bounded readback, and freezes `completed-outputs.json`.
- **Stage 4 — Generation audit (`audit`)**: Re-verifies every artifact's
  identity binding, length, and CRC-32C checksum, re-derives the record chain,
  and runs an exact per-ordinal source-row identity audit (accepted spill
  records vs. final `.tidx` locators via bounded external sort — no duplicates,
  omissions, extras, or misrouted clusters, reading zero source Parquet).
- **Stage 5 — Atomic version-chain publication (`meta`, `publish`)**:
  Constructs the deterministic `IndexMeta` candidate, persists
  `publish-intent.json` (binding candidate length, CRC-32C, and the original
  `PublishCondition`), re-runs the revision gate immediately before commit, and
  publishes via one atomic `create_new` (`If-None-Match: *`) at the next
  version slot under `meta/versions/`.

Publication outcomes are explicit: `Published` (first creation or replacement),
`PublishConflict` (another generation won; the original condition is never
refreshed or overwritten), `PublishUnknown` (ambiguous commit or lost response
reconciled against the chain head on the next resume), plus terminal
`Invalidated`, `Failed`, and `Cancelled` outcomes. No automatic GC is enabled
yet; staging workspaces and artifacts of failed, conflicted, or invalidated
builds are retained.

## Running and resuming a build

The root `tarn` binary exposes two subcommands sharing the startup TOML
configuration (`--config`, `TARN_CONFIG`, or `./tarn.toml`):

```console
# Capture a plan for the mount and drive all stages through atomic
# version-chain publication of IndexMeta.
$ tarn --config tarn.toml index-build --mount /finance/reports
index=0196f8a2-7c4e-7b20-9a1d-3f8c2e6b1d04 plan=018f3e… generation=b21c07…
published: generation b21c07… is the current index meta (first publication, created)
training_id=9c1b02…
frozen routing: K=4096 S=16
accepted: indexed_files=1 indexed_rows=120000 scan_files=0
segment ordinal=0 id=9d0f1c… vectors=7680 length=1048576
…
empty ordinal=…
sample: 262144 usable of 262144 physical rows (0 deleted, 0 NULL, 0 unencodable), 64 row groups, 67108864 bytes read
resume with: tarn --config <path> index-resume --index 0196f8a2-7c4e-7b20-9a1d-3f8c2e6b1d04 --plan 018f3e…

# Resume by tenant (defaults to `default`) and the printed UUID identities:
# completed stages are reused after revalidation, a published build confirms
# without a second write, and an ambiguous publish reconciles against the
# current meta version-chain head.
$ tarn --config tarn.toml index-resume --tenant default --index 0196f8a2-7c4e-7b20-9a1d-3f8c2e6b1d04 --plan 018f3e…
```

Terminal non-published outcomes print their reason and exit non-zero:
`invalidated at stage …`, `failed at stage … after N attempts`, `publish
conflict`, `publish result unknown`, or `cancelled at stage …`.

## Durable object layout

Under Tarn's shared object storage, published index objects and disposable
build staging are separated into sibling subtrees under each tenant
(`_tarn/v1/tenants/<tenant>/`):

```text
_tarn/v1/tenants/<tenant>/
  indexes/<index_id>/                                           # published data (UUIDv7 index_id)
    meta/versions/{u64::MAX - version:020}.json                 # reverse-ordered IndexMeta version chain
    generations/<index_generation>/
      training/<training_id>                                    # frozen TTRN training artifact
      segments/<segment_id>.tidx                                # immutable .tidx v2 segments
  staging/<index_id>/<plan_id>/                                 # build workspace (safe to sweep by age)
    plan.json                                                   # immutable pinned-input BuildPlanRecord
    status.json                                                 # informational progress only
    map-assignment.json                                         # frozen Map task assignment
    training-results/<attempt>.json                             # per-attempt training completion records
    map-results/<task>/<attempt>.json                           # per-attempt Map task completion records
    seg_<ordinal>/from_task_<task>_<attempt>_<part>.spill       # durable Map spill parts (TSPL/SPL0 v2)
    accepted/<manifest_id>.json                                 # frozen accepted manifest
    reduce-results/<ordinal>/<attempt>.json                     # per-attempt Reduce completion records
    completed-outputs.json                                      # frozen output list (Reduce endpoint)
    publish-intent.json                                         # candidate digest + original condition, pre-commit
    publish-result.json                                         # publication history record
```

Recovery derives the real stage from completion records and validated
artifacts, never from `status.json`. Spill parts of a dead attempt (uploaded
without a completion record) and segments uploaded without their completion
record are inert orphans. Local sorted runs and in-progress segment files live
under a disposable temporary directory (`ReduceBudget::temp_dir`) and are
rebuilt from the accepted spills if lost.

## Query integration

The newest object in `_tarn/v1/tenants/<tenant>/indexes/<index_id>/meta/versions/`
is the sole query entry point for a mount's index. Each published `IndexMeta`
carries the full binding (source/mount names, paths, revisions, snapshot,
schema digest, delete policy), query configuration, shared training descriptor,
inline `RANGE_UNIFORM` routing with explicit empty ordinals, complete
`indexed_files` / `scan_files` coverage, and segment descriptors with footer
range hints.

On `POST /v1/search/{*path}` (`mode = "auto"`), `SearchService` and
`tarn-query` discover the chain head, validate its structure and `BindingView`
against the request's resolved table snapshot, read the shared training
artifact and bounded `.tidx` ranges (optionally through the Foyer read-through
cache `[index.cache]`), score candidates with 1-bit `RaBitQ` and in-index `SQ8`
refine, merge exact supplement scans for `scan_files`, and fall back
transparently to a full exact scan on filtered queries, `mode = "exact"`, or
any index fault.
