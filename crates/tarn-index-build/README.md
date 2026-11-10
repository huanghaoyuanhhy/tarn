# tarn-index-build

Durable index construction for Tarn. This crate owns the fixed-input build
plan, immutable plan persistence, revision validation and recovery described
in the [index build design](../../design/index-build.md)
([简体中文](../../design/index-build.zh-CN.md)).

The server adapts its once-only Mount/Source/table resolution to
`BuildResolver`. Credentials and provider configuration stay at that
composition boundary; plan objects never contain them. The build library
depends on catalog, table-reader and storage protocols, not on the server
binary.

`tarn-index` remains the pure algorithm and persistent-format crate. This
crate coordinates those primitives with source data and durable state; the
query path does not depend on it.

The current implementation covers Stage 0→3 end to end: plan capture and
recovery (`plan`), the single-process coordination protocol with per-attempt
completion records (`stage`), budgeted row-group sampling over the pinned
snapshot (`sampling`), the deterministic seeded trainer that freezes the
training artifact (`train`), the Map stage (`map`) — the frozen whole-file
task assignment, the one full scan with bounded spill persistence, per-task
attempt selection and the immutable accepted manifest (`manifest`) — the
Reduce stage (`reduce`) — one bounded merge per ordinal over the accepted
manifest, sorted local runs with a limited fan-in, streaming immutable TIDX
assembly with explicit empty results, the bounded streaming upload with a
worker-side bounded readback, per-ordinal completion records and the frozen
output list — and the Driver that advances the durable stage boundaries with
revision gates, cooperative cancellation and record-driven recovery
(`driver`). The end state of a drive is the frozen output list
(`completed-outputs.json`): every ordinal has exactly one selected
completion — a validated immutable segment or an explicit empty result. The
generation-wide coverage audit and CAS publication build on that boundary in
a later phase.

## Running and resuming a build

The root binary exposes the chain as two subcommands. Both take the startup
configuration (which names the shared Tarn-owned storage and catalog
credentials).

```console
# Capture a plan for the mount and drive it: sampling, training, Map,
# and Reduce through the frozen output list.
$ tarn --config tarn.toml index-build --mount /finance/reports
index=%2Ffinance%2Freports plan=018f3e… generation=b21c07…
completed: outputs frozen over accepted manifest 5d2a91… (16 segments, 0 empty ordinals)
training_id=9c1b02…
frozen routing: K=4096 S=16
accepted: indexed_files=1 indexed_rows=120000 scan_files=0
segment ordinal=0 id=9d0f1c… vectors=7680 length=1048576
…
empty ordinal=…
sample: 262144 usable of 262144 physical rows (0 deleted, 0 NULL, 0 unencodable), 64 row groups, 67108864 bytes read
resume with: tarn --config <path> index-resume --index %2Ffinance%2Freports --plan 018f3e…

# Resume by the printed identities: completed stages are reused after
# revalidation, incomplete stages retry with fresh attempt identities.
$ tarn --config tarn.toml index-resume --index %2Ffinance%2Freports --plan 018f3e…
```

Terminal outcomes are reported, not hidden: a revision change prints
`invalidated at stage …`, budget exhaustion prints `failed at stage … after
N attempts`, and both exit non-zero. A cancelled build prints the stage it
was in and resumes with the same identities.

## Durable object layout

Under the shared Tarn-owned storage, one build persists:

```text
_tarn/v1/indexes/<index_id>/
  index-meta.json                                  # the CAS publication target
  builds/<plan_id>/
    plan.json                                      # the immutable pinned-input plan
    status.json                                    # informational progress only
    map-assignment.json                            # the frozen Map task assignment
    training-results/<attempt>.json                # per-attempt training records
    map-results/<task>/<attempt>.json              # per-attempt Map task records
    accepted/<manifest_id>.json                    # the frozen accepted manifest
    reduce-results/<ordinal>/<attempt>.json        # per-attempt Reduce records
    completed-outputs.json                         # the frozen output list (stage endpoint)
  generations/<index_generation>/
    training/<training_id>                         # the frozen training artifact
    segments/<segment_id>.tidx                     # immutable Reduce outputs
  staging/<index_generation>/seg_<ordinal>/…       # durable spill parts (retained)
```

Recovery derives the real stage from the records and artifacts, never from
`status.json`. Spill parts of a dead attempt (uploaded but never recorded)
and segments uploaded without their completion record are inert orphans;
reclamation is a separate policy, and spills are retained this release.
Local sorted runs and the in-progress segment live under a disposable
temporary directory and are rebuilt from the accepted spills whenever lost.
