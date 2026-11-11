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
(`driver`). The end state of a drive is the published index meta: Reduce
freezes the output list (`completed-outputs.json`) with exactly one selected
completion per ordinal — a validated immutable segment or an explicit empty
result — and Stage 4 then validates the whole generation and publishes. The
validation stage (`audit`) re-verifies every artifact's identity binding,
length and checksum, re-derives the record chain, and runs the exact
per-ordinal source-row identity audit — accepted spill records versus final
TIDX locators, bounded external sort, exact match with no duplicates,
omissions, extras or misrouted clusters — reading no source Parquet. The
publication stage (`meta`, `publish`) constructs the deterministic
`index-meta.json` candidate (TIDX §1.4 layout), persists the publish intent
binding the candidate and the original captured condition, re-runs the
revision gate immediately before the CAS, and publishes through exactly one
conditional write. Outcomes are explicit: `published` (created or
replaced), `conflict` (another generation won; never refreshed or
overwritten), `unknown` (an ambiguous CAS or lost response reconciled on
the next resume), plus the existing `invalidated`/`failed`/`cancelled`.
No automatic GC is enabled; artifacts of failed, conflicted or invalidated
builds are retained.

## Running and resuming a build

The root binary exposes the chain as two subcommands. Both take the startup
configuration (which names the shared Tarn-owned storage and catalog
credentials).

```console
# Capture a plan for the mount and drive it: sampling, training, Map,
# Reduce through the frozen output list, whole-generation validation,
# and the CAS publication of the index meta.
$ tarn --config tarn.toml index-build --mount /finance/reports
index=%2Ffinance%2Freports plan=018f3e… generation=b21c07…
published: generation b21c07… is the current index meta (first publication, created)
training_id=9c1b02…
frozen routing: K=4096 S=16
accepted: indexed_files=1 indexed_rows=120000 scan_files=0
segment ordinal=0 id=9d0f1c… vectors=7680 length=1048576
…
empty ordinal=…
sample: 262144 usable of 262144 physical rows (0 deleted, 0 NULL, 0 unencodable), 64 row groups, 67108864 bytes read
resume with: tarn --config <path> index-resume --index %2Ffinance%2Freports --plan 018f3e…

# Resume by the printed identities: completed stages are reused after
# revalidation (the audit re-runs over the durable artifacts), a published
# build is confirmed without a second write, and an ambiguous publication
# outcome reconciles against the current index meta.
$ tarn --config tarn.toml index-resume --index %2Ffinance%2Freports --plan 018f3e…
```

Terminal outcomes are reported, not hidden: a revision change prints
`invalidated at stage …`, budget exhaustion or a failed audit prints
`failed at stage … after N attempts`, a lost CAS prints `publish conflict`,
an unprovable outcome prints `publish result unknown` with what evidence
exists, and all of them exit non-zero. A cancelled build prints the stage it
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
    completed-outputs.json                         # the frozen output list (reduce endpoint)
    publish-intent.json                            # candidate + original condition, pre-CAS
    publish-result.json                            # the publication's own history record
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

The published `index-meta.json` is the only query entry point: it carries
the binding (source/mount names, paths, revisions, snapshot, schema digest,
delete policy), the query configuration, the training descriptor, the
inline routing with explicit empty ordinals, the complete `indexed_files` /
`scan_files` coverage, and one descriptor per nonempty segment. Whether the
ANN query path uses it remains up to the query implementation (design §15
phase 3) — building and publishing are complete; no query code consumes
the meta yet.
