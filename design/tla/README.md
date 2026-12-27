# TLA+ Protocol Specifications

Formal specifications for Tarn's concurrency and persistence protocols,
model-checked with [TLC](https://github.com/tlaplus/tlaplus).

## Catalog Version Chain (`catalog/CatalogChain.tla`)

Models the per-tenant version chain implemented in
[`crates/tarn-catalog/src/repository/mod.rs`](../../crates/tarn-catalog/src/repository/mod.rs)
and [`crates/tarn-catalog/src/head.rs`](../../crates/tarn-catalog/src/head.rs)
(specified in [`design/catalog.md`](../catalog.md) §4, §5, §10).

`RETAINED_VERSIONS = 8` is scaled to `Retained = 2` with `MaxVersion = 5` so
TLC exhaustively explores the entire interleaving space in ~1 second while
preserving every protocol invariant.

### Core Invariant

- `LinearizableRead`: every read that begins when the ground-truth highest
  committed version is `rStartCommitted[r]` and ends at `committed` must
  return a version in `[rStartCommitted[r], committed]`.

### Configurations

| Config | Purpose | Expected TLC Result |
|---|---|---|
| `CatalogChain_current.cfg` | Exact model of today's `tarn-catalog` | **FAIL** (9–10 step counterexample) |
| `bug_check_head.cfg` | Isolates `submit()` deleting its own committed version when `max != next_version` | **FAIL** (9-step counterexample) |
| `bug_compact_desc.cfg` | Isolates `compact()` deleting expired versions newest-first past delete errors | **FAIL** (15-step counterexample) |
| `bug_zombie_revival.cfg` | Isolates a stalled writer reviving a compacted slot via `create_new` | **FAIL** (24-step counterexample) |
| `neg_parallel_probe.cfg` | Proves why `head::resolve` must not issue `v+1` and `v` probes in parallel | **FAIL** (15–16 step counterexample) |
| `CatalogChain_probes_fixed.cfg` | 2-probe reader with all three writer/compaction bugs removed and serial probes | **PASS** (0 errors) |
| `CatalogChain_list_read.cfg` | 1-RTT `LIST` (`max(store)`) reader under all compaction/zombie interleavings | **PASS** (0 errors) |

## Running TLC

Requires Java (`java >= 11`). The runner script caches `tla2tools.jar` under
`target/tla/` (or uses `TLA2TOOLS_JAR` if already set) and writes TLC state
files under `target/tla-states/` so the source tree stays clean:

```bash
# Run the full suite (verifies passing configs pass and bug/negative configs
# reproduce their expected LinearizableRead counterexamples):
./scripts/check-tla.sh

# Inspect the full counterexample trace for a single config:
./scripts/check-tla.sh design/tla/catalog/bug_check_head.cfg
```
