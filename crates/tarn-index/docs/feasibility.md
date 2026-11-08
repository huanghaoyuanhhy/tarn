# Index build feasibility experiment (phase 1)

[English](feasibility.md) — 记录随实现同步维护；本文只覆盖第一期可行性实验。

The phase-1 feasibility experiment ([`examples/index_feasibility.rs`](../examples/index_feasibility.rs))
validates the three questions the build design §15 asks before production
work: what a budgeted Parquet sample actually costs in I/O, whether the
rotation → k-means → RaBitQ pipeline scores accurately enough to be worth
routing through, and how the dense scalar bitsets really grow. Run it with:

```sh
cargo run --release -p tarn-index --example index_feasibility
```

Everything is seeded (`SplitMix64`, no external RNG), so every number below
is reproducible byte-for-byte. Results recorded 2026-11-09,
`cargo run --release`, Zen 2 (3900X).

## 1. Sampling I/O metering

Setup: one 40 000-row `list<float32>` Parquet file (768-dim vectors, 5 × 8 000
row groups, ~10.25 MB of vector column chunks) on a local-fs object store;
footer suffix read and per-row-group vector-column chunk ranges fetched
through the production `ObjectStore` with a `ReadMeter`, sampling whole row
groups until a 40 % byte budget is reached (design §5's explicit row-group
fallback; page-level sampling waits for page-index support).

| metric | value |
| --- | --- |
| row groups | 2 of 5 sampled (budget stop after the 2nd) |
| rows sampled | 16 000 of 40 000 (40.0 %) |
| object-store requests | 3 range GETs (1 footer suffix + 2 chunk ranges) |
| bytes sampled | 4 164 910 (40.6 % of the 10 248 435-byte full scan) |

**Finding:** row-group sampling tracks the row fraction closely (40.0 % of
rows for 40.6 % of bytes); the 0.6 % overhead is row-group size variance. A
40 % row budget costs one range GET per row group plus one suffix read —
request count scales with sampled row groups, not with rows, which is what
the stage-1 budget needs.

## 2. Training quality and recall vs the exact oracle

Setup: 5 000 vectors, D = 768, 16 well-separated clusters (each with a
dominant 48-dimension mean block, unit per-dimension noise), seeded
mini-batch k-means (12 iterations, batch 512) in a seeded random-orthogonal
rotation space, K = 16, L2 assignment with lowest-id tie-break, one-bit
RaBitQ encode against the assigned centroid, 50 queries drawn from held-out
rows (self-match excluded), exact brute-force oracle top-10.

| metric | exact rows | +10 % query noise |
| --- | --- | --- |
| k-means cost | 7 664 871 → 3 931 170 | same |
| empty clusters after training | 0 | 0 |
| **mean relative distance error** | **0.012** | **0.012** |
| recall@10, nprobe 1 | 0.510 | 0.516 |
| recall@10, nprobe 4 | 0.510 | 0.516 |
| recall@10, nprobe 16 | 0.510 | 0.516 |
| recall@10, nprobe 32 (all) | 0.510 | 0.516 |

**Findings:**

- The estimator is accurate: the mean relative distance error is **1.2 %**
  at D = 768, consistent with the RaBitQ relative-error scale (~1/√D ≈ 3.6 %
  bound). A one-shot diagnostic comparing estimated and true distances per
  row confirmed per-candidate errors far below the metric spread.
- recall@10 is flat across `nprobe` **by data geometry, not by a scoring
  defect**: within one synthetic cluster every row is the mean plus iid
  noise, so the true top-10 distances are order statistics of a
  chi-square-like distribution whose gaps are smaller than the estimator's
  absolute error (1.2 % of ~1 536). Probing everything cannot beat that
  floor. Real embedding workloads have structured neighborhoods with larger
  neighbor gaps, and the build design already requires raw-vector refinement
  (§9.2 step 7) precisely because the quantized scores carry no safe pruning
  bound.
- Two early experiment bugs are worth recording because they shaped the
  result: k-means seeding from rows `c·(N/K)` landed on only two true
  clusters under the 16-row cycling layout (degenerate centroids → huge
  residuals → recall collapse), and the first query generator drew
  far-away random Gaussians whose nearest neighbors degenerate into
  cross-cluster ties. Both are fixed in the committed example; the empty
  cluster count went 30 → 0 after the init fix.

## 3. Dense bitset growth

Setup: real `DenseBitset` postings over 8 192 rows, each row belonging to
exactly one term, plus the two always-present NULL/NaN masks
(`scalar_bitmap_bytes` accounting from TIDX design §1.5).

| stored terms | postings + masks bytes |
| ---: | ---: |
| 1 | 3 072 |
| 32 | 34 816 |
| 256 | 264 192 (0.25 MiB) |
| 1 024 | 1 050 624 (1.00 MiB) |
| 8 192 | 8 390 656 (8.00 MiB) |

**Finding:** the design's warning is exact — an 8 192-row chunk whose field
takes a distinct value per row needs 8 MiB of postings alone (8 194 ×
1 024 bytes), and the growth is linear in stored terms, not in fields. The
per-field "1/8 byte per row" intuition underestimates by the full term
count. Chunk formation must therefore account actual encoded bytes (design
§9), which the segment writer does.

## Limitations

- Sampling granularity is row-group; page-level sampling needs Parquet
  page-index support and lands with phase 2's sampler.
- Decoded row values come from the deterministic fixture model; the *I/O*
  metering is real, but the experiment does not exercise the production
  scanner's decode path.
- The recall section is a synthetic-data sanity harness, not a benchmark:
  no SIMD dispatch, single-threaded, and the recall floor is a property of
  tie-heavy synthetic geometry (see above), not of the production pipeline.
- Trainer, rotation generation and part-switching policies remain phase-2
  decisions (design §14).
