# RaBitQ microbenchmarks

Run from the repository root:

```sh
cargo bench -p tarn-index --bench rabitq
RUSTFLAGS='-C target-cpu=native' cargo bench -p tarn-index --bench rabitq
```

The dependency-free harness separately measures `encode`, `prepare_query`,
and `PreparedQuery::estimate` for squared L2 and inner product. Defaults are
128/768/1536 dimensions, 4096 deterministic input vectors, 50 ms warmup, and
five samples of at least 100 ms per operation. Every timing interval covers
complete sweeps, with `black_box` around the inputs and results.

Configuration is available through `RBQ_BENCH_DIMS`, `RBQ_BENCH_CODES`
(at least 4096), `RBQ_BENCH_SAMPLES`, `RBQ_BENCH_MS`,
`RBQ_BENCH_WARMUP_MS`, and `RBQ_BENCH_LABEL`. For example:

```sh
RBQ_BENCH_DIMS=767,768 RBQ_BENCH_SAMPLES=7 RBQ_BENCH_LABEL=native \
  RUSTFLAGS='-C target-cpu=native' cargo bench -p tarn-index --bench rabitq
```

`encode` and `prepare_query` include input validation, allocation, shared
context ownership, and destruction of the returned value. `estimate`
reuses one prepared query and scans distinct, already-encoded vectors;
there is no encoding or allocation in its timing interval. Sweeps are
warm, without cache flushing. The reported logical code size excludes the
in-memory object and allocator overhead; it is not measured memory traffic.
These timings exclude rotation, candidate selection, refinement and I/O.

## Local measurements: 2026-11-06

Environment: AMD Ryzen 9 3900X, Linux under WSL2, rustc 1.99.1
(`58cf8f9c3`), LLVM 23.1.1, release optimization level 3. Each benchmark
binary ran sequentially, pinned to logical CPU 2 with `taskset -c 2`.
The default workload and sample counts above were used. All binaries were
compiled from the same harness, linked to the corresponding before/after
release library. This is a local warm-cache comparison, not an end-to-end
query throughput claim or a hardware-independent performance guarantee.

### Estimator optimization

Median nanoseconds per encoded vector, for `estimate`:

| Dimensions | Metric | Before, default | After, default | Before, native | After, native | After, native, vectorization off |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 128 | L2 | 379.3 | 159.8 | 387.4 | 48.5 | 357.9 |
| 128 | IP | 378.2 | 160.2 | 379.8 | 47.8 | 361.0 |
| 768 | L2 | 2255.0 | 928.7 | 2255.6 | 221.4 | 2164.6 |
| 768 | IP | 2243.2 | 954.7 | 2340.2 | 225.6 | 2213.7 |
| 1536 | L2 | 4606.1 | 1882.9 | 4628.2 | 431.5 | 4358.8 |
| 1536 | IP | 4546.8 | 1885.1 | 4521.5 | 430.2 | 4457.9 |

The before implementation used `chunks(8)` with a dynamic inner loop. The
after implementation uses `as_chunks::<8>()` and handles the partial last
byte separately. Each accumulator receives values in the same order as
before. No intrinsics, unsafe code, fast-math, or global target settings
were introduced. The packed sign representation is unchanged.

At this stage, the native after build at 768 dimensions measured about
5.7–6.0 us for encoding, 2.5 us for L2 query preparation, and 4.1 us for IP query
preparation. Their arithmetic loops remained scalar; the change targets
the estimator, which runs once for each candidate. Query preparation is
normally amortized across those candidates.

The disabled-vectorization control uses:

```sh
RUSTFLAGS='-C target-cpu=native -C no-vectorize-loops -C no-vectorize-slp' \
  cargo bench -p tarn-index --bench rabitq
```

### Encoding, preparation, and validation optimization

The next change also vectorizes `encode`, `prepare_query`, and
`validate_finite`. The before build here already includes the estimator
optimization above. Environment, harness and sampling are unchanged;
the 768-dimensional before library was measured again for this comparison.
Median nanoseconds per vector:

| Operation | Metric | Before, default | After, default | Before, native | After, native | After, native, vectorization off |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| encode | L2 | 5443.5 | 580.4 | 5498.6 | 356.3 | 1038.5 |
| encode | IP | 5419.7 | 717.6 | 5489.1 | 381.5 | 1407.8 |
| prepare_query | L2 | 2470.6 | 501.0 | 2442.3 | 337.2 | 1015.4 |
| prepare_query | IP | 3993.7 | 663.3 | 3957.9 | 413.5 | 1343.8 |

Native encoding improves by about 14.4–15.4x and preparation by 7.2–9.6x.
This includes metric dispatch outside the hot loops, branchless sign
packing, block validation, and removal of per-coordinate `Vec::push`
capacity checks. It is not all attributable to SIMD: disabling both LLVM
vectorizers on the new implementation makes encoding 2.9–3.7x slower and
preparation 3.0–3.3x slower than the new native build. Validation is included
in these timings, not measured as a separate public operation.

The same native comparison at 128, 767 (with a seven-coordinate tail), and
1536 dimensions also improved both operations. At 767 dimensions, the new
L2/IP encode medians were 370.3/388.1 ns and preparation medians were
340.9/414.9 ns. At 768 dimensions, the unchanged estimator measured
221.6/220.6 ns for L2/IP. The [CSV results](results/2026-11-06-preparation.csv)
include every measured dimension, medians, min/max sample times, and counts.

Both arithmetic kernels use four independent f64 accumulators per
statistic, processing two groups of four coordinates per full sign byte.
This changes the sum grouping relative to the previous sequential scalar
implementation, so factors and scores are compared with numerical
tolerances, not bit identity. It does not enable fast-math or change the
sign convention. Query preparation stages each complete block in arrays
before writing the residual: interleaving scalar stores with the reductions
had inhibited LLVM's vectorization. Validation checks every lane in a full
block, then finds the first invalid coordinate only on the error path.

### Mixed-precision optimization

The final change uses f32 full-block residuals and accumulators, f64
horizontal sums and scalar finalization, and f64 fallback for extreme
residual norms. The IP centroid dot product remains f64. This takes the
float working representation from Faiss's `qb = 0` approach while retaining
the stable signed-sum formula and explicit range checks described in the
crate README.

The before build here is the already-vectorized f64 implementation from
the preceding section. All five builds were measured again sequentially
on CPU 2, with the same harness, sample counts and workloads. Median
nanoseconds per vector at 768 dimensions:

| Operation | Metric | f64 default | Mixed default | f64 native | Mixed native | Mixed native, vectorization off |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| encode | L2 | 596.9 | 351.2 | 357.2 | 235.4 | 1091.1 |
| encode | IP | 714.0 | 435.1 | 369.1 | 247.0 | 1344.9 |
| prepare_query | L2 | 530.4 | 289.6 | 338.7 | 250.6 | 798.0 |
| prepare_query | IP | 660.0 | 454.2 | 401.7 | 329.8 | 1353.0 |
| estimate | L2 | 938.1 | 211.7 | 222.2 | 138.9 | 276.2 |
| estimate | IP | 927.8 | 210.5 | 222.3 | 140.8 | 276.8 |

Native encoding is about 1.5x faster, preparation 1.2–1.4x faster, and
estimation 1.6x faster. Default-target estimation improves about 4.4x.
The query residual cache for this normal-range workload drops from 6144
to 3072 bytes at 768 dimensions; extreme-range fallback queries still use
f64 storage. The [measurement CSV](results/2026-11-06-mixed-precision.csv)
also includes 128, 767 and 1536 dimensions, with sample min/max and counts.
Small-query preparation did not improve uniformly: 128-dimensional IP
preparation measured 88.4 to 103.3 ns with native instructions (default:
135.9 to 138.4 ns). At that dimension, native encoding and estimation still
improved. Preparation occurs once per query/cluster and is amortized over
candidate scores; the table should not be read as a speedup for every call.

These gains include cheaper sign-bit selection as well as narrower
arithmetic and storage. The no-vectorization control consequently differs
from the earlier scalar control; it is the final mixed implementation with
both LLVM vectorizers disabled. No benchmark includes index routing, I/O,
rotation, or refinement, and none represents end-to-end query latency.

## Precision regression check

```sh
cargo run -p tarn-index --release --example precision_quality
RUSTFLAGS='-C target-cpu=native' \
  cargo run -p tarn-index --release --example precision_quality
```

This compares the public API with an independent scalar f64 implementation
of the normalized-vector equations, including f32 factor and result storage.
It covers 1024 candidates and 16 queries for each combination of L2/IP,
128/767/768/1536 dimensions, and coordinate scales 1 and 1e-4. The centroid
is nonzero, signs are checked exactly, and the tool reports factor/score
errors, top-10 set overlap, and recall against exact raw-vector scores.
Inputs are deterministic synthetic vectors in the working coordinate space;
no rotation is generated and this is not a real-dataset recall evaluation.

For the final mixed-precision default and native builds, all 16 scenarios
passed. The maximum factor error divided by its sum-of-terms scale was
3.81e-7; the maximum similarly scaled score error was 2.93e-7. The largest
absolute score difference was 3.90e-4, at 1536 dimensions. All top-10 sets
matched the f64 reference, and every query's synthetic exact-neighbor recall
was unchanged. These observed values are not general error bounds.
The [quality CSV](results/2026-11-06-precision-quality.csv) includes both
builds and the per-scenario metrics. Separate regression tests cover tiny
nonzero residuals, overflowing f32 intermediate norms, values near the f32
overflow rounding boundary, mixed query/code ranges, and centroid-dot
cancellation.

## Check the generated code

```sh
cargo rustc -p tarn-index --release --lib -- \
  --emit=asm,llvm-ir -C debuginfo=1 \
  -C 'remark=loop-vectorize slp-vectorizer'
RUSTFLAGS='-C target-cpu=native' cargo rustc -p tarn-index --release --lib -- \
  --emit=asm,llvm-ir -C debuginfo=1 \
  -C 'remark=loop-vectorize slp-vectorizer'
```

Inspect the newly emitted `tarn_index-*.s` and `.ll` in
`target/release/deps`. An XMM/YMM
register name or a vector move alone does not prove vectorized arithmetic.
For the original f64 estimator optimization, on the measured compiler and CPU:

- Before: scalar `addsd`/`vaddsd` and per-coordinate sign/length branches.
- After, default x86-64: three `addpd xmm` operations process six lanes;
  the other two lanes are scalar.
- After, native: two `vaddpd ymm` operations process all eight lanes per
  block, with vector sign selection. AVX2 is available on this CPU.
- After, native, both vectorizers disabled: no packed floating-point
  arithmetic in the estimator; performance returns near the scalar case.

LLVM reports successful **SLP** vectorization across the independent lanes.
The loop vectorizer can still report that floating-point reordering is not
safe; that does not negate the separate SLP optimization. Tail handling
and the final reduction remain separate from the full-block hot loop.

For the f64 encoding and preparation optimization, inspect `RaBitQ::encode` and
`RaBitQ::prepare_query` (the private metric-specialized helpers are inlined
on the measured compiler):

- Default x86-64: packed `cvtps2pd`, `subpd`, `mulpd`, and `addpd` on XMM.
- Native: packed `vcvtps2pd`, `vsubpd`, `vmulpd`, and `vaddpd` on YMM;
  preparation also writes whole residual blocks with vector stores.
  Encoding uses vector comparison and `vmovmskps` to pack signs.
- `validate_finite`: integer SIMD checks, including `pcmpgtd` in the default
  build and `vpaddd`/`vpminud`/`vptest` in the native build.
- With both vectorizers disabled, packed arithmetic disappears from the
  encoding and preparation kernels, and the block validation is scalar.

For the final mixed-precision implementation, inspect `encode_blocks`,
`RaBitQ::prepare_query`, and `PreparedQuery::estimate`:

- Native full blocks use eight-lane YMM `vsubps`/`vmulps`/`vaddps`; the
  signed-dot loop has one `vaddps` per eight coordinates, with integer
  shifts and XOR for signs. Default x86-64 uses four-lane XMM operations.
- The encoding helper deliberately stays out of line and returns three
  arrays of lane sums. Inlining the horizontal reductions caused LLVM to
  combine different statistics, producing much slower code. Reducing tails
  independently also prevents partial vectorization of the full-block loop.
- Widening a sign byte before shifting lets LLVM emit `vpsllvd` and avoids
  the legacy `insertq` produced by a boolean-to-sign-bit alternative on this
  native target. The selected form was checked with actual timing.
- The centroid inner product and scalar finalization still use f64.
  Extreme-range queries use the f64 fallback kernel. No packed f32 arithmetic
  remains in the normal kernels when both vectorizers are disabled.

Scalar tails and final reductions are expected. These observations apply
to this compiler and CPU; source-level blocking is not a promise that
every target or future compiler will emit the same instructions.
