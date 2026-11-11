# tarn-index

Vector index building blocks for Tarn. The crate provides the one-bit
`RaBitQ` quantization primitive plus the phase-1 slice of the index build
plan ([Index build design](../../design/index-build.md)
([简体中文](../../design/index-build.zh-CN.md)), §15): capacity planning,
static cluster routing, immutable identities, the frozen training-artifact
and spill encodings, and the minimal pure-vector
[`.tidx` storage format](../../design/tidx.md)
([简体中文](../../design/tidx.zh-CN.md)) writer/reader, pinned by committed
fixed-format fixtures. The sampled trainer, Map/Reduce orchestration,
acceptance manifests, CAS publication, and the query path are future
phases.

## Modules

| module | contents |
| --- | --- |
| `rabitq` | One-bit `RaBitQ` encoding, query preparation and estimation |
| `plan` | `N_plan`/`N_indexed` capacity planning: dimension, bit width, row base, `K`/`S` with overflow checks and empty-plan/sample outcomes |
| `routing` | `RANGE_UNIFORM` static cluster→partition routing and the empty/non-empty ordinal partition contract |
| `identity` | UUID identities (generation, training, segment, plan) and the id vocabulary (`segment_ordinal` vs `segment_id`, plan `input_file_id` vs segment-local `file_id`) |
| `training` | Immutable training artifact (rotation, centroids, algorithm contract) with validated `RaBitQ` context restore |
| `spill` | Versioned Map-stage spill parts: streaming writer, binding-checked reader, 16-byte `SPL0` trailer |
| `tidx` | Minimal pure-vector `.tidx`: streaming segment writer and fully validating reader (tail anchors, section catalog, chunk topology, resource limits) |
| `meta` | The published `index-meta.json` vocabulary: record types, the schema-identity digest, and structure/binding validation a query can run against its own resolved view |
| `preprocess` | Metric preprocessing (cosine unit-normalization), the seeded rotation application and its eight-lane `f64` dot kernel, shared by build and query |
| `bitset` | `PLAIN_DENSE_LSB` dense bitsets and the scalar-bitmap cost model |
| `config` | The frozen logical-configuration vocabulary shared by the training artifact and `VectorConfig` |
| `crc32c` | CRC-32C over the `crc` crate |

The phase-1 feasibility experiment (sampling I/O metering, estimator
accuracy vs the exact oracle, dense-bitset growth) lives in
[`examples/index_feasibility.rs`](examples/index_feasibility.rs) with
results and limitations in [`docs/feasibility.md`](docs/feasibility.md).
Scalar index sections (kinds 5–7) are deliberately not written and not
faked: this release declares no scalar coverage, and readers must fall
back to scan for scalar-filtered queries.

```rust
use tarn_index::rabitq::{Metric, RaBitQ};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let quantizer = RaBitQ::new(Metric::SquaredL2, vec![0.0, 0.0])?;
    let code = quantizer.encode(&[1.0, -1.0])?;
    let query = quantizer.prepare_query(&[2.0, 0.0])?;
    let distance = query.estimate(&code)?;
    assert!((distance - 2.0).abs() < 1e-5);
    Ok(())
}
```

The caller supplies a centroid and applies the same orthogonal rotation to
the centroid, database vectors, and queries before calling this API. The
example uses the identity transform for clarity. A random rotation is part
of the `RaBitQ` method; this crate does not generate one. For cosine
similarity, normalize database vectors and queries before rotating them,
and use `Metric::InnerProduct` with a centroid in that same space.

Codes and prepared queries retain their quantizer's shared context. They
must originate from the same `RaBitQ` instance or its clones; independently
constructing a quantizer with equal parameters does not make its codes
interchangeable. The caller remains responsible for using the same external
rotation throughout. No persistent code format or Faiss serialization
compatibility is promised.

## Encoding and scoring

All quantities below are in the caller's rotated coordinate system. For a
database vector `x`, centroid `c`, query `q`, and dimension `d`, define:

```text
r = x - c
u = q - c
n2 = dot(r, r)
s[j] = +1 if r[j] > 0, otherwise -1
m = n2 * sqrt(d) / sum(abs(r))
z = dot(s, u) / sqrt(d)
```

The stored sign uses one bit per dimension, least significant bit first
within each byte: a positive residual sets bit `j % 8` in byte `j / 8`.
Exactly zero residual coordinates leave their bits clear. Unused bits in
the last byte are zero. Each encoded vector stores `ceil(d / 8)` sign bytes
and two `f32` factors, `b` and `m`:

| Metric | Stored `b` | Estimate |
| --- | --- | --- |
| `SquaredL2` | `n2` | `max(0, b + dot(u,u) - 2*m*z)` |
| `InnerProduct` | `n2 - dot(x,x)` | `-0.5 * (b + dot(u,u) - 2*m*z - dot(q,q))` |

Smaller squared L2 estimates are better; larger inner product estimates are
better. The inner product result is a similarity, not a negated distance.
For `x == c`, the encoder explicitly sets `m = 0` instead of dividing by
zero. Inner product scoring then uses `dot(q,c)` directly, avoiding
cancellation against the rounded stored bias. Nonzero residuals use the
formula without an epsilon cutoff.

The normal path uses `f32` residuals and eight independent accumulation
lanes. Horizontal sums, short tails, and final factor/score arithmetic use
`f64`. Query preparation also keeps the centroid inner product in `f64`,
including the special case for a centroid code. Stored factors and returned
scores remain `f32`. A normal query's residual cache occupies `4*d` bytes.

Encoding and preparation recompute in `f64` when the residual squared norm
is outside `[d * f32::MIN_POSITIVE, f32::MAX / 2]`; encoding also retries
nonfinite statistics or unrepresentable final factors. A fallback query
retains an `8*d`-byte f64 residual cache. This handles extreme ranges and
tiny nonzero residuals without an epsilon replacement. It does not recover
every term lost to f32 rounding: individual subnormal products or strongly
cancelling sums can still differ from a full-f64 reference.

Inputs must have a nonzero, matching dimension and finite values. Operations
reject overflow beyond the stored or returned representation; finite values
below the `f32` subnormal range round to zero. Comparisons with Faiss or the
previous full-f64 implementation require numerical tolerances, not bit
identity. The precision comparison tool described in the benchmark notes
checks both score errors and ranking changes on deterministic synthetic data.

These are approximate scores. Clamping squared L2 to zero prevents negative
distances but does not make the ordering exact. The API supplies no error
bound or exact top-k guarantee. Raw-vector refinement, index construction,
rotation generation, query quantization, multiple bits per dimension,
hand-written SIMD kernels, and persistence are outside this implementation.

## Performance

Run `cargo bench -p tarn-index --bench rabitq` for separate encoding, query
preparation, and prepared-query estimation measurements. The harness has no
additional dependencies and reports median nanoseconds per vector across
repeated samples. To enable the host CPU's instruction set, run the same
command with `RUSTFLAGS="-C target-cpu=native"`.

Encoding, query preparation, estimation, and finite-input validation
separate complete eight-coordinate blocks from the tail. Fixed-size blocks
and independent accumulators let LLVM auto-vectorize the common path;
metric dispatch occurs outside the encoding and preparation loops. The
inspected default x86-64 and native AVX2 builds generate packed arithmetic
without intrinsics, unsafe code, or fast-math. See
[benchmark notes](benches/README.md) for the compiler/CPU, measured results,
workload limits, and assembly checks.

## References

The equations and sign convention follow the one-bit, unquantized-query
path in [Faiss RaBitQuantizer.cpp at
`9246aa7dd0a2ff5fa09703b37e674545a7cfded4`](https://github.com/facebookresearch/faiss/blob/9246aa7dd0a2ff5fa09703b37e674545a7cfded4/faiss/impl/RaBitQuantizer.cpp).

The mixed-precision optimization also references the float residual and
factor calculations in [Faiss v1.15.1 RaBitQuantizer.cpp](https://github.com/facebookresearch/faiss/blob/v1.15.1/faiss/impl/RaBitQuantizer.cpp)
and [RaBitQUtils.cpp](https://github.com/facebookresearch/faiss/blob/v1.15.1/faiss/impl/RaBitQUtils.cpp).
Tarn retains a direct signed sum, its stable factor formula, and explicit
range fallbacks; it does not adopt Faiss's epsilon replacement or relaxed
floating-point loop macros.

Milvus delegates `RaBitQ` to Knowhere's vendored Faiss. Its inspected Knowhere
dependency is
[`b045acd9f3b2f3cbe8a6aca9b3e0246f4291b747`](https://github.com/zilliztech/knowhere/tree/b045acd9f3b2f3cbe8a6aca9b3e0246f4291b747).
The [IVF wrapper](https://github.com/zilliztech/knowhere/blob/b045acd9f3b2f3cbe8a6aca9b3e0246f4291b747/src/index/ivf/ivfrbq_wrapper.cc)
composes an external random rotation, IVF `RaBitQ`, and an optional refiner;
the [quantizer utilities](https://github.com/zilliztech/knowhere/blob/b045acd9f3b2f3cbe8a6aca9b3e0246f4291b747/thirdparty/faiss/faiss/impl/RaBitQUtils.cpp)
compute the per-vector factors. Tarn implements the quantizer primitive,
without those surrounding index layers.
