# tarn-index

Pure, I/O-free vector index algorithms and persistent format codecs for Tarn.
This crate is shared by the durable build pipeline (`tarn-index-build`) and
the online ANN query executor (`tarn-query`), keeping format knowledge and
scoring math in one leaf crate with zero storage or server dependencies.

See the design specifications for full protocol and format details:

- [Index build design](../../design/index-build.md) ([简体中文](../../design/index-build.zh-CN.md))
- [`.tidx` storage format](../../design/tidx.md) ([简体中文](../../design/tidx.zh-CN.md))
- [Search execution (Scan & ANN)](../../design/search.md) ([简体中文](../../design/search.zh-CN.md))

## Modules

| module | contents |
| --- | --- |
| `rabitq` | One-bit `RaBitQ` coarse encoding + per-vector signed 8-bit (`SQ8`) residual refine, query preparation, and estimation |
| `tidx` | Immutable pure-vector `.tidx` format v2 (`FORMAT_MAJOR = 2`): streaming segment writer, whole-object validating reader, and bounded range-read query access (`tidx::bounded`) over 1-bit coarse chunks and 4 KiB-aligned per-chunk `SQ8` refine extents |
| `training` | Frozen `TTRN` v1 training artifact (row-major `f32` orthogonal rotation matrix, ordered `K` centroids, algorithm contract, CRC-32C trailer) with validated `RaBitQ` context restore |
| `spill` | Versioned `TSPL`/`SPL0` Map-stage spill parts (record v2 carrying 1-bit coarse codes, factors, `SQ8` refine scale/bytes, and source locators): streaming writer and binding-checked reader |
| `meta` | Published `IndexMeta` record types, SHA-256 `schema_identity`, structural & `BindingView` validation, and per-tenant version-chain object keys under `_tarn/v1/tenants/<tenant>/indexes/<index_id>/meta/versions/` (where `index_id` is a write-once UUIDv7 minted by the mount) plus the sibling `staging/` prefix |
| `plan` | `N_plan`/`N_indexed` capacity planning: dimension, coarse + `SQ8` refine row base bytes, `K`/`S` heuristics with overflow checks |
| `routing` | Static `RANGE_UNIFORM` cluster→partition routing (`segment_ordinal(c) = floor(c * S / K)`) and empty/non-empty ordinal partition contracts |
| `identity` | Distinct UUID identities (`IndexGeneration`, `TrainingId`, `SegmentId`, `PlanId`) and typed numeric IDs (`SegmentOrdinal`, `InputFileId` vs segment-local `LocalFileId`, `GlobalClusterId` vs `LocalClusterId`, `PhysicalRowOffset`, `ChunkId`) |
| `preprocess` | Shared metric preprocessing (`UnitL2` cosine normalization, `None` for L2/IP), row-major orthogonal rotation application, and fixed 8-lane `f64` dot kernel shared by build and query |
| `bitset` | `PLAIN_DENSE_LSB` dense bitsets, sign-bit tail-zero validation, and the scalar-bitmap cost model |
| `config` | Frozen on-disk configuration enums (`Metric`, `Normalization`, `ZeroVectorPolicy`, `RefineEncoding`, etc.) shared by the training artifact and `.tidx` `VectorConfig` |
| `crc32c` | SIMD-accelerated CRC-32C (Castagnoli) over `crc-fast` (`Crc32Iscsi`) |

Format notes:

- **Format v2 (`.tidx`)**: Per-segment `Centroids`/`Transform` sections were removed in format major 2; the shared `TTRN` training artifact is the sole authority for centroids and rotation. Each chunk carries a 4 KiB-aligned 1-bit coarse payload plus a second 4 KiB-aligned `SQ8` refine extent.
- **No scalar index sections yet**: Scalar index sections (kinds 5–7) are deliberately not written and not faked; readers declare no scalar coverage and fall back transparently to exact scan for scalar-filtered queries.
- **Integration**: `tarn-index-build` orchestrates sampling, deterministic IVF + orthogonal rotation training, Map/Reduce, auditing, and atomic version-chain publication of `IndexMeta`. `tarn-query` validates the published `IndexMeta` head against its resolved snapshot, probes the shared training artifact, runs bounded `.tidx` range reads with 1-bit `RaBitQ` coarse retrieval + in-index `SQ8` refine, and merges exact supplement scans for any unindexed `scan_files`.
- **Feasibility notes**: The phase-1 feasibility experiment (sampling I/O metering, estimator accuracy vs exact oracle, dense-bitset growth) lives in [`examples/index_feasibility.rs`](examples/index_feasibility.rs) with results in [`docs/feasibility.md`](docs/feasibility.md).

## Quantizer usage

```rust
use tarn_index::rabitq::{Metric, RaBitQ};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let quantizer = RaBitQ::new(Metric::SquaredL2, vec![0.0, 0.0])?;
    let code = quantizer.encode(&[1.0, -1.0])?;
    let query = quantizer.prepare_query(&[2.0, 0.0])?;
    let coarse = query.estimate(&code)?;
    let refined = query.estimate_sq8_code(code.refine_code(), code.refine_scale())?;
    assert!((coarse - 2.0).abs() < 1e-5);
    assert!((refined - 2.0).abs() < 1e-2);
    Ok(())
}
```

The `rabitq` primitive itself operates in the caller's rotated coordinate
system: supply a centroid and apply the same orthogonal rotation to the
centroid, database vectors, and queries before calling `RaBitQ` (the example
uses the identity transform for clarity). In the full pipeline, `tarn-index-build`
trains the deterministic orthogonal rotation and IVF centroids into a `TTRN`
artifact, and both build and query apply preprocessing and rotation through
`tarn_index::preprocess`. For cosine similarity, `preprocess` unit-normalizes
vectors before rotation and scores under `Metric::InnerProduct`.

Codes and prepared queries retain their quantizer's shared context. They must
originate from the same `RaBitQ` instance or its clones (or be restored into a
fresh quantizer context via `RaBitQ::restore_code` / scored via
`PreparedQuery::estimate_code` and `PreparedQuery::estimate_sq8_code`);
independently constructing a quantizer with equal parameters does not make its
`EncodedVector` handles interchangeable. No Faiss serialization compatibility
is promised.

## Encoding and scoring

All quantities below are in the rotated coordinate system. For a database
vector `x`, centroid `c`, query `q`, and dimension `d`, define:

```text
r = x - c
u = q - c
n2 = dot(r, r)
s[j] = +1 if r[j] > 0, otherwise -1
m = n2 * sqrt(d) / sum(abs(r))
z = dot(s, u) / sqrt(d)
```

### 1-bit `RaBitQ` coarse stage

The stored sign uses one bit per dimension, least significant bit first within
each byte: a positive residual sets bit `j % 8` in byte `j / 8`. Exactly zero
residual coordinates leave their bits clear, and unused high bits in the last
byte are zero. Each encoded vector stores `ceil(d / 8)` sign bytes and two
`f32` factors, `b` and `m`:

| Metric | Stored `b` | Coarse estimate |
| --- | --- | --- |
| `SquaredL2` | `n2` | `max(0, b + dot(u,u) - 2*m*z)` |
| `InnerProduct` | `n2 - dot(x,x)` | `-0.5 * (b + dot(u,u) - 2*m*z - dot(q,q))` |

Smaller squared L2 estimates are better; larger inner product estimates are
better. The inner product result is a similarity, not a negated distance. For
`x == c`, the encoder explicitly sets `m = 0` instead of dividing by zero;
inner product scoring then uses `dot(q, c)` directly, avoiding cancellation
against the rounded stored bias. Nonzero residuals use the formula without an
epsilon cutoff.

### Per-vector `SQ8` refine stage

Each encoded vector also stores a signed 8-bit scalar quantization of the same
residual `r = x - c` with a per-vector `f32` scale:

```text
scale = max(|r[j]|) / 127
q8[j] = round(r[j] / scale)    // signed i8 (two's-complement byte), d bytes total
x_hat = c + scale * q8         // dequantized reconstruction
```

`PreparedQuery::estimate_sq8_code` scores the exact metric against the
dequantized reconstruction `x_hat`:

- `SquaredL2`: `max(0, scale^2 * sum(q8^2) + dot(u, u) - 2 * scale * dot(q8, u))`, deriving `sum(q8^2)` at query time so no second factor is stored.
- `InnerProduct`: `dot(q, c) + scale * (dot(q8, u) + dot(q8, c))`.

Zero residuals (and scales too small to represent as positive `f32`) use the
sentinel convention `scale = 0.0` with all-zero `q8` bytes, matching the
coarse `m = 0` sentinel and scoring identically to the centroid.

### Numerical precision and guarantees

The normal path uses `f32` residuals and eight independent accumulation lanes.
Horizontal sums, short tails, and final factor/score arithmetic use `f64`.
Query preparation also keeps `dot(q, c)` in `f64`, including the centroid
special case. Stored factors and returned scores remain `f32`.

Encoding and preparation recompute in `f64` when the residual squared norm is
outside `[d * f32::MIN_POSITIVE, f32::MAX / 2]`; encoding also retries
nonfinite statistics or unrepresentable final factors. A fallback query retains
an `8 * d`-byte `f64` residual cache. This handles extreme ranges and tiny
nonzero residuals without an epsilon replacement.

Inputs must have a nonzero, matching dimension and finite values. Operations
reject overflow beyond the stored or returned representation; finite values
below the `f32` subnormal range round to zero. Coarse 1-bit scores are
approximate estimator values (not pruning bounds); `SQ8` refine scores are exact
for `x_hat` up to `||x_hat - x||` quantization noise. Multi-bit `RaBitQ`, query
quantization, and hand-written `unsafe` SIMD intrinsics are outside this crate
(the workspace enforces `#![forbid(unsafe_code)]`).

## Performance

Run `cargo bench -p tarn-index --bench rabitq` for separate encoding, query
preparation, and prepared-query estimation measurements. The harness has no
additional dependencies and reports median nanoseconds per vector across
repeated samples. To enable the host CPU's instruction set, run with
`RUSTFLAGS="-C target-cpu=native"`.

Encoding, query preparation, estimation, and finite-input validation separate
complete eight-coordinate blocks from the tail so LLVM auto-vectorizes the
common path without intrinsics, `unsafe` code, or fast-math. See
[benchmark notes](benches/README.md) for the compiler/CPU, measured results,
workload limits, and assembly checks.

## References

The coarse equations and sign convention follow the one-bit, unquantized-query
path in [Faiss RaBitQuantizer.cpp at
`9246aa7dd0a2ff5fa09703b37e674545a7cfded4`](https://github.com/facebookresearch/faiss/blob/9246aa7dd0a2ff5fa09703b37e674545a7cfded4/faiss/impl/RaBitQuantizer.cpp).

The mixed-precision optimization also references the float residual and factor
calculations in [Faiss v1.15.1 RaBitQuantizer.cpp](https://github.com/facebookresearch/faiss/blob/v1.15.1/faiss/impl/RaBitQuantizer.cpp)
and [RaBitQUtils.cpp](https://github.com/facebookresearch/faiss/blob/v1.15.1/faiss/impl/RaBitQUtils.cpp).
Tarn retains a direct signed sum, its stable factor formula, and explicit range
fallbacks; it does not adopt Faiss's epsilon replacement or relaxed
floating-point loop macros.

Milvus delegates `RaBitQ` to Knowhere's vendored Faiss (inspected at
[`b045acd9f3b2f3cbe8a6aca9b3e0246f4291b747`](https://github.com/zilliztech/knowhere/tree/b045acd9f3b2f3cbe8a6aca9b3e0246f4291b747)):
its [IVF wrapper](https://github.com/zilliztech/knowhere/blob/b045acd9f3b2f3cbe8a6aca9b3e0246f4291b747/src/index/ivf/ivfrbq_wrapper.cc)
composes an external random rotation, IVF `RaBitQ`, and an optional refiner,
while its [quantizer utilities](https://github.com/zilliztech/knowhere/blob/b045acd9f3b2f3cbe8a6aca9b3e0246f4291b747/thirdparty/faiss/faiss/impl/RaBitQUtils.cpp)
compute the per-vector factors. In Tarn, `tarn-index` provides the 1-bit
`RaBitQ` + `SQ8` refine primitives, shared preprocessing/rotation, and `.tidx`
codecs, while `tarn-index-build` and `tarn-query` provide the surrounding IVF
training, rotation generation, durable build pipeline, and ANN query layers.
