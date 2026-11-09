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

The current implementation covers Stage 0 plan capture and recovery. Sampling,
training, Map/Reduce, acceptance manifests and CAS publication build on this
boundary in subsequent phases.
