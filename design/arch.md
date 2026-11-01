# Tarn Code Architecture

[简体中文](arch.zh-CN.md)

This document defines the repository's Rust module and crate boundaries. For the product model, HTTP API, and query pipeline, see the [MVP design](en.md).

## 1. Goals and current scope

Tarn uses a Cargo workspace with a small number of coarse-grained crates. Crates enforce dependency and visibility boundaries; modules organize implementation within a crate. A box in the product architecture is not automatically a crate.

**Implemented in this restructuring:**

- The root `tarn` package remains the executable and workspace root.
- `tarn-core` owns transport-independent domain types.
- `tarn-catalog` defines the versioned control-plane object-key layout, current commit pointers and delete/recreate state machine.
- `tarn-storage` validates and resolves bucket-relative object locations and owns physical object access.
- Existing startup behavior, including Clap, Tokio, tracing, configuration tests, and the `tarn.toml` contract, is preserved.

**Implemented since:** the OpenDAL object store with conditional-write semantics (`tarn-storage/opendal.rs`), the Source and Mount repositories following the catalog commit protocol over it (`tarn-catalog/repository.rs` and `tarn-catalog/repository/mount.rs`), and the axum HTTP service exposing the Source and Mount APIs (`src/transport/http/`).

**Not yet implemented:** namespace routing, table-format readers, and search execution. Their planned locations below are extension points, not claims of existing functionality.

## 2. Current repository layout

```text
.
├── Cargo.toml                 # Workspace, root executable, shared package/lint settings
├── Cargo.lock
├── crates/
│   ├── tarn-core/
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── source.rs      # SourceSpec, providers, redacted credentials, SourceName
│   │       ├── mount.rs       # MountSpec, canonical MountPath, vector/cache settings
│   │       ├── query.rs       # Search query, filter AST, comparison operators, hits
│   │       └── schema.rs      # Format-neutral schema vocabulary
│   ├── tarn-catalog/
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── layout.rs      # Immutable versions scoped by generation, current keys
│   │       ├── model.rs       # Current envelope and delete/recreate state machine
│   │       └── repository.rs  # Generic commit protocol, Source and Mount repositories
│   └── tarn-storage/
│       └── src/
│           ├── lib.rs
│           ├── location.rs    # Safe base_path + subpath + object-key resolution
│           └── opendal.rs     # OpenDAL store with conditional-write semantics
├── design/
│   ├── en.md / ch.md          # Product and API design
│   ├── arch.md / arch.zh-CN.md
│   └── catalog.md / catalog.zh-CN.md
├── src/
│   ├── config.rs              # Startup configuration loading and validation
│   ├── main.rs                # CLI, tracing, startup and dependency assembly
│   └── transport/
│       └── http/              # axum router, Source handlers, DTOs, error mapping
└── tarn.example.toml
```

The root package is both the workspace root and the executable. This avoids moving a small entry point into a one-file `crates/tarn` package solely for symmetry. It can be moved later without changing the domain crates.

## 3. Crate responsibilities

### `tarn-core`

Contains the small, stable vocabulary shared across components. It must not depend on another Tarn crate or on OpenDAL, object-store SDKs, Arrow, Parquet, Iceberg, Axum, or Tokio.

- Domain types may use lightweight serialization and validation libraries.
- Canonical `SourceName` and `MountPath` types prevent malformed identifiers from reaching storage.
- `Credentials` and `ProviderConfig` have redacted `Debug` implementations; logging must never print secret material.
- `MountPath` requires a leading slash, no trailing slash, and no empty, `.` or `..` segment. Prefix checks operate on segment boundaries.
- Core data types are not automatically HTTP DTOs or versioned persistence documents.

Do not turn this crate into a collection of generic utilities, all error types, or every trait in the system.

### `tarn-catalog`

Owns Source and Mount metadata persistence. Object storage is authoritative; memory routes and metadata caches are disposable projections.

Each Source/Mount has an independent current commit point, with immutable versions scoped by generation:

```text
_tarn/v1/catalog.json
_tarn/v1/sources/<encoded-name>/current.json
_tarn/v1/sources/<encoded-name>/generations/<generation>/versions/<version>.json
_tarn/v1/mounts/<encoded-path>/current.json
_tarn/v1/mounts/<encoded-path>/generations/<generation>/versions/<version>.json
```

A Source name or Mount path is percent-encoded into one key component; `/finance/reports` becomes `%2Ffinance%2Freports`. Current records active or tombstone state, generation, version location and operation ID. Recreating a name uses a new generation and never overwrites old immutable records.

`layout.rs` implements object-key contracts and `model.rs` implements pure commit-state transitions. `repository.rs` implements the generic entity commit protocol plus the Source repository, and `repository/mount.rs` adds the Mount repository over the same protocol, committing through the object store provided by `tarn-storage`; the catalog crate itself carries no storage-SDK dependency.

`v1` versions the key namespace; each record also carries an explicit schema version. Create and update must write the immutable version first, then publish through a conditional current ETag swap. The state machine alone does not provide cross-node mutual exclusion; plain overwrite is not CAS. The MVP provides single-entity commits, not cross-Source/Mount transactions.

See the [Catalog design](catalog.md) for the complete commit, recovery, backend-verification and GC protocols.

### `tarn-storage`

Owns physical object access and bucket-relative locations. It does not understand logical Mount routing or query semantics.

- `StorageLocation` derives a bucket and normalized base path from a `SourceSpec` (an `fs` root acts as the container; `ram` has no physical location).
- `ObjectLocation` represents an object key, always using `/`, independently of the host OS.
- Startup `base_path` tolerates leading/trailing separators and redundant `.` segments. Mount subpaths and object keys are strict: absolute paths, empty or ambiguous segments, backslashes, NUL bytes and `..` traversal are rejected.
- `opendal.rs` hosts the OpenDAL object store with the conditional-write semantics the catalog commit protocol requires: S3 uses server-side `If-None-Match: *` / `If-Match` conditions, while `ram` and `fs` serialize writers with a lock (process-wide mutex and host-wide file lock respectively) and verify a content-hash token. Data-plane operators, connection reuse and credential lifecycle for registered Sources belong here or in clearly named submodules.
- Callers resolve physical locations; the query layer must not receive or manipulate Source credentials.

The `OpenDAL` SDK is introduced here first, behind a real and tested conditional-write client; data-plane readers follow when implemented.

### Root `tarn` executable

Owns process-specific concerns: CLI arguments, TOML loading, tracing, HTTP transport and dependency assembly. `config.rs` may reuse `SourceSpec` for the catalog's startup configuration. It must not become the owner of Source domain types again.

HTTP request and response types live under `src/transport/http/` and are converted into domain types at the boundary. Startup errors, HTTP status mapping and storage errors are not conflated: handlers map `RepoError` to the stable categories (`NotFound`, `Conflict`, `InvalidInput`, `Unavailable`, `Internal`).

## 4. Planned execution crates

Create these crates together with their first real implementations:

```text
crates/
├── tarn-namespace/           # Mount service, LPM routing, replaceable route snapshots
├── tarn-query/               # Planning, pruning, scan orchestration, Top-K, projection
├── tarn-format-parquet/      # Parquet metadata and vector-column reads
└── tarn-format-iceberg/      # Snapshots, manifests, Iceberg statistics
```

Suggested internal modules:

```text
tarn-namespace/src/
├── router.rs                  # Longest-prefix matching
├── handle.rs                  # ResolvedMount / MountHandle
└── service.rs                 # Mount validation and lifecycle

tarn-query/src/
├── plan.rs                    # Logical/physical planning contracts
├── prune.rs                   # Format-neutral file pruning
├── filter.rs                  # Filter compilation and evaluation
├── scan.rs                    # Candidate scan and I/O scheduling
├── distance.rs                # Cosine/L2/IP kernels
├── topk.rs                    # Bounded Top-K collector
└── project.rs                 # Lazy projection for final hits
```

Do not freeze `TableSnapshot`, `DataFile`, scan traits or Arrow dependencies before implementing a real format reader. A format-neutral pruning interface should consume normalized statistics, while Iceberg manifest interpretation remains in the Iceberg adapter.

## 5. Dependency rules

The dependency graph must remain acyclic:

```text
                         ┌──► tarn-storage ──► tarn-core
root tarn / bootstrap ───┼──► tarn-catalog ──► tarn-storage
                         ├──► tarn-namespace ─► tarn-core
                         ├──► tarn-query ─────► tarn-core
                         └──► tarn-format-* ──► tarn-core
```

A future format adapter may depend on `tarn-storage` for object access and expose a query-facing planning/scanning interface. Its exact placement must preserve one rule: lower-level storage and format code must not depend on the HTTP executable or query orchestration.

- `tarn-core` depends on no other internal crate.
- `tarn-catalog` depends on `tarn-storage` for its object store; it must not import OpenDAL or any storage SDK directly.
- Catalog, storage, namespace and format code do not depend on HTTP.
- Query orchestration consumes logical mounts and format-neutral execution contracts, not credentials or HTTP requests.
- Traits belong near their consumer or the abstraction they define; do not put every trait in core merely to break a cycle.
- Prefer concrete types until substitution or dependency inversion provides a concrete benefit. Avoid blanket `Arc<dyn Trait>` usage.
- Cross-crate exports are part of an internal API. Keep implementation details private and use `pub(crate)` for module-internal sharing.

## 6. Consistency, caching and errors

- Source and Mount metadata writes go through the catalog; there is no second authoritative local store.
- Route tables, open file metadata and footers are rebuildable caches. Process-local state must not silently become authoritative.
- An unmount operation must account for catalog deletion, cache eviction and queries already holding a resolved mount or snapshot. A route-tree deletion alone is insufficient.
- Do not create one giant error enum containing every dependency's failures. Preserve concrete errors within a component and map them to stable categories such as `NotFound`, `AlreadyExists`, `Conflict`, `InvalidInput`, `Unavailable` and `Internal` at service boundaries.
- Conditional-write conflicts are distinct from generic storage failures. Underlying errors remain available through error sources without leaking credentials into logs.

## 7. When to add or split a crate

Add a crate when at least one of these is true:

1. It has a real implementation and a stable responsibility that benefits from compiler-enforced visibility.
2. It isolates heavyweight dependencies or a meaningful Cargo feature.
3. It has another consumer, binary or test suite that should not inherit the full server dependency graph.

Split an existing crate when an internal module has a stable interface and an independent consumer or compilation boundary—not merely because its file count grows. Do not create placeholder crates, one-struct crates, or a general-purpose `common` crate.

## 8. MVP implementation order

1. Implement catalog records and OpenDAL persistence, including backend-specific conditional-write behavior and concurrency tests.
2. Implement Source/Mount services and canonical longest-prefix routing over rebuildable snapshots.
3. Implement one format reader, preferably Parquet, and validate the execution contracts against real metadata.
4. Implement query orchestration: pruning, vector scan, distance calculation and bounded Top-K; add lazy projection after correctness tests.
5. Add HTTP DTOs, routes and error mapping in the executable.
6. Add Iceberg through the format boundary without duplicating the generic query pipeline.

At each stage, keep the workspace buildable and prefer tests that exercise the owning crate's public contract over tests coupled to private directory structure.
