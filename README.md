# Tarn

[简体中文](README.zh-CN.md)

Tarn is a search engine for the Lakehouse. It aims to provide a unified logical namespace, vector similarity search, and scalar filtering for Iceberg, Parquet, and other data stored on object storage systems such as S3.

Inspired by the Linux VFS, Tarn uses a three-layer architecture that separates physical storage, logical mounts, and query execution. Queries target logical paths without exposing the location or credentials of the underlying object storage.

> **Project status**: Tarn is in early development. The Source and Mount control planes are working end to end: Sources and Mounts are stored as single objects in an object-storage catalog and committed with atomic conditional writes, and the HTTP service exposes the Source and Mount APIs below. The search pipeline is still design-stage, and Mount responses currently carry the published mapping only—snapshot, schema, and stats fields arrive with the table-format readers.

## Core Design Principles

- **Object-storage-only persistence**: Object storage—not necessarily S3—is the sole persistence layer and the single source of truth for all data and metadata. Tarn does not persist state on local disks or in an external database.
- **Completely stateless services**: Service processes retain no state across requests. Source registrations, Mount mappings, and other control-plane metadata are stored in object storage, allowing every node to rebuild its working state and be replaced or scaled independently.
- **Disposable caches**: In-memory routing and metadata caches can always be reconstructed from object storage. Cache loss or process restarts never lose authoritative data or metadata.

## Design Goals

- **Decouple storage from compute**: Centrally manage object storage connections and credentials, allowing tables to reuse storage configurations through mounts.
- **Provide a unified logical namespace**: Map storage subpaths to logical paths such as `/finance/reports`, hiding physical data layouts from queries.
- **Support hybrid vector and scalar search**: Offer Cosine, L2, and Inner Product distance metrics alongside structured JSON filters.
- **Read object storage on demand**: Reduce scan volume with metadata pruning and HTTP Range requests, fetching projection columns only for the final Top-K results.
- **Embrace Lakehouse-native data**: Design query execution around Iceberg snapshots, manifest statistics, and the Parquet columnar layout.

## Architecture

```text
┌───────────────────────────────────────────────────────────────┐
│ Source: Physical Storage                                      │
│ S3 endpoint / region / bucket / credentials / connections     │
└──────────────────────────┬────────────────────────────────────┘
                           │ Source + subpath
                           ▼
┌───────────────────────────────────────────────────────────────┐
│ Mount: Logical Namespace (VFS)                                │
│ Logical path / format / vector column / metric / cache TTL    │
└──────────────────────────┬────────────────────────────────────┘
                           │ Path + vector + filter
                           ▼
┌───────────────────────────────────────────────────────────────┐
│ Search: Query Execution                                       │
│ Routing → metadata pruning → vector scan → Top-K → projection │
└───────────────────────────────────────────────────────────────┘
```

| Concept | Responsibility |
| --- | --- |
| **Source** | Manages the S3 bucket, base path, region, endpoint, and credentials independently of table schemas. |
| **Mount** | Maps a Source subpath to a logical path and binds the table format, vector column, distance metric, and metadata cache TTL. |
| **Search** | Executes queries against logical paths and accesses data through mounts without directly handling storage credentials. |

## Query Execution Pipeline

1. **Route resolution**: Resolve the request path to its Mount using an in-memory longest-prefix-match (LPM) radix tree.
2. **Metadata pruning**: Skip irrelevant data files using min/max statistics from Iceberg manifests or Parquet footers.
3. **Vector scanning**: Use S3 HTTP Range requests to read only the target vector column chunks from candidate Parquet files.
4. **Distance calculation**: Calculate distances with SIMD-accelerated kernels and maintain results in a heap bounded by `top_k`.
5. **Lazy projection**: Fetch the scalar columns specified by `columns` only for the final Top-K rows, reducing network overhead for wide tables.

## Build and Run

### Prerequisites

- Rust 1.89 or later (the project uses Rust 2024 edition)
- Cargo

### Local Development

```bash
cargo build --workspace
cargo run
cargo test --workspace
```

The server loads the startup configuration, initializes the catalog in the configured object storage, and serves the Source and Mount APIs on `127.0.0.1:8080` by default (see the `[server]` section below). `provider = "ram"` keeps all metadata in process memory, which is handy for trying the API without any storage setup.

## Configuration

On startup, Tarn reads a TOML configuration file. The path is resolved in the following order:

1. `--config <path>` command-line argument
2. `TARN_CONFIG` environment variable
3. `tarn.toml` in the working directory (default)

The optional `server` section sets the HTTP listener:

```toml
[server]
bind = "127.0.0.1:8080"
```

The `storage` section defines Tarn's own object storage, shared by both planes: the catalog keeps its control-plane records here under `_tarn/v1/catalog/`, and the planned index plane keeps immutable artifacts and a stable `index-meta.json` under its own key prefix. Its structure mirrors the Source API (`PUT /v1/sources/{source_name}`) request body, so the same storage can later be registered as a Source verbatim. Three providers are supported:

```toml
# S3 and S3-compatible stores (MinIO, OSS, R2, ...)
[storage]
provider = "s3"

[storage.provider_config]
bucket = "corp-lakehouse"
base_path = "warehouse"
region = "us-west-2"

[storage.provider_config.cred]
type = "iam"

# A local directory (single-host: catalog writers are serialized with a
# file lock, sharing the root across hosts is not supported)
[storage]
provider = "fs"

[storage.provider_config]
root = "/tmp/tarn-data"

# Process-local memory for tests and development; metadata is lost on restart
[storage]
provider = "ram"
```

For `s3`, credential types are `iam`, `static` (with `access_key_id`, `secret_access_key`, and an optional `session_token`), and `anonymous`. S3-compatible stores such as MinIO can set `endpoint` and `force_path_style`. See [`tarn.example.toml`](tarn.example.toml) for a fully commented template; copy it to `tarn.toml` (git-ignored) and edit.

The catalog is a **per-tenant version chain**: every commit is a complete JSON snapshot of the tenant's entities, published by atomically creating the next version object (`If-None-Match: *`). There are no tombstones — a delete is absence from the next snapshot — and no overwrite CAS anywhere in the write path. See the [Catalog design](design/catalog.md) for the snapshot schema, the freshness probe and the submit loop. `fs` and `ram` serialize conditional writes in-process, so they are scoped to one writer process: `fs` is a local testing and experience backend, and production requires an S3-compatible store with atomic and conditional writes. The S3 path is exercised against RustFS by `crates/tarn-catalog/tests/s3_live.rs` (ignored by default).

## API

All endpoints use `/v1/{action}/{*path}` prefix routing. The Source and Mount endpoints below are implemented; the Search endpoints are still design-stage. Mount responses currently carry the published mapping only; snapshot, schema, and stats fields arrive with the table-format readers.

| Method | Path | Purpose | Status |
| --- | --- | --- | --- |
| `PUT` | `/v1/sources/{source_name}` | Register or update a physical storage Source | Implemented |
| `GET` | `/v1/sources/{source_name}` | Check Source connectivity | Implemented |
| `GET` | `/v1/sources` | List registered Sources | Implemented |
| `DELETE` | `/v1/sources/{source_name}` | Delete a Source (removes it from the catalog; data is untouched) | Implemented |
| `PUT` | `/v1/mounts/{*path}` | Create or update a logical mount | Implemented |
| `GET` | `/v1/mounts/{*path}` | Get Mount metadata | Implemented |
| `GET` | `/v1/mounts` | List all mounts | Implemented |
| `DELETE` | `/v1/mounts/{*path}` | Unmount a path (removes it from the catalog) | Implemented |
| `POST` | `/v1/search/{*path}` | Execute vector search and scalar filtering | Planned |

### 1. Register a Source

```bash
curl -X PUT http://localhost:8080/v1/sources/s3-prod \
  -H 'Content-Type: application/json' \
  -d '{
    "provider": "s3",
    "provider_config": {
      "bucket": "corp-lakehouse",
      "base_path": "warehouse",
      "region": "us-west-2",
      "endpoint": null,
      "force_path_style": false,
      "cred": { "type": "iam" }
    }
  }'
```

The first registration answers `201 Created`, updates answer `200 OK`, and responses never echo credentials:

```json
{
  "source_name": "s3-prod",
  "provider": "s3",
  "status": { "phase": "ready" },
  "revision": "8f14e45fceea167a5a36dedd4bea2543",
  "created_at": 1793404800,
  "updated_at": 1793404900
}
```

`GET` probes the configured backend (a `list` against its root) and answers `200 OK` with the same body when reachable, or `503 Service Unavailable` when the probe fails. As with Mounts, the server-observed state lives under the `status` object (`phase` only for Sources today). `DELETE` answers `204 No Content` and removes the record from the catalog; re-registering the same name later is an ordinary create with a fresh revision. Errors use `{"error": "<code>", "message": "..."}` with codes `invalid_input`, `not_found`, `conflict`, `unavailable`, and `internal`.

### 2. Mount a Source subpath

```bash
curl -X PUT http://localhost:8080/v1/mounts/finance/reports \
  -H 'Content-Type: application/json' \
  -d '{
    "source": "s3-prod",
    "subpath": "finance/quarterly_reports",
    "format": "iceberg",
    "vector_schema": {
      "column": "embedding",
      "metric": "cosine",
      "dimension": 3
    },
    "cache_policy": {
      "metadata_ttl_seconds": 300
    }
  }'
```

`source` must be a registered Source; mounting an unregistered one answers `404 Not Found`. The first mount of a path answers `201 Created`, updates answer `200 OK`:

```json
{
  "path": "/finance/reports",
  "source": "s3-prod",
  "subpath": "finance/quarterly_reports",
  "format": "iceberg",
  "status": { "phase": "ready" },
  "vector_schema": { "column": "embedding", "metric": "cosine", "dimension": 3 },
  "cache_policy": { "metadata_ttl_seconds": 300 },
  "revision": "8f14e45fceea167a5a36dedd4bea2543",
  "created_at": 1793404800,
  "updated_at": 1793404900
}
```

`subpath` is optional and defaults to the Source root; it must be a relative path without empty, `.`, or `..` segments. `format` accepts `iceberg`, `parquet`, `milvus_backup`, and `auto` (default). Distance metrics are `cosine` (default), `l2`, and `ip`. `vector_schema.dimension` declares the vector length the column carries; it is required, and a query whose vector has a different length is rejected with `400 Bad Request` at resolution time, before any table metadata is read. A `metadata_ttl_seconds` of `-1` pins the metadata without expiration. Logical paths must be canonical (no empty, `.`, or `..` segments, no trailing slash).

`GET /v1/mounts/{*path}` keeps the published mapping at the top level and puts the observed table state under `status` (the Kubernetes status analogue), computed on read from object storage and never persisted: `status.phase` is always present, while `status.snapshot_id`, `status.schema` (rendered field types such as `list[float32]`), and `status.stats` (`total_data_files`, `total_records`) appear for formats with a reader. An `iceberg` mount whose subpath holds no table answers `404 Not Found`, and a vector column that is not a `list<float32>` field of the table schema answers `400 Bad Request`. `DELETE` answers `204 No Content` and removes the record from the catalog. Re-mounting a deleted path is an ordinary create with a fresh revision, and Mounts hold only the Source's logical name—deleting a Source later does not transactionally delete its Mounts (see the [Catalog design](design/catalog.md)).

### 3. Execute a Search (planned)

```bash
curl -X POST http://localhost:8080/v1/search/finance/reports \
  -H 'Content-Type: application/json' \
  -d '{
    "vector": [0.034, -0.125, 0.892, 0.007],
    "top_k": 10,
    "filter": {
      "and": [
        { "field": "year", "op": "gte", "value": 2025 },
        { "field": "department", "op": "eq", "value": "tech" }
      ]
    },
    "columns": ["doc_id", "title"]
  }'
```

Filters use a JSON AST with `and`, `or`, and `not` logical branches, together with `eq`, `neq`, `gt`, `gte`, `lt`, `lte`, and `in` comparison operators. `is_null` and `is_not_null` test missing values without a `value` field. Ordinary comparisons follow SQL three-valued logic: null comparisons are `UNKNOWN`, remain `UNKNOWN` under `not`, and do not pass the filter; use `is_null` to select them explicitly.

## Project Structure

```text
.
├── Cargo.toml             # Workspace and executable configuration
├── crates/
│   ├── tarn-core/         # Domain types: Source, Mount, query and schema
│   ├── tarn-catalog/      # Object layout, record schema, atomic Source/Mount repositories
│   ├── tarn-index/        # Vector index algorithms: one-bit RaBitQ quantization
│   └── tarn-storage/      # Object locations + OpenDAL store (conditional writes)
├── design/
│   ├── en.md / ch.md      # Product and API design
│   ├── arch.md / arch.zh-CN.md
│   └── catalog.md / catalog.zh-CN.md
├── src/
│   ├── config.rs          # Startup configuration
│   ├── main.rs            # Entry point and dependency assembly
│   └── transport/http/    # axum router, DTOs, handlers, error mapping
└── tarn.example.toml      # Commented configuration template
```

## Design Documents

For complete API fields, response examples, and execution details, see:

- [English Design Document](design/en.md)
- [中文设计文档](design/ch.md)

For crate boundaries, module responsibilities, and the implementation roadmap, see:

- [English Code Architecture](design/arch.md)
- [中文代码架构](design/arch.zh-CN.md)

For the version-chain snapshot model, the freshness probe, the backend contract, and the history/audit boundary, see:

- [English Catalog Design](design/catalog.md)
- [中文 Catalog 设计](design/catalog.zh-CN.md)

For sampled index training, a single normal-path scan with durable spill,
static cluster routing, TIDX storage, and atomic publication, see:

- [English Index Build Design](design/index-build.md)
- [中文索引构建设计](design/index-build.zh-CN.md)
- [English TIDX Format Design](design/tidx.md)
- [中文 TIDX 格式设计](design/tidx.zh-CN.md)
