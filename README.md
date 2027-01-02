<div align="center">

# Tarn

**Stateless vector and scalar search engine for Lakehouse tables on object storage.**

[![Rust 1.95+](https://img.shields.io/badge/Rust-1.95%2B%20%282024%29-orange?logo=rust)](Cargo.toml)
[![Platform: Linux](https://img.shields.io/badge/Platform-Linux-lightgrey?logo=linux)](#prerequisites)
[![Unsafe Code](https://img.shields.io/badge/unsafe__code-forbid-brightgreen)](Cargo.toml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue)](LICENSE)

English · [简体中文](README.zh-CN.md)

[Highlights](#highlights) · [Quick Start](#quick-start) · [Architecture](#architecture) · [API and CLI](#api-and-cli) · [Configuration](#configuration) · [Security](#security-and-trust-model) · [Roadmap](#project-status-and-roadmap) · [Design Docs](#design-documents)

</div>

---

Tarn searches embeddings and scalar predicates directly over Apache Iceberg tables backed by Parquet on object storage — without copying data into a stateful vector database or exposing storage credentials to query callers.

Inspired by the Linux VFS, Tarn separates **physical storage (`Source`)**, **logical mounts (`Mount`)**, and **query execution (`Search`)**. Queries address canonical logical paths such as `/finance/reports` and run over either a parallel exact scan or an immutable sidecar ANN index (`.tidx`) stored in object storage.

> [!WARNING]
> **Early development — no compatibility guarantees.** Tarn is still in an early stage of development and is not yet production-ready. HTTP APIs, CLI commands, TOML configuration, catalog snapshot schemas, index metadata, and `.tidx` storage formats may change in breaking ways without backward compatibility or migration support.

## Highlights

- **Object-storage-only persistence**: Object storage is the sole source of truth for control-plane metadata, `.tidx` sidecar indexes, and build staging. Tarn keeps no local database and no cross-request server state.
- **Disposable caches**: Every node can be replaced or scaled horizontally at any time; in-memory and local NVMe caches are purely rebuildable projections.
- **VFS-style namespace decoupling**: Register physical storage once as a `Source`, mount table subpaths to logical paths, and run searches without passing storage locations or credentials on the query path.
- **Dual execution (Exact Scan + IVF-RaBitQ / SQ8 ANN)**: Automatically serves unfiltered queries through published immutable `.tidx` indexes (1-bit RaBitQ coarse retrieval + in-index SQ8 refine + exact supplement scan for unindexed files), and falls back transparently to a parallel exact scan with Iceberg manifest pruning, Parquet row-group pruning, position-delete subtraction, and page-index late projection.
- **Durable, resumable index construction**: `tarn index-build` and `tarn index-resume` execute budgeted sampling, deterministic IVF + orthogonal rotation training, single-scan Map with bounded spill, streaming `.tidx` Reduce, row-identity auditing, and atomic version-chain publication.
- **Two-tier read-through index cache**: Optional Foyer cache (`mem`, `hybrid`, or `disk_all`, with `psync` or Linux `io_uring`) keeps hot centroids and routing metadata in RAM and chunk extents on local NVMe with zero invalidation logic.
- **Encrypted control plane in pure safe Rust**: Optional AES-256-GCM `[vault]` seals catalog snapshots at rest; the entire workspace enforces `#![forbid(unsafe_code)]` with LLVM auto-vectorized Cosine, L2, and Inner Product kernels.

## Quick Start

Try the complete end-to-end flow locally in about a minute — no S3 bucket required.

### Prerequisites

- **Platform Support: Linux only** — Tarn currently builds and runs on **Linux** only because the `foyer` index cache backend integrates Linux-specific `io_uring` and `O_DIRECT` device APIs. macOS and Windows are not supported (on Windows, use WSL2 with Linux).
- **Rust 1.95+** (Rust 2024 edition) and Cargo

### 1. Seed a sample Iceberg table locally

```bash
cargo run --example seed_fs_fixture -- /tmp/tarn-data
```

This writes a 3-row, 3-dimensional Iceberg v2 + Parquet table under `/tmp/tarn-data/table/` with `id` (`5`, `6`, `9`), nullable `label` (`"apple"`, `"zebra"`, `null`), and `embedding` (`[1.0, 0.0, 0.0]`, `[0.0, 1.0, 0.0]`, `[1.0, 1.0, 0.0]`). Re-running against the same directory safely overwrites the fixture files in place.

### 2. Configure and start Tarn

Create a minimal `tarn.toml` (git-ignored) backed by a local directory for Tarn's catalog and index plane:

```toml
[server]
bind = "127.0.0.1:8080"

[storage]
provider = "fs"

[storage.provider_config]
root = "/tmp/tarn-catalog"
```

Start the HTTP server:

```bash
cargo run
```

> **Note**: `fs` storage serializes conditional writes with an in-process mutex only (no cross-process lock) — do not run concurrent write operations against the same `fs` root. For zero-disk control-plane testing, set `provider = "ram"` under `[storage]` (metadata is lost on restart). Production deployments should use an S3-compatible store with server-side conditional writes (`If-None-Match: *`).

### 3. Register a Source, mount the table, and search

In another terminal:

```bash
# 1. Register the local fixture directory as a physical Source
curl -sS -X PUT http://localhost:8080/v1/sources/local-lake \
  -H 'Content-Type: application/json' \
  -d '{
    "provider": "fs",
    "provider_config": { "root": "/tmp/tarn-data" }
  }'

# 2. Mount the Iceberg table at a logical path
curl -sS -X PUT http://localhost:8080/v1/mounts/demo/reports \
  -H 'Content-Type: application/json' \
  -d '{
    "source": "local-lake",
    "subpath": "table",
    "format": "iceberg",
    "vector_schema": { "column": "embedding", "metric": "cosine", "dimension": 3 },
    "cache_policy": { "metadata_ttl_seconds": 300 }
  }'

# 3. Inspect live table metadata (snapshot, schema, file/row stats)
curl -sS http://localhost:8080/v1/mounts/demo/reports

# 4. Run a vector search (uses exact scan because no index is published yet)
curl -sS -X POST http://localhost:8080/v1/search/demo/reports \
  -H 'Content-Type: application/json' \
  -d '{
    "vector": [1.0, 0.2, 0.0],
    "top_k": 2,
    "columns": ["id", "label"]
  }'
```

### 4. Build an ANN index and search again

Build and atomically publish a `.tidx` index generation for `/demo/reports` (avoid concurrent catalog `PUT`/`DELETE` writes or parallel builds against the same `fs` root):

```bash
cargo run -- index-build --mount /demo/reports
```

Re-run the same `POST /v1/search/demo/reports` request — Tarn automatically discovers the published generation and serves it over the ANN path (`"execution": "ann"`, `"plan_reason": "ann"`), while `"mode": "exact"` forces a full exact scan at any time.

## Architecture

```mermaid
flowchart TB
    Client["Client (HTTP / CLI)"]

    subgraph Server["Tarn Stateless Process"]
        direction TB
        API["HTTP API (/v1/sources, /v1/mounts, /v1/search)"]
        CLI["CLI (index-build / index-resume)"]
        Catalog["Catalog + Vault (AES-256-GCM)"]
        Planner["Query Planner & Executor (Scan / ANN)"]
        Builder["Index Builder (Sample -> Map -> Reduce -> Audit)"]
        Cache["Foyer Read-Through Cache (RAM / NVMe, disposable)"]
    end

    subgraph OwnStore["Tarn-Owned Object Storage (_tarn/v1/tenants/...)"]
        Meta["Catalog Version Chain (catalog/versions/)"]
        Idx["Published TIDX Segments & Index Meta (indexes/)"]
        Stage["Durable Build Staging (staging/)"]
    end

    subgraph DataStore["User Data Sources (S3 / GCS / FS / RAM)"]
        Iceberg["Iceberg Metadata & Manifests"]
        Parquet["Parquet Data & Position-Delete Files (HTTP Range)"]
    end

    Client --> API
    Client --> CLI
    API --> Catalog
    API --> Planner
    CLI --> Catalog
    CLI --> Builder

    Catalog --> Meta
    Builder --> Stage
    Builder --> Idx
    Builder --> Iceberg
    Builder --> Parquet

    Planner --> Idx
    Planner --> Cache
    Cache --> Idx
    Planner --> Iceberg
    Planner --> Parquet
```

### Core Concepts

| Concept | Responsibility |
| --- | --- |
| **Source** | Manages physical storage configuration (`s3`, `gcs`, `fs`, `ram`), endpoints, and credentials independently of table schemas. Never echoed back over HTTP. |
| **Mount** | Maps a Source subpath to a canonical logical path (`/finance/reports`) and binds table format, vector schema, optional `id_column`, cache policy, and an engine-minted write-once `index_id` (UUIDv7). |
| **Search** | Resolves a mount once per request from a single catalog snapshot and executes hybrid vector + scalar search without exposing storage credentials to the executor. |

### Query Execution Paths

A rule-based planner validates the query against the resolved table schema and selects one of two execution paths:

1. **ANN Path (`mode = "auto"`, published index matches snapshot, unfiltered)**:
   - Pins the head of the mount's immutable index-meta version chain and verifies binding against the resolved snapshot, schema identity, and vector configuration.
   - Probes top `nprobe` IVF centroids from the shared training artifact, fetches bounded byte ranges from immutable `.tidx` segments (optionally through the Foyer cache), generates candidates with **1-bit RaBitQ**, and rescores them against the chunks' **SQ8 refine** blocks.
   - Merges exact scan results from any unindexed `scan_files` in the same snapshot, performs late projection for the final Top-K rows, and transparently falls back to a full exact scan on any index fault.
2. **Exact Scan Path (`mode = "exact"`, filtered queries, or no applicable index)**:
   - Prunes files with Iceberg manifest min/max bounds and null counts, then prunes Parquet row groups using footer statistics.
   - Applies Iceberg position deletes, reads only required columns via bounded parallel HTTP Range requests (`FileScanner` morsel pump), evaluates the JSON filter AST with SQL three-valued logic, scores surviving rows with auto-vectorized Cosine/L2/IP kernels into a bounded Top-K heap, and fetches payload columns only for the final `k` hits using Parquet offset indexes when present.

### Durable Index Build Pipeline

`tarn index-build` runs a stage-checkpointed pipeline whose intermediate records live in object storage so interrupted runs can resume cleanly via `tarn index-resume`:

```text
Plan Capture (pin snapshot + files)
  → Stage 1: Budgeted Row-Group Sampling & Deterministic IVF + Rotation Training
  → Stage 2: Single-Scan Parallel Map (assign clusters, encode, write bounded spills)
  → Stage 3: Bounded Reduce per Partition (assemble immutable .tidx segments + SQ8 refine)
  → Stage 4: Generation-Wide Source-Row Identity Audit
  → Stage 5: Atomic Version-Chain Index-Meta Publication
```

## API and CLI

### HTTP Endpoints

All endpoints use `/v1/{action}/{*path}` prefix routing. Every endpoint below is implemented. The HTTP API is unauthenticated cleartext HTTP — review [Security and Trust Model](#security-and-trust-model) before exposing it beyond loopback.

| Method | Path | Purpose | Notes |
| --- | --- | --- | --- |
| `PUT` | `/v1/sources/{source_name}` | Register or update a Source | `201 Created` / `200 OK`; credentials never echoed |
| `GET` | `/v1/sources/{source_name}` | Probe Source reachability | `200 OK` with observed `status.phase`: `ready` or `unreachable` |
| `GET` | `/v1/sources` | List registered Sources | `200 OK`, ordered by name (`status.phase = "published"`) |
| `DELETE` | `/v1/sources/{source_name}` | Remove a Source from catalog | `204 No Content`; underlying data untouched |
| `PUT` | `/v1/mounts/{*path}` | Create or update a logical Mount | `201 Created` / `200 OK`; mints write-once `index_id` |
| `GET` | `/v1/mounts/{*path}` | Inspect Mount + live table state | `200 OK` with observed `status` (`snapshot_id`, `schema`, `stats`) |
| `GET` | `/v1/mounts` | List all Mounts | `200 OK`, ordered by path (`status.phase = "published"`) |
| `DELETE` | `/v1/mounts/{*path}` | Unmount a logical path | `204 No Content` |
| `POST` | `/v1/search/{*path}` | Execute vector + scalar search | `200 OK`; supports `auto` (ANN/fallback) and `exact` modes |

> **Observed state vs. request errors**: Single-resource `GET` for Sources and Mounts separates published metadata from server-observed state under `status` (analogous to Kubernetes `status`). Reachability or table-observation failures are reported under `status.phase` + `status.reason` with `200 OK`; only missing catalog records (`404`) or catalog outages (`5xx`) fail the HTTP request. `POST /v1/search/{*path}` always fails the request on resolution or read faults so errors are never confused with empty results.
>
> All error responses use `{"error": "<code>", "message": "..."}` with codes `invalid_input` (`400`), `not_found` (`404`), `conflict` (`409`), `unavailable` (`503`), and `internal` (`500`).

<details>
<summary><strong>1. Source API example (PUT / GET)</strong></summary>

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

`PUT` and `GET /v1/sources` return `"status": { "phase": "published" }` without probing the backend:

```json
{
  "source_name": "s3-prod",
  "provider": "s3",
  "status": { "phase": "published" },
  "revision": "8f14e45fceea167a5a36dedd4bea2543",
  "created_at": 1793404800,
  "updated_at": 1793404900
}
```

`GET /v1/sources/s3-prod` runs a root `list` connectivity probe and returns `200 OK` with `"phase": "ready"` or `"phase": "unreachable"` (plus `"reason"`).

</details>

<details>
<summary><strong>2. Mount API example (PUT / GET)</strong></summary>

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
    "id_column": "doc_id",
    "cache_policy": {
      "metadata_ttl_seconds": 300
    }
  }'
```

Response (`201 Created` on create, `200 OK` on update):

```json
{
  "path": "/finance/reports",
  "source": "s3-prod",
  "subpath": "finance/quarterly_reports",
  "format": "iceberg",
  "status": { "phase": "published" },
  "vector_schema": { "column": "embedding", "metric": "cosine", "dimension": 3 },
  "cache_policy": { "metadata_ttl_seconds": 300 },
  "revision": "8f14e45fceea167a5a36dedd4bea2543",
  "index_id": "0196f8a2-7c4e-7b20-9a1d-3f8c2e6b1d04",
  "created_at": 1793404800,
  "updated_at": 1793404900
}
```

- `subpath`: optional relative canonical path (defaults to Source root).
- `format`: `iceberg`, `parquet`, `milvus_backup`, or `auto` (default). Iceberg and `auto` (detecting Iceberg) currently have table readers.
- `vector_schema`: `column`, `metric` (`cosine` default, `l2`, `ip`), and required `dimension` (wrong-length query vectors are rejected with `400` before reading table metadata).
- `id_column`: optional string column for hit IDs; when omitted, falls back to the first non-nullable string column, then to the physical row locator (`"<file>#<row>"`).
- `cache_policy.metadata_ttl_seconds`: non-negative seconds, or `-1` (pinned).
- `GET /v1/mounts/finance/reports` computes live table observation under `status`: `phase` (`ready`, `pending`, `published`, `unresolvable`, `invalid`, `unreachable`, or `error`), plus `snapshot_id`, `schema`, and `stats` (`total_data_files`, `total_records`) when resolved.

</details>

<details>
<summary><strong>3. Search API example (POST /v1/search/{*path})</strong></summary>

```bash
curl -X POST http://localhost:8080/v1/search/finance/reports \
  -H 'Content-Type: application/json' \
  -d '{
    "vector": [0.034, -0.125, 0.892],
    "top_k": 10,
    "mode": "auto",
    "ann": {
      "nprobe": 16,
      "candidate_limit": 256
    },
    "filter": {
      "and": [
        { "field": "year", "op": "gte", "value": 2025 },
        { "field": "department", "op": "eq", "value": "tech" }
      ]
    },
    "columns": ["doc_id", "title"]
  }'
```

- `mode`: `"auto"` (default — uses published ANN index when applicable, otherwise scans) or `"exact"` (never consults the index plane; rejects `ann` params with `400`).
- `ann`: optional `nprobe` (default `16`, max `4096`) and per-segment `candidate_limit` (default `256`, max `65536`, must be `>= top_k`).
- `filter`: JSON AST with `and`, `or`, `not`, comparisons `eq`, `neq`, `gt`, `gte`, `lt`, `lte`, `in`, and null predicates `is_null`, `is_not_null` (without `value`). Ordinary comparisons follow SQL three-valued logic (`UNKNOWN` remains `UNKNOWN` under `not` and does not pass; use `is_null` explicitly).

Example response (includes full execution and I/O telemetry):

```json
{
  "took_ms": 12,
  "returned_hits": 1,
  "execution": "scan",
  "plan_reason": "the published index provides no scalar predicate execution; scanning the full snapshot",
  "io": { "object_gets": 3, "range_gets": 4, "bytes_read": 65536 },
  "index_io": { "object_gets": 2, "range_gets": 0, "bytes_read": 4096 },
  "counters": {
    "files_total": 8,
    "files_scanned": 2,
    "row_groups_total": 16,
    "row_groups_scanned": 3,
    "rows_scanned": 24576,
    "rows_selected": 412
  },
  "hits": [
    {
      "id": "doc-42",
      "score": 0.9412,
      "fields": { "doc_id": "doc-42", "title": "Q4 Earnings" }
    }
  ]
}
```

When the ANN path executes, `execution` is `"ann"`, `index_generation` carries the generation UUID, and `ann` reports `probed_clusters`, `empty_clusters`, `segments_opened`, `chunks_read`, `rows_scored`, `candidates_kept`, `rerank_rows`, `rerank_row_groups`, and `supplement_files`.

</details>

### CLI Subcommands

```bash
# Serve the HTTP API (default subcommand)
tarn [--config <path>] serve

# Capture a build plan and build + publish an index generation for a mount
tarn [--config <path>] index-build --mount /finance/reports

# Resume an interrupted or failed build from its durable checkpoints
tarn [--config <path>] index-resume --tenant default --index <index_id> --plan <plan_id>
```

## Configuration

Tarn reads a TOML config file resolved in order: `--config <path>` → `TARN_CONFIG` env var → `./tarn.toml`. See [`tarn.example.toml`](tarn.example.toml) for a fully commented template.

| Section | Required | Purpose |
| --- | --- | --- |
| `[server]` | Optional | HTTP listener address (`bind`, default `127.0.0.1:8080`). |
| `[storage]` | Required | Tarn's own object storage (`s3`, `gcs`, `fs`, or `ram`), mirroring the Source API schema. |
| `[vault]` | Optional | At-rest envelope sealing for catalog snapshots: `noop` (default), `static` (AES-256-GCM), `kms` (reserved). |
| `[index.cache]` | Optional | Foyer two-tier read-through cache for immutable index artifacts (`mem`, `hybrid`, `disk_all`). Disabled when omitted. |

```toml
[server]
bind = "127.0.0.1:8080"

[storage]
provider = "s3"

[storage.provider_config]
bucket = "corp-lakehouse"
base_path = "warehouse"
region = "us-west-2"
# endpoint = "http://127.0.0.1:9000"  # for S3-compatible stores (MinIO, RustFS, OSS, R2)
# force_path_style = true

[storage.provider_config.cred]
type = "iam"                          # "iam" | "static" | "anonymous"

# Optional: seal catalog snapshots at rest with AES-256-GCM
[vault]
provider = "static"

[vault.provider_config]
key_id = "k1"
key_env = "TARN_VAULT_KEY_K1"         # export TARN_VAULT_KEY_K1="$(openssl rand -base64 32)"

# Optional: two-tier Foyer read-through cache for published index artifacts
[index.cache]
layout = "hybrid"                     # "mem" | "hybrid" | "disk_all"
engine = "psync"                      # "psync" (default) | "uring" (Linux io_uring)
direct = false                        # true enables O_DIRECT on Linux
dir = "/var/cache/tarn"
meta_memory_bytes = 268435456         # 256 MiB (centroids & routing metadata)
data_memory_bytes = 67108864          # 64 MiB resident slice for chunk extents
disk_bytes = 4294967296               # 4 GiB per hybrid tier
```

<details>
<summary><strong>Local development storage backends (fs / ram) & storage layout</strong></summary>

```toml
# Single-process local directory (testing and local experience only)
[storage]
provider = "fs"

[storage.provider_config]
root = "/tmp/tarn-catalog"

# Process-local memory (zero setup; metadata lost on restart)
[storage]
provider = "ram"
```

Tarn namespaces all internal state per tenant under `_tarn/v1/tenants/<tenant>/`:

- `catalog/versions/{u64::MAX - version:020}.json` — reverse-ordered immutable JSON snapshots committed via `If-None-Match: *` (no tombstones, no overwrite CAS; newest 8 versions retained).
- `indexes/<index_id>/` — published training artifacts, immutable `.tidx` segments, and the index-meta version chain.
- `staging/` — resumable build plans, attempt records, and Map spills.

`fs` and `ram` serialize conditional writes with an in-process mutex (one writer process per store). Production multi-node deployments require an S3-compatible object store supporting server-side `If-None-Match: *`.

</details>

## Security and Trust Model

> [!IMPORTANT]
> **Unauthenticated cleartext HTTP.** Tarn's HTTP server does not implement authentication, authorization, or TLS, and `PUT /v1/sources/{source_name}` transmits physical storage credentials (such as S3 static access keys) in JSON request bodies.

- **Network boundary**: Keep `[server].bind` on loopback (`127.0.0.1:8080`) for local development. In shared or non-local environments, deploy Tarn only on trusted private networks behind an authenticated, TLS-terminating reverse proxy — never expose the Tarn HTTP port directly to untrusted networks or the public internet.
- **Credential handling**: Source credentials are never echoed in HTTP responses, and optional `[vault]` (`provider = "static"`, AES-256-GCM) seals catalog snapshots at rest in object storage so leaked storage objects alone do not expose registered credentials. However, anyone who can reach the HTTP API can register Sources (pointing at local `fs` paths or S3 endpoints), modify Mounts, and run queries.
- **Reporting vulnerabilities**: See [`SECURITY.md`](SECURITY.md) for the security policy and private vulnerability reporting instructions.

## Project Status and Roadmap

Tarn is in **early, active development** and makes **no backward compatibility guarantees** across commits or releases — APIs, configuration, catalog schemas, and `.tidx` index formats remain subject to breaking changes. The control plane, Iceberg/Parquet read path, exact hybrid search, durable `.tidx` index construction, ANN query execution, credential vault, and Foyer index cache are all implemented and verified end to end.

### Implemented

- [x] **Per-tenant version-chain catalog & HTTP control plane**: Atomic `If-None-Match: *` commits, Source/Mount CRUD, connectivity probes, and Kubernetes-style `status` observation.
- [x] **At-rest catalog sealing**: `[vault]` envelope encryption (`static` AES-256-GCM via `key_env` or inline `key`; `noop` default).
- [x] **Iceberg v2 & Parquet readers**: Metadata/manifest discovery, schema & statistics normalization, field-ID column resolution, Iceberg position-delete subtraction, and offset-index-aware page projection.
- [x] **Exact hybrid search (`POST /v1/search/{*path}`)**: File & row-group pruning, JSON AST filters with SQL three-valued logic, auto-vectorized Cosine/L2/IP kernels, bounded Top-K, late projection, and I/O telemetry.
- [x] **Durable `.tidx` index builder (`tarn index-build` / `index-resume`)**: Budgeted sampling, deterministic IVF + rotation training, single-scan Map + spill, streaming Reduce (1-bit RaBitQ + SQ8 refine), row-identity audit, and atomic version-chain publication.
- [x] **End-to-end ANN search**: Rule planner (`auto` / `exact`), bounded `.tidx` range reads, 1-bit RaBitQ candidate generation, in-index SQ8 refine, unindexed `scan_files` supplement merge, and automatic fallback to exact scan.
- [x] **Disposable Foyer index cache (`[index.cache]`)**: Two-tier `mem` / `hybrid` / `disk_all` read-through cache with `psync` and Linux `io_uring` engines.
- [x] **Verification harnesses**: Live S3 conditional-write test suite against RustFS, NumPy float64 exact search oracle, and 1M-scale ANN recall/latency harness (SIFT1M / GIST1M).

### Planned

- [ ] **Scalar index sections in `.tidx`**: Filtered ANN execution (filtered queries on non-empty indexes currently fall back to exact scan).
- [ ] **Additional table readers**: Standalone bare `parquet` and `milvus_backup` mount readers (vocabulary accepted; Iceberg & `auto` currently implemented).
- [ ] **HTTP multi-tenancy**: Expose tenant routing on the HTTP surface (storage and catalog already isolate per tenant).
- [ ] **In-memory routing & metadata TTL caches**: Longest-prefix-match (LPM) route snapshots and TTL-bounded table-metadata caching.
- [ ] **Extended Iceberg delete semantics**: Equality deletes and Iceberg v3 deletion vectors (currently rejected explicitly with `Unsupported`).
- [ ] **KMS vault provider**: Cloud KMS integration for `[vault]` (`provider = "kms"` is reserved).
- [ ] **Distributed & API-driven index builds**: Remote Map/Reduce workers and HTTP-triggered index lifecycle endpoints.

## Project Structure

```text
.
├── Cargo.toml                  # Workspace manifest, root binary, lints (forbid unsafe)
├── tarn.example.toml           # Commented configuration template
├── src/                        # Root `tarn` binary
│   ├── main.rs                 # CLI (`serve`, `index-build`, `index-resume`) & wiring
│   ├── config.rs               # TOML config loading & validation (`server`, `storage`, `vault`, `index.cache`)
│   ├── service.rs              # Mount resolution, live table observation, SearchService
│   ├── index_build.rs          # CLI build/resume composition over `tarn-index-build`
│   └── transport/http/         # axum router, DTOs, handlers, stable error mapping
├── crates/
│   ├── tarn-core/              # Format-neutral domain types (Source, Mount, Query, Schema, Vault)
│   ├── tarn-storage/           # Object locations, OpenDAL conditional-write store, ObjectStoreCache, Foyer cache
│   ├── tarn-catalog/           # Per-tenant version-chain snapshots, freshness probe, Source/Mount repos
│   ├── tarn-format-iceberg/    # Iceberg v2 metadata, manifest stats, position-delete discovery
│   ├── tarn-format-parquet/    # Byte-range Parquet decoder, field-ID projection, page-index reads
│   ├── tarn-query/             # Rule planner, pruning, filter VM, distance kernels, Top-K, Scan & ANN
│   ├── tarn-index/             # 1-bit RaBitQ, SQ8 refine, `.tidx` codec, training/spill/meta formats
│   └── tarn-index-build/       # Durable plan, sampling, training, Map, Reduce, audit, CAS publish driver
├── examples/                   # Local/S3 fixtures (`seed_fs_fixture`, `seed_e2e_s3`) & eval runners
├── scripts/                    # RustFS live test, search correctness & ANN benchmark harnesses
└── design/                     # Bilingual product, architecture, catalog, search, build & TIDX specs
```

## Testing and Evaluation

```bash
# Format, lint, and run the full workspace test suite
cargo fmt --all --check
cargo clippy --workspace --all-targets
cargo test --workspace

# Run live S3 conditional-write tests against a local RustFS instance
./scripts/rustfs-live-test.sh

# Run 1-bit RaBitQ encoding / scoring microbenchmarks
RUSTFLAGS="-C target-cpu=native" cargo bench -p tarn-index --bench rabitq
```

For large-scale correctness verification against a NumPy float64 oracle and 1M-vector ANN recall/latency evaluation (SIFT1M / GIST1M), see:

- [Search Correctness Evaluation](scripts/SEARCH_EVAL.md)
- [ANN Recall & Performance Evaluation](scripts/ANN_EVAL.md)

## Design Documents

| Topic | English | 中文 |
| --- | --- | --- |
| Product & API Design | [design/en.md](design/en.md) | [design/ch.md](design/ch.md) |
| Code Architecture & Crate Boundaries | [design/arch.md](design/arch.md) | [design/arch.zh-CN.md](design/arch.zh-CN.md) |
| Catalog Version-Chain Protocol | [design/catalog.md](design/catalog.md) | [design/catalog.zh-CN.md](design/catalog.zh-CN.md) |
| Search Execution (Scan & ANN) | [design/search.md](design/search.md) | [design/search.zh-CN.md](design/search.zh-CN.md) |
| Durable Index Construction | [design/index-build.md](design/index-build.md) | [design/index-build.zh-CN.md](design/index-build.zh-CN.md) |
| TIDX Sidecar Index Format | [design/tidx.md](design/tidx.md) | [design/tidx.zh-CN.md](design/tidx.zh-CN.md) |
| `tarn-index` Algorithms & Formats | [crates/tarn-index/README.md](crates/tarn-index/README.md) | — |
| `tarn-index-build` Build Pipeline | [crates/tarn-index-build/README.md](crates/tarn-index-build/README.md) | — |

## License

Tarn is licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).
