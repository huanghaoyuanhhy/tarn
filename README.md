# Tarn

[简体中文](README.zh-CN.md)

Tarn is a search engine for the Lakehouse. It aims to provide a unified logical namespace, vector similarity search, and scalar filtering for Iceberg, Parquet, and other data stored on object storage systems such as S3.

Inspired by the Linux VFS, Tarn uses a three-layer architecture that separates physical storage, logical mounts, and query execution. Queries target logical paths without exposing the location or credentials of the underlying object storage.

> **Project status**: Tarn is currently in the MVP design stage. This repository contains design documents and an initial Rust project. The HTTP service and search pipeline described below are not yet implemented. The API examples illustrate the intended interface rather than currently available functionality.

## Design Goals

- **Decouple storage from compute**: Centrally manage object storage connections and credentials, allowing tables to reuse storage configurations through mounts.
- **Provide a unified logical namespace**: Map storage subpaths to logical paths such as `/finance/reports`, hiding physical data layouts from queries.
- **Support hybrid vector and scalar search**: Offer Cosine, L2, and Inner Product distance metrics alongside structured JSON filters.
- **Read object storage on demand**: Reduce scan volume with metadata pruning and HTTP Range requests, fetching projection columns only for the final Top-K results.
- **Embrace Lakehouse-native data**: Design query execution around Iceberg snapshots, manifest statistics, and the Parquet columnar layout.

## Architecture

```text
┌─────────────────────────────────────────────────────────────┐
│ Source: Physical Storage                                    │
│ S3 endpoint / region / bucket / credentials / connections   │
└──────────────────────────┬──────────────────────────────────┘
                           │ Source + subpath
                           ▼
┌─────────────────────────────────────────────────────────────┐
│ Mount: Logical Namespace (VFS)                              │
│ Logical path / format / vector column / metric / cache TTL  │
└──────────────────────────┬──────────────────────────────────┘
                           │ Path + vector + filter
                           ▼
┌─────────────────────────────────────────────────────────────┐
│ Search: Query Execution                                     │
│ Routing → metadata pruning → vector scan → Top-K → projection│
└─────────────────────────────────────────────────────────────┘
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

- Rust 1.85 or later (the project uses Rust 2024 edition)
- Cargo

### Local Development

```bash
cargo build
cargo run
cargo test
```

The current binary is a placeholder. Running it prints `Hello, world!`; it does not start an HTTP server.

## API Design

All planned endpoints use `/v1/{action}/{*path}` prefix routing:

| Method | Path | Purpose |
| --- | --- | --- |
| `PUT` | `/v1/sources/{source_name}` | Register or update a physical storage Source |
| `GET` | `/v1/sources/{source_name}` | Check Source connectivity |
| `DELETE` | `/v1/sources/{source_name}` | Delete a Source and release its connection resources |
| `PUT` | `/v1/mounts/{*path}` | Create or update a logical mount |
| `GET` | `/v1/mounts/{*path}` | Get Mount metadata, snapshot, and schema |
| `DELETE` | `/v1/mounts/{*path}` | Unmount a path and evict its metadata cache |
| `POST` | `/v1/search/{*path}` | Execute vector search and scalar filtering |

### 1. Register a Source

The following example shows the intended request format. The server's default listening address has not yet been defined.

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

The planned credential types are `iam`, `static`, and `anonymous`. See the design documents for static credential fields and complete response formats.

### 2. Mount a Table

```bash
curl -X PUT http://localhost:8080/v1/mounts/finance/reports \
  -H 'Content-Type: application/json' \
  -d '{
    "source": "s3-prod",
    "subpath": "finance/quarterly_reports",
    "format": "iceberg",
    "vector_schema": {
      "column": "embedding",
      "metric": "cosine"
    },
    "cache_policy": {
      "metadata_ttl_seconds": 300
    }
  }'
```

The planned `format` values are `iceberg`, `parquet`, `milvus_backup`, and `auto`. Supported distance metrics are `cosine`, `l2`, and `ip`.

### 3. Execute a Search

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

Filters use a JSON AST with `and`, `or`, and `not` logical branches, together with `eq`, `neq`, `gt`, `gte`, `lt`, `lte`, and `in` comparison operators.

## Project Structure

```text
.
├── Cargo.toml          # Rust project configuration
├── design/
│   ├── ch.md           # Chinese design document
│   └── en.md           # English design document
└── src/
    └── main.rs         # Current placeholder entry point
```

## Design Documents

For complete API fields, response examples, and execution details, see:

- [English Design Document](design/en.md)
- [中文设计文档](design/ch.md)
