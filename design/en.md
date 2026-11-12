# Tarn: Lakehouse Search Engine Design (MVP)

## 1. Architectural overview

Tarn adopts a three-tier decoupled model inspired by Linux VFS and Kubernetes storage primitives (PV/VolumeMount), separating physical cloud storage, logical namespaces, and vector compute.

```text
  [Physical Storage Tier (Source)]
     s3-prod (Bucket: corp-lakehouse, Base: warehouse, Cred: IAM/Static)
        │
        ├── subpath: "finance/q3" ──┐
        └── subpath: "algo/recall"  ──┼── [VFS Mount Mapping]
                                      │
  [Logical Namespace Tier (Mount / VFS)]
     /finance/reports <───────────────┘ (Format: Iceberg, Metric: Cosine)
        │
  [Data Plane Query Execution (Search)]
     POST /v1/search/finance/reports (Vector + JSON AST Filter -> HTTP Range)
```

Key architectural principles:

- **Object-storage-only persistence:** Object storage—not necessarily S3—is the only persistence layer and the single source of truth for both data and metadata. Tarn never stores persistent state on local disks or in another database.
- **Completely stateless services:** Control-plane metadata, including Source registrations and Mount mappings, is also stored in object storage. Service processes retain no state across requests, allowing any node to reconstruct its working state from object storage and be replaced or scaled horizontally.
- **Source (physical layer):** manages cloud endpoints, regions, connection pools, and credential lifecycles (IAM Role and AKSK), decoupled from table schemas.
- **Mount (logical VFS layer):** maps a Source and subpath to a slash-separated logical path, binding the table format, vector column, distance metric, and cache TTL.
- **Search (data plane layer):** performs purely logical queries without visibility into S3 credentials. It supports structured JSON AST filtering and HTTP Range-based vector scans.

In-memory Mount metadata, Iceberg manifests, and Parquet footers are disposable, reconstructible caches rather than authoritative state. Cache expiration, cache loss, and service restarts do not affect data or metadata persisted in object storage.

## 2. API routing conventions

All endpoints use prefix routing (`/v1/{action}/{*path}`) to eliminate path ambiguity and maximize routing radix-tree lookup efficiency.

| Verb | Path | Purpose |
| --- | --- | --- |
| `PUT` | `/v1/sources/{source_name}` | Register or update a physical storage Source |
| `GET` | `/v1/sources/{source_name}` | Inspect storage Source connectivity |
| `GET` | `/v1/sources` | List registered Sources |
| `DELETE` | `/v1/sources/{source_name}` | Delete a Source (publish a tombstone; data is untouched) |
| `PUT` | `/v1/mounts/{*path}` | Mount a Source subpath to a logical namespace |
| `GET` | `/v1/mounts/{*path}` | Get Mount metadata, snapshot, and schema |
| `GET` | `/v1/mounts` | List all mounts |
| `DELETE` | `/v1/mounts/{*path}` | Unmount a path (publish a tombstone) |
| `POST` | `/v1/search/{*path}` | Execute vector search and scalar filtering |

## 3. Detailed API contracts

### 3.1 Physical source management (Source)

#### Register or update a Source

```http
PUT /v1/sources/{source_name}
```

Request body:

```json
{
  "provider": "s3",
  "provider_config": {
    "bucket": "corp-lakehouse",
    "base_path": "warehouse",
    "region": "us-west-2",
    "endpoint": null,
    "force_path_style": false,
    "cred": {
      "type": "iam"
    }
  }
}
```

Supported `cred.type` values:

- `iam`: use instance metadata credentials (IRSA, Task Role, or EC2 IMDS).
- `static`: requires `access_key_id` and `secret_access_key`, with an optional `session_token`.
- `anonymous`: for public read-only datasets.

Response (`201 Created` / `200 OK`):

```json
{
  "source_name": "corp-lakehouse",
  "provider": "s3",
  "status": { "phase": "published" },
  "revision": "8f14e45fceea167a5a36dedd4bea2543",
  "created_at": 1793404800,
  "updated_at": 1793404900
}
```

#### Inspect a Source

```http
GET /v1/sources/{source_name}
```

Probes the configured backend for reachability. Returns `200 OK` with the published metadata plus, under `status`, the observed connectivity: `phase` is `ready` when the backend answers and `unreachable` — with a `reason` — when the probe fails. Observed state never changes the transport outcome: only a missing Source (`404 Not Found`) or a catalog storage fault fails the request.

#### List Sources

```http
GET /v1/sources
```

Returns `200 OK` with a JSON array of every registered Source, ordered by name:

```json
[
  {
    "source_name": "corp-lakehouse",
    "provider": "s3",
    "status": { "phase": "published" },
    "revision": "8f14e45fceea167a5a36dedd4bea2543",
    "created_at": 1793404800,
    "updated_at": 1793404900
  }
]
```

Listing is metadata-only: unlike the single-Source GET, it does not probe backends for connectivity, so `status` stays at `published`. Deleted (tombstoned) Sources do not appear.

#### Delete a Source

```http
DELETE /v1/sources/{source_name}
```

Delete the Source by replacing its record with a tombstone; the underlying data is untouched, and a Mount that still references the name fails when it is next resolved.

### 3.2 Logical mount management (Mount)

#### Create or update a Mount

```http
PUT /v1/mounts/{*path}
```

URL example:

```http
PUT /v1/mounts/finance/reports
```

Request body:

```json
{
  "source": "corp-lakehouse",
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
}
```

Field definitions:

- `source`: registered Source identifier.
- `subpath` (optional): subdirectory under the Source's `base_path`; defaults to `""`.
- `format` (optional): `iceberg`, `parquet`, `milvus_backup`, or `auto`.
- `vector_schema.column`: name of the target vector column.
- `vector_schema.metric`: `cosine` (default), `l2`, or `ip` (inner product).
- `vector_schema.dimension`: the vector length the column carries; required and positive. A query whose vector has a different length is rejected at resolution time, before any table metadata is read.
- `cache_policy.metadata_ttl_seconds`: metadata cache TTL in seconds; `-1` pins the metadata statically without automatic expiration.

Response (`201 Created`):

```json
{
  "path": "/finance/reports",
  "source": "corp-lakehouse",
  "subpath": "finance/quarterly_reports",
  "format": "iceberg",
  "status": { "phase": "published" },
  "vector_schema": {
    "column": "embedding",
    "metric": "cosine",
    "dimension": 3
  },
  "cache_policy": { "metadata_ttl_seconds": 300 },
  "revision": "8f14e45fceea167a5a36dedd4bea2543",
  "created_at": 1793404800,
  "updated_at": 1793404900
}
```

Following the Kubernetes resource shape, everything the client declared lives at the top level and everything the server observes lives under `status`. Writing or listing a Mount does not touch the table, so `status` stays at `published`; `GET /v1/mounts/{*path}` resolves the table and fills the observed state in.

#### Get Mount metadata

```http
GET /v1/mounts/{*path}
```

Returns `200 OK` with the published mapping plus, under `status`, the observed table state for formats with a reader: `snapshot_id`, `schema`, and `stats` — computed on read from object storage, never persisted. Observed failures are phases under `status` — each with a `reason` — not transport errors: a deleted Source or a subpath without table metadata is `unresolvable`, a vector column that is not a `list<float32>` field of the table schema is `invalid`, unreadable or unsupported metadata is `error`, and an unreachable object store is `unreachable`; only a missing mount (`404 Not Found`) or a catalog storage fault fails the request. Formats without a reader (`parquet`, `milvus_backup`) stay at `published`; an `auto` mount whose subpath holds no table metadata is `pending` until one appears.

```json
{
  "path": "/finance/reports",
  "source": "corp-lakehouse",
  "subpath": "finance/quarterly_reports",
  "format": "iceberg",
  "status": {
    "phase": "ready",
    "snapshot_id": 8392104928193821,
    "schema": [
      { "name": "doc_id", "type": "string", "nullable": false },
      { "name": "title", "type": "string", "nullable": true },
      { "name": "year", "type": "int32", "nullable": true },
      { "name": "department", "type": "string", "nullable": true },
      { "name": "embedding", "type": "list[float32]", "nullable": true }
    ],
    "stats": {
      "total_data_files": 16,
      "total_records": 1200000
    }
  },
  "vector_schema": {
    "column": "embedding",
    "metric": "cosine",
    "dimension": 3
  },
  "cache_policy": { "metadata_ttl_seconds": 300 },
  "revision": "8f14e45fceea167a5a36dedd4bea2543",
  "created_at": 1793404800,
  "updated_at": 1793404900
}
```

#### List Mounts

```http
GET /v1/mounts
```

Returns `200 OK` with a JSON array of every active mount, ordered by logical path. Listing is metadata-only: no per-mount table probing, so `status` stays at `published` (the observed fields arrive on the single-mount GET):

```json
[
  {
    "path": "/finance/reports",
    "source": "corp-lakehouse",
    "subpath": "finance/quarterly_reports",
    "format": "iceberg",
    "status": { "phase": "published" },
    "vector_schema": { "column": "embedding", "metric": "cosine", "dimension": 3 },
    "cache_policy": { "metadata_ttl_seconds": 300 },
    "revision": "8f14e45fceea167a5a36dedd4bea2543",
    "created_at": 1793404800,
    "updated_at": 1793404900
  }
]
```

Unmounted (tombstoned) paths do not appear.

#### Delete a Mount

```http
DELETE /v1/mounts/{*path}
```

Unmounts the path by publishing a tombstone. A query that already resolved the mount may finish with its in-memory mapping; a new resolution returns `404 Not Found`. Returns `204 No Content`.

### 3.3 Vector and scalar search (Search)

```http
POST /v1/search/{*path}
```

URL example:

```http
POST /v1/search/finance/reports
```

Request body:

```json
{
  "vector": [0.034, -0.125, 0.892, 0.007],
  "top_k": 10,
  "filter": {
    "and": [
      { "field": "year", "op": "gte", "value": 2025 },
      { "field": "department", "op": "eq", "value": "tech" }
    ]
  },
  "columns": ["doc_id", "title"]
}
```

Filter AST structure. Each JSON object is exactly one node: a logical key
cannot coexist with another logical key or with comparison keys, and unknown
keys are rejected.

- Logical branches: `"and": [...]`, `"or": [...]`, and `"not": {...}`.
- Comparison predicates:
  - `op`: `eq`, `neq`, `gt`, `gte`, `lt`, `lte`, or `in`.
  - `field`: string identifying the target field.
  - `value`: scalar, or an array when using `in`. Null literals are rejected.
- Null predicates:
  - `op`: `is_null` or `is_not_null`.
  - `field`: string identifying the target field; no `value` field is accepted.

Ordinary comparisons follow SQL three-valued logic: a comparison with null is
`UNKNOWN`, remains `UNKNOWN` under `not`, and does not pass the filter. Use
`is_null` or `is_not_null` to select rows by missing values explicitly.

Response (`200 OK`):

```json
{
  "took_ms": 18,
  "returned_hits": 10,
  "hits": [
    {
      "id": "doc_83921",
      "score": 0.9421,
      "fields": {
        "doc_id": "doc_83921",
        "title": "2025 Q4 Infrastructure Review"
      }
    }
  ]
}
```

## 4. Query execution pipeline

The detailed execution design (crates, reader seams, DuckDB-derived execution model, kernels) lives in the [search design](search.md).

### 4.1 Route resolution

Match the logical path against active Mount entries using an in-memory longest-prefix-match (LPM) radix tree to locate the corresponding `MountHandle`.

### 4.2 Metadata skipping

Evaluate the JSON AST filter against in-memory Iceberg manifest file statistics (min/max bounds) or Parquet footers, and immediately prune irrelevant data files.

### 4.3 Vector scan (HTTP Range requests)

Read candidate Parquet files using S3 byte-range requests that target only the column chunks for the vector column.

### 4.4 Distance calculation and Top-K heap

Use SIMD-accelerated distance kernels (Cosine/L2/IP) to compute similarities, streaming results into a bounded min-heap of size `top_k`.

### 4.5 Two-stage projection (lazy fetching)

Only the final Top-K rows trigger targeted byte-range fetches for the requested scalar projection columns (`columns`), preventing network overhead from wide rows.
