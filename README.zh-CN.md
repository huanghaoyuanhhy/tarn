<div align="center">

# Tarn

**面向 Lakehouse 对象存储的无状态向量与标量搜索引擎。**

[![Rust 1.95+](https://img.shields.io/badge/Rust-1.95%2B%20%282024%29-orange?logo=rust)](Cargo.toml)
[![Platform: Linux](https://img.shields.io/badge/Platform-Linux-lightgrey?logo=linux)](#环境要求)
[![Unsafe Code](https://img.shields.io/badge/unsafe__code-forbid-brightgreen)](Cargo.toml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue)](LICENSE)

[English](README.md) · 简体中文

[核心特性](#核心特性) · [快速开始](#快速开始) · [架构设计](#架构设计) · [API 与 CLI](#api-与-cli) · [配置说明](#配置说明) · [安全模型](#安全与信任模型) · [路线图](#项目状态与路线图) · [设计文档](#设计文档)

</div>

---

Tarn 直接在对象存储上的 Apache Iceberg（Parquet）数据表之上提供向量相似度检索与标量过滤能力——无需将数据复制到有状态向量数据库，也无需向查询方暴露底层存储位置和凭证。

受 Linux VFS 启发，Tarn 将**物理存储（`Source`）**、**逻辑挂载（`Mount`）**与**查询执行（`Search`）**解耦：查询面向 `/finance/reports` 等规范逻辑路径发起，可自动经由对象存储中的不可变旁路索引（`.tidx`）执行 ANN 检索，或在需要时透明回退到并行精确扫描。

> [!WARNING]
> **早期开发阶段，无兼容性承诺。** Tarn 仍处于早期开发中，尚未达到生产可用状态。HTTP API、CLI 命令、TOML 配置、Catalog 快照结构、索引元数据以及 `.tidx` 存储格式均可能发生破坏性变更，当前不提供向后兼容性保证或数据迁移承诺。

## 核心特性

- **纯对象存储持久化**：对象存储是唯一的持久化层与权威数据源，统一承载控制面元数据、`.tidx` 旁路索引和构建 staging；不依赖本地磁盘数据库或外部元数据服务。
- **服务无状态、缓存可随时丢弃**：进程不保存跨请求状态，任意节点均可独立替换或水平扩展；内存与本地 NVMe 缓存均可在重启后按需重建。
- **类 Linux VFS 的命名空间解耦**：`Source` 集中管理对象存储连接与凭证，`Mount` 将存储子路径和向量 schema 映射到逻辑路径，`Search` 只面向逻辑路径发起请求，执行层完全不接触凭证。
- **双路径执行（精确扫描 + IVF-RaBitQ / SQ8 ANN）**：无过滤查询可自动命中已发布的不可变 `.tidx` 索引（1-bit RaBitQ 粗召回 + 索引内 SQ8 精排 + 未索引文件精确补扫）；带标量过滤、`mode = "exact"` 或索引不可用时透明走并行精确扫描，结合 Iceberg manifest 裁剪、Parquet row-group 裁剪、position delete 扣除与页索引延迟投影。
- **持久化、可断点续跑的索引构建**：`tarn index-build` / `tarn index-resume` 实现预算采样、确定性 IVF + 正交旋转训练、单次扫描 Map + 有界 spill、流式 `.tidx` Reduce、全局行身份审计以及版本链原子发布。
- **双层可丢弃索引缓存**：可选 Foyer 透传缓存（`mem` / `hybrid` / `disk_all`，支持 `psync` 与 Linux `io_uring`）将高频 centroid 与路由元数据留在内存、chunk 载荷下沉到本地 NVMe，利用索引不可变性实现零失效管理。
- **控制面静态加密与纯安全 Rust**：可选 `[vault]`（AES-256-GCM）对落盘的 catalog 快照整体加密；整个 workspace 强制 `#![forbid(unsafe_code)]`，Cosine / L2 / Inner Product 距离内核通过 LLVM 自动向量化。

## 快速开始

无需配置 S3，大约一分钟即可在本地跑通完整链路（数据准备 → 挂载 → 精确检索 → 构建索引 → ANN 检索）。

### 环境要求

- **平台支持：仅支持 Linux** —— Tarn 当前仅支持在 **Linux** 上编译和运行，因为 `foyer` 索引缓存后端直接集成了 Linux 专有的 `io_uring` 与 `O_DIRECT` 设备接口。暂不支持 macOS 与 Windows（Windows 环境可使用 WSL2 Linux）。
- **Rust 1.95+**（Rust 2024 edition）与 Cargo

### 1. 生成本地示例 Iceberg 表

```bash
cargo run --example seed_fs_fixture -- /tmp/tarn-data
```

该命令会在 `/tmp/tarn-data/table/` 下生成一张包含 3 行、3 维向量的 Iceberg v2 + Parquet 示例表，字段包括 `id`（`5`、`6`、`9`）、可空 `label`（`"apple"`、`"zebra"`、`null`）与 `embedding`（`[1.0, 0.0, 0.0]`、`[0.0, 1.0, 0.0]`、`[1.0, 1.0, 0.0]`）。对同一目录重复执行会幂等覆盖示例文件。

### 2. 配置并启动 Tarn

在项目根目录创建 `tarn.toml`（已被 git 忽略），使用本地目录承载 Tarn 的 catalog 与索引平面：

```toml
[server]
bind = "127.0.0.1:8080"

[storage]
provider = "fs"

[storage.provider_config]
root = "/tmp/tarn-catalog"
```

启动 HTTP 服务：

```bash
cargo run
```

> **注意**：`fs` 存储仅通过进程内互斥锁串行化条件写（无跨进程文件锁），切勿对同一个 `fs` 根目录并发执行写操作。如仅需零磁盘体验控制面 API，可将 `[storage]` 设为 `provider = "ram"`（进程重启后元数据丢失）。生产多节点部署需要具备服务端条件写（`If-None-Match: *`）的 S3 兼容对象存储。

### 3. 注册 Source、挂载数据表并执行检索

打开另一个终端执行：

```bash
# 1. 将本地示例目录注册为物理 Source
curl -sS -X PUT http://localhost:8080/v1/sources/local-lake \
  -H 'Content-Type: application/json' \
  -d '{
    "provider": "fs",
    "provider_config": { "root": "/tmp/tarn-data" }
  }'

# 2. 将 Iceberg 表挂载到逻辑路径
curl -sS -X PUT http://localhost:8080/v1/mounts/demo/reports \
  -H 'Content-Type: application/json' \
  -d '{
    "source": "local-lake",
    "subpath": "table",
    "format": "iceberg",
    "vector_schema": { "column": "embedding", "metric": "cosine", "dimension": 3 },
    "cache_policy": { "metadata_ttl_seconds": 300 }
  }'

# 3. 查看实时观测到的表状态（snapshot_id、schema、文件与行数统计）
curl -sS http://localhost:8080/v1/mounts/demo/reports

# 4. 发起向量检索（尚未构建索引，自动走精确扫描）
curl -sS -X POST http://localhost:8080/v1/search/demo/reports \
  -H 'Content-Type: application/json' \
  -d '{
    "vector": [1.0, 0.2, 0.0],
    "top_k": 2,
    "columns": ["id", "label"]
  }'
```

### 4. 构建 ANN 索引并再次检索

为 `/demo/reports` 构建并原子发布一代 `.tidx` 索引（使用本地 `fs` 存储时，避免同时对同一 `fs` 根目录发起修改 catalog 的 `PUT`/`DELETE` 请求或并行构建）：

```bash
cargo run -- index-build --mount /demo/reports
```

再次执行上面的 `POST /v1/search/demo/reports` 请求，Tarn 会自动发现最新发布的索引代次并切换至 ANN 路径（响应中 `"execution": "ann"`、`"plan_reason": "ann"`）；随时可通过 `"mode": "exact"` 强制执行全局精确扫描。

## 架构设计

```mermaid
flowchart TB
    Client["客户端 (HTTP / CLI)"]

    subgraph Server["Tarn 无状态进程"]
        direction TB
        API["HTTP API (/v1/sources, /v1/mounts, /v1/search)"]
        CLI["CLI (index-build / index-resume)"]
        Catalog["Catalog + Vault (AES-256-GCM)"]
        Planner["查询规划与执行引擎 (Scan / ANN)"]
        Builder["索引构建器 (Sample -> Map -> Reduce -> Audit)"]
        Cache["Foyer 透传缓存 (RAM / NVMe, 可丢弃)"]
    end

    subgraph OwnStore["Tarn 自有对象存储 (_tarn/v1/tenants/...)"]
        Meta["Catalog 版本链 (catalog/versions/)"]
        Idx["已发布 TIDX 段与 Index Meta (indexes/)"]
        Stage["构建持久化 Staging (staging/)"]
    end

    subgraph DataStore["用户数据 Source (S3 / GCS / FS / RAM)"]
        Iceberg["Iceberg 元数据与 Manifest"]
        Parquet["Parquet 数据与 Position-Delete 文件 (HTTP Range)"]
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

### 核心概念

| 概念 | 职责 |
| --- | --- |
| **Source** | 独立于具体表结构管理物理存储配置（`s3` / `gcs` / `fs` / `ram`）、endpoint 和凭证；HTTP 响应永不回显凭证。 |
| **Mount** | 将 Source 子路径绑定到规范逻辑路径（如 `/finance/reports`），声明表格式、向量列与维度、可选 `id_column`、缓存策略，并由引擎铸造一次性 `index_id`（UUIDv7）。 |
| **Search** | 每次请求从同一份 catalog 快照一次性完成解析，在不向执行器传递存储凭证的前提下执行向量与标量混合检索。 |

### 查询执行路径

基于规则的规划器先针对目标快照 schema 校验并绑定查询，随后选择两条执行路径之一：

1. **ANN 路径（`mode = "auto"`、已发布索引与当前快照绑定匹配且无标量过滤）**：
   - 固定读取该 Mount 不可变 index-meta 版本链的头部版本，校验快照、schema 摘要与向量配置绑定关系。
   - 使用共享训练产物选出前 `nprobe` 个 IVF 簇，通过有界字节范围读取不可变 `.tidx` 段（可选经由 Foyer 缓存），先用 **1-bit RaBitQ** 生成候选集，再基于 chunk 内的 **SQ8 refine** 块重打分。
   - 合并同一快照中未建索引文件（`scan_files`）的精确补扫结果，对最终 Top-K 延迟读取投影列；任意索引读取或校验异常都会透明回退为同快照全量精确扫描。
2. **精确扫描路径（`mode = "exact"`、带标量过滤或无可用索引）**：
   - 先用 Iceberg manifest 的 min/max 统计与空值计数裁剪文件，再用 Parquet footer 统计裁剪 row group。
   - 扣除 Iceberg position delete，经由并发受限的 HTTP Range 扫描泵（`FileScanner`）仅拉取所需列，按 SQL 三值逻辑计算 JSON AST 过滤条件，通过自动向量化的 Cosine / L2 / IP 内核维护容量受 `top_k` 限制的堆，并借助 Parquet offset index 仅拉取最终 `k` 行所在数据页完成延迟投影。

### 持久化索引构建流水线

`tarn index-build` 在每个阶段将中间状态持久化到对象存储，中断后可通过 `tarn index-resume` 复用已校验阶段并续跑：

```text
Plan Capture（锁定快照与输入文件）
  → Stage 1：预算化 Row-Group 采样 & 确定性 IVF + 旋转训练
  → Stage 2：单次扫描并行 Map（簇分配、编码、写有界 spill）
  → Stage 3：按分区有界 Reduce（流式组装不可变 .tidx 段与 SQ8 refine）
  → Stage 4：全局源行身份完整性审计（Audit）
  → Stage 5：版本链原子发布 Index Meta（CAS）
```

## API 与 CLI

### HTTP 端点一览

所有接口采用 `/v1/{action}/{*path}` 前缀路由，下表全部端点均已实现。HTTP API 默认提供未鉴权的明文 HTTP 服务，在监听环回地址以外的网络前请先阅读[安全与信任模型](#安全与信任模型)。

| 方法 | 路径 | 用途 | 说明 |
| --- | --- | --- | --- |
| `PUT` | `/v1/sources/{source_name}` | 注册或更新 Source | `201 Created` / `200 OK`，不回显凭证 |
| `GET` | `/v1/sources/{source_name}` | 探测 Source 连通性 | `200 OK`，`status.phase` 为 `ready` 或 `unreachable` |
| `GET` | `/v1/sources` | 列出已注册的 Source | `200 OK`，按名称排序（`status.phase = "published"`） |
| `DELETE` | `/v1/sources/{source_name}` | 从 catalog 删除 Source | `204 No Content`，不动底层数据 |
| `PUT` | `/v1/mounts/{*path}` | 创建或更新逻辑 Mount | `201 Created` / `200 OK`，自动铸造 `index_id` |
| `GET` | `/v1/mounts/{*path}` | 查看 Mount 及实时表状态 | `200 OK`，`status` 携带 `snapshot_id`、`schema`、`stats` |
| `GET` | `/v1/mounts` | 列出全部 Mount | `200 OK`，按路径排序（`status.phase = "published"`） |
| `DELETE` | `/v1/mounts/{*path}` | 卸载逻辑路径 | `204 No Content` |
| `POST` | `/v1/search/{*path}` | 执行向量与标量检索 | `200 OK`，支持 `auto`（ANN/回退）与 `exact` 模式 |

> **观测状态与请求错误分离**：单个 Source 与 Mount 的 `GET` 接口采用类似 Kubernetes `status` 的模型——已发布配置留在顶层，后端连通性或表观测结果（包括失败原因）放在 `status.phase` / `status.reason` 中以 `200 OK` 返回；仅在记录不存在（`404`）或 catalog 故障（`5xx`）时返回错误状态码。`POST /v1/search/{*path}` 则在解析或读取失败时直接报错，避免与“无匹配结果”混淆。
>
> 统一错误体为 `{"error": "<code>", "message": "..."}`，错误码包括 `invalid_input`（`400`）、`not_found`（`404`）、`conflict`（`409`）、`unavailable`（`503`）和 `internal`（`500`）。

<details>
<summary><strong>1. Source API 示例（PUT / GET）</strong></summary>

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

`PUT` 与 `GET /v1/sources` 不执行后端探测，返回 `"status": { "phase": "published" }`：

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

`GET /v1/sources/s3-prod` 对根路径执行一次 `list` 探测，返回 `200 OK` 且 `status.phase` 为 `"ready"` 或 `"unreachable"`（附带 `"reason"`）。

</details>

<details>
<summary><strong>2. Mount API 示例（PUT / GET）</strong></summary>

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

响应示例（首次挂载 `201 Created`，更新 `200 OK`）：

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

- `subpath`：可选相对规范路径，省略时默认为 Source 根路径。
- `format`：支持 `iceberg`、`parquet`、`milvus_backup` 和 `auto`（默认）；当前已为 `iceberg` 与 `auto`（自动识别 Iceberg）提供表读取器。
- `vector_schema`：包含 `column`、`metric`（`cosine` 默认 / `l2` / `ip`）及必填 `dimension`（查询向量维度不匹配时在读取表元数据前即返回 `400`）。
- `id_column`：可选字符串列，用于返回命中 ID；省略时依次回退至首个非空字符串列或物理行定位符（`"<file>#<row>"`）。
- `cache_policy.metadata_ttl_seconds`：非负秒数，或 `-1`（固定缓存）。
- `GET /v1/mounts/finance/reports` 实时计算表观测状态并放入 `status`：`phase` 取值为 `ready`、`pending`、`published`、`unresolvable`、`invalid`、`unreachable` 或 `error`，成功解析时包含 `snapshot_id`、`schema` 及 `stats`（`total_data_files`、`total_records`）。

</details>

<details>
<summary><strong>3. Search API 示例（POST /v1/search/{*path}）</strong></summary>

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

- `mode`：`"auto"`（默认，优先使用匹配的已发布索引并在需要时回退扫描）或 `"exact"`（全局精确 Top-K，不访问索引平面，携带 `ann` 参数时返回 `400`）。
- `ann`：可选 `nprobe`（默认 `16`，上限 `4096`）与单段候选上限 `candidate_limit`（默认 `256`，上限 `65536`，且须 `>= top_k`）。
- `filter`：JSON AST，支持 `and`、`or`、`not`、`eq`、`neq`、`gt`、`gte`、`lt`、`lte`、`in` 以及不带 `value` 的 `is_null` / `is_not_null`。普通比较遵循 SQL 三值逻辑（null 比较为 `UNKNOWN`，经 `not` 仍为 `UNKNOWN` 且不会通过过滤；选中空值需显式使用 `is_null`）。

响应示例（包含完整的执行路径与对象存储 I/O 遥测）：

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

走 ANN 路径时，`execution` 为 `"ann"`，`index_generation` 返回索引代次 UUID，并附带 `ann` 统计对象（`probed_clusters`、`empty_clusters`、`segments_opened`、`chunks_read`、`rows_scored`、`candidates_kept`、`rerank_rows`、`rerank_row_groups`、`supplement_files`）。

</details>

### CLI 子命令

```bash
# 启动 HTTP 服务（默认子命令）
tarn [--config <path>] serve

# 为指定 Mount 生成构建计划并完成端到端索引构建与发布
tarn [--config <path>] index-build --mount /finance/reports

# 根据持久化的 plan 标识断点续跑未完成或失败的构建任务
tarn [--config <path>] index-resume --tenant default --index <index_id> --plan <plan_id>
```

## 配置说明

配置文件按 `--config <path>` → `TARN_CONFIG` 环境变量 → 当前目录 `./tarn.toml` 的顺序解析。完整注释模板见 [`tarn.example.toml`](tarn.example.toml)。

| 配置段 | 是否必填 | 说明 |
| --- | --- | --- |
| `[server]` | 可选 | HTTP 监听地址（`bind`，默认 `127.0.0.1:8080`）。 |
| `[storage]` | 必填 | Tarn 自有对象存储（`s3` / `gcs` / `fs` / `ram`），字段结构与 Source API 保持一致。 |
| `[vault]` | 可选 | Catalog 快照静态加密信封：`noop`（默认）、`static`（AES-256-GCM）、`kms`（预留）。 |
| `[index.cache]` | 可选 | 不可变索引产物的 Foyer 双层透传缓存（`mem` / `hybrid` / `disk_all`），省略时关闭。 |

```toml
[server]
bind = "127.0.0.1:8080"

[storage]
provider = "s3"

[storage.provider_config]
bucket = "corp-lakehouse"
base_path = "warehouse"
region = "us-west-2"
# endpoint = "http://127.0.0.1:9000"  # S3 兼容存储（MinIO、RustFS、OSS、R2 等）
# force_path_style = true

[storage.provider_config.cred]
type = "iam"                          # "iam" | "static" | "anonymous"

# 可选：使用 AES-256-GCM 对落盘的 catalog 快照整体加密
[vault]
provider = "static"

[vault.provider_config]
key_id = "k1"
key_env = "TARN_VAULT_KEY_K1"         # export TARN_VAULT_KEY_K1="$(openssl rand -base64 32)"

# 可选：已发布索引产物的 Foyer 双层透传缓存
[index.cache]
layout = "hybrid"                     # "mem" | "hybrid" | "disk_all"
engine = "psync"                      # "psync"（默认）| "uring"（Linux io_uring）
direct = false                        # true 在 Linux 上启用 O_DIRECT
dir = "/var/cache/tarn"
meta_memory_bytes = 268435456         # 256 MiB（centroid 与路由元数据）
data_memory_bytes = 67108864          # 64 MiB（chunk 数据层常驻内存）
disk_bytes = 4294967296               # 4 GiB（每个 hybrid 层的磁盘容量）
```

<details>
<summary><strong>本地开发存储后端（fs / ram）与对象存储目录布局</strong></summary>

```toml
# 本地目录（仅用于单进程本地测试与体验）
[storage]
provider = "fs"

[storage.provider_config]
root = "/tmp/tarn-catalog"

# 进程内存（零配置；重启后元数据丢失）
[storage]
provider = "ram"
```

Tarn 将内部持久化数据按租户隔离在 `_tarn/v1/tenants/<tenant>/` 下：

- `catalog/versions/{u64::MAX - version:020}.json`：倒序命名的不可变 JSON 快照，通过 `If-None-Match: *` 原子创建（无 tombstone、无覆盖式 CAS，自动保留最新 8 个版本）。
- `indexes/<index_id>/`：已发布的训练产物、不可变 `.tidx` 段文件与 index-meta 版本链。
- `staging/`：可续跑的构建计划、attempt 记录与 Map 阶段 spill 文件。

`fs` 和 `ram` 通过进程内互斥锁串行化条件写，仅支持单写者进程；生产多节点环境需要支持服务端 `If-None-Match: *` 的 S3 兼容对象存储。

</details>

## 安全与信任模型

> [!IMPORTANT]
> **未鉴权的明文 HTTP。** Tarn 的 HTTP 服务不内置身份认证、访问授权或 TLS 加密，且 `PUT /v1/sources/{source_name}` 会通过 JSON 请求体传输物理存储凭证（例如 S3 静态密钥）。

- **网络边界**：本地开发时请保持 `[server].bind` 绑定环回地址（`127.0.0.1:8080`）。在共享或非本地环境中，仅应将 Tarn 部署在受信任的私有网络内，并置于具备身份认证与 TLS 终止能力的反向代理之后——切勿将 Tarn HTTP 端口直接暴露到不受信任的网络或公网。
- **凭证处理**：Source 凭证永不在 HTTP 响应中回显，开启 `[vault]`（`provider = "static"`，AES-256-GCM）可对对象存储中的 catalog 快照进行静态加密，避免仅凭泄漏的存储对象反推出已注册凭证。但任何可访问 HTTP API 的调用方都可以注册 Source（包括本地 `fs` 目录或 S3 endpoint）、修改 Mount 并发起检索。
- **漏洞报告**：安全策略及私密漏洞反馈方式请参阅 [`SECURITY.md`](SECURITY.md)。

## 项目状态与路线图

Tarn 仍处于**早期开发中**，**不作任何向后兼容性承诺**——HTTP API、配置项、Catalog 结构及 `.tidx` 索引格式均可能随演进发生破坏性调整。目前控制面、Iceberg/Parquet 读取链路、精确混合检索、持久化 `.tidx` 索引构建、ANN 检索执行、凭证加密 Vault 以及 Foyer 索引缓存均已端到端实现并经过测试验证。

### 已实现

- [x] **按租户版本链 Catalog 与 HTTP 控制面**：基于 `If-None-Match: *` 的原子提交、Source/Mount 完整 CRUD、连通性探测以及类 Kubernetes `status` 观测面。
- [x] **Catalog 静态加密 Vault**：`[vault]` 快照信封加密（`static` AES-256-GCM，支持 `key_env` 与内联 `key`；默认 `noop`）。
- [x] **Iceberg v2 与 Parquet 读取器**：元数据/manifest 发现、schema 与文件统计归一化、基于稳定 field ID 的列解析、Iceberg position delete 扣除以及基于 offset index 的按页延迟投影。
- [x] **精确混合检索（`POST /v1/search/{*path}`）**：文件与 row-group 裁剪、SQL 三值逻辑 JSON AST 过滤、自动向量化 Cosine/L2/IP 距离内核、有界 Top-K、延迟投影与对象存储 I/O 遥测。
- [x] **持久化 `.tidx` 索引构建（`tarn index-build` / `index-resume`）**：预算采样、确定性 IVF + 旋转训练、单次扫描 Map + spill、流式 Reduce（1-bit RaBitQ + SQ8 refine）、行身份审计与版本链原子发布。
- [x] **端到端 ANN 检索**：规则规划器（`auto` / `exact`）、有界 `.tidx` 范围读、1-bit RaBitQ 粗召回、索引内 SQ8 精排、未索引文件（`scan_files`）精确补扫与故障自动回退精确扫描。
- [x] **可丢弃 Foyer 索引缓存（`[index.cache]`）**：`mem` / `hybrid` / `disk_all` 双层透传缓存，支持 `psync` 与 Linux `io_uring`。
- [x] **自动化验证与评测体系**：RustFS 真实 S3 条件写集成测试、NumPy float64 精确检索正确性校验，以及百万级向量（SIFT1M / GIST1M）ANN 召回与性能评测工具。

### 规划中

- [ ] **`.tidx` 标量索引段**：支持索引内标量过滤（当前对非空索引发起带过滤查询会自动回退精确扫描）。
- [ ] **更多表格式读取器**：原生裸 `parquet` 目录与 `milvus_backup` 读取器（配置词汇已支持，当前已实现 `iceberg` 与 `auto`）。
- [ ] **HTTP 层多租户路由**：在 HTTP 入口暴露租户隔离（底层存储与 catalog 布局已按租户分棵）。
- [ ] **内存路由与元数据 TTL 缓存**：最长前缀匹配（LPM）路由快照与受 TTL 约束的表元数据缓存。
- [ ] **更完整的 Iceberg 删除语义**：Equality deletes 与 Iceberg v3 deletion vectors（当前显式返回 `Unsupported`）。
- [ ] **KMS Vault 后端**：接入云 KMS 托管密钥（`[vault]` 已预留 `provider = "kms"`）。
- [ ] **分布式与 API 触发的索引构建**：远程 Map/Reduce Worker 与 HTTP 索引生命周期管理接口。

## 项目结构

```text
.
├── Cargo.toml                  # Workspace 清单、根可执行程序与全局 lint（forbid unsafe）
├── tarn.example.toml           # 带完整注释的配置模板
├── src/                        # 根二进制 `tarn`
│   ├── main.rs                 # CLI（`serve`、`index-build`、`index-resume`）与装配入口
│   ├── config.rs               # TOML 配置加载与校验（`server`、`storage`、`vault`、`index.cache`）
│   ├── service.rs              # Mount 解析、实时表状态观测与 SearchService
│   ├── index_build.rs          # CLI 索引构建/续跑与 `tarn-index-build` 衔接层
│   └── transport/http/         # axum 路由、DTO、处理器与稳定错误映射
├── crates/
│   ├── tarn-core/              # 格式无关领域类型（Source、Mount、Query、Schema、Vault）
│   ├── tarn-storage/           # 对象路径解析、OpenDAL 条件写存储、ObjectStoreCache 与 Foyer 缓存
│   ├── tarn-catalog/           # 按租户版本链快照、新鲜度 probe、Source/Mount 仓库
│   ├── tarn-format-iceberg/    # Iceberg v2 元数据、manifest 统计与 position-delete 发现
│   ├── tarn-format-parquet/    # Parquet 字节范围解码、field-ID 投影与页索引按页读取
│   ├── tarn-query/             # 规则规划器、裁剪、过滤求值、距离内核、Top-K、Scan 与 ANN
│   ├── tarn-index/             # 1-bit RaBitQ、SQ8 refine、`.tidx` 编解码与训练/spill/meta 协议
│   └── tarn-index-build/       # 持久化计划、采样训练、Map、Reduce、审计与 CAS 发布驱动
├── examples/                   # 本地/S3 数据生成器（`seed_fs_fixture`、`seed_e2e_s3`）与评测程序
├── scripts/                    # RustFS 实测脚本、检索正确性与 ANN 性能评测工具
└── design/                     # 中英双语产品、架构、Catalog、检索、索引构建与 TIDX 设计文档
```

## 测试与评测

```bash
# 格式检查、Clippy 静态检查与全 Workspace 测试
cargo fmt --all --check
cargo clippy --workspace --all-targets
cargo test --workspace

# 启动临时 RustFS 执行真实 S3 条件写集成测试
./scripts/rustfs-live-test.sh

# 运行 1-bit RaBitQ 编码与打分微基准测试
RUSTFLAGS="-C target-cpu=native" cargo bench -p tarn-index --bench rabitq
```

基于 NumPy float64 精确 oracle 的检索正确性验证，以及百万级向量（SIFT1M / GIST1M）ANN 召回率与延迟评测方法，请参阅：

- [Search 正确性评测指南](scripts/SEARCH_EVAL.md)
- [ANN 召回与性能评测指南](scripts/ANN_EVAL.md)

## 设计文档

| 主题 | 中文 | English |
| --- | --- | --- |
| 产品与 API 设计 | [design/ch.md](design/ch.md) | [design/en.md](design/en.md) |
| 代码架构与 Crate 边界 | [design/arch.zh-CN.md](design/arch.zh-CN.md) | [design/arch.md](design/arch.md) |
| Catalog 版本链协议 | [design/catalog.zh-CN.md](design/catalog.zh-CN.md) | [design/catalog.md](design/catalog.md) |
| 查询执行（Scan 与 ANN） | [design/search.zh-CN.md](design/search.zh-CN.md) | [design/search.md](design/search.md) |
| 持久化索引构建 | [design/index-build.zh-CN.md](design/index-build.zh-CN.md) | [design/index-build.md](design/index-build.md) |
| TIDX 旁路索引格式 | [design/tidx.zh-CN.md](design/tidx.zh-CN.md) | [design/tidx.md](design/tidx.md) |
| `tarn-index` 算法与格式说明 | — | [crates/tarn-index/README.md](crates/tarn-index/README.md) |
| `tarn-index-build` 索引构建说明 | — | [crates/tarn-index-build/README.md](crates/tarn-index-build/README.md) |

## 许可证

Tarn 使用 **Apache License 2.0** 许可协议（详见 [`LICENSE`](LICENSE)）。
