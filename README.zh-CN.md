# Tarn

[English](README.md)

Tarn 是一个面向 Lakehouse 的搜索引擎，目标是在 S3 等对象存储之上，为 Iceberg、Parquet 等数据提供统一的逻辑命名空间，以及向量相似度检索和标量过滤能力。

项目采用类似 Linux VFS 的三层解耦设计，将物理存储、逻辑挂载和查询执行分离：查询面向逻辑路径发起，无需感知底层对象存储的位置和凭证。

> **项目状态**：项目处于早期开发阶段。Source 与 Mount 控制面已端到端可用：Source 和 Mount 以单对象形式存入对象存储 Catalog，并通过原子条件写提交；HTTP 服务已提供下述 Source 与 Mount API。检索流程仍处于设计阶段，且 Mount 响应当前只返回已发布的映射信息——快照、schema 与统计字段将随表格式读取器一同提供。

## 核心设计原则

- **纯对象存储持久化**：对象存储是唯一的持久化层，不限定为 S3，也是所有数据与元数据的唯一权威来源。Tarn 不通过本地磁盘或外部数据库保存持久状态。
- **服务完全无状态**：服务进程不持有跨请求状态。Source 注册、Mount 映射等控制面元数据同样存储在对象存储中，任意节点均可重建运行状态，支持独立替换和水平扩缩容。
- **缓存可随时丢弃**：内存中的路由与元数据缓存始终可以从对象存储重建。缓存丢失或进程重启不会丢失权威数据和元数据。

## 设计目标

- **存储与计算解耦**：集中管理对象存储的连接信息和凭证，数据表通过挂载复用存储配置。
- **统一的逻辑命名空间**：将存储子路径映射为 `/finance/reports` 等逻辑路径，屏蔽物理数据布局。
- **向量与标量混合检索**：支持 Cosine、L2、Inner Product 距离度量，以及结构化 JSON 过滤条件。
- **按需读取对象存储**：利用元数据裁剪和 HTTP Range 请求减少扫描量，仅延迟读取 Top-K 结果需要的投影列。
- **Lakehouse 原生**：围绕 Iceberg 快照、manifest 统计信息和 Parquet 列式布局设计查询流程。

## 架构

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

| 概念 | 职责 |
| --- | --- |
| **Source** | 管理 S3 bucket、基础路径、region、endpoint 和凭证，与具体表结构解耦。 |
| **Mount** | 将 Source 下的子路径挂载到逻辑路径，并绑定表格式、向量列、距离度量和缓存 TTL。 |
| **Search** | 在逻辑路径上执行检索，通过挂载信息访问数据，不直接处理存储凭证。 |

## 查询执行流程

1. **路由解析**：通过内存中的最长前缀匹配（LPM）基数树，将请求路径解析到对应的 Mount。
2. **元数据裁剪**：利用 Iceberg manifest 的 min/max 统计信息或 Parquet footer，跳过不满足过滤条件的数据文件。
3. **向量扫描**：通过 S3 HTTP Range 请求，仅读取候选 Parquet 文件中目标向量列的 column chunk。
4. **距离计算**：使用 SIMD 距离计算内核，并通过容量受 `top_k` 限制的堆维护结果。
5. **延迟投影**：仅对最终 Top-K 行读取 `columns` 指定的标量列，减少宽表投影带来的网络开销。

## 构建与运行

### 环境要求

- Rust 1.89 或更高版本（项目使用 Rust 2024 edition）
- Cargo

### 本地构建

```bash
cargo build --workspace
cargo run
cargo test --workspace
```

服务启动后会加载配置、在配置的对象存储中初始化 catalog，并默认在 `127.0.0.1:8080` 提供 Source 与 Mount API（监听地址见下方 `[server]` 段）。`provider = "ram"` 将全部元数据保存在进程内存中，无需任何存储即可体验 API。

## 配置

Tarn 启动时读取一份 TOML 配置文件，路径按以下顺序解析：

1. `--config <path>` 命令行参数
2. `TARN_CONFIG` 环境变量
3. 工作目录下的 `tarn.toml`（默认）

可选的 `server` 段设置 HTTP 监听地址：

```toml
[server]
bind = "127.0.0.1:8080"
```

`storage` 段定义 Tarn 自身的对象存储，由两个平面共用：catalog 的控制面记录放在 `_tarn/v1/catalog/` 前缀下，规划中的 index 平面以自己的 key 前缀保存不可变产物与稳定的 `index-meta.json`。字段结构与 Source API（`PUT /v1/sources/{source_name}`）的请求体一致，之后可将同一份存储原样注册为 Source。支持三种 provider：

```toml
# S3 及 S3 兼容存储（MinIO、OSS、R2 等）
[storage]
provider = "s3"

[storage.provider_config]
bucket = "corp-lakehouse"
base_path = "warehouse"
region = "us-west-2"

[storage.provider_config.cred]
type = "iam"

# 本地目录（单机场景：catalog 写入通过文件锁串行化，不支持跨主机共享同一 root）
[storage]
provider = "fs"

[storage.provider_config]
root = "/tmp/tarn-data"

# 进程内存，用于测试和开发；重启后元数据丢失
[storage]
provider = "ram"
```

`s3` 的凭证类型支持 `iam`、`static`（包含 `access_key_id`、`secret_access_key`，可选 `session_token`）和 `anonymous`。MinIO 等 S3 兼容存储可设置 `endpoint` 与 `force_path_style`。完整注释模板见 [`tarn.example.toml`](tarn.example.toml)，复制为 `tarn.toml`（已被 git 忽略）后修改即可。

Catalog 为每个 Source/Mount 保存**一个对象**：对象里是完整的当前记录和一个随机 `revision`；删除会把记录替换为 `spec` 为 null 的 tombstone。每次变更都是一次条件 PUT，因此不存在“指针与记录”之间的窗口。记录结构、tombstone 生命周期与后端行为见 [Catalog 设计](design/catalog.zh-CN.md)。在 S3 上条件写由服务端执行（ETag 的 `If-None-Match: *` / `If-Match`）；`ram` 和 `fs` 通过锁串行化写入者，适用范围分别为单进程和单机。S3 路径由 `crates/tarn-catalog/tests/s3_live.rs` 在 RustFS 上验证（默认 ignored）。

## API

所有端点采用 `/v1/{action}/{*path}` 前缀路由。下表中的 Source 与 Mount 端点已实现，Search 端点仍在设计阶段。Mount 响应当前只返回已发布的映射信息；快照、schema 与统计字段将随表格式读取器一同提供。

| 方法 | 路径 | 用途 | 状态 |
| --- | --- | --- | --- |
| `PUT` | `/v1/sources/{source_name}` | 注册或更新物理存储 Source | 已实现 |
| `GET` | `/v1/sources/{source_name}` | 检查 Source 连通性 | 已实现 |
| `GET` | `/v1/sources` | 列出已注册的 Source | 已实现 |
| `DELETE` | `/v1/sources/{source_name}` | 删除 Source（写 tombstone；底层数据不动） | 已实现 |
| `PUT` | `/v1/mounts/{*path}` | 创建或更新逻辑挂载 | 已实现 |
| `GET` | `/v1/mounts/{*path}` | 获取 Mount 元数据 | 已实现 |
| `GET` | `/v1/mounts` | 列出全部挂载 | 已实现 |
| `DELETE` | `/v1/mounts/{*path}` | 卸载路径（写 tombstone） | 已实现 |
| `POST` | `/v1/search/{*path}` | 执行向量检索和标量过滤 | 规划中 |

### 1. 注册 Source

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

首次注册返回 `201 Created`，更新返回 `200 OK`，响应中不会回显任何凭证：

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

`GET` 会对配置的后端做连通性探测（对其根前缀执行一次 list），可达时返回 `200 OK` 与相同结构，探测失败返回 `503 Service Unavailable`。与 Mount 一致，服务端观测的状态放在 `status` 对象里（当前 Source 只有 `phase`）。`DELETE` 返回 `204 No Content`，并把记录替换为 `spec`（连同凭证）被清空的 tombstone；同名重建会用新 revision 替换 tombstone，旧 incarnation 的写入者无法复活旧实体。错误响应为 `{"error": "<code>", "message": "..."}`，code 取值 `invalid_input`、`not_found`、`conflict`、`unavailable` 和 `internal`。

### 2. 挂载 Source 子路径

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

`source` 必须是已注册的 Source；挂载未注册的 Source 会返回 `404 Not Found`。路径首次挂载返回 `201 Created`，更新返回 `200 OK`：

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

`subpath` 可省略，默认为 Source 根路径；必须是相对路径，且不含空段、`.` 或 `..`。`format` 支持 `iceberg`、`parquet`、`milvus_backup` 和 `auto`（默认）；距离度量支持 `cosine`（默认）、`l2` 和 `ip`。`vector_schema.dimension` 声明向量列的维度：必填，查询向量长度与之不符时在解析期立即返回 `400 Bad Request`，不会读取任何表元数据。`metadata_ttl_seconds` 为 `-1` 表示元数据固定缓存、不过期。逻辑路径必须规范：不含空段、`.` 或 `..`，也不允许尾部斜杠。

`GET /v1/mounts/{*path}` 把已发布的映射信息留在顶层，观测到的表状态放进 `status` 子对象（对应 Kubernetes 的 status）：读取时从对象存储现算、不落盘。`status.phase` 始终存在；`status.snapshot_id`、`status.schema`（渲染后的字段类型，如 `list[float32]`）和 `status.stats`（`total_data_files`、`total_records`）只在有读取器的格式上出现。`iceberg` mount 的 subpath 下没有表时返回 `404 Not Found`，向量列不是表 schema 中的 `list<float32>` 字段时返回 `400 Bad Request`。`DELETE` 返回 `204 No Content` 并用 tombstone 替换记录。重新挂载已删除的路径会用新 revision 替换 tombstone；Mount 只保存 Source 的逻辑名称——之后删除 Source 并不会事务性地删除其 Mount（见 [Catalog 设计](design/catalog.zh-CN.md)）。

### 3. 执行检索（规划中）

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

过滤条件使用 JSON AST，支持 `and`、`or`、`not` 逻辑分支，以及 `eq`、`neq`、`gt`、`gte`、`lt`、`lte`、`in` 比较操作。`is_null` 和 `is_not_null` 不带 `value` 字段，用于判断缺失值。普通比较遵循 SQL 三值逻辑：null 比较得到 `UNKNOWN`，经 `not` 后仍是 `UNKNOWN`，不会通过过滤；如需选中 null 行，必须显式使用 `is_null`。

## 项目结构

```text
.
├── Cargo.toml             # Workspace 与可执行程序配置
├── crates/
│   ├── tarn-core/         # 领域类型：Source、Mount、查询与 schema
│   ├── tarn-catalog/      # 对象布局、记录结构、原子 Source/Mount 仓库
│   ├── tarn-index/        # 向量索引算法：1-bit RaBitQ 量化
│   └── tarn-storage/      # 对象位置 + 带条件写语义的 OpenDAL 存储
├── design/
│   ├── en.md / ch.md      # 产品与 API 设计
│   ├── arch.md / arch.zh-CN.md
│   └── catalog.md / catalog.zh-CN.md
├── src/
│   ├── config.rs          # 启动配置
│   ├── main.rs            # 启动入口与依赖组装
│   └── transport/http/    # axum 路由、DTO、handler 与错误映射
└── tarn.example.toml      # 配置模板（含注释）
```

## 设计文档

完整的 API 字段、响应示例和执行细节请参阅：

- [中文设计文档](design/ch.md)
- [English Design Document](design/en.md)

crate 边界、模块职责与实施顺序请参阅：

- [中文代码架构](design/arch.zh-CN.md)
- [English Code Architecture](design/arch.md)

单对象记录模型、条件写、tombstone 与历史/审计边界请参阅：

- [中文 Catalog 设计](design/catalog.zh-CN.md)
- [English Catalog Design](design/catalog.md)

采样训练、正常路径单次扫描与持久 spill、静态簇路由、TIDX 存储及原子发布请参阅：

- [中文索引构建设计](design/index-build.zh-CN.md)
- [English Index Build Design](design/index-build.md)
- [中文 TIDX 格式设计](design/tidx.zh-CN.md)
- [English TIDX Format Design](design/tidx.md)
