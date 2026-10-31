# Tarn

[English](README.md)

Tarn 是一个面向 Lakehouse 的搜索引擎，目标是在 S3 等对象存储之上，为 Iceberg、Parquet 等数据提供统一的逻辑命名空间，以及向量相似度检索和标量过滤能力。

项目采用类似 Linux VFS 的三层解耦设计，将物理存储、逻辑挂载和查询执行分离：查询面向逻辑路径发起，无需感知底层对象存储的位置和凭证。

> **项目状态**：目前处于 MVP 设计阶段。仓库包含设计文档和 Rust 初始工程，HTTP 服务及下述检索流程尚未实现。本文中的 API 示例描述目标接口，不代表当前已可使用。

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
┌─────────────────────────────────────────────────────────────┐
│ Source：物理存储层                                          │
│ S3 endpoint / region / bucket / 凭证 / 连接池               │
└──────────────────────────┬──────────────────────────────────┘
                           │ Source + subpath
                           ▼
┌─────────────────────────────────────────────────────────────┐
│ Mount：逻辑命名空间层（VFS）                                │
│ 逻辑路径 / 表格式 / 向量列 / 距离度量 / 元数据缓存策略      │
└──────────────────────────┬──────────────────────────────────┘
                           │ 逻辑路径 + 向量 + 过滤条件
                           ▼
┌─────────────────────────────────────────────────────────────┐
│ Search：查询执行层                                          │
│ 路由解析 → 元数据裁剪 → 向量扫描 → Top-K → 延迟投影         │
└─────────────────────────────────────────────────────────────┘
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

- Rust 1.85 或更高版本（项目使用 Rust 2024 edition）
- Cargo

### 本地构建

```bash
cargo build --workspace
cargo run
cargo test --workspace
```

当前二进制启动后仅加载启动配置并打印 catalog 存储摘要，尚未启动 HTTP 服务。

## 配置

Tarn 启动时读取一份 TOML 配置文件，路径按以下顺序解析：

1. `--config <path>` 命令行参数
2. `TARN_CONFIG` 环境变量
3. 工作目录下的 `tarn.toml`（默认）

`catalog` 段定义 Tarn 自身控制面元数据所在的对象存储，字段结构与 Source API（`PUT /v1/sources/{source_name}`）的请求体一致，之后可将同一份存储原样注册为 Source：

```toml
[catalog]
provider = "s3"

[catalog.provider_config]
bucket = "corp-lakehouse"
base_path = "warehouse"
region = "us-west-2"

[catalog.provider_config.cred]
type = "iam"
```

凭证类型支持 `iam`、`static`（包含 `access_key_id`、`secret_access_key`，可选 `session_token`）和 `anonymous`。MinIO 等 S3 兼容存储可设置 `endpoint` 与 `force_path_style`。完整注释模板见 [`tarn.example.toml`](tarn.example.toml)，复制为 `tarn.toml`（已被 git 忽略）后修改即可。

## API 设计

所有规划中的端点采用 `/v1/{action}/{*path}` 前缀路由：

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| `PUT` | `/v1/sources/{source_name}` | 注册或更新物理存储 Source |
| `GET` | `/v1/sources/{source_name}` | 检查 Source 连通性 |
| `DELETE` | `/v1/sources/{source_name}` | 删除 Source 并释放连接资源 |
| `PUT` | `/v1/mounts/{*path}` | 创建或更新逻辑挂载 |
| `GET` | `/v1/mounts/{*path}` | 获取 Mount 元数据、快照和 schema |
| `DELETE` | `/v1/mounts/{*path}` | 卸载路径并清除元数据缓存 |
| `POST` | `/v1/search/{*path}` | 执行向量检索和标量过滤 |

### 1. 注册 Source

以下示例展示目标请求格式，服务默认监听地址尚未定义：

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

凭证类型规划支持 `iam`、`static` 和 `anonymous`。静态凭证的请求字段及完整响应格式见设计文档。

### 2. 挂载数据表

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

`format` 规划支持 `iceberg`、`parquet`、`milvus_backup` 和 `auto`；距离度量支持 `cosine`、`l2` 和 `ip`。

### 3. 执行检索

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

过滤条件使用 JSON AST，支持 `and`、`or`、`not` 逻辑分支，以及 `eq`、`neq`、`gt`、`gte`、`lt`、`lte`、`in` 比较操作。

## 项目结构

```text
.
├── Cargo.toml             # Workspace 与可执行程序配置
├── crates/
│   ├── tarn-core/         # 领域类型：Source、Mount、查询与 schema
│   ├── tarn-catalog/      # 不可变元数据版本与 current 提交指针
│   └── tarn-storage/      # bucket 内对象位置处理
├── design/
│   ├── en.md / ch.md      # 产品与 API 设计
│   └── arch.md / arch.zh-CN.md
├── src/
│   ├── config.rs          # 启动配置
│   └── main.rs            # 启动入口与依赖组装
└── tarn.example.toml      # 配置模板（含注释）
```

## 设计文档

完整的 API 字段、响应示例和执行细节请参阅：

- [中文设计文档](design/ch.md)
- [English Design Document](design/en.md)

crate 边界、模块职责与实施顺序请参阅：

- [中文代码架构](design/arch.zh-CN.md)
- [English Code Architecture](design/arch.md)

元数据原子提交、条件写、恢复和垃圾回收协议请参阅：

- [中文 Catalog 设计](design/catalog.zh-CN.md)
- [English Catalog Design](design/catalog.md)
