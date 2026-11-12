# Tarn：Lakehouse 搜索引擎设计（MVP）

## 1. 架构概览

Tarn 采用三层解耦模型，设计灵感来自 Linux VFS 和 Kubernetes 存储原语（PV／VolumeMount），将物理云存储、逻辑命名空间和向量计算分离。

```text
  [物理存储层（Source）]
     s3-prod（Bucket: corp-lakehouse，Base: warehouse，Cred: IAM/Static）
        │
        ├── subpath: "finance/q3" ──┐
        └── subpath: "algo/recall"  ──┼── [VFS 挂载映射]
                                      │
  [逻辑命名空间层（Mount / VFS）]
     /finance/reports <───────────────┘（Format: Iceberg，Metric: Cosine）
        │
  [数据面查询执行层（Search）]
     POST /v1/search/finance/reports（向量 + JSON AST 过滤 -> HTTP Range）
```

核心架构原则：

- **纯对象存储持久化**：对象存储是唯一持久化层，不限定为 S3，同时也是数据与元数据的唯一权威来源（Source of Truth）。Tarn 不使用本地磁盘或其他数据库存储持久状态。
- **服务完全无状态**：Source 注册、Mount 映射等控制面元数据也全部保存在对象存储中，服务进程不持有跨请求状态。任意节点均可从对象存储重建运行所需的信息，支持独立替换和水平扩缩容。
- **Source（物理层）**：管理云端 endpoint、region、连接池和凭证生命周期（IAM Role、AKSK），与表 schema 解耦。
- **Mount（逻辑 VFS 层）**：将一个 Source 及其 subpath 映射到以斜杠分隔的逻辑路径，并绑定表格式、向量列、距离度量和缓存 TTL。
- **Search（数据面层）**：纯粹的逻辑查询，不感知 S3 凭证；支持结构化 JSON AST 过滤和基于 HTTP Range 的向量扫描。

内存中的 Mount 元数据、Iceberg manifest 和 Parquet footer 等内容均属于可丢弃、可重建的缓存，不是权威状态。缓存过期、丢失或服务重启不会影响持久化在对象存储中的数据和元数据。

## 2. API 路由约定

所有端点均采用前缀路由 `/v1/{action}/{*path}`，消除路径歧义，并最大限度地提高路由基数树的查找效率。

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| `PUT` | `/v1/sources/{source_name}` | 注册或更新物理存储 Source |
| `GET` | `/v1/sources/{source_name}` | 检查存储 Source 的连通性 |
| `GET` | `/v1/sources` | 列出已注册的 Source |
| `DELETE` | `/v1/sources/{source_name}` | 删除 Source（写 tombstone；底层数据不动） |
| `PUT` | `/v1/mounts/{*path}` | 将 Source 的 subpath 挂载到逻辑命名空间 |
| `GET` | `/v1/mounts/{*path}` | 获取 Mount 元数据、snapshot 和 schema |
| `GET` | `/v1/mounts` | 列出全部挂载 |
| `DELETE` | `/v1/mounts/{*path}` | 卸载路径（写 tombstone） |
| `POST` | `/v1/search/{*path}` | 执行向量检索和标量过滤 |

## 3. API 详细约定

### 3.1 物理存储管理（Source）

#### 注册或更新 Source

```http
PUT /v1/sources/{source_name}
```

请求体：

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

支持的 `cred.type`：

- `iam`：使用实例元数据凭证（IRSA、Task Role、EC2 IMDS）。
- `static`：必须提供 `access_key_id` 和 `secret_access_key`，可选提供 `session_token`。
- `anonymous`：用于公开的只读数据集。

响应（`201 Created`／`200 OK`）：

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

#### 检查 Source

```http
GET /v1/sources/{source_name}
```

检查存储 Source 的连通性。响应为 `200 OK`，含已发布的元数据，并在 `status` 下附上观测到的连通性：后端可达时 `phase` 为 `ready`；探测失败时为 `unreachable`，并附 `reason`。观测状态不改变传输层结果——只有 Source 不存在（`404 Not Found`）或 catalog 存储故障才让请求失败。

#### 列出 Source

```http
GET /v1/sources
```

响应为 `200 OK`，返回全部已注册 Source 的 JSON 数组，按名称排序：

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

列表接口只读元数据：与单个 Source 的 GET 不同，它不会探测后端连通性，因此 `status` 停留在 `published`。已删除（tombstone）的 Source 不会出现。

#### 删除 Source

```http
DELETE /v1/sources/{source_name}
```

删除 Source：用 tombstone 替换记录；底层数据不动，仍引用该名字的 Mount 会在下次解析时失败。

### 3.2 逻辑挂载管理（Mount）

#### 创建或更新 Mount

```http
PUT /v1/mounts/{*path}
```

URL 示例：

```http
PUT /v1/mounts/finance/reports
```

请求体：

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

字段定义：

- `source`：已注册的 Source 标识符。
- `subpath`（可选）：Source 的 `base_path` 下的子目录，默认为 `""`。
- `format`（可选）：`iceberg`、`parquet`、`milvus_backup` 或 `auto`。
- `vector_schema.column`：目标向量列的名称。
- `vector_schema.metric`：`cosine`（默认）、`l2` 或 `ip`（Inner Product，内积）。
- `vector_schema.dimension`：向量列承载的维度；必填且为正数。查询向量长度与之不符时在解析期立即拒绝，不会读取任何表元数据。
- `cache_policy.metadata_ttl_seconds`：元数据缓存 TTL，单位为秒；`-1` 表示静态固定，不自动过期。

响应（`201 Created`）：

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

沿用 Kubernetes 的资源形状：客户端声明的一切都在顶层，服务端观测到的一切都放在 `status` 里。写入与列出 Mount 不会触碰表，因此 `status` 停留在 `published`；`GET /v1/mounts/{*path}` 解析表并填入观测状态。

#### 获取 Mount 元数据

```http
GET /v1/mounts/{*path}
```

响应为 `200 OK`，包含已发布的映射信息，并在 `status` 下附上有读取器格式的观测表状态：`snapshot_id`、`schema` 和 `stats`——读取时从对象存储现算、不落盘。观测失败以 `status.phase` 表达、伴随 `reason`，而不是传输层错误：Source 已删除或 subpath 下没有表元数据为 `unresolvable`，向量列不是表 schema 中的 `list<float32>` 字段为 `invalid`，元数据不可读或使用了不支持的特性为 `error`，对象存储不可达为 `unreachable`；只有 mount 本身不存在（`404 Not Found`）或 catalog 存储故障才让请求失败。没有读取器的格式（`parquet`、`milvus_backup`）保持 `published`；subpath 下尚无表元数据的 `auto` mount 为 `pending`，直到表出现。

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

#### 列出 Mount

```http
GET /v1/mounts
```

响应为 `200 OK`，返回全部活跃挂载的 JSON 数组，按逻辑路径排序。列表只含元数据、不逐个探测表，因此 `status` 停留在 `published`（观测字段在单个 Mount 的 GET 中返回）：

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

已卸载（tombstone）的路径不会出现。

#### 删除 Mount

```http
DELETE /v1/mounts/{*path}
```

卸载路径：写 tombstone。已经解析到该 Mount 的查询可以用内存中的映射完成；新的解析返回 `404 Not Found`。响应为 `204 No Content`。

### 3.3 向量与标量检索（Search）

```http
POST /v1/search/{*path}
```

URL 示例：

```http
POST /v1/search/finance/reports
```

请求体：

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

过滤 AST 结构。每个 JSON 对象恰好表示一个节点：逻辑键不能与其它逻辑键或比较键共存，
未知键会被拒绝。

- 逻辑分支：`"and": [...]`、`"or": [...]`、`"not": {...}`。
- 比较谓词：
  - `op`：`eq`、`neq`、`gt`、`gte`、`lt`、`lte` 或 `in`。
  - `field`：字符串，表示目标字段。
  - `value`：标量；使用 `in` 时为数组。拒绝 null 字面量。
- null 谓词：
  - `op`：`is_null` 或 `is_not_null`。
  - `field`：字符串，表示目标字段；不接受 `value` 字段。

普通比较遵循 SQL 三值逻辑：与 null 比较得到 `UNKNOWN`，经 `not` 后仍是 `UNKNOWN`，
不会通过过滤。如需按缺失值筛选行，必须显式使用 `is_null` 或 `is_not_null`。

响应（`200 OK`）：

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

## 4. 查询执行流水线

详细的执行设计（crate 划分、reader 接缝、源自 DuckDB 的执行模型、kernel）见 [search 设计](search.zh-CN.md)。

### 4.1 路由解析

在内存中使用最长前缀匹配（LPM）基数树，将逻辑路径与活跃的 Mount 条目进行匹配，定位对应的 `MountHandle`。

### 4.2 元数据跳过

根据内存中的 Iceberg manifest 文件统计信息（min/max 边界）或 Parquet footer 对 JSON AST 过滤条件进行求值，立即裁剪无关的数据文件。

### 4.3 向量扫描（HTTP Range 请求）

通过 S3 字节范围请求读取候选 Parquet 文件，仅读取目标向量列的 column chunk。

### 4.4 距离计算与 Top-K 堆

使用 SIMD 加速的距离计算内核（Cosine／L2／IP）计算相似度，并以流式方式将结果写入容量受 `top_k` 限制的最小堆。

### 4.5 两阶段投影（延迟读取）

只有最终进入 Top-K 的行才触发针对性的字节范围请求，读取请求中指定的标量投影列（`columns`），避免宽行带来的额外网络开销。
