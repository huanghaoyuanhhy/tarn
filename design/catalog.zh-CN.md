# Tarn Catalog 设计

[English](catalog.md)

本文定义 Tarn 控制面元数据在对象存储中的持久化和提交协议。代码边界见[代码架构](arch.zh-CN.md)，Source/Mount API 见 [MVP 设计](ch.md)。

## 1. 范围与保证

Catalog 是 Source 和 Mount 元数据的唯一权威存储。对象存储是唯一持久化层；路由、缓存和句柄都是可重建的派生状态。

MVP 保证的目标是：

- **每个 Source 或 Mount 独立原子提交**：读者看到完整旧版本或完整新版本，不看到半次更新。
- **乐观并发控制**：基于旧状态的写入者不能覆盖已提交的新状态。
- **删除后重建隔离**：同名新实体与旧实体属于不同 generation，旧写入者不能复活旧实体。
- **提交结果可恢复**：超时后能通过 operation ID 判断操作是否已发布。
- **读取不依赖目录列举**：正常读取通过 current 精确定位版本对象；唯一的例外是显式的实体枚举（§6）。

MVP **不保证跨 Source、跨 Mount 或 Source 与 Mount 之间的多实体事务**，也不通过全局锁或全局 current 伪装这种保证。

当前代码实现对象布局、持久化信封、纯状态转换、OpenDAL 对象存储（位于 `tarn-storage`）、Source 仓库和 Source HTTP API。S3 的条件写由服务端执行（`If-None-Match: *` / `If-Match`）；`ram` 和 `fs` 采用锁串行化加内容哈希 token，适用范围分别为单进程和单机。具体 S3 兼容服务的条件写行为仍需对每个声明的后端逐一验证。

## 2. 为什么需要 current

不可变版本对象适合保存完整记录，但不能单独说明哪个版本已经发布。`current.json` 是每个 Source/Mount 的唯一提交点：

1. 新版本完整写入不可变对象；
2. 通过条件写切换 current；
3. current 切换成功才代表提交成功，读者才能看到新版本。

直接覆盖业务记录虽然可能单次写入原子，却不能提供旧版本保护、删除代数、审计历史和恢复语义。版本对象未发布时，即使上传成功，也不影响读者。

## 3. 对象布局

```text
_tarn/v1/
├── catalog.json
├── sources/
│   └── <encoded-source-name>/
│       ├── current.json
│       └── generations/
│           └── <020-digit-generation>/
│               └── versions/
│                   ├── <020-digit-version>.json
│                   └── ...
└── mounts/
    └── <encoded-mount-path>/
        ├── current.json
        └── generations/
            └── <020-digit-generation>/
                └── versions/
                    ├── <020-digit-version>.json
                    └── ...
```

例如 Source `s3-prod` 的第 1 代第 2 版：

```text
_tarn/v1/sources/s3-prod/generations/00000000000000000001/versions/00000000000000000002.json
```

Mount `/finance/reports` 的提交指针：

```text
_tarn/v1/mounts/%2Ffinance%2Freports/current.json
```

名称和逻辑路径分别经百分号编码为一个 key 段，防止碰撞和额外路径段。版本号固定为 20 位十进制，使 key 可排序；但正常读取**不得依赖对象列表或最大版本号推测 current**。

generation 必须属于版本对象路径。若删除后从 version 1 重建，却仍复用旧版本路径，就会违反不可变性，并让异步 GC 可能删除新记录。

## 4. 根描述文件不是事务指针

`catalog.json` 描述控制面格式与整个 Catalog 的初始化身份：

```json
{
  "schema_version": 1,
  "epoch": "01JYCATALOG..."
}
```

- `schema_version` 控制持久化格式演进；
- `epoch` 只在有意重新初始化整个 Catalog 时改变；
- 它不负责 Source/Mount 的每次提交；
- 它不是全局锁，也不让多个实体写入成为事务。

正常启动时，如果 descriptor 不存在，需要通过 `If-None-Match: *` 或等价机制防止并发初始化覆盖。发现已有 descriptor 后必须校验格式版本；不支持时不能继续写入。

## 5. current 与版本记录

一个 active current 示例：

```json
{
  "schema_version": 1,
  "entity": "_tarn/v1/mounts/%2Ffinance%2Freports",
  "state": "active",
  "generation": 3,
  "version": 42,
  "record_key": "_tarn/v1/mounts/%2Ffinance%2Freports/generations/00000000000000000003/versions/00000000000000000042.json",
  "operation_id": "01JYOPERATION...",
  "committed_at": 1793404800
}
```

`record_key` 指向该实体、该 generation、该 version 的不可变记录。读取时必须校验其归属，不能盲目追随指针。`committed_at` 是 Unix 秒时间戳，只用于审计和调试，不参与并发正确性。

版本记录应包含完整业务状态，而不是要求读取者拼接未定义的 diff。建议 Mount 版本记录使用如下 envelope：

```json
{
  "schema_version": 1,
  "entity": "mount",
  "generation": 3,
  "version": 42,
  "spec": {
    "source": "s3-prod",
    "subpath": "finance/quarterly_reports",
    "format": "iceberg",
    "vector_schema": { "column": "embedding", "metric": "cosine" },
    "cache_policy": { "metadata_ttl_seconds": 300 }
  }
}
```

上述业务版本记录的 envelope 是后续 repository 实现契约，目前代码只实现 current 和状态机。持久化模型与 HTTP DTO 分离；不能在 API 响应中暴露静态凭证。

## 6. 读取协议

正常读取一个 Source/Mount：

1. 精确读取它的 `current.json`；
2. 校验 schema version、entity、generation、version 和 record key；
3. 如果是 tombstone，返回 Not Found，但保留墓碑供写入协调；
4. 如果是 active，精确读取 record key 指向的版本对象；
5. 校验版本记录身份和完整性，再构造领域对象。

一个 current 对应一个提交视图。读取过程中另一个提交可以发生，但只要版本对象未被 GC，当前读者仍读完整旧版本。current 与其版本对象的读取不是一个跨对象事务，因此 GC 必须尊重活跃读取的保留期限或引用保护。

### 枚举（Listing）

`GET /v1/sources` 与 `GET /v1/mounts` 枚举实体，这是唯一允许列目录的读取路径：

1. 在 `sources/` 或 `mounts/` 前缀下递归列出 `current.json`；版本对象与无关键一律忽略；
2. 对每个命中的指针重新读取，并按单实体读取同样地校验；
3. 跳过 tombstone：已删除的实体不出现。

枚举是逐实体的最终一致快照：每个实体反映的是调用期间某一时刻的已提交状态，并发提交或删除的实体相互之间可能出现或不出现，不存在跨实体快照。

## 7. 创建、更新和删除

### 创建

1. 确认 current 不存在；
2. 构造 generation 1、version 1 的不可变版本记录；
3. 完整上传版本对象；
4. 用 `If-None-Match: *` 创建 current；
5. 条件写成功才返回 Created。

若 current 已存在，不能把创建当作普通更新；如果它是 tombstone，必须走重建流程。

### 更新

1. 读取 current，保留存储返回的 ETag 或对象版本 token；
2. 校验业务 requirements 和预期 generation/version；
3. 生成 operation ID 和下一版完整记录；
4. 写入新的不可变版本对象；
5. 用 previous ETag 对应的 `If-Match` 替换 current；
6. 条件写成功即提交；ConditionNotMatch 表示冲突。

冲突后必须重新读取 current，并重新验证业务前提。不能盲目重试同一个 CAS，也不能直接覆盖新 current。可复用未发布的版本对象，但只有新 current 指向它后才生效。

**状态机检查和 ETag 条件写都必要，但作用不同：**

- generation/version 是业务状态和删除隔离；
- ETag/对象版本 token 是存储提交时的互斥条件；
- 客户端计算“下一版本”不等于已原子发布。

### 删除

1. 读取 active current 并保留 ETag；
2. 基于相同 generation/version 构造 tombstone current；
3. 用 `If-Match` 替换 current；
4. 成功后不再向普通读取者返回实体；
5. 异步回收历史版本，不在提交路径里立即擦除 current 和历史。

tombstone 示例：

```json
{
  "schema_version": 1,
  "entity": "_tarn/v1/sources/s3-prod",
  "state": "tombstone",
  "generation": 3,
  "operation_id": "01JYDELETE...",
  "committed_at": 1793404900
}
```

### 同名重建

只有 tombstone 可以触发重建。读取旧 tombstone，构造 generation + 1、version 1 的版本对象和 current，再对 tombstone 的 ETag 做条件切换。

旧 incarnation 的写入者即使仍持有旧 version，也不能通过新 generation 校验。旧版本对象保持不可变，历史不会与新 incarnation 混淆。

## 8. 后端条件写不是默认假设

S3 的条件写、S3 兼容服务和 OpenDAL 后端能力并不完全一致。需要分别为每个支持的后端验证：

- `If-None-Match: *` 是否提供互斥创建；
- `If-Match` 是否真正比较对象当前 ETag；
- 并发覆盖时是否返回可识别的条件冲突；
- ETag 是否能安全用作 CAS token；
- current 写成功后何时可被其他客户端读取；
- 超时、连接中断时结果是否未知。

如果后端不能提供安全条件写，只有两种诚实选择：

1. 声明该后端不支持多写入者，并限制为单写入者部署；
2. 引入具备事务/CAS 能力的外部协调服务。

普通覆盖写、本地锁、进程内 mutex 或先读后写在多节点下都不等价于原子提交，也不能因为单进程测试通过就宣称满足 Catalog 协议。若引入外部协调服务，需要重新审视“对象存储唯一持久化状态”的产品约束。

## 9. 结果未知、重试与幂等

current 切换后响应可能丢失。每次写操作必须有稳定的 operation ID：

- 创建/更新/删除/重建时，将其放入待发布 current；
- 超时后先重读 current；
- 若 current 的 operation ID 与本次相同，且状态符合预期，则操作已成功；
- 若不同，则读取最新状态并重新校验要求；
- 不确定时返回结果未知，不能声称提交失败。

客户端重试同一逻辑操作应复用 operation ID。不同逻辑操作必须使用不同 ID，避免把新操作误判为已完成。当前模型保存最近一次 operation ID，不承诺保存所有历史幂等结果。

## 10. 引用完整性与跨实体事务

创建 Mount 时读到 Source 存在，并不阻止另一节点随后删除 Source。单 Mount current 的 CAS 无法同时锁住 Source。

因此 MVP 选择明确边界：

- Mount 保存 Source 的逻辑名称；
- 使用时重新解析 Source；
- Source 不可用或已删除时返回明确的引用失效错误；
- 不宣称创建 Mount 与 Source 生命周期之间具有外键事务保证；
- 后续若禁止删除被引用 Source，需设计引用跟踪、删除状态和恢复协议，或采用真正支持事务的 Catalog。

若需要批量切换多个 Mount，必须另设事务记录和明确的批量提交协议。单个全局 current 会让无关写入互相冲突，还涉及整份命名空间复制、读一致性、失败恢复和 GC，不能作为 MVP 的默认方案。

## 11. 缓存、路由和进行中操作

路由表和 Source/Mount handle 都只是已发布 current 的派生缓存：

- 只能根据 current 定位已发布版本，不扫描 versions 猜最新状态；
- 缓存更新失败不影响权威元数据；
- 卸载需要删除/tombstone current，并使路由缓存失效；
- 已持有旧 handle 的查询可以继续使用其不可变版本，直到完成，或按明确的取消策略终止；
- Source 变更是否影响已构建连接和正在执行的查询，需要独立生命周期策略，不属于 Mount 指针原子切换本身。

## 12. 垃圾回收与恢复

版本对象先于 current 写入，因此崩溃可能留下不可达对象。GC 是异步维护过程：

- 不删除 current 指向的对象；
- 不删除仍在提交保留窗口内、可能被并发提交引用的对象；
- 不删除仍允许活跃读取使用的旧版本；
- tombstone 必须按删除协调需要保留，不能和普通业务版本同时立即清理；
- 只有新 current 已发布后，旧版本才成为回收候选；
- 清理必须容错，回收失败不影响读取正确性。

保留窗口是运维和正确性参数，不是仅靠“文件看起来旧”即可安全删除。后续实现 GC 前，需要定义最大提交耗时、读者快照保留期限、时钟偏差和恢复扫描规则。

## 13. 实现顺序与测试

1. 将 current 和不可变版本记录的序列化、身份校验及状态转换保持为纯 Rust 测试；
2. 实现 OpenDAL repository，分离业务记录写入与 current 条件发布；
3. 对每个声明支持的后端运行并发创建、更新、删除重建和结果未知测试；
4. 加入路由缓存和读取保留规则后，再实现 GC；
5. 在任何文档或 API 中，只声明经过真实后端测试的一致性能力。

重点测试不是单纯 JSON round-trip，而是两个写入者基于同一 ETag 提交时只能一个成功、旧 generation 不能覆盖新 incarnation、超时重试不会重复发布，以及 current 指向的版本对象不会被 GC 提前删除。
