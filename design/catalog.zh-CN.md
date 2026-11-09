# Tarn Catalog 设计

[English](catalog.md)

本文定义 Tarn 如何在对象存储上持久化和提交 Source 与 Mount 元数据。crate 边界见[代码架构](arch.zh-CN.md)，Source/Mount API 见 [MVP 设计](ch.md)。

## 1. 范围与保证

Catalog 是 Source 和 Mount 元数据的唯一权威存储。对象存储是唯一的持久化层；路由、缓存和句柄都是从它派生、可重建的状态。

Tarn 为**每个实体保存一个对象**。完整的当前记录就在这个对象里，一次条件 PUT 就是提交。MVP 的目标是：

- **原子发布**：读者看到完整的旧记录或完整的新记录，永远不会看到半截更新。
- **乐观并发**：基于过期对象读取的写者会输掉 compare-and-swap，重新读取已发布记录后重试（或收到 409）。
- **删除/重建隔离**：每次写入都带一个新的随机 `revision`，即使 spec 不变，字节和存储 token 也会变化。删除/重建之前捕获的 token 永远无法匹配新 incarnation，从而在 token 是内容哈希的后端上避免 ABA。
- **删除即清除凭证**：tombstone 把 spec 置为 `null`，删除 Source 时静态凭证也从当前记录中移除。
- **无需 operation ID 也能恢复未知结果**：`PUT` 按值幂等，`GET` 可以确定结果；删除已删除实体返回 `404`。没有 operation ID 历史需要核对。
- **读不需要 listing**：读单个实体就是一次 `GET`；listing 只用于实体枚举。

MVP **不提供**：

- 实体对象内部的版本历史、审计或时间旅行；
- 跨 Source、跨 Mount，或两者之间的多实体事务；
- Mount 与 Source 之间的引用完整性；
- tombstone 的自动垃圾回收；
- 在未经验证的后端上安全的条件写（见 §7）。

计划中的索引构建契约复用这些当前记录：任一配置 revision 变化就使构建失效，不引入 Source/Mount MVCC，也不保留旧配置。见 §12.1 和[索引构建设计](index-build.zh-CN.md)。这部分索引构建集成尚未实现。

## 2. 每个实体一个对象

```text
_tarn/v1/
└── catalog/                          # catalog 平面子树
    ├── catalog.json                  # 格式描述符
    ├── sources/
    │   └── <encoded-source-name>.json
    ├── mounts/
    │   └── <encoded-mount-path>.json
    └── .writer.lock                  # 仅 fs 后端
```

`catalog/` 子树是 catalog 平面在 Tarn `_tarn/v1` 命名空间下的家；index 平面的对象以自己的前缀放在它旁边。Source 名或 Mount 路径经百分号编码后只占一个 key 段；`/finance/reports` 变成 `%2Ffinance%2Freports`。编码保证名字或路径不能增加 key 段。

为什么用单对象，而不是“指针 + 不可变版本记录”：

- Source/Mount 记录很小，一次 `PUT` 就能原子发布；
- 不存在“写完记录、再发布指针”之间的窗口，因此指针不可能指向另一个操作写的记录；
- 正常读取是一次 `GET`，而不是指针加记录；
- listing 每个实体读一个对象，而不是指针加记录。

目前没有生产数据；旧的测试 bucket 应当清空或使用新的 base path。

## 3. 记录结构

active 记录：

```json
{
  "schema_version": 1,
  "entity": "source",
  "revision": "8f14e45f-ceea-167a-5a36-dedd4bea2543",
  "created_at": 1793404800,
  "updated_at": 1793404900,
  "deleted_at": null,
  "spec": {
    "provider": "s3",
    "provider_config": {
      "bucket": "corp-lakehouse",
      "base_path": "warehouse",
      "region": "us-west-2",
      "cred": { "type": "iam" }
    }
  }
}
```

tombstone：

```json
{
  "schema_version": 1,
  "entity": "source",
  "revision": "b6d767d2-f8ed-5d21-a44b-0e5886680cb9",
  "created_at": 1793404800,
  "updated_at": 1793405200,
  "deleted_at": 1793405200,
  "spec": null
}
```

字段：

- `schema_version`：记录格式版本。不支持的版本会被拒绝，而不会被覆盖。
- `entity`：`"source"` 或 `"mount"`。Mount 记录的该字段是 `"mount"`，尽管 key 位于 `mounts/` 下。
- `revision`：每次写入生成的新 UUID。它是用于 ABA 防护和未来客户端 `If-Match` 的写令牌，**不是**历史链；只保存最新 revision。
- `created_at`：当前 incarnation 首次创建的时间；更新时保留，重建时重置。
- `updated_at`：本记录最后一次写入的时间（包括删除）。
- `deleted_at`：active 记录为 `null`；tombstone 为删除时间。
- `spec`：完整的 `SourceSpec` 或 `MountSpec`；tombstone 为 `null`。

写入和读取时都会校验的不变量：

- schema 和 entity 标记匹配；
- `revision` 非空；
- active（有 `spec`、无 `deleted_at`）或 tombstone（无 `spec`、有 `deleted_at`），不能混合；
- active spec 通过 `SourceSpec::validate` 或 `MountSpec::validate`。

## 4. 描述符

`_tarn/v1/catalog/catalog.json` 描述控制面格式：

```json
{
  "schema_version": 1,
  "epoch": "01JYCATALOG..."
}
```

`epoch` 只在整库被刻意重新初始化时改变。描述符**不是**事务指针，也不参与实体提交。初始化用 `If-None-Match: *` 避免覆盖并发创建的描述符；已存在的描述符会被校验并返回，因此进程日志里打印的是实际 epoch，而不是本地生成的随机值。

## 5. 读协议

读取 Source/Mount：

1. 对精确 key 执行 `GET`。
2. 解析记录并校验 schema、entity 标记和身份。
3. tombstone 对普通调用者返回 `NotFound`。
4. 校验 active spec。
5. 返回 spec，以及 `revision`、`created_at`、`updated_at`。

没有指针要跟随，也没有 record key 要校验。并发写可能在读取之后替换对象；读者手里已经是一个完整、自包含的值。

### Listing

`GET /v1/sources` 和 `GET /v1/mounts` 枚举 active 实体。listing 是唯一允许列目录的操作：

1. 递归列出 `sources/` 或 `mounts/` 前缀；
2. 只保留直接的 `<encoded>.json`；描述符、writer lock 和任何嵌套 key 都不是实体；
3. 逐个读取、校验并跳过 tombstone；
4. 按名字或逻辑路径排序。

Listing 按实体最终一致：每一项反映调用过程中某一时刻的已提交状态，并发提交或删除的实体可能相对彼此出现或消失；没有跨实体快照。

## 6. 创建、更新、删除与重建

所有变更使用同一顺序：读取当前对象（如果有），构造一个带新 `revision` 的完整记录，再用一次条件写发布。

### 创建

1. 读取精确 key，必须不存在。
2. 构造 active 记录，`created_at = updated_at = now`。
3. 用 `If-None-Match: *` 执行 `PUT`。
4. 只有条件写成功后才返回 Created。

### 更新

1. 读取当前 active 记录，保留其存储 token。
2. 如果 spec 完全相同，返回当前记录，不写入、不产生新 revision。
3. 构造下一条 active 记录：保留 `created_at`，设置 `updated_at = now`，生成新 `revision`。
4. 用第 1 步的 token 做 `If-Match` 条件 `PUT`。
5. 成功即提交；条件失败表示输掉竞争。

如果实体是 tombstone，`PUT` 会重建它（见下文）。

### 删除

1. 读取 active 记录，保留其存储 token。
2. 构造 tombstone：`deleted_at = updated_at = now`，`spec = null`，新 `revision`；保留 `created_at`。
3. 用 `If-Match` 条件 `PUT`。
4. 普通读取不再看到该实体；tombstone 保留。
5. 删除不存在或已删除的实体返回 `NotFound`。

### 重建

对 tombstone 执行 `PUT` 会构造新的 active 记录：`created_at = updated_at = now`、新 `revision`、给定 spec，然后用 tombstone 的 token 做 `If-Match` 替换。旧 incarnation 的写者无法获胜：它们的 token 属于已经不存在的字节，而新记录的 revision 又保证字节唯一。

### 输掉竞争

条件失败表示另一个写者先发布。仓库重新读取当前记录，并在有界次数（32 次）内重试。每次重试之间让出调度，避免一个写者在紧凑的读/CAS 循环里饿死另一个写者。次数耗尽后 API 返回 `409 Conflict`。

`PUT` 是 upsert：如果实体被并发删除，重试会重建它。重复发布相同的 active spec 是无操作。创建和重建返回 `201`；更新和无操作返回 `200`。

## 7. 各后端的条件写

S3 及 S3 兼容服务：

- 创建使用 `If-None-Match: *`（`PUT` 的 `If-None-Match`）；
- 更新、删除、重建使用读取时捕获的 ETag 做 `If-Match`。

OpenDAL 把失败的条件写表示为 `ConditionNotMatch`（412）。S3 在并发冲突时还可能返回 409 `ConditionalRequestConflict`，以及在 `If-Match` 覆盖时对象被并发删除返回 404；OpenDAL 分别表示为 `Conflict` 和 `NotFound`。`tarn-storage` 把这三者都映射成 `StoreError::ConditionNotMatch`，让仓库重新读取并重试，而不是把瞬态冲突暴露成 503。`If-None-Match` 需要 `s3:PutObject`；`If-Match` 还需要 `s3:GetObject`。条件写要求 Signature Version 4，SDK 路径会自动使用。

上面的保证适用于 S3 general purpose bucket。Directory bucket 和 S3 on Outposts 的功能与一致性支持不同，不是目标。开启 versioning 时，`If-None-Match` 针对当前版本，delete marker 视为不存在；Tarn 不依赖 versioning，但开启后会保留旧对象版本（包括旧凭证），直到 lifecycle 规则清理。

S3 路径由 `crates/tarn-catalog/tests/s3_live.rs` 在 RustFS 上验证；MinIO 和 AWS S3 需要同样验证后才能声明支持。

`fs`：

- 创建和条件替换在 `_tarn/v1/catalog/.writer.lock` 的独占 `flock` 下模拟；读取使用共享锁，因此读者不会看到写了一半的文件；
- token 是对象字节的 SHA-256；
- `flock` 只在同一主机有效，因此不支持跨主机共享 catalog root。

`ram`：

- 进程级互斥锁串行化写者；后端只存在于一个进程内，元数据不会跨重启保留。

如果后端没有安全的条件写，只有两个诚实的选项：声明它不支持多写者部署，或者引入具备真实 CAS 语义的外部协调服务。普通覆盖写和本地 read-then-write 都不是提交。

## 8. 未知结果与重试

记录里没有 operation ID。丢失响应后的结果由已发布状态确定：

- `PUT` 按值幂等：用相同 body 重试；如果 `GET` 已经显示相同 spec，操作已完成。重复发布相同的 active spec 是无操作。
- 删除不存在或已删除的实体返回 `404`；如果意图是删除，重试可以把它当作成功。调用前应确认 API 契约。
- `GET` 始终是当前状态的权威来源；没有历史可供重建。

本轮的 HTTP API 不向客户端暴露 precondition。并发 `PUT` 由服务端 CAS 循环串行化，但后写者获胜；API 在值层面是 last-writer-wins。如果调用方需要检测丢失更新，后续 API 可以接受针对读取时返回的 `revision` 的 `If-Match`（不是后端 ETag）。

## 9. 引用完整性与多实体操作

Mount 只保存 Source 的逻辑名称，不保存引用计数或钉住的 incarnation。不存在跨实体事务：

- 创建 Mount 时做一次“Source 存在”的尽力检查。并发的 Source 删除仍可能留下悬空 Mount；该检查是建议性的，不是外键。
- 查询使用 Mount 时重新解析 Source。Source 不存在或后端不可达时，查询明确失败。
- 删除 Source 不会事务性地删除或拒绝其 Mount。已经解析到 Source 的运行中查询可以用内存里的 spec 完成；新的解析得到 `404`。

这就是懒删除契约。要强制“有 Mount 引用时不能删 Source”，需要引用追踪或真正事务化的 catalog，明确不在范围内。

## 10. Tombstone、凭证与垃圾回收

删除发布 tombstone，不删除对象，而且 **tombstone 会保留**。对控制面来说这是刻意的：tombstone 只有几百字节，listing 会跳过，且 `spec` 为 `null`，不携带凭证。

没有自动 GC。在 S3 上“删除旧 tombstone”的朴素做法是不安全的，因为 S3 的条件删除不是基于 ETag 的（OpenDAL 也没有暴露）：GC 决定删除 tombstone 后，可能与一次重建竞争——重建发布了新的 active 对象，而无条件 DELETE 随后把新实体删掉。grace period 只能缩小窗口，不能让删除变成条件删除。

如果将来必须回收 tombstone，安全选项是：

1. 开启 S3 versioning，按具体的旧 `versionId` 删除（绝不动当前版本）；
2. 按 incarnation 分 key，让旧 tombstone 和新实体成为不同对象，GC 旧 key 不可能碰到新实体；
3. 显式的维护窗口或离线 purge，绝不在热路径上 GC。

删除 Source 不是安全擦除：S3 的 versioning、lifecycle 规则或备份可能仍保留旧字节。凭证清除只针对当前记录（tombstone 的 `spec: null`），不保证覆盖所有历史副本。

## 11. 历史与审计是分开的

实体对象只存当前状态。历史和审计刻意不混入其中：

- **审计**是独立的 append-only 事件流（尚未实现）。事件包含 `event_id`、实体 key、操作、`before_revision`、`after_revision`、actor、request id、时间、结果和脱敏摘要。它不含凭证，永不出现在查询路径上，拥有独立的访问控制和保留策略。在声称它是审计轨迹之前，必须明确交付保证（提交后 best-effort，还是 intent/outbox + 对账）。没有认证就没有 actor；认证是前提。
- **历史 / 时间旅行**是第三件事：它需要完整的旧 spec（含凭证），必须有严格的访问控制和加密，既不是审计流，也不是实体对象。

这两套系统以后都可以在不改变读路径和实体记录结构的前提下加入。

## 12. 数据面是另一份契约

Catalog 对每个 Mount 或 Source 返回一份完整的当前记录。分别读取 Mount、Source 和表格式元数据，并不构成跨这些对象的原子快照。数据快照引用来自表格式自身的提交元数据；Catalog 不保证其中的数据文件仍然存在。查询必须：

- 在开始时解析一次 Mount、Source 和表快照，然后在查询生命周期内钉住；
- 缺失、损坏或无权限的数据文件是明确错误，不能当成空文件；
- 默认返回严格结果；如果将来提供 partial，必须显式标记并列出失败；
- 统计信息不可读时选择“不裁剪、多读”，绝不能“跳过文件”；
- 给整个查询设置 deadline。

Catalog 的条件写不能替代这份契约；它只原子替换一个实体记录，不会原子绑定 Mount、其 Source 和表快照。

### 12.1 索引构建的配置 revision 失效规则

这是计划中的契约，Catalog 与索引的集成尚未实现。[索引构建设计](index-build.zh-CN.md)定义构建状态和发布协议。Catalog 仍然只保存当前记录，不引入 Source/Mount MVCC，也不提供历史 spec 查询。

Map-Spill-Reduce 构建无需常驻 coordinator，但会在对象存储中持久化计划、冻结的文件/attempt 接受清单、spill 描述符与完成产物记录。这些构建记录用于恢复，不是 Catalog 历史，也不是第二个发布权威；稳定的 `index-meta.json` 仍是唯一发布入口。

`BuildPlan` 除了数据快照和索引输入，还从已解析的当前记录中捕获 `mount_path`、`mount_revision`、`source_name` 和 `source_revision`。在阶段边界、恢复时以及发布前，构建器绕过过期配置缓存，重新读取权威的当前 Catalog 记录，确认两份记录都为 active、revision 与计划相同，并且 Mount 仍引用捕获的 Source。这是逐对象核对，不是跨对象事务。

- revision 变化、删除或重建都会使构建进入终态 `invalidated`。停止调度工作，尽可能取消在途任务，并忽略迟到的结果。重新构建必须捕获新计划；在旧构建里刷新预期 revision 不属于恢复。
- 所有实际配置 revision 变化都算变更，包括凭证轮换和 `cache_policy` 变化。同 spec 的 PUT 若为 no-op，revision 不变，也不会使构建失效。删除后重建即使最终 spec 相同，也会获得新的 revision。
- Catalog 读取错误不证明配置发生变化，不归为 `invalidated`。按错误策略重试或失败；读不到记录不能视为校验通过，也不能放行发布。
- 只有捕获的 revision 仍匹配时才允许恢复。这并不保证固定的数据快照或文件仍可用；构建仍须独立校验快照、schema 和文件身份。

发布的 `index-meta.json` binding 保存相同的四个字段。查询将它与本次请求新鲜解析的 Source/Mount revisions 核对；不匹配则不能使用该索引，可对本次解析的数据快照走 scan。Source/Mount 缺失或不可读仍按原有契约报错。因此，即使只轮换凭证，带旧 binding 的已发布索引也不能服务解析到新配置的请求。已经固定旧配置和索引的在途查询，可以按原有在途查询契约完成。

发布前校验与 `index-meta.json` 条件写针对不同对象。Source 或 Mount 可能在校验后、索引写入前改变；只要 index meta 的 token 尚未变化，带旧 binding 的迟到写入仍可能成功。单对象 CAS **不能**关闭这个竞态。保证的是：检测到变化就使构建失效，解析到新 revision 的请求拒绝旧 binding；迟到的元数据写入不等于旧索引在新配置下可用。这里不保证 worker 即刻停止，也不保证完全没有过期元数据写入。发布必须使用之前捕获的 index meta token；发生冲突不能让旧构建换用新 token 覆盖较新的发布。

未来的集成测试须覆盖 revision 变化（含凭证和缓存策略）、同 spec no-op、删除/重建、读取错误、恢复、校验与发布之间的竞态，以及已经使用旧 binding 的查询。下述 Catalog 测试只覆盖其依赖的单记录保证。

## 13. 测试

单元测试覆盖受保护后端（`ram`、`fs`）：

- 创建/更新/无操作/删除/重建生命周期与时间戳；
- tombstone 清空 `spec` 和凭证；
- revision 变化，以及删除/重建后的 ABA 拒绝；
- 持有同一 token 的两个写者只有一个成功；
- 写入和读取时的校验，以及损坏记录拒绝；
- listing 顺序、跳过 tombstone、Source 与 Mount 的 key 隔离。

Live 套件（`crates/tarn-catalog/tests/s3_live.rs`）在真实 S3 兼容端点上验证同样的不变量和原始 `If-None-Match`/`If-Match` 行为。它默认 ignored，运行方式：

```bash
TARN_TEST_S3_ENDPOINT=http://127.0.0.1:9000 \
TARN_TEST_S3_BUCKET=tarn-test \
TARN_TEST_S3_ACCESS_KEY=... \
TARN_TEST_S3_SECRET_KEY=... \
cargo test -p tarn-catalog --test s3_live -- --ignored --test-threads=1
```

测试已在 RustFS 1.0.4 上通过。串行执行避免独立测试 runtime 与共享 HTTP 客户端之间的干扰。关键不变量是：同一 token 的两个写者恰好一个提交；删除/重建前捕获的 token 不能覆盖新记录；tombstone 没有 spec；`get` 返回的记录就是存储上的对象。
