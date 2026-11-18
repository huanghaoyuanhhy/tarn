# Tarn Catalog 设计

[English](catalog.md)

本文定义 Tarn 如何在对象存储上持久化与提交 Source、Mount 元数据。crate 边界见
[代码架构](arch.zh-CN.md)，Source/Mount API 见 [MVP 设计](ch.md)。

## 1. 范围与保证

Catalog 是 Source 与 Mount 元数据的唯一权威存储。对象存储是唯一持久层；路由、缓存、
句柄都是可重建的派生状态。

Tarn 将 catalog 持久化为**每租户一条版本链**：每个版本一个不可变 JSON 快照，通过
原子创建下一个版本对象来提交。写路径上不存在任何覆盖式 CAS。MVP 目标：

- **原子发布**：读者看到的要么是完整的旧快照、要么是完整的新快照——是一个实体组合，
  永远不会出现版本 *n* 的一个实体挨着版本 *n+1* 的另一个实体。
- **无指针的全序**：版本号单调，每个版本对象恰好被创建一次（S3 兼容存储上是
  `If-None-Match: *`，`ram` 上是原子 map 插入），并发写者在版本号槽位上天然串行。
  输掉竞争的写者不覆盖任何东西——它重读 head，把自己的意图重放到赢家的快照上再试。
- **删除即缺席**：没有墓碑。删除 = 从下一个快照里去掉该实体。旧的单对象记录模型的
  delete/recreate 竞争及其无法回收的残留随之消失。
- **跨实体原子性**：Source 与 Mount 一起提交。一个 Mount 和它的 Source 可以在一个
  commit 里创建；一次解析从同一份快照读两者，请求中途永不互相矛盾。
- **无操作 ID 的可恢复语义**：`PUT` 按值幂等，`GET` 消解未知结局，删除不存在的实体
  返回 `404`。

MVP **不**提供：

- 对外的历史/时间旅行 API（链上保留有界窗口，见 §10——那是 GC 决策，不是合约）；
- 客户端前置条件（`If-Match`），见 §8；
- Mount 与 Source 之间的引用完整性，见 §9；
- default 之外的多租户：每租户一条链的形态与 catalog API 从第一天就带 tenant，
  HTTP 层尚未接入。

## 2. 每租户一条链

```text
_tarn/v1/
└── catalog/
    └── tenants/
        └── default/                 # 每租户一条链
            └── versions/
                ├── 18446744073709551614.json   # version 1（genesis）
                ├── 18446744073709551613.json   # version 2
                └── ...                         # {u64::MAX - version:020}
```

对象名 = 版本号被 `u64::MAX` 减去后零填充 20 位（Lance V2 命名）：字典序即版本
降序，升序 listing 的第一个 key 就是最新的版本。版本从 1 开始；version 0 不存在。

租户是命名空间，不是注册表条目。没有租户列表文件：租户集合 = 对 `tenants/` 的一级
listing，创建租户 = 写它的第一个版本。`TenantId` 是普通路径段，字符集严格
（`[a-z0-9][a-z0-9-]{0,62}`），**绝不** percent-encode——转义后的 id 可能拼出路径
穿越（`%2E%2E` 解码为 `..`），也会破坏前缀级 IAM 隔离。服务端当前钉死 default
租户；catalog API 带租户参数，后续多租户只需换掉 resolver。

实体名与 mount 路径以**原始形式**作为 JSON map key 存在快照内部。旧的单实体对象
key 的 percent-encoding 在 JSON 文档里没有存在理由，key 空间也不再泄露内部结构：
`versions/` 下的每个对象都是一个版本。

## 3. 快照 schema

每个版本对象 = 校验和信封 + JSON body：

```text
<body JSON 的 sha256，64 个十六进制字符>\n<body JSON>
```

body 与校验和不符 → 解码前响亮失败（`Corrupt`）——撕裂或被篡改的 commit 绝不被
静默跳过。

```json
{
  "schema_version": 1,
  "version": 42,
  "epoch": "<genesis uuid>",
  "sources": {
    "s3-prod": {
      "revision": "<uuid>",
      "created_at": 1700000000,
      "updated_at": 1700000500,
      "spec": { "...": "..." }
    }
  },
  "mounts": { "/finance/reports": { "...": "..." } }
}
```

- `schema_version` 必须匹配，否则 catalog 启动即 fail-closed。
- `version` 必须等于从对象 key 解析出的版本号，不等即损坏。这把 body 和 key 绑定，
  快照永远不可能被当成另一个世代。
- `epoch` 只在整库有意重建时变化。
- 实体条目携带 `revision`、`created_at`、`updated_at` 与 `spec`。revision 是每次
  写入的新 UUID——不透明、只做相等比较——delete/recreate 必然产生新的化身。条目
  缺席即删除；没有 `deleted_at`。

快照 body 是 vault 的保护单元：编码时整个序列化后的 body 进入带版本号的 JSON
信封——加密 vault 下是 AES-256-GCM 密文，`Vault::Noop` 下是原样嵌套的明文
JSON——解码时先开封再解析 body。版本对象自身的 key
（`tenants/<tenant>/catalog/versions/<v>.json`）作为关联数据绑入信封，因此
信封无法被重放到另一个租户或另一个链版本；对存储 payload 字节的 checksum
则在不接触任何密钥的情况下检出断裂写。不存在逐字段的「要不要保护」决策：
未来新增的实体字段天然被覆盖。

## 4. Head 发现与新鲜度 probe

发现 = listing 链 + 取最高版本。链被 compaction 限界（§10），一次 listing 只有
几个 key，结果与顺序无关。

持有缓存快照的读者用至多两个 1 字节 GET 证明自己仍是 head：

```text
缓存版本 v:
    GET v+1（1 字节）  存在  → 陈旧：listing + 读 head
    GET v+1  不存在         → GET v（1 字节）证明 v 还活着：
        v 存在  → v 就是 head；直接服务缓存快照
        v 不存在 → compaction 裁掉了窗口；重新发现
```

这个证明依赖两个不变量：链版本连续，compaction 只裁旧端。`v+1` 不存在，要么从未
写过（`v` 是 head），要么被 compaction 裁掉——而裁掉 `v+1` 意味着 head ≥ `v+9`，
此时 `v` 也被裁掉了，读者回到重新发现。稳态 = 两个 1 字节 GET；冷读者付一次
listing 加一次完整 GET。

被服务的缓存快照就是内存里已有的那个 `Arc`——不重新解码。解码只在版本真正变化时
发生；约 380 B/mount，1k mount 的 catalog 解码约 1 毫秒，比一次同区域 GET 还便宜。

## 5. 提交循环

每次写入都是一个施加到 head 上的意图：

```text
loop:
    head = 解析当前快照（§4）
    applied = 把意图施加到 head 上         # 校验、same-spec no-op
    无变化: 返回 head                      # 不提交版本
    create_new(versions/{head.version + 1}, applied)
        ConditionNotMatch → rebase：用新 head 重试
        成功:
            listing 链
            我的版本是 max → 提交；compact；返回
            否则 → below-head landing：删掉自己的对象，rebase 重试
```

- create 是唯一的串行化点。后端用**自己的原语**决定：S3 兼容存储 = `if_not_exists`，
  `ram` = 原子 map 插入。不存在对已有对象的 read-modify-write，也没有写者锁。
- 意图可重放：`Upsert(spec)`（create-or-replace，相同 spec 即 no-op）与
  `Delete(name)`。校验与存在性失败是终态的——rebase 治不了它们，只能重新观察到。
- **Below-head landing**：解析到非常陈旧 head 的写者，可能发现自己的槽位被
  compaction 重新打开而链已经前进。它的 create 成功，但发现逻辑取 max，这个对象
  对所有读者不可见；写者自己的 create 后 listing 检测到它，删除对象并 rebase。
  残余窗口：create 与断言之间，缓存版本恰好等于该槽位的读者可能瞬时服务到那个
  陈旧快照。这要求读者落后至少 `2 × 保留窗口` 且与提交赛跑，结果是读到一次一致但
  陈旧的数据——有界陈旧，永不不一致。
- 提交成功后写者把自己的快照放进进程内缓存：进程内 read-your-writes 是精确的。

`init` 引导一个租户：创建 genesis 版本 1。竞争或重复的 init 解析现有 head 并报告
其 epoch，所有调用方收敛到同一个 catalog。

## 6. 删除即缺席

删除 = 从下一个快照中去掉实体。推论：

- 没有墓碑对象、没有 `deleted_at`、没有 GC 难题：删除本身就是一次普通提交，
  compaction（§10）是版本对象的唯一删除者——那些对象不可变，也从不被按身份引用。
- 旧模型的 delete/recreate 竞争（GC 删墓碑时 recreate 恰好重新发布）不存在：
  两个操作被版本链全序化。
- 删除不存在的实体返回 `404`；recreate 是普通 create，新的生日、新的 revision。
- 删除 Source 不是安全擦除：桶版本控制、生命周期规则或备份可能保留旧字节。凭据
  移除作用于删除之后的活跃快照——compaction 按正常节奏把带凭据的旧版本裁掉。

## 7. 后端与存储合同

协议只依赖两个存储能力，并把它们写成生产合同：

1. **原子写**：对象要么完整可见、要么完全不可见。
2. **条件创建**：创建已存在的对象必须失败（`If-None-Match: *`）。

| 后端 | 原子写 | 条件创建 | 定位 |
|---|---|---|---|
| S3 / OSS 兼容 | 有（对象可见性） | `If-None-Match: *` | **生产** |
| `ram` | 互斥锁下整值替换 | 原子 map 插入 | 测试（原生、进程内） |
| `fs` | 暂存写 + rename | 仅进程内 | 本地体验与测试 |

`fs` 是**测试与体验后端**。它的条件创建是先检查后无条件 rename（`OpenDAL` RFC
7818 明确没有可移植的 no-replace 原语），两个 tarn 进程指向同一个 root 时可能
静默分叉或丢失提交。服务端配置为 `fs` 时启动即告警。生产要求 S3 兼容存储；具体
厂商是否兑现条件写必须逐个验证（live 测试套件就是干这个的，§13）。条件写已在
RustFS 1.0.4 上验证；MinIO 与 AWS S3 尚未验证。

Guarded 后端（`fs`、`ram`）的条件写用一个进程内锁串行化；合同是**每个 store 一个
写者进程**。读不加锁：暂存写把完整对象 rename 到位，读者永远看不到撕裂的内容。

## 8. 未知结局与重试

没有操作 ID。丢失响应的结局从已发布状态消解：

- `PUT` 按值幂等：重试同一 body；`GET` 已显示相同 spec 即完成（且未提交任何版本）。
- 删除不存在的实体返回 `404`；意图是删除时，重试方可视其为成功。
- `GET` 解析当前 head；进程内，调用者自己的写立即可见（写者把快照放进缓存）。

HTTP API 本期不暴露客户端前置条件。并发 `PUT` 被链全序化，但值层面仍是
last-writer-wins。若调用方需要检测丢失更新，未来 API 可以接受基于实体 `revision`
的 `If-Match`：检查放在意图内部（快照中的 revision 不符则意图失败），只加一个
意图字段，不动协议。

## 9. 引用完整性与多实体操作

Mount 存 Source 的逻辑名。仍然没有外键：

- 创建 Mount 时尽力检查 Source 存在；并发的 Source 删除仍可能留下悬空 Mount。
- 与单实体模型不同，检查和写入可以共享同一份快照——Mount 与其 Source 可以原子
  提交——但 HTTP API 尚未暴露多实体请求。
- 删除 Source 不会事务性删除它的 Mount。已解析一份快照的请求对两个记录的看法
  一致；删除后的解析显式观察到缺席（`SourceMissing`）。

这是惰性删除合同；"Mount 还在引用就不许删 Source"仍在范围之外。

## 10. Compaction 与垃圾回收

版本对象的唯一删除者是提交者顺手的 compaction 扫描：保留最新的
`RETAINED_VERSIONS = 8` 个版本，删掉其余。head 永远不是候选。一次 compaction
删除失败只是让链更长一点，留给下一次提交修剪。

保留窗口必须超过最新鲜读者的 probe 窗口（§4）：整个窗口被裁掉的读者退回重新
发现并付一次 listing——正确性从不依赖窗口，只有延迟依赖。窗口把每租户对象数
限界在 `8 + 1`，与写入量无关；每个保留版本都是完整快照，compaction 不需要合并
或重放。

两个被接受且有界的残余性质：

- **Below-head 残骸**：被放弃的落地槽位由其写者立即删除；在那之前崩溃只留下一个
  发现逻辑会忽略、下一次提交的 compaction 会收走的对象。
- `versions/` 下的 **version 0 / 外来对象**不是链版本（`parse_version` 很严格），
  catalog 不去动它们；它们意味着外部篡改，是该人来排查的事，不是 catalog 该
  服务的事。

如果实体规模超出舒适区（每租户数千），阀门是 delta journal + 折叠成快照——etcd
compaction/defrag 的同构——而不是改 schema。

## 11. 历史与审计是独立的

链保留近期版本是出于 GC 原因，不是 API：没有任何读路径能读到旧版本，保留窗口
也不是合约。

- **审计**是独立的追加事件流（尚未实现）。事件携带 `event_id`、实体、操作、
  `before_revision`、`after_revision`、actor、请求 id、时间、结局与脱敏摘要。
  不含凭据、不进查询路径、有自己的访问控制与保留策略。没有认证就没有 actor；
  认证是前提。
- **历史 / 时间旅行**是第三件事：需要含凭据的旧 spec 与严格的访问控制。它既不是
  审计流，也不是版本链。

## 12. 数据平面是另一份合同

一次解析读一份 catalog 快照——mount 与 Source 记录现在天然一致——但 catalog 不
保证表格式的数据文件仍然存在。查询必须：

- 解析一次，然后在查询期间钉住记录与表快照；
- 把缺失、损坏或未授权的数据文件当作显式错误，而不是空文件；
- 默认严格结果；若将来提供部分结果，显式标记并列出失败；
- 不可读的统计信息 = "不剪枝、多读"，绝不是"跳过文件"；
- 给整个查询设 deadline。

### 12.1 index build 的配置版本失效

[index build 设计](index-build.md)定义其构建状态与发布协议。catalog 存当前快照
与逐实体 `revision`；没有历史 spec 查询。

`BuildPlan` 从解析到的快照捕获 `mount_path`、`mount_revision`、`source_name` 与
`source_revision`。在阶段边界、恢复时与发布前，构建器重新解析当前快照，验证两个
记录都存在、revision 与计划一致、Mount 仍指向捕获的 Source。两个记录来自同一份
快照，检查本身是原子的；但它仍然不是对未来的跨对象事务。

- revision 变化、删除或 recreate 都使构建终态 `invalidated`。替代构建必须捕获
  新计划。
- 任何 revision 变化都算数，包括凭据轮换与 `cache_policy` 变化。same-spec PUT
  是 no-op，不失效任何东西；delete/recreate 即使 spec 相同也获得新 revision。
- catalog 读错误不是 `invalidated`；重试或失败，绝不跳过这道闸。
- 已发布的 `index-meta.json` binding 对照请求解析到的快照检查。不匹配则索引
  不可用，查询可以走扫描路径。发布必须保留捕获的发布前置条件；竞争失败不是把
  旧构建 rebase 到更新发布之上的许可。

## 13. 测试

单元测试跑在 `ram` 上——条件创建原生原子，竞争由存储决定而不是锁的时序：

- 版本 key 数学（`u64::MAX` 减法、20 位填充、非法拒绝）、typed genesis 字节与
  信封 JSON 精确形态的手推 fixture；
- vault 信封的篡改矩阵（翻转密文字节、陈旧 checksum、截断、未知字段、错误
  provider、错误信封版本）与 body-vs-key 版本绑定；
- 生命周期：create/update/no-op/delete/recreate、时间戳与 revision 新鲜度；封存
  的 body 不以明文落存储字节；信封的跨租户、跨版本重放失败；
- 竞争性质：N 个并发写者连续落地、每个版本号恰一次提交；相同 spec 的并发 PUT
  折叠成一个版本；不同 spec 竞争收敛到 last-writer-wins；
- compaction 恰好保留最新窗口且所有实体仍可读；
- head probe 行为（新鲜缓存不重解码、陈旧缓存刷新、窗口被
  裁后重新发现）。

live 套件（`crates/tarn-catalog/tests/s3_live.rs`）在真实 S3 兼容端点上运行同样
的不变量与裸 `If-None-Match` 互斥性。默认忽略：

```bash
TARN_TEST_S3_ENDPOINT=http://127.0.0.1:9000 \
TARN_TEST_S3_BUCKET=tarn-test \
TARN_TEST_S3_ACCESS_KEY=... \
TARN_TEST_S3_SECRET_KEY=... \
cargo test -p tarn-catalog --test s3_live -- --ignored --test-threads=1
```

测试已在 RustFS 1.0.4 上运行。决定性不变量：两个写者创建同一 key 恰有一个提交；
并发下链保持连续；recreate 的实体携带新 revision；`get` 返回的是一次提交的快照。
