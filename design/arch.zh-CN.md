# Tarn 代码架构

[English](arch.md)

本文定义仓库的 Rust 模块与 crate 边界。产品模型、HTTP API 和查询流程见 [MVP 设计文档](ch.md)。

## 1. 目标与当前范围

Tarn 使用少量粗粒度 crate 组成 Cargo workspace。crate 负责强制执行依赖和可见性边界，模块负责组织 crate 内部实现；产品架构图中的一个框不自动对应一个 crate。

**本次已经落地：**

- 根 `tarn` package 同时作为可执行程序和 workspace 根。
- `tarn-core` 持有与传输协议无关的领域类型。
- `tarn-catalog` 定义每租户版本链布局、快照结构（校验和信封、逐实体 revision）与原子创建的提交循环。
- `tarn-storage` 校验并解析 bucket 内的对象位置，并负责物理对象访问。
- 保留现有启动行为，包括 Clap、Tokio、tracing、配置测试和 `tarn.toml` 配置契约。

**后续落地：** 带条件写语义的 OpenDAL 对象存储（`tarn-storage/opendal.rs`）、在其之上实现版本链 Source/Mount 仓库（`tarn-catalog/repository.rs`，含 `head.rs` 与 `snapshot.rs`）、暴露 Source 与 Mount API 的 axum HTTP 服务（`src/transport/http/`）、针对 `If-Match` / `If-None-Match` 的真实 S3 兼容测试（RustFS），以及 Iceberg 元数据读取器（`tarn-format-iceberg`）：基于 `ram`/S3 对象存储读取表元数据、当前快照、manifest 和归一化的文件级统计信息。

**尚未实现：** 命名空间路由、检索执行和 Parquet 读取器。Iceberg 读取器只读元数据——不应用 delete 文件，只列出数据文件但不打开。下文的位置是扩展点，不代表现有能力。

## 2. 当前目录结构

```text
.
├── Cargo.toml                 # Workspace、根可执行程序、共享 package/lint 配置
├── Cargo.lock
├── crates/
│   ├── tarn-core/
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── source.rs      # SourceSpec、provider、脱敏凭证、SourceName
│   │       ├── mount.rs       # MountSpec、规范 MountPath、向量与缓存配置
│   │       ├── query.rs       # 查询、过滤 AST、比较操作、命中结果
│   │       └── schema.rs      # 与表格式无关的 schema 类型
│   ├── tarn-catalog/
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── layout.rs      # 租户/版本链 key 数学与严格 TenantId
│   │       ├── snapshot.rs    # 快照 schema、校验和信封、凭据封存
│   │       ├── head.rs        # head 发现与新鲜度 probe
│   │       └── repository.rs  # 提交循环、Source 与 Mount 仓库、init
│   ├── tarn-storage/
│   │   └── src/
│   │       ├── lib.rs
│   │       ├── location.rs    # 安全的 base_path + subpath + 对象 key 解析
│   │       └── opendal.rs     # 带条件写语义的 OpenDAL 存储
│   └── tarn-format-iceberg/
│       └── src/
│           ├── lib.rs
│           ├── error.rs       # ReaderError：TableNotFound / Corrupt / Unsupported / Store
│           ├── locator.rs     # 元数据 URI → 对象 key 解析、元数据发现
│           ├── reader.rs      # 元数据 → manifest list → manifest → 数据文件
│           └── stats.rs       # Iceberg schema/统计 → 格式无关词汇
├── design/
│   ├── en.md / ch.md          # 产品与 API 设计
│   ├── arch.md / arch.zh-CN.md
│   └── catalog.md / catalog.zh-CN.md
├── src/
│   ├── config.rs              # 启动配置加载和校验
│   ├── main.rs                # CLI、tracing、启动和依赖组装
│   └── transport/
│       └── http/              # axum 路由、Source handler、DTO 与错误映射
└── tarn.example.toml
```

根 package 同时作为 workspace 根和可执行程序，避免为了形式对称而把很小的入口搬进只有单个文件的 `crates/tarn`。将来可以移动入口，不影响领域 crate。

## 3. Crate 职责

### `tarn-core`

包含跨组件共享的小型稳定领域词汇。不得依赖其他 Tarn crate，也不得依赖 OpenDAL、对象存储 SDK、Arrow、Parquet、Iceberg、Axum 或 Tokio。

- 领域类型可以使用轻量的序列化和校验库。
- 规范的 `SourceName` 和 `MountPath` 防止非法标识符进入存储层。
- `Credentials` 和 `ProviderConfig` 使用脱敏的 `Debug` 实现；日志不得输出密钥。
- `MountPath` 必须有前导 `/`，不能有尾部 `/`、空段、`.` 或 `..`；前缀判断遵守路径段边界。
- 核心数据类型不自动等于 HTTP DTO 或带版本的持久化文档。

不要把此 crate 变成通用工具、所有错误类型或全部 trait 的集合。

### `tarn-catalog`

负责 Source 和 Mount 元数据持久化。对象存储是唯一权威数据源；内存路由与元数据缓存只是可丢弃的投影。

catalog 的状态是每租户一条版本链：

```text
_tarn/v1/catalog/tenants/<tenant>/versions/<u64::MAX - version:020>.json
```

每个版本对象都是该租户实体的完整 JSON 快照，外面包着 SHA-256 校验和信封。倒序命名
（Lance V2 风格）让升序 listing 的第一个 key 就是最新的版本。没有 tombstone：删除
= 从下一个快照中去掉实体。

`layout.rs` 负责 key 数学与严格的 `TenantId` 路径段。`snapshot.rs` 定义快照 schema
及其编解码（校验和、schema fail-closed、body 与 key 的版本绑定、把租户绑进关联
数据的凭据封存）。`head.rs` 负责 head 发现与两个 1 字节 GET 的新鲜度 probe。
`repository.rs` 实现提交循环——把可重放的意图施加到 head 上、原子创建下一个版本、
落地后断言 head、压缩链——以及 `Catalog` facade 与 Source/Mount 仓库；crate 自身
不携带存储 SDK 依赖。

每次变更都是施加一个意图后原子创建下一个版本（`if_not_exists` 风格）；输掉竞争的
写者 rebase 到赢家的快照上重试。提交者保留最新的八个版本并删除其余。删除即缺席，
因此早先 tombstone 模型的 delete/recreate 竞争不存在。历史和审计属于独立的
append-only 系统，不属于链。请求读一份快照（`Catalog::snapshot`），Mount 与其
Source 永远一致。

快照 schema、probe 协议、提交循环与后端合同见 [Catalog 设计](catalog.zh-CN.md)。

### `tarn-storage`

负责物理对象访问与 bucket 内位置，不理解逻辑 Mount 路由或查询语义。

- `StorageLocation` 从 `SourceSpec` 得到 bucket 和规范化 base path（`fs` 的 root 充当容器；`ram` 没有物理位置）。
- `ObjectLocation` 表示对象 key，始终使用 `/`，与宿主操作系统无关。
- 启动配置的 `base_path` 允许首尾 `/` 和冗余 `.` 段；Mount subpath 与对象 key 则采用严格规则，拒绝绝对路径、空段、歧义段、反斜杠、NUL 和 `..` 穿越。
- `opendal.rs` 承载带条件写语义的 OpenDAL 对象存储，满足 catalog 版本链的要求：S3 兼容后端使用服务端 `If-None-Match: *` / `If-Match` 条件写；`ram` 和 `fs` 在"每个 store 一个写者进程"的合同下用一个进程内锁串行化条件写（`fs` 是本地测试与体验后端；生产要求 S3 兼容的原子写与条件写）。存储暴露读改写链路所需的带 token `read`、纯读路径使用的 `read_plain` / 区间 `read_range` / 后缀 `read_suffix` 变体（任何 GET 之前都不发 stat），以及 `create_new`、`compare_and_swap`、`delete` 和 `list`。服务端条件失败会映射为 `StoreError::ConditionNotMatch`，让仓库的重试循环与后端无关。已注册 Source 的数据面 operator、连接复用与凭证生命周期放在这里或命名明确的子模块。
- 由调用方解析物理位置；查询层不得接收或处理 Source 凭证。

`OpenDAL` SDK 由此处率先引入，背后是真实、经过测试的条件写客户端；数据面读取客户端在实现后再加入。

### 根 `tarn` 可执行程序

负责进程相关事项：CLI 参数、TOML 加载、tracing、HTTP 传输和依赖组装。`config.rs` 可以复用 `SourceSpec` 作为 catalog 启动配置，但不得再次成为 Source 领域类型的所有者。

根 crate 同时承载 mount service（`src/service.rs`）：这是 Mount API 与未来 search 共用的组合层——catalog 记录、mount 引用的 Source、其背后的表格式读取器。Mount GET 观测到的表状态（snapshot、schema、stats）在此按需计算、不落盘；数据面 operator 按 Source 配置复用（`tarn-storage/store_cache.rs`）。该模块在路由落地时迁入 `tarn-namespace`。

HTTP 请求/响应类型放在 `src/transport/http/`，在边界转换到领域类型。启动错误、HTTP 状态映射与存储错误不混为一谈：handler 将 `RepoError` 映射到稳定分类（`NotFound`、`Conflict`、`InvalidInput`、`Unavailable`、`Internal`）。

## 4. 规划中的执行 crate

以下 crate 应与首个真实实现一同创建：

```text
crates/
├── tarn-namespace/           # Mount 服务、LPM 路由、可替换的路由快照
├── tarn-query/               # 规划、裁剪、扫描编排、Top-K、投影
└── tarn-format-parquet/      # Parquet 元数据与向量列读取
```

`tarn-format-iceberg` 已经实现：它把绝对元数据 URI 解析成 bucket 相对 key，发现当前元数据文档（取最高版本 `v{N}.metadata.json`，回退 `version-hint.text`），通过 `iceberg` crate 的 spec 层遍历快照 manifest（只使用其 Avro 解析——不使用其 scan 流水线和 `FileIO`），并把 schema 与文件级统计归一化成格式无关词汇。不应用 delete 文件，也不打开数据文件：扫描由查询流水线负责。

建议的内部模块：

```text
tarn-namespace/src/
├── router.rs                  # 最长前缀匹配
├── handle.rs                  # ResolvedMount / MountHandle
└── service.rs                 # Mount 校验与生命周期

tarn-query/src/
├── plan.rs                    # 逻辑/物理规划契约
├── prune.rs                   # 与表格式无关的文件裁剪
├── filter.rs                  # 过滤器编译与执行
├── scan.rs                    # 候选扫描与 I/O 调度
├── distance.rs                # Cosine/L2/IP 内核
├── topk.rs                    # 有界 Top-K 收集器
└── project.rs                 # 最终命中结果的延迟投影
```

在实现真实格式读取器前，不要冻结 `TableSnapshot`、`DataFile`、扫描 trait 或 Arrow 依赖。通用裁剪接口应消费归一化统计信息，Iceberg manifest 的解释留在 Iceberg 适配器中。

## 5. 依赖规则

依赖图必须保持无环：

```text
                         ┌──► tarn-storage ──► tarn-core
根 tarn / bootstrap ─────┼──► tarn-catalog ──► tarn-storage
                         ├──► tarn-namespace ─► tarn-core
                         ├──► tarn-query ─────► tarn-core
                         └──► tarn-format-* ──► tarn-core / tarn-storage
```

未来的格式适配器可以依赖 `tarn-storage` 访问对象，并向查询层提供规划/扫描接口。具体组装必须遵守一条底线：底层存储与格式代码不得依赖 HTTP 可执行程序或查询编排。

- `tarn-core` 不依赖其他内部 crate。
- `tarn-catalog` 依赖 `tarn-storage` 获取对象存储，不得直接引入 OpenDAL 或任何存储 SDK。
- Catalog、storage、namespace 和 format 代码不依赖 HTTP。
- 查询编排消费逻辑 Mount 与通用执行契约，不接触凭证或 HTTP 请求。
- trait 靠近消费方或所属抽象；不要为了解除循环而把所有 trait 放进 core。
- 在有替换或依赖倒置的实际收益前，优先使用具体类型，避免普遍使用 `Arc<dyn Trait>`。
- 跨 crate 导出属于内部 API。隐藏实现细节，模块内部共享使用 `pub(crate)`。

## 6. 一致性、缓存与错误

- Source 和 Mount 元数据写入必须经过 catalog，不存在第二个本地权威存储。
- 路由表、打开的文件元数据和 footer 都是可重建缓存，进程内状态不得悄悄变成权威状态。
- 卸载必须同时考虑 catalog 删除、缓存失效和已持有 Mount/快照的进行中查询；只删除路由树节点并不足够。
- 不建立容纳所有依赖错误的大而全错误枚举。组件内部保留具体错误，在服务边界映射为 `NotFound`、`AlreadyExists`、`Conflict`、`InvalidInput`、`Unavailable` 和 `Internal` 等稳定分类。
- 条件写入冲突不同于普通存储故障。通过错误 source 保留下层原因，同时不在日志泄漏凭证。

## 7. 何时新增或拆分 crate

满足以下至少一项时才新增 crate：

1. 已有真实实现和稳定职责，需要编译器强制可见性边界。
2. 需要隔离重量级依赖或有意义的 Cargo feature。
3. 存在其他使用方、二进制或测试套件，不应继承完整服务器依赖图。

只有内部模块接口稳定，且存在独立使用方或编译边界时才拆分 crate；不能仅因文件数量增加而拆。不要创建占位 crate、单 struct crate 或通用 `common` crate。

## 8. MVP 实施顺序

1. 实现单对象 catalog 记录与条件写，包括各后端（RustFS/MinIO/AWS）的验证与并发测试。
2. 实现 Source/Mount 服务，以及基于可重建快照的规范最长前缀路由。
3. 实现一种格式读取器，优先 Parquet，并用真实元数据验证执行契约。
4. 实现查询编排：裁剪、向量扫描、距离计算和有界 Top-K；通过正确性测试后增加延迟投影。
5. 在可执行程序中增加 HTTP DTO、路由和错误映射。
6. 通过格式边界接入 Iceberg，不复制通用查询流程。

每个阶段都保持 workspace 可构建；优先测试 owning crate 的公开契约，避免测试耦合私有目录结构。
