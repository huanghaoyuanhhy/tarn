# Tarn Search 执行设计

[English](search.md)

状态：扫描路径与第一版 ANN 查询链路均已实现（2026-11）。构建侧贯通采样、训练、
Map、Reduce、整代校验与 index meta 版本链发布；查询侧已落地规则 planner
（Scan/Ann）、有界 TIDX 范围读取、RaBitQ 候选生成、索引内 SQ8 refine 重打分、
scan_files 补扫
归并、请求级回退与 mode/ann HTTP 词汇。缓存接入、page-index 读取与自适应
探测仍是后续项（§13、§15）。基础 API 见 [MVP 设计](ch.md) §3.3/§4；crate 边界见
[架构文档](arch.zh-CN.md) §4。

## 1. 范围与问题形态

已存在的输入：

- `SearchQuery { vector, top_k, filter, columns }` 与 `Filter` AST
  （`tarn-core/query.rs`），以及 `SearchHit { id, score, fields }`。
- `MountSpec.vector_schema`（`VectorSchema { column, metric, dimension }`，
  metric = cosine 默认、l2、ip）与 `CachePolicy`（`tarn-core/mount.rs`）。
- `IcebergReader::current_snapshot` → `TableSnapshot { schema, data_files }`
  附带文件级 `FileStatistics`（min/max 边界、null 计数）—— 剪枝的原料。

查询有两种访问计划：`Scan` 与 `Ann`。现有**暴力向量扫描**负责精确查询和
正确性基线：统计剪枝、按需取列、向量化距离、有界 Top-K、最终 k 行延迟投影。
ANN 通过候选生成接入：全局选簇、读取 TIDX、RaBitQ 候选、索引内 SQ8 refine 重打分候选池，
再与同快照 `scan_files` 的扫描结果合并（§14）。补扫是 `Ann` 内部的覆盖处理，
不引入独立的 `Hybrid` 计划或查询模式。

首版支持无标量过滤的 ANN；索引缺少完整谓词执行能力时使用扫描。规则 planner
只根据请求、固定源快照和索引能力生成计划（§5），不估算访问路径成本，也没有
CBO、通用算子树或计划搜索。现有文件/row-group 统计剪枝继续保留。
默认模式为 `auto`，索引适用时自动使用 ANN；需要全局精确 Top-K 时显式指定
`exact`（§10）。

数据量说明了管线的优化优先级。一百万条 768 维 f32 向量约 2.9 GB 原始向量数据；
Parquet 对浮点负载压缩率很差（约 1.2–1.5×），所以对象存储上一次全量无过滤扫描是
数秒到数十秒的 I/O，kernel 再快也改变不了。本设计的所有内容服务于三个目标，按序：
取更少的字节（剪枝、列投影、延迟物化），让在途字节重叠起来（有界并行泵），让 CPU
侧自动向量化且对缓存友好从而永远不成为瓶颈。

## 2. 从 DuckDB 拿什么 —— 不拿什么

| DuckDB 概念 | Tarn 决策 |
| --- | --- |
| 向量化引擎：固定尺寸 `Vector` 组成的 `DataChunk`（2048） | `RowBatch`：一个 row group 切片 —— 向量列为扁平 `f32` 值 + 每行偏移，过滤列为类型化数组 |
| 过滤后的 selection vector | 每批行掩码（`u64` bitset），AND/OR/NOT 按位组合，先于距离 kernel 压缩成 selection |
| Morsel 驱动并行（管线内数据并行） | 每文件一个 async 任务顺序走 row group；row group 内按固定行数切片（"morsel"）；并发由任务数与在途字节数约束 |
| 管线与管线中断型 sink | 每个 morsel 一条迷你管线：取数 → 过滤 → 距离 → 沉入本地有界 Top-K 堆；最后全局归并 |
| Top-N 阈值收紧 | 堆内阈值削减堆操作；跨任务共享原子阈值是后续实测项（它省不掉距离计算，§8） |
| Zone map（row group min/max） | 两级共用一个求值器：Iceberg manifest 边界（文件级、JSON 类型）与 Parquet footer min/max（row-group 级、类型化）；page index 是未来的第三级 |
| 延迟物化 | 负载列与命中 id 只为最终 k 行取（§9） |
| 基线 SIMD、无运行时分派（自动向量化；速度来自执行模型） | 距离 kernel 是多累加器分块循环 —— 无 `unsafe`、无 `target_feature`、无 nightly（§7） |

有意**不**拿：拉取式 volcano 循环（延迟主导的对象存储需要的是带扇出的 async 推泵，
不是同步拉取链）、通用表达式引擎（`Filter` AST 就是全部语法）、join/聚合/spill
（Top-K 受 k 约束、极小）、代码生成。一个引擎、一种查询形态 —— 做扎实。

## 3. Crate 划分与依赖规则

```text
tarn-core        查询、schema、源文件、Mount 等领域词汇
tarn-index       共享 IndexMeta/绑定、训练预处理/选簇、RaBitQ、TIDX codec/校验
tarn-query       绑定、规则规划、Scan/Ann 执行、SQ8 refine 重打分、Top-K、投影与回退
                 └─ 依赖：tarn-core、tarn-index；不依赖 tarn-index-build
tarn-format-parquet
                 扫描、标量投影
                 └─ 依赖：tarn-query、tarn-storage、tarn-core
tarn-storage     ObjectStore 范围读、缓存与 I/O 计量接缝
tarn-format-iceberg  源表快照、schema、文件和删除可见性
root crate       SearchService、源/索引存储适配、已发布 meta 读取及 HTTP
```

依赖方向遵循架构文档的规则：格式适配器"暴露面向查询的规划/扫描接口"——执行契约
（`RowBatch`、扫描接缝）归消费者 `tarn-query` 所有，Parquet 适配器去实现它。分派是
静态的 —— 执行器对接缝泛型 —— 不引入 `dyn`/`async-trait`，遵守架构文档"避免泛滥的
`Arc<dyn Trait>`"。组合关系（哪种 mount 用哪个扫描器）留在 root crate，直到
`tarn-namespace` 落地。

新增索引读取接缝也由 `tarn-query` 定义，root 提供持有索引存储句柄的静态适配器，
用 `tarn-index` 的纯解析器实现范围读取。查询和构建共同消费 `tarn-index` 中的
发布词汇与算法，不从 `tarn-index-build` 导入计划、任务或恢复记录。当前构建中的
normalization、rotation 和选簇数值规则应下移为共享实现，避免查询复制另一套算法。

两点值得明说的推论：

- `FileStatistics` 与 `DataFileInfo` 是 `tarn-core` 中供规划消费的格式中立词汇。
  `TableSnapshot` 留在 `tarn-format-iceberg` 承载 Iceberg 语义；查询接收已解析的
  schema、文件、position deletes 和绑定身份，不自己解释表元数据。
- 执行器永远接触不到凭证：view 携带 `ObjectStoreCache` 为已解析 Source 构建的
  `ObjectStore`（§4.1）。

## 4. 请求作用域 view 与两层 reader 接缝

search 落在两层职责清晰的 reader 之上。这就是本设计的"reader 抽象"：元数据 reader
决定*哪些文件可见*，数据 reader 决定*字节如何变成类型化的行*。两者之间还有一个
塑造它们形态的契约：请求作用域 view。

### 4.1 请求作用域 view（`ResolvedMount`）

一个请求在入口处对 mount 恰好解析一次：catalog mount 记录 → Source 记录 → 格式
reader → 快照。产物是一个自包含的 view。索引接入需要保留当前查询 view 尚未保留的
Mount 路径、两个 revision、源/表身份及 metadata location；下列类型为概念形态，
`SourceIdentity`/`TableIdentity` 的表达与发布 binding 共用，不用单独一个 snapshot ID
代替表身份：

```rust
/// 每请求解析一次；此后不可变；随请求生灭。
pub struct ResolvedMount {
    pub spec: MountSpec,           // 解析时克隆：向量列、metric、id 列
    pub mount_path: MountPath,
    pub mount_revision: String,   // 待新增：解析得到的 Mount 记录 revision
    pub source_revision: String,  // 待新增：解析得到的 Source 记录 revision
    pub source_identity: SourceIdentity,
    pub table_identity: TableIdentity,
    pub metadata_location: String,
    pub snapshot_id: Option<i64>,
    pub schema: Schema,
    pub files: Vec<DataFileInfo>,  // 该快照的存活数据文件 + 统计
    pub position_deletes: Vec<DeleteFileInfo>,
    pub store: ObjectStore,        // 已解析 Source 的数据平面 operator
}
```

解析必须新鲜确认当前 Mount 和 Source 记录，不能让过期 catalog 缓存掩盖 revision
变化。请求的 mount 路径、`spec.source` 与这两个 revision 共同标识索引绑定必须
匹配的配置（§14）。这是请求内的记录副本，无需 Source/Mount MVCC 或历史记录。
Revision 描述配置，不能代替快照、schema 或物理文件身份验证。

`auto` 请求在绑定成功后，由组合层读取并固定一份 published index meta（§14.1）；
`exact` 不读取索引。索引位于 Tarn 自有存储，源 Parquet 位于 Source 的存储，两者
分别提供固定的读取句柄。纯 planner 只消费这些读取结果，不自己访问存储或 catalog。

它的生命周期属于请求，并由此推出两条性质。

**对整个请求不可变。** view 持有的是克隆来的纯数据 —— 一份 spec、一份 schema、
一份已解析的文件列表。它背后的 Iceberg 快照是不可变的（writer 提交新快照，但从不
改动已解析快照引用的文件），view 手里的 `ObjectStore` 句柄也保证即便 Source 被重
注册、`ObjectStoreCache` 在请求中途逐出旧条目，operator 依然存活。因此并发的
unmount、Source 更新、表提交都改变不了在途请求读到的东西 —— 与 Mount DELETE
文档化的契约一致（"已解析 mount 的查询可以带着内存中的映射跑完"）。唯一残余的
暴露面在 Tarn 控制之外：外部引擎做过期清理时可能删掉正被读取的数据文件；
Iceberg 的 min-snapshot-age 是湖侧的守护。

**执行过程绝不二次解析。** 从 view 开始，任何代码路径都不再触碰 catalog、Source
记录或 `ObjectStoreCache`：reader 经 `view.store` 打开文件，规划消费 `view.files` 与
`view.schema`，Top-K/投影阶段看不到别的。这让执行器在没有 catalog 的情况下可测，
也是索引执行复用的接缝（§14）。索引 reader 只使用已经固定的 generation 及其
不可变对象引用；发生回退也不重新解析源快照或读取 current meta。

所有解析失败 —— 请求级（mount 不存在、catalog 存储故障）与观测态（Source 缺失、
表缺失、向量列非法、元数据损坏、存储不可达）—— 都在构造时浮出。此后执行只会因
扫描/存储错误失败（§10）。

view 是元数据量级（上千个文件也只有 KB 级），所以每请求解析、不做缓存是可行的；
`CachePolicy` TTL 缓存（§15）是与 Mount GET 共享的延迟优化，快照是现读还是缓存
命中，契约不变。快照元数据缓存与配置解析分开：依据新鲜解析的 revision 选择相应
缓存项，不能复用其他配置 revision 的快照 view。

### 4.2 元数据 reader（已有）

`IcebergReader::current_snapshot` 已经产出 schema、当前快照的存活数据文件及其统计；
view 构造（§4.1）恰好就是这一次调用加上背后的 Source/store 解析。裸 `parquet`
Mount 以后通过列 key + 读 footer 产出同样的 `Vec<DataFileInfo>` —— 扫描层永远
不知道 view 的文件列表是谁产的。

### 4.3 数据 reader（`tarn-format-parquet`）

只有一个具体 reader，因为被扫描的文件一律是 Parquet，与表格式无关（Iceberg 的数据
文件就是 Parquet；`milvus_backup` 也写 Parquet）。reader 经 view 的 `ObjectStore`
（§4.1）打开，不携带任何其他上下文。契约：

```rust
/// 元数据趟：footer → row-group 布局、每列 chunk 的
/// 字节区间（offset/len）与用于 row-group 剪枝的类型化 min/max。
pub fn metadata(&mut self) -> Result<FileLayout, ScanError>;

/// 扫描趟：一个 row-group 切片作为 RowBatch —— 向量字段加上计划解析出的过滤字段。
/// 字典编码还原为普通值；可空性显式表达。
pub fn scan_batch(&mut self, row_group: usize, rows: Range<usize>,
                  columns: &ScanColumns) -> impl Future<Output = Result<RowBatch, ScanError>>;

/// 投影趟：k 个存活行在 id 与负载字段上的值。
pub fn fetch_rows(&mut self, row_group: usize, rows: &[usize],
                  fields: &[Field]) -> impl Future<Output = Result<ProjectionBatch, ScanError>>;
```

（确切的 async trait 形态 —— 泛型执行器上的 AFIT —— 实现时定夺；接缝保持静态分派。）

**按字段 ID 投影。** 读取契约的列身份是领域 `Field`（`tarn-core`）携带的稳定字段
ID：计划把查询里的名字对快照 schema 解析，之后扫描器收到的每个请求 —— 过滤字段、
向量字段、投影 —— 都带着自己的 ID、当前名字、类型与可空性。这就是 Iceberg 的投影
规则：字段 ID 在字段加入时分配且永不复用，文件按 footer 里内嵌的 ID 解析列。重命名
在旧名字时代写下的文件里保持身份；删除后同名新增的字段拿到新 ID，旧文件答不出来 ——
字段可空时整列返回 null（required 字段则让扫描失败，因为带默认值的加列尚不支持）。
manifest 与 footer 统计全程按字段 ID 键控。schema 未内嵌 ID 的文件一律拒绝，而不做
按名字的兜底。唯一的例外是 position-delete 文件：它的两列 schema 由 Iceberg 规范按
名字固定，不存在演进问题。

要紧的实现注记：

- **字节区间读，而非流式。** footer = 对象末尾 1KB；column chunk 用
  `ObjectStore::read_range` GET 取回，以内存 `Bytes` 交给 `parquet` crate
  （`ChunkReader` 为 `Bytes` 实现过），由它解码页、字典/RLE 与 levels。MVP 不引入
  Arrow：管线只需要两种列形态 —— `list<float32>` 与标量过滤/投影类型 —— 且
  `RowBatch` 是自有词汇。逃生舱：若标量类型或 list 处理复杂度增长，再考虑该 crate
  的 `arrow` feature 解码。
- **`list<float32>` 解码**走标准三层 LIST 结构（def/rep levels）：`rep == 0` 划分行
  边界，definition level 标记 null 向量（该行不参与打分）与 null 元素。旧式两层
  LIST 以 `Unsupported` 拒绝。
- **Page index（offset index）存在时提供子 chunk 粒度：**只取覆盖目标行区间的页
  （§6），过滤后跳过全空的向量页。这是后续优化，当前实现读取整个 column chunk。
  缺 index 时使用 chunk 粒度；正确性从不依赖它。ANN 不再回表取向量：候选在索引内
  用捕获的 SQ8 refine 块重打分（§14.5）。

### 4.4 `RowBatch` —— Vector 的对应物

```rust
pub struct RowBatch {
    pub rows: Range<usize>,                // 文件内行号（内存下标）
    pub vector: VectorColumn,              // values: Vec<f32>（扁平）、每行 offsets、validity
    pub scalars: Vec<ScalarColumn>,        // slot n == ScanColumns.scalars[n]
}
pub struct Selection(pub Vec<usize>);      // 由行掩码压缩而来
```

`CompiledFilter` 叶子通过这些稠密的 plan-local slot 寻址标量列。`SearchPlan.filter_fields`
把 slot 映射回稳定字段 ID，供文件解析与统计剪枝使用。每个扫描器都按
`ScanColumns.scalars` 的请求顺序产出标量列，包括为缺失 nullable 字段合成的全空列；
绝不按字段 ID 排序。

行号、元素偏移与 selection 一律用 `usize`：batch 受内存约束，扫描词汇就用内存下标
类型；只有对象存储的偏移与字节大小保持 `u64`。Parquet 的 `i64` 元数据计数在扫描器
边界一次性转换，负数表示元数据损坏。

每个标量列是一个 typed values buffer 加独立的 validity
（`enum Validity { AllValid, AllNull, Bits(Vec<u64>) }`）：过滤热路径直接比较原始值，
没有逐行的 `Option` 解包；null 槽保存元素默认值（可读、无意义）；全有效或全空的列
完全跳过 bitmap。字符串集中存放于一个 UTF-8 arena，用 `u32` offsets 寻址，null 行
是零长度 span —— 区分 null 与 `""` 的是 validity 而非 arena。解码器直接产出该布局
（required 与无 null 的数值 chunk 整体接管已解码 buffer；字符串边解码边追加进 arena），
row group 切片在原 buffer 上就地裁剪。

过滤求值保持编译树的形状，逐批遍历；叶子是 typed 内核，对（列类型、literal 类型、
操作符）一次性分派，每个 64 值 chunk 一遍原始值比较，把命中位打包成与行掩码相同的
`u64` word 布局。validity（浮点列再加 NaN 掩码）随后按 word 组合，null 从不进入
比较循环。AND/OR/NOT 原地组合一对 (TRUE, FALSE) 掩码 —— AND 为 TRUE 求交 / FALSE
求并，OR 相反，NOT 是交换；UNKNOWN 即两者并集的补集 —— 最终掩码只保留 TRUE 行，
再压缩成 `Selection`，驱动 kernel 收集选中行的向量切片。缺失值必须显式使用
`is_null` / `is_not_null` 谓词，它们直接读 validity。

## 5. 规则规划

规划分为查询绑定与访问路径选择。当前 `plan.rs` 的 `SearchPlan` 主要承担前者；
下文把它概念上称为 `BoundQuery`，由新的 `SearchPlan` 组合绑定结果和访问路径。
这里的类型是待实现接口，不要求为了命名先做独立重构。

```text
SearchQuery + 固定源快照 → bind → BoundQuery
BoundQuery + 索引可用性检查结果 → choose_access → SearchPlan
```

绑定先于索引读取和数据扫描；读取 schema 所需的源元数据已经在解析阶段完成。
不能因为无索引、过滤不支持或零行输入而跳过请求校验。绑定失败是请求错误（400）：

- **schema 检查：**`filter` 的每个字段与 `columns` 的每项都必须命名快照 schema 中的
  字段；每个比较的 literal 必须能强转到该字段的 `DataType`（JSON 数值按类型 →
  i64/f64；`null` literal 拒收）。`is_null` / `is_not_null` 不带值，也支持 list 字段。
  向量列在 mount 观测时已验证为 `list<float32>`。解析出的字段在计划里按稳定字段 ID
  传递（§4.3）—— 名字面向 API，ID 面向文件。
- **id 列**解析（§9）。
- **维度检查**：查询长度在解析期即与 mount 声明的 `vector_schema.dimension`
  比对，先于任何表元数据读取（§4.1）；扫描期再对每个解码行检查同一声明（Iceberg
  的 `list<float32>` 不携带长度）。查询长度不符返回 400；源行维度错误沿用现有
  扫描错误语义，本设计不另改源数据错误分类。

`BoundQuery` 持有查询向量、metric、Top-K、完整类型化谓词、字段 ID、id 和投影。
文件剪枝在绑定后对被计划扫描的文件执行；row-group 剪枝在执行时取得 footer 后执行。
两者是语义允许的跳过规则，不需要选择性估算或成本模型。

### 5.1 边界求值器（一个求值器，两种粒度）

每个谓词在文件/row-group 的值域上保守推导“可能为 TRUE / FALSE / UNKNOWN”，依据
min/max 边界与 null 计数；`AND`/`OR` 组合这些可能性，`NOT` 交换 TRUE/FALSE 并保留
UNKNOWN。缺失或词汇表外的统计保留全部可能性。只有不可能包含 TRUE 行的块才剪枝；
公共结果仅为 `Prune` / `Scan`，不会把 SQL 真值交给调用方取反。Null 计数为
`is_null` / `is_not_null` 提供精确剪枝；全 null 块不能满足普通比较，即使在 `NOT`
下也一样，因为 SQL UNKNOWN 不会变成 TRUE。
这就是 DuckDB 的 zone-map 逻辑用到 manifest 统计上，也正是 `FileStatistics` 用 JSON
类型的原因：同一个求值器经一个小 trait 即可跑在类型化的 footer min/max 上。

### 5.2 访问计划

```rust
// 概念类型：FileRef 引用固定源快照中的文件，保留原始 file_idx。
struct SearchPlan {
    bound: BoundQuery,
    access: AccessPlan,
    reason: PlanReason,
}

enum AccessPlan {
    Scan { files: Vec<FileRef> },
    Ann {
        index: ValidatedIndex,
        nprobe: usize,
        candidate_limit: usize,
        scan_files: Vec<FileRef>,
    },
}
```

`ValidatedIndex` 表示固定 published meta 的结构、配置绑定和整代覆盖已通过检查，
不是所有 training/segment/Chunk 字节都已读取。不可变产物仍须在消费时校验。
Planner 输入是组合层给出的 absent/unusable/validated 索引状态，无存储 I/O。
全局选簇、目录展开及 Chunk 调度在执行阶段完成，不要求计划预先列出全部字节范围。

`Scan.files` 通常为整个固定快照的文件；只有经过验证的零索引行代，才可直接只扫描
其 `scan_files`。ANN 中的 `scan_files` 表示同快照未索引文件的精确补扫，不是额外的
`Hybrid` 分支，也不是“旧快照索引加新文件”。扫描、重打分后的 Top-K 和投影共用实现。

### 5.3 决策顺序与首版边界

省略 `mode` 按 `auto` 处理，再应用以下规则。

| 顺序 | 条件 | 结果 |
| --- | --- | --- |
| 1 | 请求绑定或参数校验失败 | 请求错误，不尝试索引或扫描 |
| 2 | `mode = exact` | `Scan`；不读取索引 meta |
| 3 | meta 缺失、不可读、不合法、版本不支持，或绑定/快照/schema/覆盖不匹配 | `Scan` 全固定快照，记录原因 |
| 4 | 有效发布代的 indexed row 总数为零 | `Scan(scan_files)`；不加载 training/segments，仍执行请求谓词 |
| 5 | 非空索引缺少完整谓词执行能力 | `Scan` 全固定快照；首版带 filter 的查询走此分支 |
| 6 | 查询无法按索引数值契约预处理，例如 cosine 零范数 | `Scan` 全固定快照 |
| 7 | 其余条件满足 | `Ann`，按固定参数执行索引和声明的补扫 |

规则只回答“能否使用”，不回答“哪个更便宜”。小表、较大的 `nprobe` 或较多补扫
文件都不会触发猜测性的成本切换。缓存命中率也不影响计划合法性。首版没有 CBO、
通用算子树、优化规则搜索或自动扩大探测；性能计数用于评测和后续决策。
源解析错误不能降级成缺少索引；取消、deadline 或请求资源限制也不是索引不可用
的替代表示。执行中的索引失败由 §14.6 的回退状态转换处理。

## 6. 执行：morsel 泵

```text
             ┌─ 每文件任务（有界：min(文件数, max_tasks)）──────────────────┐
 ScanPlan ──►│ 对每个 row group（footer 剪枝后）：                            │
             │   取过滤列 chunk（区间读）                                    │
             │   对每个行区间切片（约 8k 行）作为 morsel：                    │
             │     求值 filter → 掩码 → selection                            │
             │     取该切片的向量页（跳过全空页）                            │
             │     对选中行跑对应 metric 的距离 kernel                       │
             │     本地 Top-K 堆（有界、过阈值检查）                         │
             └───────────────────────────────────────────────────────────────┘
 全局归并各任务堆 → k 个定位器 (file, row_group, row)
 延迟投影（§9）→ hits
```

- **并发模型：**DuckDB 把 morsel 调度给固定线程池；Tarn 的稀缺资源是对象存储延迟，
  所以泵是 async 的：每文件一个任务（文件内顺序走 row group —— footer 局部性、无
  seek），文件间并行，受任务数上限与进程级在途字节信号量（默认 64 MiB）约束，N 个
  并发查询不会耗尽内存。文件倾斜（单个超大文件）MVP 阶段接受；宽 row group 的
  page-index 子分片是后续项。
- **先过滤后取数：**过滤列很窄；向量列约 D×4 B/行。先读过滤列、只为掩码非空的切片
  取向量页，是过滤选择性强时最大的 I/O 杠杆。没有 page index 时向量 chunk 整体取回
  —— 仍正确，只是粒度粗。
- **计算位置：**每 morsel 的 kernel 约 1–10 ms；先在 async 任务内联执行。若并发查询
  下尾延迟显形，再把 kernel+堆一段挪到 `spawn_blocking`（或 rayon），接缝不变 ——
  morsel 自包含，改动是局部的。
- **失败语义：**任一文件失败即整查询失败（MVP 不做部分结果）。取消 = 丢弃泵（客户端
  断连、超时）；在途区间读随任务丢弃。

门面把各阶段串起来，是传输层唯一看到的类型：

```rust
pub struct SearchExecutor<S: FileScannerFactory> { /* 扫描器工厂、限额 */ }
impl SearchExecutor<_> {
    pub async fn search(&self, mount: &ResolvedMount, query: SearchQuery)
        -> Result<SearchResponse, SearchError>;
}
// SearchResponse { took_ms, returned_hits, hits: Vec<SearchHit> }
```

## 7. 距离 kernel

一条内部约定：**堆看到的分数永远高者更优** —— cosine 相似度与内积原样，L2 取负的
平方距离。响应报告各 metric 的原生分数（L2 = 平方距离，低者更优）；排序语义属于
metric，不属于引擎。

- **每个 metric 一个 kernel。**L2 用直差 `Σ(q−v)²`（每元素 3 次浮点，无抵消）；
  内积只算点积（每元素 2 次）；cosine 是唯一还需要 `Σv²` 的 metric，因此保留
  dot + 平方范数的融合趟，`Σq²` 每查询算一次。L2 **刻意不用**展开式
  `Σq² + Σv² − 2·dot`：它用 O(|v|²) 量级的项相减得到 O(|q−v|²) 的结果，向量接近时
  f32 会丢掉全部有效数字（近重复向量实测：相对误差最高 ~2.8×、1–4% 出现负距离、
  最多 19% 直接塌成 0）。零范数行 cosine 记 0 分；NaN 处理沿用 manifest 统计的
  先例（丢弃而非传播）。
- **按 row group 分派 metric，而不是按行。**执行器每个 row group 只 match 一次
  metric，然后调用泛型打分循环，于是每个 metric 得到自己单态化的循环、kernel 内联
  其中；热路径上不再有 metric 分支。
- **无分派的自动向量化。**单输出 kernel 采用 `as_chunks::<8>()` 配内层固定循环更新
  `[f32; 8]` 累加数组；cosine 保留 4 累加器切片形态，因为向量化器只会把这种双输出
  循环打包成 4 lane，8-lane 变体会被标量化。两个实测过的坑决定了这些形状（在 AMD
  Zen 2 本地微基准测试中实测）：浮点归约永不自动向量化（精确 FP 语义禁止
  重结合，`iter().zip().map().sum()` 保持标量）；手写 `while i + 8 <= n` 展开同样不
  向量化（逐元素边界检查会存活并阻断向量化器）。同一组测量也印证了 DuckDB 立场：
  **形状胜过宽度**。768 维下单输出 kernel 达到 75 ns/行（L2）与 83 ns/行（dot），
  即每核 ~18–22 GB/s 的流式吞吐；融合的 cosine kernel 因两个输出共用一条 4-lane 链
  而受延迟约束，143 ns/行（~10–12 GB/s），`target-cpu=native`（Zen 2 的 AVX2，
  256-bit 指令解码为两个 128-bit µop）只多 ~13%。`unsafe`/`target_feature`/nightly
  不进工作区（`unsafe_code = forbid`）。若日后剖析需要更多，显式 `f32::mul_add`
  可解锁 FMA（这类 CPU 带 `+fma`），`pulp` 式运行时分派是 kernel 内部的孤立改动。
- **复杂度：**O(选中行数 × D) 浮点。768 维下单输出 kernel 已在每核流式上限，融合
  cosine kernel 则是计算受限 —— 所以杠杆是按 metric 分核，而不是更宽的向量。按 §1
  的 I/O 数字，MVP 规模下 kernel 仍很少成为瓶颈；过滤查询按比例更便宜，因为只有
  选中行到达 kernel。

## 8. Top-K

- 每文件任务持有容量 `top_k` 的有界小顶堆，元素
  `(internal_score, file_idx, row_idx)`；堆满后最差元素即本地阈值 —— 劣于阈值的
  候选不入堆。以 `(file_idx, row_idx)` 做确定性 tie-break，同一查询结果稳定。
- 全局结果归并各任务堆：至多 `文件数 × top_k` 条，微不足道。
- **共享**的跨任务原子阈值（DuckDB 式 Top-N 收紧）只能减少堆操作 —— 距离计算照跑
  —— 所以是实测后的后续项，不进 MVP。

## 9. 延迟投影与命中 id

- 堆里只有定位器，没有负载。归并后，投影趟只为最终至多 k 行取 id 与请求的 `columns`
  （`fetch_rows`，重读该 row group 的列 chunk；未来用 page index 精确定位）。同时
  也是过滤列的投影列选择重读而非保留 —— 保留会把泵的内存与投影宽度耦合，MVP 无益。
- **命中 id：**`MountSpec.id_column` 可选，存在时必须命名一个 String 字段。
  默认选 schema 首个 non-nullable `String` 字段；不存在则用定位器
  `"{file}#{row}"`。扫描与 ANN 复用这一选择和投影行为。

## 10. HTTP 表面与错误映射

处理器：经 `MountService::resolve_search` 固定源 view，绑定请求，按模式检查索引，
选择访问计划，执行并映射。接口仍为 `POST /v1/search/{*path}`。

新增请求字段如下，当前代码尚未提供：

| 字段 | 契约 |
| --- | --- |
| `mode` | `auto`（省略时默认）或 `exact`；需要全局精确 Top-K 时显式指定 `exact` |
| `ann.nprobe` | 可选正整数；全局探测簇预算，使用有效非空索引时取 `min(请求值或服务默认值, K)` |
| `ann.candidate_limit` | 可选正整数；每个参与 segment 的候选上限 `R >= top_k` |

`ann` 对象允许用于显式或默认的 `auto`，省略 `mode` 时也可提供；显式 `exact`
携带该对象返回 400。ANN 参数为零、`R < top_k` 或超出服务参数上限也返回 400，
即使本次没有可用索引。省略的参数由有界服务策略补齐，
默认候选预算必须至少为 `top_k`；无法满足资源上限时返回明确错误，不能偷偷缩小 R。
默认数值与资源配置位置仍待评测，格式不固定候选倍数。

`auto` 允许近似召回及回退，第一版不增加严格 `ann` 模式。ANN 返回的分数是对
候选 SQ8 重建向量 `x̂ = c + s·q8` 的精确 metric（§14.5）——排名噪声只有
‖x̂ − x‖ 的估计，不是对源向量的精确 f32 距离；补扫命中保留扫描路径的精确分数。
召回仍是近似的，`nprobe = K` 加量化候选截断也不等于全局精确 Top-K。
固定探测得到不足 k 条候选时，允许返回少于 k 条，不暗中扩大探测或触发补足全扫。

请求级失败沿用既有类别：

| 失败 | 类别 | HTTP |
| --- | --- | --- |
| mount 路径不在 catalog | `NotFound` | 404 |
| Iceberg mount 下没有表元数据（`auto` 且尚无表） | `NotFound` | 404 |
| 维度不匹配、未知过滤字段/列、坏 literal/AST、非法模式或参数 | `InvalidInput` | 400 |
| Source 已删除；对象存储不可达 | `Unavailable` | 503 |
| 观测时向量列非法、元数据损坏或不支持 | `Internal` | 500 |

一处与 Mount GET 状态语义决策的有意分歧：Mount GET 对观测到的表故障返回 200 +
`status.phase`，因为检视就是它的目的；**search 则让请求失败**，因为对 search 客户端
而言，空的 200 与"无命中"无法区分，会污染召回指标。错误体保持 `{"error", "message"}`
形态。索引故障在 `auto` 下按 §14.6 回退；源数据故障继续使用上表的错误行为。

## 11. 可观测性

每查询一个 `tracing` span 带计数：`files_total/files_scanned`、
`row_groups_scanned`、`rows_scanned/rows_selected`、阶段耗时
（plan/scan/merge/project）。按架构文档，任何每请求缓存状态都不是权威态 ——
只做计数。

响应携带本次请求的工作量与 I/O 统计，用于解释计划和评测，不要求实现 CBO：
`counters`（上面的剪枝与扫描工作量）和 `io` —— 请求对其 Source 发起的对象读。
计量器位于存储适配层边界（`ObjectStore::with_meter`）：每请求一个计量器，同时
覆盖解析阶段的表元数据读取和扫描阶段的数据读取；catalog 记录读取是每请求的固定
开销，不计量。`io` 区分整对象 GET（`object_gets`）与字节范围 GET
（`range_gets`），并携带返回的 `bytes_read`。不发起任何 HEAD：纯读路径直接整
对象 GET，Parquet footer 探测用后缀 range。请求计数覆盖所有已发起的请求（对象
缺失也要一次往返），字节数只累计实际返回的数据。响应同时带 `took_ms`。

ANN 接入新增如下观测项；具体 DTO 分组随实现落地，含义在此固定：

- 请求模式与最终 `execution = scan | ann`，计划/回退原因、固定 snapshot、使用的
  generation；失败的 ANN 尝试另记录 generation，不能把回退标成 ANN 成功。
  有效零行代可能帮助生成 `Scan(scan_files)`，这时也记录用于覆盖证明的 generation。
- 实际 `nprobe`、每 segment 候选上限、已探测簇/segments/Chunks、评分行数、保留
  候选数、refine 重打分行数及涉及的 row groups、补扫文件数。
- 源数据与索引读取分开计量，保留总 I/O；索引的 meta/training/目录/Chunk/refine
  读取可按阶段细分，缓存记录命中/未命中。两个存储句柄分别绑定本请求
  meter，不能因索引和 catalog 共用 backend 就漏算索引读取。
- 绑定/规划、training 与选簇、索引读取/评分、refine 重打分、补扫、归并、投影耗时。
  总耗时和 I/O 包括最终被放弃的 ANN 工作，回退不重置计数、deadline 或资源预算。

## 12. 测试

- **kernel oracle：**每个 kernel 对拍朴素标量参考实现（保序求和），容差比较。
- **管线 oracle：**测试内暴力参考执行器（单线程、无剪枝、无延迟物化）与真实引擎在
  随机 fixture 上对拍 —— "过滤后 Top-K 等于暴力 Top-K"这一性质就是正确性契约。
- **fixture：**dev-deps 用 `parquet` crate 的 writer 写 Parquet（字典/RLE 变体、
  null、page index 开关），经既有 `ram`/fs store fixture 播种。
- **在线套件：**RustFS/S3 条件写套件获得区间读姊妹篇（字节区间正确性、page index
  在场），因为 `read_range` 开始承重。

ANN 验收把正确性与召回质量分开：

- **Planner 表驱动测试：**覆盖 §5.3 的分支；省略 mode 与显式 auto 行为相同，
  均可携带 ann 参数并在条件满足时使用索引；无索引、零行索引和不支持谓词也必须
  拒绝非法查询；显式 exact 不读取索引；绑定失效不能信任旧覆盖；有效零行代只扫描
  声明的补扫文件。改变统计或缓存状态不会引入未声明的成本决策。
- **身份和评分：**三个 metric 共用预处理规则；跨 segment 的相同源文件、局部
  file ID 冲突、跨 row-group locator、并列分数和 position deletes 正确；与扫描
  oracle 对拍命中的 id 集合和最终投影——ANN 返回分数是 SQ8 重建估计，不比较
  精确分值。NULL、零范数和不支持向量沿用源路径语义。
- **覆盖和回退：**indexed/scan 集合不交且覆盖快照，零行代、空簇、空分区、全补扫
  都有 fixture；索引对象缺失、截断、CRC/身份错误、版本不支持、快照/revision
  变化不漏行、不重复。执行中失败须丢弃补扫的已完成结果；源故障/超时/取消不重扫。
- **确定性和边界：**异步完成次序与 Chunk 切分不影响固定候选策略；`R >= k`、
  有效 nprobe、资源上限和不足 k 条结果都有验证。全簇探测且预算能保留所有索引行的
  小 fixture 的命中 id 集合应与 exact 相同；候选截断时不宣称这一性质。
- **召回与性能：**固定数据集及独立查询，以 exact 为 oracle 测 recall@k，扫描
  nprobe/R 组合，报告冷/热缓存延迟、吞吐、请求数、重打分行数/row groups 和资源
  峰值。每 segment 与全局候选预算如作比较，使用相同重打分行数，单列布局
  影响；索引回退次数必须可见，不能混入 ANN 成功样本。

## 13. 实施顺序

原扫描路径的交付顺序如下，基础链路已经实现；page-index 等优化仍以实际能力为准：

1. `tarn-storage`：`read_range`（+ 测试）。
2. `tarn-core`：迁移 `FileStatistics`/`DataFileInfo`；`MountSpec.id_column`。
3. `tarn-format-parquet`：footer/`FileLayout`、chunk 读取、`list<f32>` + 标量解码为
   `RowBatch`（批次类型先落 `tarn-query`）。
4. `tarn-query`：filter/plan/prune + 单文件单线程扫描 → Top-K，对拍 oracle。
5. `tarn-query`：泵（多文件、有界）、归并、投影、门面。
6. Root：`SearchService`、路由、DTO、错误映射、测试。
7. 性能后续项，逐项实测：page-index 子区间与空页跳过、row-group 分片、共享阈值、
   kernel 调优。

ANN 按以下顺序落地，每一步保持扫描路径可用：

1. 冻结共享 `IndexMeta`、绑定/覆盖及发布契约；把构建和查询共用的预处理/旋转/
   选簇内核放入 `tarn-index`。构建整代校验与版本链发布是在线入口的前置条件。

   以上 1-5 均已实现（2026-11）；第 6 步的召回/IO 报告已具备（`ann_e2e`
   的 recall 套件），预算调优、缓存与 range 合并仍待实测。
2. 拆清查询绑定与规则选择，保留源身份，加入 `Scan / Ann` 计划及决策原因。
3. 实现复用 codec 校验的有界 TIDX 范围 reader，加载共享 training 并全局选簇。
4. 打通每 segment 候选（入堆时捕获 refine 块）、索引内 SQ8 refine 重打分、补扫归并和最终 k 行投影。
5. 接入请求级回退、HTTP 模式/参数和观测，完成故障与绑定变更的端到端验收。
6. 用扫描 oracle 测召回和真实 I/O，再调整预算、缓存、range 合并及 page-index。

## 14. ANN 查询执行

本节定义查询执行；持久格式与缓存键见 [TIDX 设计](tidx.zh-CN.md)，构建、整代校验
和发布见[索引构建设计](index-build.zh-CN.md)。索引通过候选生成接口接入，复用
查询绑定、精确距离、Top-K 和延迟投影。

```text
固定源快照 → 绑定请求 → 规则 planner
  Scan ─────────────────→ 精确扫描 ─────────────────────────┐
  Ann → training/全局选簇 → TIDX Chunks → RaBitQ 候选 → refine 重打分 ├→ Top-K → 最终投影
      └────────────────→ scan_files 精确扫描 ───────────────┘
```

候选分数只对各自的 SQ8 重建向量精确；补扫保留精确分数。两个访问分支互为替代，
补扫属于选中的 ANN 分支。

### 14.1 索引发现、绑定与覆盖

每个 Mount 在首次创建时获得一个系统铸造、写后不变的 index 身份
`index_id`（`MountEntity.index_id`，UUIDv7，使索引面的 listing 按创建时间
排序）；删除重建产生新身份。发布入口是该 index 的**不可变 meta 版本链**：
`_tarn/v1/tenants/<tenant>/indexes/<index_id>/meta/versions/`，每个版本一个
完整 `IndexMeta` JSON 快照，以原子创建下一版本提交（与 catalog 链同一协议）。
发现 = listing 链前缀 + 取最新版本（版本对象名是 `u64::MAX - version` 的
Lance V2 命名，升序 listing 的第一个 key 就是 head）；查询只认 head 一次读取，
不跟踪执行期间新发布的 head，也不混合不同代。查询不把 `completed-outputs.json`、
接受清单、staging 或孤立 TIDX 当作已发布索引。

在信任任何覆盖前，将 meta 的 `source_name/source_revision`、
`mount_path/mount_revision` 与本请求固定记录核对。还需验证源/表身份、快照、
schema 字段 ID/类型、向量配置、删除语义以及源文件身份。首版要求相同源快照；
快照变化即全扫本次固定快照，不能只扫描新增文件后复用旧索引。配置变化包含凭证
与缓存策略；no-op PUT 保持 revision，删除重建更换 revision 与 index_id。

`indexed_files` 和 `scan_files` 必须不交且并集恰好等于固定快照文件集合。
构建无法完整编码一个文件时，它整体进入 `scan_files`，不得仍保留其部分索引贡献。
同一个 indexed file 可以跨多个 segment，但每条可搜索行只有一个 locator。
NULL/已删除行按既定资格排除；没有可搜索行的文件可以被完整覆盖而不贡献 segment。
segment 引用文件须属于 indexed 集合，并与其局部 FileManifest 一致。

非空代必须提供共享 training、内联 routing 和完整 ordinal 划分：非空 segment
与显式空 ordinal 不交且覆盖 `[0,S)`。零索引行代用空 segments 和空 training/routing，
在覆盖验证后只扫描 `scan_files`；零行不是省略绑定检查或请求校验的理由。

版本链发布保证完整一代可见（一个版本对象要么完整可见、要么不可见），不能使
Source/Mount 的独立 revision 检查和发布原子化。
因此查询仍拒绝迟到且不适用的 meta；已固定旧配置的在途请求可以完成。整个请求
固定一代，不重读 current meta 来拼接任何部分，旧代保留由独立 GC 策略保证。

### 14.2 共享预处理、全局选簇和路由

读取并校验 meta 指定的不可变 training，核对 generation、training ID、长度、
checksum、字段/维度/metric、normalization、旋转和选簇版本。索引本地参数也必须
与这一共享参数集相符，不能为每个 segment 重新训练或独立选簇。

build/query 共用数值实现：cosine 先在 f64 中归一化，再旋转，最后存为 f32；
普通 L2/IP 不归一化。不能在 cosine 归一化后提前转成 f32 而引入另一套舍入。
L2 选簇最小化平方距离（等价于最大化 `2*dot(q,c)-dot(c,c)`）；IP/cosine
按冻结规则最大化 dot。同分时取较小 global cluster ID。cosine 零查询回退扫描。

有效 `nprobe = min(请求值或默认值, K)`，计全局逻辑簇。选出固定数量的簇后，
计算 `ordinal = floor(c*S/K)`，再按 ordinal 分组。局部簇号为
`c - ceil(ordinal*K/S)`。每个参与 segment 只打开一次，只有显式空分区或已验证
目录中的空簇可以跳过；缺失映射属于索引失败。所选非空簇的全部 Chunks 都须执行，
不能把大簇任意截短来满足任务预算。

### 14.3 范围读取、校验和缓存

当前 `TidxReader` 借用整对象内存；查询需要有界范围 reader。复用已有 tail/footer
parser、目录/拓扑和 Chunk codec 校验，按 meta 的长度读取 tail/footer、所需目录与
配置，再读取选中簇的 Chunk payload。不能通过整对象下载实现在线查询，也不能在
query crate 复制一套字节布局。校验 UUID、training 绑定、section 范围、簇归属、
Chunk 拓扑和每个已消费 payload 的 CRC；整代完整性审计属于发布门禁。

metadata 与 payload 分开限额。大目录首版可在上限内整段读取并校验；未来分页必须
有独立校验单位，不能用整段 CRC 为任意切片背书。已知不可变对象长度时直接范围读，
无需为每次查询额外 HEAD。邻接 Chunk 可以有界合并读取，但仍逐块校验。

共享 training、footer/目录和 Chunk 可缓存；缓存键包含存储身份及不可变 generation、
segment、Chunk 和表示版本，精确规则见 TIDX §9.1。缓存缺失只增加回源开销，不能
改变覆盖或召回。缓存后端、预热和持久缓存可以独立推进，首个执行器必须能无缓存运行。

并发任务、在途读取、元数据、解码向量与候选分别有预算；不把已有读取字节 limiter
当作所有内存的上限。采用有界调度和反压；达不到合法计划所需资源时明确失败，
不以少读 Chunk 或缩小候选数伪装执行完成。

### 14.4 候选生成与过滤

首版每个参与 segment 对全部选中簇保留最多 `R = candidate_limit >= k` 条候选。
使用恢复自同一 training 的 RaBitQ 上下文，按已验证的 Chunk 借用/批量评分；
避免热路径逐行复制 code、分配对象。近似分数统一为内部高者更优，仅用于候选排序。
所有保留下来的候选都进入重打分，重打分前不再按估计分数做一次全局截断。

参与 segment 数为 P 时，总候选数最多 P×R，计数乘法须检查溢出并受预算约束。
允许有界分批重打分后归并精确 Top-K，不允许因临时内存不足丢弃候选。每 segment
预算使召回受 S/分区布局影响；全请求共用 R 是未来需单独评测的策略变化。

locator 先由 segment-local file ID 映射为固定快照的源文件身份和物理行号。
同分排序使用快照原始文件序号及物理行号，与扫描保持一致；选择文件子集不能重编号。
不能用 Chunk ID、segment-local file ID 或异步完成次序决定跨段 tie-break。

当前纯向量 TIDX 不提供完整标量谓词执行能力，非空索引遇到 filter 时 planner
选择全扫。后续标量能力必须在候选截断前按 SQL 三值逻辑求完整谓词，只有 TRUE
行入候选；不能以 Top-R 后回表过滤替代。可选 ClusterEquality 缺失可跳过粗筛；
其存在时也须先载入所属 segment 的完整摘要，不能假定全局路由已提供它。

### 14.5 索引内 refine 重打分、补扫与投影

Phase B 在补扫文件精确扫描的同时，用索引内 SQ8 refine 距离对候选池重打分；
任何候选都不触碰源数据文件。

每个进入 per-segment 候选堆的候选都捕获其 refine 块行——所在 Chunk 的 SQ8
有符号 code 字节与每向量 scale（TIDX 设计 §6.5、§8.2）。因此重打分从不读取
源向量：捕获的块就是评分所需的全部。按源文件分组候选只是为了用该文件的
footer 为每个 locator 定位 row group，供延迟投影使用——每个候选文件一次元数据
读取，不解码向量。评分前对行号排序、去重并剔除 position deletes。不能跨
segment 直接用局部 file ID 分组，也不能按业务 `id_column` 去重不同的物理行。

重打分通过 `PreparedQuery::estimate_sq8_code(refine_code, refine_scale)` 在
候选所属全局簇的 prepared query 下进行；该 query 按簇缓存在本阶段内，旋转查询
与质心上下文只重建一次。分数是对反量化重建向量 `x̂ = c + s·q8` 的精确 metric：
L2 是真实平方距离，IP/cosine 是对应内积形式——排名噪声只有 ‖x̂ − x‖。数值
溢出只让该行离开候选集；其余 refine 故障都是索引故障，走 §14.6 回退。

`scan_files` 使用相同 `BoundQuery`、快照 position deletes、行资格和扫描内核，
保留精确 Top-K。其精确 Top-K 与重打分后的候选归并进同一个全局 Top-K。
整代的整文件不交覆盖保证两者无重叠；补扫文件是本 ANN 计划的一部分，不是单独的
`Hybrid` 计划或跨快照更新机制。

归并后才为存活 k 行读取 id 和投影列；不为任何候选物化 payload。重打分找不回
未访问簇或已被候选预算丢弃的 indexed 行，且 ANN 返回分数是量化重建估计——
正确性 oracle 比较命中 id 集合，不比较精确分数（§12）。

### 14.6 执行失败与请求级回退

规划前就知道索引不可用时直接选择全扫。执行中发生索引存储读取失败、必需索引产物
缺失/损坏、身份/版本不符或精确过滤能力不可用，则进行一次请求级状态转换：

1. 停止并收束 ANN 与补扫任务，丢弃全部候选、重打分结果和已完成补扫结果。
2. 复用固定 view 和 `BoundQuery`，对整个源快照执行 `Scan`，保留正常统计剪枝。
3. 不重新解析 catalog/源快照，不换 generation，不重置 deadline、取消状态、
   已消耗的资源预算、耗时和 I/O。剩余资源不足时返回错误。

不能只补扫坏 segment 引用的源文件：健康 segment 可能也含这些文件的行，会使
覆盖重叠。第一版不做局部回退，也不反复尝试其他 generation。

源 Parquet/position-delete 读取或解码失败继续按源路径报错；取消、超时及请求级
资源限制也直接终止，不能被宽泛的索引错误捕获后重扫。回退扫描自身失败就返回错误，
任何路径都不返回成功的部分结果。

## 15. 后续选择与非首版范围

1. **新鲜度/TTL** —— Mount GET 与 search 共享的快照缓存语义
   （`metadata_ttl_seconds`、`-1` 固定）；牵涉"current"快照可容忍多旧。
2. **配置面与默认值** —— nprobe/R 默认值、最大候选量、元数据/解码预算和超时
   的实测值，以及 `[search]` TOML 的具体表达。
3. **读取优化** —— Page-index 读取、邻接范围合并、缓存后端与预热、CPU 调度。
4. **标量 ANN** —— 完整三值谓词和截断前过滤能力落地后，再开放对应计划。
5. **候选策略** —— 全局候选预算、自适应探测需独立验证召回与资源语义。
6. **跨快照复用** —— 另行定义文件移除/重写、新增 deletes 和新文件补扫协议；
   首版严格同快照。多索引选择、局部故障回退与成本优化也不属于本期。
