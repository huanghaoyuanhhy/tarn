# Tarn Search 执行设计

[English](search.md)

状态：草稿。本文设计 search 数据平面 —— `tarn-query` 与 `tarn-format-parquet`
两个 crate —— 以 DuckDB 的执行模型为参照。API 契约见 [MVP 设计](ch.md)
§3.3/§4；本文所填充的 crate 草图见[架构文档](arch.zh-CN.md) §4。

## 1. 范围与问题形态

已存在的输入：

- `SearchQuery { vector, top_k, filter, columns }` 与 `Filter` AST
  （`tarn-core/query.rs`），以及 `SearchHit { id, score, fields }`。
- `MountSpec.vector_schema`（`VectorSchema { column, metric, dimension }`，
  metric = cosine 默认、l2、ip）与 `CachePolicy`（`tarn-core/mount.rs`）。
- `IcebergReader::current_snapshot` → `TableSnapshot { schema, data_files }`
  附带文件级 `FileStatistics`（min/max 边界、null 计数）—— 剪枝的原料。

引擎是**暴力向量扫描**：能用统计剪枝的先剪枝，只取查询需要的列，向量化地算距离，
维护有界 Top-K，最后只为存活的 k 行取投影列。这是有意把 DuckDB 交给普通 scan
的角色复刻过来：执行模型（而非 ANN 索引）是正确性与性能的基线。规划中的索引平面
（不可变产物与稳定的 index-meta.json）以后作为同一接缝之后的另一种扫描源接入
（§14）。

成本模型让管线的优先级落到实处。一百万条 768 维 f32 向量约 2.9 GB 原始向量数据；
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
tarn-core        + FileStatistics、DataFileInfo（自 tarn-format-iceberg 迁入）、
                   MountSpec.id_column（§9）—— 纯词汇，不加依赖
tarn-query (新)  | plan / prune / filter / batch / source / scan /
                 | distance / topk / project / search
                 └─ 依赖：tarn-core
tarn-format-parquet (新)
                 | 基于 object store 的 footer + column chunk 读取器，
                 | 实现 tarn-query 的扫描接缝
                 └─ 依赖：tarn-query、tarn-storage、tarn-core
tarn-storage     + ObjectStore::read_range（HTTP 字节区间读）
tarn-format-iceberg  行为不变；把迁走的类型改为引用 tarn-core
root crate       + SearchService（与 MountService 并列的组合层）、POST /v1/search
```

依赖方向遵循架构文档的规则：格式适配器"暴露面向查询的规划/扫描接口"——执行契约
（`RowBatch`、扫描接缝）归消费者 `tarn-query` 所有，Parquet 适配器去实现它。分派是
静态的 —— 执行器对接缝泛型 —— 不引入 `dyn`/`async-trait`，遵守架构文档"避免泛滥的
`Arc<dyn Trait>`"。组合关系（哪种 mount 用哪个扫描器）留在 root crate，直到
`tarn-namespace` 落地。

两点值得明说的推论：

- `FileStatistics` 与 `DataFileEntry` 是被另一个 crate 的规划层消费的格式中立数据，
  所以迁入 `tarn-core`（`DataFileEntry` 更名 `DataFileInfo`）。`TableSnapshot` 留在
  `tarn-format-iceberg` —— 它承载 Iceberg 快照语义 —— 查询层只接收
  `schema + Vec<DataFileInfo>`。
- 执行器永远接触不到凭证：view 携带 `DataPlane` 为已解析 Source 构建的
  `ObjectStore`（§4.1）。

## 4. 请求作用域 view 与两层 reader 接缝

search 落在两层职责清晰的 reader 之上。这就是本设计的"reader 抽象"：元数据 reader
决定*哪些文件可见*，数据 reader 决定*字节如何变成类型化的行*。两者之间还有一个
塑造它们形态的契约：请求作用域 view。

### 4.1 请求作用域 view（`ResolvedMount`）

一个请求在入口处对 mount 恰好解析一次：catalog mount 记录 → Source 记录 → 格式
reader → 快照。产物是一个自包含的 view，拥有执行所需的一切、也只有这些。索引接入
需要给 view 增加下列两个 revision 字段；它们是设计中的新增字段，尚非当前实现已有字段：

```rust
/// 每请求解析一次；此后不可变；随请求生灭。
pub struct ResolvedMount {
    pub spec: MountSpec,           // 解析时克隆：向量列、metric、id 列
    pub mount_revision: String,   // 待新增：解析得到的 Mount 记录 revision
    pub source_revision: String,  // 待新增：解析得到的 Source 记录 revision
    pub snapshot_id: Option<i64>,
    pub schema: Schema,
    pub files: Vec<DataFileInfo>,  // 该快照的存活数据文件 + 统计
    pub store: ObjectStore,        // 已解析 Source 的数据平面 operator
}
```

解析必须新鲜确认当前 Mount 和 Source 记录，不能让过期 catalog 缓存掩盖 revision
变化。请求的 mount 路径、`spec.source` 与这两个 revision 共同标识索引绑定必须
匹配的配置（§14）。这是请求内的记录副本，无需 Source/Mount MVCC 或历史记录。
Revision 描述配置，不能代替快照、schema 或物理文件身份验证。

它的生命周期属于请求，并由此推出两条性质。

**对整个请求不可变。** view 持有的是克隆来的纯数据 —— 一份 spec、一份 schema、
一份已解析的文件列表。它背后的 Iceberg 快照是不可变的（writer 提交新快照，但从不
改动已解析快照引用的文件），view 手里的 `ObjectStore` 句柄也保证即便 Source 被重
注册、`DataPlane` 缓存在请求中途逐出旧条目，operator 依然存活。因此并发的
unmount、Source 更新、表提交都改变不了在途请求读到的东西 —— 与 Mount DELETE
文档化的契约一致（"已解析 mount 的查询可以带着内存中的映射跑完"）。唯一残余的
暴露面在 Tarn 控制之外：外部引擎做过期清理时可能删掉正被读取的数据文件；
Iceberg 的 min-snapshot-age 是湖侧的守护。

**执行过程绝不二次解析。** 从 view 开始，任何代码路径都不再触碰 catalog、Source
记录或 `DataPlane`：reader 经 `view.store` 打开文件，规划消费 `view.files` 与
`view.schema`，Top-K/投影阶段看不到别的。这让执行器在没有 catalog 的情况下可测，
也是索引平面将来整体替换的接缝（§14）。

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

### 4.3 数据 reader（新：`tarn-format-parquet`）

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
  （§6），过滤后跳过全空的向量页。缺 index 时退化为 chunk 粒度；正确性从不依赖它。

### 4.4 `RowBatch` —— Vector 的对应物

```rust
pub struct RowBatch {
    pub rows: Range<usize>,                // 文件内行号（内存下标）
    pub vector: VectorColumn,              // values: Vec<f32>（扁平）、每行 offsets、validity
    pub scalars: BTreeMap<FieldId, ScalarColumn>, // 类型化数组：Bool/I32/I64/F32/F64/Str
}
pub struct Selection(pub Vec<usize>);      // 由行掩码压缩而来
```

行号、元素偏移与 selection 一律用 `usize`：batch 受内存约束，扫描词汇就用内存下标
类型；只有对象存储的偏移与字节大小保持 `u64`。Parquet 的 `i64` 元数据计数在扫描器
边界一次性转换，负数表示元数据损坏。

过滤求值产出每批的行掩码（bitset）；AND/OR/NOT 对 SQL TRUE/UNKNOWN 状态做位运算，
最终掩码只保留 TRUE 行，再压缩成 `Selection`，驱动 kernel 收集选中行的向量切片。
缺失值必须显式使用 `is_null` / `is_not_null` 谓词。

## 5. 规划

`plan(&ResolvedMount, query)` 在取任何字节之前完成校验与化简；此处的失败一律是请求级
（400）：

- **schema 检查：**`filter` 的每个字段与 `columns` 的每项都必须命名快照 schema 中的
  字段；每个比较的 literal 必须能强转到该字段的 `DataType`（JSON 数值按类型 →
  i64/f64；`null` literal 拒收）。`is_null` / `is_not_null` 不带值，也支持 list 字段。
  向量列在 mount 观测时已验证为 `list<float32>`。解析出的字段在计划里按稳定字段 ID
  传递（§4.3）—— 名字面向 API，ID 面向文件。
- **id 列**解析（§9）。
- **文件剪枝：**边界求值器（§5.1）拿 filter 对每个文件的 `FileStatistics` 求值；
  certainly-false 的文件在泵启动前丢弃。
- **row-group 剪枝：**同一求值器在文件任务内对 footer min/max 求值。
- **维度检查**：查询长度在解析期即与 mount 声明的 `vector_schema.dimension`
  比对，先于任何表元数据读取（§4.1）；扫描期再对每个解码行检查同一声明（Iceberg
  的 `list<float32>` 不携带长度）：查询长度 ≠ 声明维度 → 400，行维度 ≠ 声明 → 400。

### 5.1 边界求值器（一个求值器，两种粒度）

每个谓词在文件/row-group 的值域上保守推导“可能为 TRUE / FALSE / UNKNOWN”，依据
min/max 边界与 null 计数；`AND`/`OR` 组合这些可能性，`NOT` 交换 TRUE/FALSE 并保留
UNKNOWN。缺失或词汇表外的统计保留全部可能性。只有不可能包含 TRUE 行的块才剪枝；
公共结果仅为 `Prune` / `Scan`，不会把 SQL 真值交给调用方取反。Null 计数为
`is_null` / `is_not_null` 提供精确剪枝；全 null 块不能满足普通比较，即使在 `NOT`
下也一样，因为 SQL UNKNOWN 不会变成 TRUE。
这就是 DuckDB 的 zone-map 逻辑用到 manifest 统计上，也正是 `FileStatistics` 用 JSON
类型的原因：同一个求值器经一个小 trait 即可跑在类型化的 footer min/max 上。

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
平方距离。响应报告各 metric 的原生气值（L2 = 距离，低者更优）；排序语义属于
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
  循环打包成 4 lane，8-lane 变体会被标量化。两个实测过的坑决定了这些形状（在本机
  Zen 2 上实测，基准在 `.zcode/bench/`）：浮点归约永不自动向量化（精确 FP 语义禁止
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

- 堆里只有定位器，没有负载。归并后，投影趟只为恰好 k 行取 id 与请求的 `columns`
  （`fetch_rows`，重读该 row group 的列 chunk；未来用 page index 精确定位）。同时
  也是过滤列的投影列选择重读而非保留 —— 保留会把泵的内存与投影宽度耦合，MVP 无益。
- **命中 id：**`SearchHit.id` 需要来源。提议：`MountSpec` 增加可选 `id_column`
  （与向量列同规则校验：必须命名一个 String 字段）。默认：schema 首个 non-nullable
  `String` 字段；不存在则 id 用定位器 `"{file}#{row}"`。§15 列为决策项 —— 备选是
  把它设为必填。

## 10. HTTP 表面与错误映射

处理器：解析 mount（`MountService::view` 路径），执行，映射。

请求级失败沿用既有类别：

| 失败 | 类别 | HTTP |
| --- | --- | --- |
| mount 路径不在 catalog | `NotFound` | 404 |
| Iceberg mount 下没有表元数据（`auto` 且尚无表） | `NotFound` | 404 |
| 维度不匹配、未知过滤字段/列、坏 literal、坏 AST | `InvalidInput` | 400 |
| Source 已删除；对象存储不可达 | `Unavailable` | 503 |
| 观测时向量列非法、元数据损坏或不支持 | `Internal` | 500 |

一处与 Mount GET 状态语义决策的有意分歧：Mount GET 对观测到的表故障返回 200 +
`status.phase`，因为检视就是它的目的；**search 则让请求失败**，因为对 search 客户端
而言，空的 200 与"无命中"无法区分，会污染召回指标。错误体保持 `{"error", "message"}`
形态。§15 存疑，若可观测性的论点在此也应胜出则可翻转。

## 11. 可观测性

每查询一个 `tracing` span 带计数：`files_total/files_scanned`、
`row_groups_scanned`、`rows_scanned/rows_selected`、阶段耗时
（plan/scan/merge/project）。按架构文档，任何每请求缓存状态都不是权威态 ——
只做计数。

响应携带本次请求的 loss 向量，即未来基于代价的优化器（CBO）读回的输入：
`counters`（上面的剪枝与扫描工作量）和 `io` —— 请求对其 Source 发起的对象读。
计量器位于存储适配层边界（`ObjectStore::with_meter`）：每请求一个计量器，同时
覆盖解析阶段的表元数据读取和扫描阶段的数据读取；catalog 记录读取是每请求的固定
开销，不计量。`io` 区分整对象 GET（`object_gets`）与字节范围 GET
（`range_gets`），并携带返回的 `bytes_read`。不发起任何 HEAD：纯读路径直接整
对象 GET，Parquet footer 探测用后缀 range。请求计数覆盖所有已发起的请求（对象
缺失也要一次往返），字节数只累计实际返回的数据。响应同时带 `took_ms`。

## 12. 测试

- **kernel oracle：**每个 kernel 对拍朴素标量参考实现（保序求和），容差比较。
- **管线 oracle：**测试内暴力参考执行器（单线程、无剪枝、无延迟物化）与真实引擎在
  随机 fixture 上对拍 —— "过滤后 Top-K 等于暴力 Top-K"这一性质就是正确性契约。
- **fixture：**dev-deps 用 `parquet` crate 的 writer 写 Parquet（字典/RLE 变体、
  null、page index 开关），经既有 `ram`/fs store fixture 播种。
- **在线套件：**RustFS/S3 条件写套件获得区间读姊妹篇（字节区间正确性、page index
  在场），因为 `read_range` 开始承重。

## 13. 实施顺序

1. `tarn-storage`：`read_range`（+ 测试）。
2. `tarn-core`：迁移 `FileStatistics`/`DataFileInfo`；`MountSpec.id_column`。
3. `tarn-format-parquet`：footer/`FileLayout`、chunk 读取、`list<f32>` + 标量解码为
   `RowBatch`（批次类型先落 `tarn-query`）。
4. `tarn-query`：filter/plan/prune + 单文件单线程扫描 → Top-K，对拍 oracle。
5. `tarn-query`：泵（多文件、有界）、归并、投影、门面。
6. Root：`SearchService`、路由、DTO、错误映射、测试。
7. 性能后续项，逐项实测：page-index 子区间与空页跳过、row-group 分片、共享阈值、
   kernel 调优。

## 14. 索引平面接入

索引平面通过候选生成接口接入，复用过滤语义、精确距离、Top-K 和延迟投影。
`FileScanner` 继续负责 Parquet 扫描和回表。Mount 引用稳定的索引 meta key。
若首次建立引用需要更新 Mount，必须先完成更新，再由构建捕获 BuildPlan.mount_revision；
构建与发布阶段不再修改 Mount 来挂接索引或切代。该引用的 API 表达尚未冻结。
每代共享冻结的索引训练参数和全局簇身份。先轻量跳跃采样，再在正常无故障路径中
执行一次全量 Map 扫描；重试读取另计。Map 任务将编码行写入 S3 持久 spill。
冻结的接受清单为每个输入范围选择一个成功 attempt，并且只接受完整成功文件；
文件末尾才触发回退时，撤回该文件的全部贡献。Reduce 只读取接受的 spill，不再
读取源文件。

Map 开始前冻结 K 个全局簇与 S 个逻辑 segment 分区，满足 `1 <= S <= K`。
簇 c 归属 `floor(c*S/K)` 分区，每个非空分区生成一个不可变 segment。即使簇或
分区超过字节软目标，归属也不改变；静态映射不保证大小均衡。通过有界排序 runs、
归并和 Chunks 控制工作内存，同簇的 Chunks 在所属 segment 中连续排列。
Segment 是存储对象，不是源文件边界，也不是独立训练的索引。

查询固定新鲜解析的 Source/Mount revision、源快照和一份完整的 index meta JSON。
信任任何索引或仅扫描覆盖之前，先将 meta binding 的 `source_name`、
`source_revision`、`mount_path`、`mount_revision` 与请求 view 比较（§4.1）。
不匹配时禁用 ANN，扫描本次请求独立固定的快照；Source/Mount 缺失或 catalog
读取失败保持既有解析错误。任何实际配置 revision 变化，包括凭证和缓存策略，
都让旧索引不再适用于新配置；no-op PUT 保持 revision，删除后重建产生新 revision。
已经固定旧配置的在途查询仍可完成。Revision 相同仍须验证快照、schema、文件身份
以及其他索引绑定。

绑定验证通过后，使用共享参数选择全局簇。对于非空索引代，index meta 内联
`cluster_routing`，包含 `version: 1`、`strategy: "RANGE_UNIFORM"`、
`num_clusters: K`、`num_segments: S` 和 `empty_segment_ordinals`。
计算 `segment_ordinal = floor(c*S/K)`，由 `segments[]` 将非空分区的 ordinal
映射到 segment UUID 与对象 key；显式标记的空分区没有 segment 对象。
非空 segment 的 ClusterDirectory 包含所属范围内的所有簇，空簇记零行、零 Chunk。
本地簇 ID 为 `c - ceil(segment_ordinal*K/S)`，对应目录项给出 Chunk 范围。
不再有独立的全局路由产物。`nprobe` 统计全局簇数，不随 segment 或 Chunk 数量变化。

加载所属 segment 的标量元数据后，ClusterEquality 可以裁剪整个簇，因为该 segment
保存该簇的全部行。它的 codec 与 LocalScalarIndex 独立；后者为每个 term 保存覆盖
Chunk 行域的 dense bitset，大小预算计入全部 term 位图及 NULL/NaN 掩码。
完整源文件覆盖属于 generation：
`indexed_files` 和 `scan_files` 划分快照的文件集合，一个已索引文件的行可以分布在
多个 segment 中。ANN 候选用原始向量精排后，再与 `scan_files` 的精确扫描结果合并。
精排不能补回 ANN 未召回的候选，精确全局 Top-K 继续使用扫描路径。

第一版遇到必需索引产物不可用，或索引缺少执行完整标量谓词的能力时，放弃本请求的 ANN 路径：
丢弃全部 ANN 候选，扫描已经固定的源快照。只补扫损坏 segment 引用的源文件，会与
健康 segment 中的行重叠。源数据读取失败保留既有错误行为，不能返回成功的部分结果。
无效查询仍由现有查询编译器拒绝。

全部不可变产物写完并验证后，通过 CAS 替换 index-meta.json 发布完整的一代索引；
重建不改写 mount 来切代。构建捕获相同配置绑定，在阶段边界、恢复和发布前核对当前
revision；发现变化时构建结束为 `invalidated`。Revision 匹配的恢复继续固定原源
快照，不自动跟随最新快照。Source/Mount 检查和 index-meta CAS 是分开的操作，
两者之间发生变化仍可能让旧 meta 晚到写入。CAS 使完整产物集合可见，查询的绑定
检查则保证新配置不会使用它。无需保存 Source/Mount 历史，也不保证 worker 即刻
停止。旧代对象保留到在途读者与缓存的旧 meta 不再需要它们。
暴力扫描保留为回退路径与正确性 oracle。发布、文件布局及读取契约见
[TIDX 设计](tidx.zh-CN.md)；采样训练、静态路由、持久 spill、资源限制与恢复见
[索引构建设计](index-build.zh-CN.md)。训练、构建器与 TIDX 持久化仍处于设计阶段；
当前 `tarn-index` 只提供 RaBitQ 量化原语。

## 15. 存疑项

1. **search 的观测失败状态** —— 让请求失败（本文推荐）还是为对齐 Mount GET 返回
   200 + `status.phase`。
2. **`id_column`** —— 可选加默认首字符串列（提议）还是 Mount 必填。
3. **新鲜度/TTL** —— Mount GET 与 search 共享的快照缓存语义
   （`metadata_ttl_seconds`、`-1` 固定）；牵涉"current"快照可容忍多旧。
4. **配置面** —— 并发旋钮（最大任务数、在途字节、超时）做成 `[search]` TOML 段还是
   MVP 用内部常量。
5. **规模天花板** —— 对象存储上的暴力扫描在多大语料后不可接受，这决定索引平面的
   优先级。
