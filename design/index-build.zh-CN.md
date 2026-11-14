# 索引构建设计

[English](index-build.md)

本文定义 Tarn 如何从固定源快照构建一代索引。[TIDX](tidx.zh-CN.md) 定义持久对象
与读取校验，[Search](search.zh-CN.md) 定义现有扫描路径及其索引接入。这些是设计
契约。§15 的第一期已在 `tarn-index` 实现：容量规划（`N_plan`/`N_indexed`、
`K`/`S`）、`RANGE_UNIFORM` 路由、不可变身份、冻结的训练产物与 spill 编码、
最小纯向量 TIDX 读写（含固定格式 fixtures 与第一期可行性实验）。第二期已在
`tarn-index-build` 落地四个切片——持久构建计划与 §4.1 revision 校验（计划捕获
与不可变持久化、加载校验与恢复）；第一条从计划捕获到训练完成的真实执行链：
对固定快照的有预算采样、§5/§6 背后的确定性训练器、冻结的训练产物与逐 attempt
的完成记录；Map 阶段（§7）：冻结的整文件任务分配、一次全量扫描与有界
spill 持久化、逐 task 的成功 attempt 选择，以及供 Reduce 绑定的不可变接受清单；
以及 Reduce 阶段（§8–§10）：按接受清单对每个 ordinal 执行有界归并、流式组装
不可变 TIDX 与显式空结果、有界上传与远端回读校验、逐 ordinal 完成记录，以及
冻结的输出清单。单进程 Driver 以 revision 门禁、协作取消与记录驱动恢复推进全部
阶段，通过 `tarn index-build` / `tarn index-resume` 暴露。Stage 4（2026-11）落地
整代校验与版本链发布：精确的逐行源身份审计（`audit`）、发布用 index-meta 记录及
publish intent/result 记录对（`meta`）、以及原子创建链下一版本的发布协议与其核对
规则（`publish`）。Stage 5（2026-11）落地 ANN 查询接入（[search 设计](search.zh-CN.md)
§14）：查询侧按 `_tarn/v1/tenants/<tenant>/indexes/<index_id>/meta/versions/`
版本链发现并固定 head，绑定校验、有界 TIDX 范围读取、RaBitQ 候选、原向量精排、
补扫归并与请求级回退全部走查询 crate 自己的接缝，不读取 `completed-outputs.json`
或其他构建记录。下表分期标注了已落地内容。

## 1 范围与决策

第一条构建路径读取以 Parquet 为数据文件的 Iceberg 快照，应用已支持的 position
deletes，生成 IVF、1-bit RaBitQ 及配置的标量索引。轻量采样冻结共享参数，并行
Map 扫描并编码源文件一次，持久化分区 spill，再由独立 Reduce 组装不可变 TIDX。
一次 CAS 发布完整 generation。

- 源 Parquet 定义 Map 输入和整文件资格，不决定 segment 边界。每条索引行只属于
  一个全局簇。
- Map 开始前冻结质心数 `K` 和逻辑分区数 `S`。簇 `c` 归属 ordinal
  `floor(c*S/K)`，不能跨 segment，也不能在编码后移动以均衡输出。
- `S` 是逻辑分区数，不一定等于物理文件数。非空分区各写一个 segment；空分区
  显式声明。目标字节数是容量估计，不是 segment 大小或内存的硬上限。
- 整文件覆盖属于 generation。同一源文件可被多个 segment 引用，但每条索引行
  恰好出现一次。
- 无故障路径在有界采样之外，只对所需源列执行一次全量顺序扫描。失败重试可以
  重读源文件，I/O 单独计账；Reduce 只读持久暂存，绝不读取源 Parquet。
- worker 使用有界内存、本地临时盘和对象存储 spill。按需运行的 Driver 推进持久
  阶段边界，无需常驻 Coordinator；worker 无状态不意味着省略恢复清单和成功
  attempt 的选择。
- 重建产生新 generation；第一版不跨快照复用 segment，也不增量维护聚类。
- 捕获的 Source/Mount revision 必须与当前记录相同。观察到变化即以 `invalidated`
  结束；重启使用新计划和 generation，无需 Source/Mount 历史记录或 MVCC。

当前源解析器尚无裸 Parquet 表发现能力。未来接入时须提供不可变文件身份或可验证
对象版本，“路径加大小”不是内容身份。本文构建器仍是设计，不是现有 RaBitQ 原语
已经实现的行为。

## 2 单位与身份

| 单位 | 职责与身份 |
| --- | --- |
| 逻辑索引 | 写后不变的 `index_id`（Mount 首次创建时铸造）及其 meta 版本链 |
| Build | 已保存计划、接受清单、完成记录与进度 |
| Generation | `index_generation`：固定输入、配置与一次完整发布 |
| 索引参数 | `training_id`：不可变的实际质心、旋转、预处理与算法契约 |
| 全局簇 | 冻结训练产物中的 `global_cluster_id:u32` |
| 源数据行 | 不可变源文件身份加原始物理行号 |
| Map task | 互不重叠的完整源文件集合；`task_id` 及不同重试的 `attempt_id` |
| 输入文件 | 计划内 `input_file_id:u32`，映射到固定的源文件描述符 |
| Segment 分区 | Map 前冻结的 `segment_ordinal:u32`，属于 `[0,S)` |
| Segment 对象 | 一个不可变 `.tidx`，以 UUID `segment_id` 标识，归属某非空 ordinal |
| Chunk | 含单个簇的行、有界的 I/O 与校验单位 |

ordinal 是路由坐标，不是不可变对象身份。Reduce 重试分配不同的 segment UUID/key，
完成记录为每个非空 ordinal 选择一份输出。Spill 的源文件 ID 不是最终 segment-local
`file_id`，标量值也不是最终 segment-local `term_id`。

训练组织已有向量，不训练 embedding 神经网络。质心由样本学习，正交旋转按算法
生成，metric 与预处理来自配置。所有 worker 使用相同的冻结参数字节。不同源行
即使向量值相等，仍是不同记录；唯一性按源行身份判断，不按向量值判断。

## 3 流水线与产物

```text
Stage 0  固定输入、估算容量、把源文件分为 M 个 Map task
Stage 1  读取所选 Page 的样本、训练、冻结实际参数与 K/S
Stage 2  一次全量扫描、投影、编码，按静态 ordinal Spill
         → 接受完整文件，每个 Map task 选择一个成功 attempt
         → 冻结接受清单
Stage 3  S 个逻辑 Reduce task 读取已接受 Spill
         → 按簇有界归并，生成字典与 Chunks
         → 每个非空分区校验并上传一个不可变 TIDX
Stage 4  校验完整覆盖及产物，提交 meta 版本链的下一版本
         → 所有消费者不再需要暂存后安全回收
```

以下是对象布局示意，不是已冻结的 key API；meta 走 tenants 前缀下的
版本链（§4），发布对象只有各版本的 JSON 快照：

```text
tenants/<tenant>/indexes/<index_id>/meta/versions/
  <u64::MAX - version，零填充 20 位>.json
  builds/<build_id>/
    plan.json
    status.json
    map-results/<task_id>/<attempt_id>.json
    accepted/<manifest_id>.json
    completed-outputs.json
  generations/<index_generation>/
    training/<training_id>
    segments/<segment_id>.tidx
tidx_staging/<index_generation>/
  seg_<segment_ordinal>/from_task_<task_id>_<attempt_id>_<part_id>.spill
```

每个 attempt 独占不可变输出 key，`part_id` 支持限制单个 spill 对象大小。Driver
完成全部文件决策与成功 attempt 选择后冻结接受清单。Reducer 消费精确描述符与
显式空贡献，无需列目录或猜测重试 key，也不必创建 `M*S` 个空对象。任务若既无
描述符又无显式空结果，属于未完成，不能默认为空。

计划和清单支持无常驻进程的恢复，status 不是第二个发布权威。本地样本、排序 runs
和临时 TIDX 可丢弃；已接受的对象存储 spill 在安全回收前是持久输入。不再生成独立
二进制簇路由产物。

单进程协调协议（已在 `tarn-index-build` 的 Stage 0→1 链路实现）固定了后续阶段
复用的 worker/driver 契约：

- worker 持久化顺序：先持久化产物（attempt 专属 key 上的原子 `create_new`），
  再持久化完成记录（第二次原子 `create_new`），最后才向 driver 报告成功。崩溃
  若发生在记录写入之前，只留下孤儿产物、没有记录——该阶段未完成，恢复时重试。
- 任务执行成功、产物被接受、阶段完成是三个不同的里程碑。driver 只有在独立核验
  持久真相（每个产物的身份、长度、checksum，均从存储现读）并再次通过 §4.1
  revision 门禁之后才能接受结果；失效后到达的结果一律拒绝。
- 派发：阶段任务通过并发预算下的 `JoinSet` 运行；一旦停止，所有仍在运行的任务
  被中止，已完成的输出不再读取。长阶段轮询 `StageCheckpoint`——每项一次廉价的
  取消探测，加上按有界节奏的一次权威 revision 读取。
- 恢复：完成记录能与产物互相核验的最高 attempt 无需重跑即被接受；其余情况以
  全新 attempt 与产物身份重试。同一进程只驱动同一 build 的一个实例；不引入
  分布式租约。`status.json` 仅供参考。
- Map 在此之上增加：全部任务结果齐备后为每个任务恰好选择一个成功 attempt，
  冻结接受清单供 Reducer 按描述符消费（绝不列目录前缀），接受时按文件覆盖
  过滤。Reduce 增加：每个 ordinal（含显式空）各有一条被选中的完成记录，输出
  以其消费的接受清单标识。两个阶段都不改动 worker 持久化顺序与接受规则。
  Map 阶段已在 `tarn-index-build::map`（分配冻结、worker、task 记录）与
  `tarn-index-build::manifest`（接受清单）实现自己的这份契约，Reduce 阶段在
  `tarn-index-build::reduce`（worker、有界归并、完成记录、输出清单）实现自己的
  契约。

## 4 一次解析并保存计划

`index_id` 来自 Mount 首次创建时系统铸造的写后不变身份（`MountEntity.index_id`，
UUIDv7），发布入口是该 index 的不可变 meta 版本链
`_tarn/v1/tenants/<tenant>/indexes/<index_id>/meta/versions/`，由
`tarn-index::meta` 的共享 helper 推导；构建与查询消费同一套 key 词汇，不需要
修改 Mount 来挂接索引。尚无已发布版本时查询走扫描路径。构建与发布保持 Mount
不变，避免挂接或切代使已保存的 `mount_revision` 失效；同路径删除重建会铸造新
`index_id`，旧链自然不再与新请求相关（binding 的四个 revision 字段仍是第一道
闸）。

为输入计划解析一次 Mount、Source、表元数据和目标快照，保存：

- 从解析到的存活 catalog 记录捕获 `mount_path`、`mount_revision`、`source_name`
  和 `source_revision`；
- 源存储身份与表身份、元数据/快照身份、schema 身份、稳定字段 ID 和类型；
- 确切的数据文件与 delete 文件清单、不可变文件身份、物理行数及应用删除所需的
  sequence 信息；
- 向量维度、metric、预处理、零向量策略、标量字段、算法版本、训练输入、随机种子
  和资源上限；
- generation 身份，以及构建开始前捕获的 index meta 存储条件令牌，或明确的首次
  发布“对象不存在”条件。

构建清单不存凭证。运行中的任务保留解析好的存储句柄；恢复时读取当前 catalog
记录，要求两个 revision 都与计划一致，再从这些记录重新取得访问能力。不查找历史
配置，也不在 Source revision 已改变后换新凭证继续旧构建。Catalog 只需当前记录协议。
重新取得访问能力走 mount 已在使用的进程级 data plane，因此恢复出的任务与捕获时
访问同一个物理存储。`ram` Source 是进程内内存，针对它捕获的计划只能在同一进程内
恢复；只有持久化 Source（`s3`、`fs`）的计划能跨重启恢复。

配置 revision 用于判断构建是否仍有效，不能替代物理数据身份。源/表、快照、schema
和文件身份仍需独立校验，因为湖表变化不一定修改 catalog。分别读取 Mount、Source
和表，也不构成三者的原子快照。

恢复已保存计划不能重新解析 `current_snapshot`。固定快照是逻辑读取契约，不是阻止
湖端过期清理文件的租约；固定输入缺失会导致构建失败。不支持的 equality deletes
或 deletion vectors 保持读取器原有的显式错误行为。

构建解析（`MountService::resolve_build`）已提供一次解析的模式，并保留两个
catalog revision 以及持久计划钉住的元数据/快照、schema 和文件身份。server
将这次解析适配到 `tarn-index-build::BuildResolver`；计划持久化与 §4.1 校验关口
位于 `tarn-index-build`。Map task 分配、抽样与训练参数冻结随各自阶段落地。

### 4.1 revision 校验与失效

启动或恢复、阶段边界、接收 worker 产物前及发布前，都从权威 catalog 存储读取当前
Source 和 Mount。耗时长的阶段还需有界的周期检查，或经权威读取确认的等效变更通知。
已保存的 spec 或过期 catalog 缓存不能证明 revision 未变。

| 当前 catalog 观察结果 | 构建行为 |
| --- | --- |
| 两个存活记录的名称/路径与 revision 都匹配计划 | 按原计划继续 |
| 任一 revision 不同、记录缺失/删除，或同名/同路径删除后重建 | 以 `invalidated` 结束 |
| 读取失败或结果不确定 | 按错误策略重试或失败，不得越过校验关口 |

任何实际 revision 变化都算失效，包括 Source 凭证轮换和 Mount 缓存策略变化。
相同 spec 的 no-op PUT 不改变 revision，也不使构建失效。修改后再改回原 spec
仍会改变 revision。仅 Iceberg 快照推进不属于 catalog revision 变化；计划仍固定
原快照。

`invalidated` 是本次构建的终态。停止派发任务、拒绝迟到产物、请求取消在途工作，
不再发起发布。它不是单文件资格失败，不能改成把文件放入 `scan_files`。变化被观察
到之前，在途计算、I/O 或发布仍可能完成；这是协作取消，不承诺瞬间停止所有 worker。
逻辑上丢弃构建，产物留待安全回收。新构建使用新计划和 generation，不能改写已保存
revision 续跑旧任务。发布竞态及查询侧防护见 §11。

### 4.2 参数化容量规划

`N_plan` 是计划数据文件物理行数的溢出检查后求和，用作保守容量输入，不承诺可见
或可编码行数。`N_indexed` 在整文件接受后审计；NULL、删除与末尾回退可能让两者
差异很大。维度 `D>0` 来自已解析 schema/配置，并在读取时与实际向量核对。

```text
B = 1
code_len(D) = ceil(D*B/8)
row_base_bytes(D) = ceil(D/8) + 4 + 4 + 8
K_recommended = clamp(next_power_of_two(ceil(4*sqrt(N_plan))), 256, 16384)
K = min(K_recommended, floor_power_of_two(N_sample_accepted))
S = clamp(ceil(N_plan*row_base_bytes(D)/T_seg), 1, min(S_max,K))
target_segment_ordinal(c) = floor(c*S/K), 0 <= c < K
```

默认 `K` 启发式保持 2 的幂，reader 不应对其他受支持的显式配置强加此条件。
公式仅用于规划输入和已接受样本均为正的情况。显式不兼容 `K` 也可直接拒绝，
记录最终实际选择。空输入/样本按 §5 处理，不能计算 `log2(0)`。Stage 0 估算 `K/S`，
Stage 1 在样本资格确定后冻结实际值。边界、乘法与对齐均检查溢出；预算和 `S_max`
须为正，非空计划满足 `1<=S<=K`。

`T_seg` 推荐调优范围为 256～512 MiB，基础估算未计标量、目录、重复的变换与对齐，
不能保证字节上限或分区均衡。`P_target` 是独立 Chunk payload 目标，范围为
512 KiB～2 MiB，初始默认 2 MiB。纯向量行容量约为
`floor(P_target/row_base_bytes(D))`，实际切块计入标量基数和全部载荷开销（§9）。
reader 依据 VectorConfig 和目录计算长度，不能依赖编译期常量。质心表占 `K*D*4`
字节，稠密旋转另占 `D*D*4`；`K_max` 不保证特定硬件缓存驻留。

1000 万规划行、`T_seg=256 MiB`，忽略 `S_max/K` 限制和基础载荷之外的开销时：

| D | 每行 Codes 字节 | 每行基础字节 | 估算 S |
| --- | --- | --- | --- |
| 384 | 48 | 64 | 3 |
| 768 | 96 | 112 | 5 |
| 1024 | 128 | 144 | 6 |
| 1536 | 192 | 208 | 8 |

最终计划保存 `N_plan`、预算、实际 `K/S`、`RANGE_UNIFORM` 路由版本、`M` 个 task
的分配及输入 ID 映射。文件分配互斥且完整，Map worker 不能自行改变计划。

## 5 Stage 1：轻量采样与前置资格检查

利用 Parquet 元数据选择有界的文件、row-group 或 Page 样本，只读所需向量数据。
采样须遵循可解码的 Page 边界，考虑嵌套向量表示和字典，并计量实际读取字节，不能
把抽样行比例等同于 I/O 比例。如果 reader 尚不能按 Page 有界采样，应使用明确受
预算约束的 row-group 采样，或报告采样策略无法执行；不能静默变成第一遍全量扫描。

position deletes 与查询共用 URI 匹配、sequence 规则和物理行号语义。大小不同的
文件保持按行权重；记录选择算法、seed、概率/权重、样本数量和可复现输入顺序。
256K～1M 条向量及低于 5% 的源 I/O 是大表的调优目标，不是通用保证；小表与 Page
粒度须有明确上限和计量。预算同时限制解码后的样本字节数和行数。

NULL 向量沿用扫描路径不可搜索行的行为。维度错误、文件损坏或不支持的源语义显式
失败。扫描仍能正确处理的不可编码向量触发整文件回退，包括 TIDX 策略下的 cosine
零向量。Equality deletes 和不支持的 deletion vectors 仍报错，不能靠 `scan_files`
获得当前扫描器没有的能力。Locator 允许每文件最多 `2^32` 个物理行，最大零基行号
才是 `2^32-1`，与删除后剩余行数无关。

采样不能证明整文件资格。尽量排除已知回退文件的训练贡献，但后续失败可撤回整个
文件输出而不重新训练；这影响样本代表性，不影响正确覆盖。

空样本不证明没有可搜索行。应按明确预算重试采样、诊断失败，或发布显式 scan-only
代，把未证实文件全部列入 `scan_files`；不能捏造质心或凭空声明索引覆盖。最终没有
索引向量的代使用 `segments=[]`、`training=null`、`cluster_routing=null`；被实际
证明无可索引行的文件可保留在 `indexed_files`，计数为零。即使发布元数据省略训练，
构建记录仍可保留已经生成的训练产物。

已实现的采样器（Stage 1，`tarn-index-build::sampling`）采用 §5 的显式有预算
row-group 策略，因为读取器无法解码到 column chunk 以下。`ROW_GROUP_PRIORITY_V1`
为每个固定文件的全部 row group 计算带 seed 的优先级，在行数/解码字节/物理读取
三项预算内贪婪选取，最后一个组可以裁剪为带 seed 的行子集；无论是否裁剪，物理
字节按整块计费。position deletes 原样复用扫描路径的 URI 匹配与 sequence 规则；
NULL 向量沿用扫描器的 validity 语义；维度错误显式失败；有限性被破坏的有效向量
作为不可编码排除并计数（其文件待 Map 落地后走整文件回退）。非空固定输入上的空
可用样本显式失败并耗尽重试预算；只有 `N_plan` 为零的输入才声明 scan-only 结果。
采样预算是 driver 层的运行期旋钮（有文档化的默认值），不是计划字段：计划固定
的是输入，而不是单次运行读取它们所花的资源，恢复运行可以使用不同预算（持久
契约是训练产物，不是样本）。

## 6 训练并冻结索引参数

不可变训练产物至少记录：

```text
training_id、artifact_version、index_generation
vector_field_id、dimension D、metric、bit width B=1
normalization、zero_vector_policy
训练/分簇/查询选簇算法版本与设置
实际 f32 旋转矩阵 R 及应用约定
按 global_cluster_id 排列的实际 f32 质心、实际 K
量化版本、位序、并列处理与数值约定
采样来源与训练诊断
```

Mini-batch K-Means 是候选 trainer，不代表已冻结库依赖。L2 分配和查询选簇最小化
`||x-c||^2`，等价于最大化 `2*dot(x,c)-||c||^2`；不能只比较点积。Cosine 先归一化
再旋转，并明确质心和训练约定；输入归一化并不使普通均值质心等长。普通 IP 保留
向量长度，需要单独定义并评估分配与选簇规则。

在一致坐标空间生成正交旋转并训练质心，不能把 RaBitQ 的旋转生成描述为训练
embedding 模型。编码前冻结实际 f32 参数，并明确确定性并列规则，例如最小簇 ID。
仅保存 seed 不能跨库版本恢复同一变换。样本不足时按 §4.2 降低 `K`，或拒绝显式
不兼容配置；空簇仍合法——训练器通过分裂最大簇来补空簇，只有无簇能分出一个点时
才保留原质心。

已实现的训练器（Stage 1，`tarn-index-build::train`）把选择冻结进每个产物的
诊断 JSON：`LLOYDS_V1`——对旋转后的样本做全批 Lloyds k-means，至多 10 轮，
从样本中带 seed 选取互异初始质心，按 metric 规则分配并以最小簇 ID 决胜并列，
全程 f64 累加，每条点积在 8 条独立 f64 lane 上求和，后端无需 target-feature
即可向量化，并做 FAISS 式空簇分裂（`FAISS_SPLIT_V1`）：每轮均值更新后，
每个空簇复制最大簇的质心，两者按坐标奇偶以 ±1/1024 对称缩放，捐赠簇的记账
计数减半，使下一轮分配看到两个不同质心（L2 下分裂面正好穿过捐赠簇质心）；
捐赠簇取计数最大者、并列取最小 ID（FAISS 用种子 1234 的随机流按比例抽取），
没有簇拥有两个点时空簇保留原质心；
`GAUSS_GRAM_SCHMIDT_V1`——带 seed 的 `f64`
高斯矩阵经 Gram–Schmidt 正交化，按行主序存为 `f32`
（`TransformKind::DenseF32RowMajor`），在 metric 预处理之后按
`y[i] = Σ_j R[i][j]·v[j]` 应用。metric 约定：L2 以最大化 `2·dot(x,c) − ||c||²`
分配；普通 IP 最大化 `dot(x,c)` 并保留向量长度；cosine 在旋转前对每个向量做
单位 L2 归一化，以单位向量的 IP 训练（`Normalization::UnitL2`）。零范数向量
无法归一化，作为不可编码离开样本；全部不可编码时显式失败。样本不足时按 §4.2
下调冻结参数（`K = min(plan K, floor_power_of_two(sample))`、
`S = min(plan S, K)`）；不可变的计划记录绝不被改写——实际路由写入完成记录，
Map 消费的最终计划对象属于后续阶段的产物。

训练过程在运行中和冻结后都可观测。每轮 Lloyds 迭代以 `info` 级别报告收敛
遥测——改变分配的行数、metric 目标值、空簇数、分裂数与最大质心移动量；最终
摘要（收敛到不动点还是撞上迭代上限、最后一次目标值及其方向、簇大小分布的
min/median/p90/max/empty）连同采样来源一起冻结进产物诊断 JSON。簇大小分布
正是 §10 构建报告要求的事实。这些观测绝不改变冻结参数。

Map 前持久化训练产物和最终计划，包括实际 `K/S` 与路由版本。

第一期冻结了不可变训练产物（version 1，小端；`crc32c` Trailer 覆盖其前全部
字节，对象长度恰为 `header_len + (D*D + K*D)*4 + 16`）：

```text
Header
  0  magic u8[4] = "TTRN"
  4  artifact_version u16 = 1
  6  reserved u16 = 0
  8  header_len u32               // 旋转矩阵的起点
 12  index_generation u8[16]
 28  training_id u8[16]
 44  vector_field_id i32
 48  dimension u32
 52  global_num_clusters u32
 56  metric u8                    // 0=SquaredL2 1=InnerProduct
 57  normalization u8             // 0=none 1=unit_l2
 58  zero_vector_policy u8        // 0=RAW_SCAN_FALLBACK
 59  assignment_rule u8           // 0=LOWEST_CLUSTER_ID
 60  selection_rule u16           // 1=METRIC_SPECIFIC_V1
 62  bits_per_dim u8              // 1
 63  transform_kind u8            // 0=IDENTITY 1=DENSE_F32_ROW_MAJOR
 64  quantizer_version u16        // 1
 66  reserved u16 = 0
 68  diagnostics_len u32
 72  diagnostics UTF-8 bytes      // 恰好结束于 header_len
Rotation  f32[D * D] 行优先，y[i] = sum_j R[i][j] * v[j]
Centroids f32[K * D] 按 global_cluster_id 排列
Trailer (16 B): crc32c u32 | reserved u32=0 | magic "TTRN" | version u32=1
```

恢复的参数按质心重建经过校验的 RaBitQ 上下文；编码期的 `Arc` 身份从不被
序列化，从存储恢复的 codes 通过经过校验的 `RaBitQ::restore_code` 构造器
重新挂接。该布局由 `tarn-index` 的固定格式测试样本钉住。worker 核对绑定并
使用相同参数字节。每个 TIDX 保留实际旋转和所属范围的全部质心，包含空簇，以支持
独立解码。编码开始后替换参数或静态分区，必须新建 generation 并重新编码。

## 7 Stage 2：一次全量扫描、Spill 与文件接受

`M` 个 Map task 各自负责互不重叠的完整文件集合。按固定 schema 和可见性读取向量
及配置的标量列，每条可索引行依次执行：

```text
原始向量 → 预处理 → 旋转 → 唯一全局簇
  → 残差 → RaBitQ codes、bias、multiplier
  → segment_ordinal = floor(global_cluster_id*S/K)
  → 对应 ordinal 的有界 Spill 缓冲
```

暂存记录逻辑上包含 `global_cluster_id:u32`、`input_file_id:u32`、
`physical_row_offset:u32`、`bias:f32`、`multiplier:f32`、`ceil(D/8)` 个 code
字节，以及含 NULL/NaN 状态的类型化标量值。输入 ID 通过计划解析，最终本地 file ID
和 term ID 由 Reduce 分配。字符串使用版本化长度或 offsets/value 区，因此不能
假定完整记录定长；向量部分定长不代表标量不占空间或受维度限制。编码后无需保留
整列原始向量。

已实现的 Map 阶段（`tarn-index-build::map`，2026-11）做出如下选择：分配规则
`WHOLE_FILE_CONTIGUOUS_V1` 按 `input_file_id` 顺序把整文件打包为不超过
`files_per_task` 的连续 task，冻结为版本化的 `map-assignment.json` 记录，恢复时
原样复用（绝不重新划分）；每个 attempt 拥有 spill key
`indexes/<index_id>/staging/<generation>/seg_<ordinal>/from_task_<task>_<attempt>_<part>.spill`，
经 `create_new` 天然不可变；编码在冻结产物上复用训练器完全一致的
预处理/旋转/指派约定（`map.rs` 的 `Encoder`，L2 质心范数提出循环外但逐位一致）；
记录在全局上限（`max_buffered_records`）内缓冲，按 `max_part_bytes` 轮转
per-ordinal part，信号量限流的不可变上传对扫描施加反压；MapBudget 各项是
driver 级运行参数，不是 plan 字段。task 结果是每个 attempt 一条
`MapTaskRecord`，落在 `builds/<plan>/map-results/<task>/<attempt>.json`，
在其命名的全部 part 持久化之后写入；数值级不可编码的行（非有限坐标、cosine
下零/非有限范数）终止该文件扫描并整文件回退，而读取错误、损坏与 schema 违规
直接失败 attempt。spill part 只承载向量记录（`scalar_field_count = 0`）；
标量载荷留待未来的记录布局版本。

### 7.1 Spill 编码与清单

每个 spill 带版本化 header，标识 generation、training、task、attempt、part、
目标 ordinal、维度/位宽、记录布局、标量 schema，以及输入文件映射/计划身份。
分配前校验 header 和记录长度；记录按声明的标量编码独立解析。首次读写实现通过
fixtures 冻结精确 header/record 字节布局，不直接序列化 Rust 原生结构。

固定 16 字节小端 Trailer：

```text
record_count:u32 | crc32c:u32 | magic:"SPL0" (4 B) | reserved:u32=0
```

第一期冻结的 header（version 1，小端；`crc32c` 覆盖 header + records，
不含 Trailer）：

```text
  0  magic u8[4] = "TSPL"
  4  header_version u16 = 1
  6  reserved u16 = 0
  8  header_len u32               // 到输入文件映射末尾
 12  index_generation u8[16]
 28  training_id u8[16]
 44  plan_id u8[16]
 60  task_id u32
 64  attempt_id u32
 68  part_id u32
 72  target_ordinal u32
 76  dimension u32
 80  global_num_clusters u32
 84  num_segments u32
 88  record_version u16 = 1
 90  scalar_field_count u16       // 第一期为 0；非零显式拒绝
 92  bits_per_dim u8              // 1
 93  reserved u8[3] = 0
 96  input_file_count u32
100  reserved u64 = 0
108  输入文件条目，每条 { input_file_id u32, identity_len u32, identity }
```

第一期 record 布局（version 1，纯向量，定长 `20 + ceil(D/8)`）为
`{ global_cluster_id u32, input_file_id u32, physical_row_offset u32,
bias f32, multiplier f32, code bytes }`。对象长度恰为
`header_len + record_count * record_len + 16`。以上布局由 `tarn-index`
的固定格式测试样本钉住。

CRC32C 覆盖前面的全部 header/record 字节，不含 Trailer。reader 校验魔数、保留
字节、版本、对象长度、完整记录边界、解析条数、参数绑定和 CRC。接受清单记录对象
key、长度、checksum 与条数，因此也绑定 Trailer 中的值。达到字节预算或 u32 条数
上限之前切换 part；part ID 与字节计算均不得回绕。完成不可变上传后才发布描述符。

### 7.2 整文件与 attempt 接受

记录写入有界文件级暂存，或带 `input_file_id` 标签的 runs。只有完整处理成功后
才能接受文件。最后一行触发回退时，须在 Reduce 输出前排除该文件在所有 segment
spill 中的先前贡献。混合 spill 可以保留，但必须在归并前按显式接受文件集合过滤。
当前文件被拒绝后仍处理同任务其他文件，不能因此静默漏掉后续输入。读取/损坏错误
导致 attempt 或构建失败，不能伪装成成功空文件。

Map 结果报告所有分配文件的结果、索引行数、回退原因，以及 spill 描述符或显式空
贡献。Driver 收集全部结果，为每个 task 选择恰好一个完整成功 attempt，再冻结
文件/attempt 接受清单，其覆盖必须等于计划输入。重试 key 隔离，CRC 有效不意味着
该 attempt 已胜出。未来按 row-group 分任务时仍须跨范围执行整文件接受。

Reducer 只消费胜出对象与已接受文件。接受清单不可变，每个 Reduce 结果记录其身份。
替换任何已接受输入都须生成新清单身份，并使依赖它的 Reduce 结果失效；不能混合
不同接受清单产生的输出。

已实现的接受逻辑（`tarn-index-build::manifest`，2026-11）：全部 task 各有一条
被接受的记录后，Driver 仅从这些记录推导清单内容（`AcceptedManifest::derive` ——
胜出的 task/attempt 对、indexed 与 scan 文件列表、spill 描述符、显式空 ordinal），
在 `builds/<plan>/accepted/<manifest_id>.json` 下一次性持久化；每次恢复都对冻结
清单做端到端校验——逐条重读被选中的 task 记录并对照持久 part 重新核验，再重新
推导内容并比较。冻结清单整体复用、绝不替换：不再能推导出清单内容的 task 记录
会导致校验失败，而不是重新冻结，因此 Reduce 消费者可以安全绑定 `manifest_id`。

训练后发生文件回退，不改变质心和路由。大簇不能成为丢行、改分配或把文件列入补扫
的理由；格式无法表示和底层写入失败仍须明确处理。

## 8 Stage 3：按静态分区有界 Reduce

`S` 个逻辑 Reduce task 各负责一个 ordinal。执行并发度独立于 `S`，同进程或临时
多机 worker 不改变任务身份。各自读取接受的 spill 描述符，执行 §7.1 校验，并过滤
全部被拒文件的贡献。

按 `(global_cluster_id, input_file_id, physical_row_offset)` 生成有界本地 runs，
再以受限 fan-in 多路归并。检查重复源行身份，不对来自不同源行的相同值去重。逐簇
流式生成连续 Chunks，不把整段或整簇载入内存。Reduce 只读暂存及冻结计划/参数，
不读源 Parquet。

静态路由均分簇 ID，不均分行数或字节数。一个簇也可能容纳近乎全部已接受行，所以
`T_seg` 不约束 reducer 内存或最终对象大小。通过 spill、反压和有界 multipart
upload 控制工作集。超大簇仍与该 ordinal 的其他簇共处一段，不存在独占大簇特例，
也不在 Map 后重新均衡分区。

归并不重新训练或量化。每条记录的全局簇须属于当前分区，源文件须已接受。空分区
产生经过校验的空结果，不写 TIDX；每个 ordinal 都必须有一份胜出的成功完成记录，
空分区也不例外。

已实现的 Reduce 阶段（`tarn-index-build::reduce`，2026-11）冻结了这些选择：worker
只消费接受清单的描述符（其结构不含 Source 句柄，读源 Parquet 在类型上不可表达），
并在记录进入归并前按冻结绑定重新校验每个 spill part；混合 spill 的排除在 run
形成前按清单的 indexed 文件集过滤。排序在有临时盘上形成有界本地 runs（固定宽度
`TRUN` run 格式，受单 run 字节预算约束），经受限 fan-in（每个 run 一个读缓冲，
超出 fan-in 时多轮归并）多路归并。记录按簇流式写入连续 Chunks（`P_target`
payload 目标，每个 Chunk 至少一行），路由区间内的每个簇——空簇在内——按本地升序
全部写入；重复源行身份令该次 attempt 失败。segment 的 `FileManifest` 恰为该
ordinal 贡献了记录的计划文件，按 `input_file_id` 升序排列；locator 的
segment-local `file_id` 即其名次，跨重试确定不变；计划的规范 URI 兼作文件的不可
变内容身份（固定的 Iceberg 数据文件不可变；未来哈希方案可在不改变格式的前提下
扩展这个不透明字段）。空 ordinal——无接受 part，或全部记录被整文件回退排除——
持久化显式空结果，不生成 TIDX。

## 9 组装字典、Chunks 与 segment

Segment 成员已经冻结。重放本地临时记录或持久 spill，生成完整类型化排序字典，
分配最终 `term_id` 与 segment-local `file_id`，再编码 Chunks。这些遍历不读取源
Parquet。FileManifest 把本地 ID 绑定到原不可变源身份；跨段回表按该身份聚合，
不能使用未限定 segment 的本地 file ID。

每个 Chunk 只含一个簇的行，codes、因子、locators 和 postings 使用相同局部行序。
LocalScalarIndex 采用原生 Dense Bitset：当 `n=chunk.row_count` 时，每个存在的
term posting 和 NULL/NaN mask 长度均为 `ceil(n/8)`，LSB-first，末字节无效位为零。
存储的空 mask 仍占固定长度。完整 posting 目录中缺失的 term 表示空集合；三值逻辑
不变。ClusterEquality 作用于簇域，保持独立版本化位图编码。

Dense 标量载荷取决于不同值数量，不仅取决于字段数：

```text
scalar_bitmap_bytes(n) = ceil(n/8) * sum_f(t_f + 2)
```

`t_f` 是该字段在当前 Chunk 出现的 term 数；两个 mask 分别是 NULL 和 NaN，不适用
时全零。目录、segment 字典和对齐另计。8192 行且某字段每行取值都不同时，仅 term
postings 就需 8 MiB；“每字段每行 1/8 B”或固定安全系数无法覆盖这种增长。

按实际编码字节在 `P_target` 软目标下形成 Chunks，计入 header、子段目录、全部数组/
mask 和内部 padding。评估候选 Chunk 大小时也须保持有界内存。高基数字典可以
spill；配置策略可显式禁用某字段索引能力，使依赖它的谓词回退扫描，但不能截断
字典/postings 后宣称完整覆盖。单行 payload 超过软目标时，仅在明确 reader/writer
资源上限内允许；记录或元数据无法表达时显式失败或按支持的能力降级策略处理。

Chunk 绝对起点按 4096 字节对齐，热点数组相对起点按 64 字节对齐。
`stored_len=align_up(payload_len,4096)`。CRC 和缓存值包含内部 padding，不含
尾部对齐 padding；内存基址仍需对齐 buffer 或支持非对齐的执行路径。Payload 调优
范围为 512 KiB～2 MiB，初始默认仍为 2 MiB，不是 reader 的格式常量。空簇不写
Chunk，小簇不填假行；数组长度由存储的维度和行数计算。

对于 ordinal `j`，定义 `start=ceil(j*K/S)`、`end=ceil((j+1)*K/S)`。非空 segment
的 Centroids 与 ClusterDirectory 按顺序包含该范围全部全局簇，包括空簇。
本地 `cluster_id=c-start`。空簇使用 `vector_count=0`、`first_chunk_id=0`、
`chunk_count=0`；非空簇拥有连续 Chunk 范围，无缺口、无重叠地覆盖
`[0,vector_count)`。`nprobe` 统计所选全局质心，也包括最终发现为空的质心。

最终 meta 内联：

```json
{
  "cluster_routing": {
    "version": 1,
    "strategy": "RANGE_UNIFORM",
    "num_clusters": 4096,
    "num_segments": 8,
    "empty_segment_ordinals": [3]
  }
}
```

`segments[]` 把每个非空 ordinal 映射到唯一不可变 segment UUID、key、长度和元数据
描述符。其 ordinal 与显式空 ordinal 恰好互斥划分 `[0,S)`；缺项是损坏，不是隐式
为空。不再读写独立 `cluster_routes` 对象。零索引向量代改用 §5 的 null 路由/训练
契约。

## 10 完成并校验不可变产物

顺序写入每个 TIDX 的 Prefix、Chunks、metadata sections、Footer、Trailer。
计算偏移、对齐和 CRC，再使用读取器独立于 writer 的计账进行验证。检查局部/全局
簇绑定、文件引用、行数、数组/位图行域、字典完整性、locator 和全部字节范围。

通过有界的不可变对象 writer 上传，不能使用现有接收整份 `&[u8]` 的 catalog 写接口。
完成上传后才记录完成。基线发布门槛以有界回读校验远端对象身份/长度和全部必需
section/Chunk 校验和，并将这次额外索引读取计入成本。未来经过验证的端到端上传
checksum 契约可以替代冗余回读，但一次成功尾读不能证明所有 payload 都正确。

已实现的上传路径（2026-11）先把 segment 编码进本地临时文件，再经 storage 层的
有界流式 writer 上传（`ObjectStore::create_new_streaming`，单次 PUT 与 multipart
complete 均带 `if_not_exists`；guarded `fs`/`ram` 后端在整个上传期间持有排他写锁
并以原子改名提交），上传过程中流式计算对象 CRC——完整对象从不以内存字节数组存在。
worker 的回读按有界 range 读走一遍 trailer、footer catalog、全部必需 section
payload 与全部 chunk payload，校验身份、长度、checksum、目录语义与 locator 边界
之后才持久化完成记录。driver 的接受与恢复独立重核远端对象的 envelope——身份、
长度与 footer checksum。

发布 meta 用带版本、object key、长度、CRC32C 和 `training_id` 的描述符引用不可变
训练，内联冻结路由参数和空 ordinal，把每个非空 ordinal 绑定到胜出的完成对象。
验证全部 Reduce 结果使用同一接受清单、训练与最终计划。TIDX 定义匹配规则；新增
record 的精确编码须有读写 fixtures，才能声明兼容。

验证整代覆盖，不能只验证 segment-local 计数：

```text
indexed_files ∩ scan_files = 空集
indexed_files ∪ scan_files = 固定快照数据文件集合
每条需要索引的源行 → 恰好一个输出 locator
每条输出行 → 恰好一个可路由的全局簇
每个非空全局簇 → 恰好一个 segment 位置
每个本地簇 → 唯一 ordinal 和精确全局 ID
非空 segment ordinal + 显式空 ordinal = 恰好 [0,S)
sum(indexed_row_count) = N_indexed = sum(segment vector counts)
```

meta 的 `indexed_files` 项包含十进制 u64 字符串 `indexed_row_count`，表示可见性
和允许的行排除处理后成功编码的数量，不是源物理行数。Segment 的 `referenced_files`
只标识文件，不声明整文件覆盖。重复一行同时漏一行，总数仍可能相同，因此输入范围
互斥、attempt 选择、文件级计账、locator 唯一性/覆盖校验必须一致。

这份完整行审计是发布门槛。查询验证固定 meta、完整 ordinal 映射及实际载入的本地元数据
和 payload；不会读取全部未选中 segment 来重复构建器的源行审计。

已实现的审计（`tarn-index-build::audit`，2026-11）把逐行身份比较做到精确：对每个
ordinal，先把接受清单命名的 spill 记录（其描述符先重新核验长度、CRC32C、头部绑定
与记录数，才允许信任其身份）流入 `TAUD` v1 固定宽度身份记录的有界外部排序；再把
segment 的 chunk payload 按同样方式流入（每个 payload 的 checksum 重新核验；簇目录
的全局 id、文件清单与计划的一致性、以及每个 locator 的边界在使用前全部检查）；最后
两条流在 `(input_file_id, physical_row_offset)` 上按序归并比较，全局簇 id 作为
payload：要求完全相等、任一侧无重复、簇归属一致。审计不读源 Parquet——它的 worker
不持有 Source store，与 Reduce 同一契约；被整文件回退排除的行不进入任何一侧，正是
Reduce 归并所用的过滤。内存由 `AuditBudget` 的 runs 界定（与 Map、Reduce 预算同一
driver 层形态）；倾斜的 ordinal 与空的 ordinal 用同样的工作集完成审计。显式空的
ordinal 必须审计为零条被接受记录。校验阶段在并发预算下派发各 ordinal 的审计并允许
逐 ordinal 重试；失败、取消、失效或产物无法重新核验都会在发布之前终止构建。

输出覆盖率、回退原因、簇大小分布、产物大小、I/O、资源峰值及训练诊断报告。抽样
ANN 查询与精确扫描 oracle 比较，将召回质量与结构正确性分开评估。是否每次构建
强制质量门槛属于策略，不是 RaBitQ 或固定 `nprobe` 自动提供的保证。

## 11 发布与查询

全部引用的不可变对象通过校验后，构造完整 index meta，binding 写入计划中的
`mount_path`、`mount_revision`、`source_name` 和 `source_revision`。CAS 前再次
读取并校验两个当前 revision；变化即 `invalidated`，读取错误也不能放行发布。
CAS 使用最初的 index-meta 条件令牌，首次发布使用条件创建。CAS 冲突结束本次发布
尝试；不能照搬 catalog 的读取/重试/upsert 循环覆盖新代。响应结果不明时，结合
已发布 generation 和持久完成记录核对；
当前已经是另一个 generation，本身不能证明更早的发布是否曾成功后又被替换。

Source、Mount 和 index meta 是独立对象，单对象条件写不能把 revision 校验与发布
合成一次原子操作：

```text
检查 Source S1、Mount M1 未变
  → Source 更新为 S2
  → 旧构建的 index-meta CAS 仍可能成功
```

CAS 成功表示完整一代已可见，不表示它适用于当前配置。查询必须将 binding 的四个
字段与本次新鲜读取并固定的 Source/Mount 记录比较；不匹配就丢弃 ANN，完整扫描
本次请求固定的源快照。已经固定旧配置的在途查询可以完成，不做在途请求撤销。
Catalog 读取失败沿用请求解析的错误策略，不能静默用旧 binding 或存储句柄绕过。

这保证按新配置解析的查询不会使用迟到的旧 meta。原始 index-meta 条件令牌还能阻止
旧构建覆盖已经发布的新代；若旧构建先赢得 CAS，新构建可能因而冲突。要禁止一切
此类迟到写，需要共同提交点或额外协调，不属于本文方案。检测到失效时不能盲删已
可见的 meta：它可能仍被旧在途请求引用，也可能已经被其他发布替换。

即使湖表推进，构建仍绑定原快照。查询必须校验自己固定的快照与发布绑定。调度器
是否取消旧表快照的构建或追加新构建，属于独立的新鲜度策略；两者都不能把旧产物
改标成新快照。Source/Mount revision 失效是强制规则，不属于这项可选的快照策略。

[查询设计](search.zh-CN.md) §5 定义基于规则的访问规划，§14 定义 ANN 执行。
默认 `auto` 请求在绑定和能力满足时可选择 `Ann`；显式 `exact` 请求使用 `Scan`。
不引入成本模型或独立的 `Hybrid` 计划：`Ann` 内的 `scan_files` 补齐同一快照的
覆盖。查询只消费已发布 meta，不读取 `completed-outputs.json` 或其他构建记录。

ANN 查询固定完整 meta，加载共享参数，全局选簇后计算所属 ordinal。只跳过显式
空分区或已加载目录中证实为空的簇；缺失映射属于错误。
Segment-local 的 ClusterEquality 汇总本文件内各个完整簇；加载所属 segment 的
元数据后，可以按正确的谓词规则裁剪整个簇。它不是打开这些 segment 前就可用的
全局摘要；更早执行剪枝需要另有明确可用的完整摘要。

候选截断前执行完整标量谓词；当前纯向量产物对带过滤的查询使用完整扫描。
第一版候选策略在各参与 segment 保留有界的 `candidate_limit >= k`，回表精排后
与 `scan_files` 结果合并。这是候选预算策略，
不是每个 segment 独立训练；精排前不按估计分数做全局截断。布局变化对召回的影响
仍需测量。精排不能找回未访问簇或此前已丢弃的候选。

第一版中，必需索引产物或精确过滤能力不可用时，本次请求丢弃全部 ANN 候选及补扫
结果，完整扫描固定源快照。损坏 segment 可能与健康 segment 引用相同源文件，
单独扫描它的引用文件会与其他贡献重叠。局部回退需要按源文件身份显式跨 segment
排除，后续再做。
缺少可选粗筛统计可以直接跳过该项优化。
取消、deadline 到期、请求资源耗尽及源数据读取失败保持停止或报错语义，不再次启动扫描。
回退复用已绑定查询和固定源 view，不刷新 catalog、快照或查询预算。

发布时不立即删除旧代或孤立上传对象。回收需要考虑活动构建、在途读者和缓存的旧
meta；自动删除启用前应另行定义保留与 GC 策略。

已实现的发布（`tarn-index-build::publish` + `meta`，2026-11）冻结了剩余选择。候选
meta 是确定性 JSON 记录（`meta_version` 1，TIDX §1.4 的布局，u64 长度与快照 id 用
十进制字符串；`object_identity` 沿用规范 URI，与 segment `FileManifest` 的内容身份
约定一致）——不含时间戳，因此恢复后的构建重新推导出逐字节相同的候选，核对时比较
内容而非仅比较 id。发布顺序为 intent → 门禁 → CAS → result：发布意图
（`builds/<plan>/publish-intent.json`，不可变 `create_new`）绑定候选的长度与
CRC32C 及逐字原始条件；driver 在写入前重新运行 §4.1 门禁；CAS 对首次发布用
`create_new`，对替换用捕获 token 的 `compare_and_swap`；结果记录
（`publish-result.json`）在确定性成功之后落盘。判定明确且绝不通过刷新修复：同一
次调用内新建 intent 下的 `ConditionNotMatch` 是冲突（判定权威）；而携带既有 intent
的 resume 重试仍然失败时报告未知——崩溃窗口使当前 generation 无法证明最初尝试的
历史。后端故障不明确时按当前 meta 核对：候选字节精确相等即确认成功；当前是另一代
则结果不可证；create 条件下 meta 缺失是可证的可重试失败，replace 条件下则是
token 已死的冲突；核对读取也无法回答时保持未知。被新代替换的构建通过自己的
result 记录保留自己的历史，且绝不覆盖胜出方；重复 resume 重新推导相同候选，
不改变任何状态。

## 12 恢复、回收与资源计账

所有恢复和复用均要求当前存活 Source/Mount revision 与计划匹配。保留产物不授权
跨 revision 复用。

| 边界 | 恢复契约 |
| --- | --- |
| Source/Mount 变化、删除或重建 | 标记 `invalidated`；替代构建使用新计划/generation |
| Catalog 校验读取失败 | 重试或失败，不能假定未变或已证实失效 |
| 参数未冻结 | 按预算对同一固定输入重新采样/训练 |
| 参数/计划冻结，Map 未完成 | 参数不变，以新 attempt key 重试缺失任务 |
| 已接受的持久 spill 存在 | 核对绑定、长度、checksum 与胜出 attempt 后复用 |
| Reduce 本地 runs 丢失 | 从已接受 spill 重建，不读源 Parquet |
| 已接受 spill 丢失或损坏 | 失败，或重跑受影响 Map 并冻结新接受清单；依赖输出失效 |
| Reduce 未完成 | 从其接受清单重试，分配新 segment UUID/key |
| 最终对象已上传并记录 | 重新核对绑定后复用，不重新训练 |
| CAS 冲突 | 保留已发布状态并报告冲突，不刷新 token 后覆盖 |
| 不明确 CAS 或响应丢失导致发布结果不可证 | resume 时以 intent + 当前 meta 核对；报告未知而非伪报成败；绝不覆盖以求确定 |

进度可区分 planned、sampling、training、mapping、reducing、validating、publishing，
以及 published/invalidated/failed/conflict/cancelled 结果。重启时核对进度、真实产物
与发布状态。本设计不宣称具备分布式租约、工作窃取或训练的细粒度 checkpoint。

预算覆盖 CPU 并发、解码向量、样本、质心/旋转、Map 分区缓冲、在途上传、排序
fan-in、Dense Bitset/字典、delete 映射、元数据、临时盘与 staging 字节。不能为每个
`M*S` 配对分配无界缓冲。现有读取字节 limiter 无法单独约束这些工作，接纳前须反压。

分别报告采样读取、正常全量扫描、重试读取、staging 写读、本地 spill、最终上传和
索引校验回读。成功路径在采样后投影向量/标量列一次，后续按需重放编码暂存；它省去
一遍源扫描，却增加持久 shuffle I/O，需要实测取舍。

发布或终止放弃后，只有不存在仍消费暂存的活动/可恢复任务，才能回收 staging。
Bucket 1～2 天 TTL 是可选运维策略，不是正确性保证：须长于允许的构建/恢复窗口，
或明确使更老构建不可恢复。Generation 前缀隔离不授权删除仍活跃的输入。已发布旧
segment/training 使用面向在途读者和缓存 meta 的独立保留策略，不能套用 staging
TTL。清理可独立于 CAS 重试。

## 13 实现接缝与验收

- 扩展一次性 Mount/Source 解析，保存两个 catalog revision 及持久的表、快照、
  schema 和文件身份，增加权威 revision 校验与查询 binding 检查；复用 Parquet
  按字段 ID 读取和物理行定位。
- 与查询共享 position-delete 可见性和行资格；不另写一套删除、NULL、非法或极端
  向量的解释。
- 围绕现有 `tarn-index` 原语补训练/旋转、冻结参数恢复和批量编码。TIDX 读写需恢复
  正确量化上下文，不能反序列化 Rust `Arc` 身份。
- 增加有界不可变上传、持久 spill 读写与接受清单；发布记录、传输和进度分别承担职责。
- 增加有预算的 Parquet Page/row-group 采样；已有扫描能力不代表已经支持向量 Page
  随机采样。
- 编排模块与首个实现一起创建，不为流水线图预建占位 crate。

验收覆盖跨 worker 共享参数、完整文件分配、单文件跨 segment、算术路由和 ordinal/UUID
区分、倾斜超大分区的有界流式输出、空输入/样本/簇/分区、末尾整文件回退、重复
attempt、丢失/截断/损坏 spill、溢出与变长标量编码、不可变 Reduce 重试、本地 runs
丢失、接受清单替换及依赖输出失效。验证 Dense 位序/尾位、高基数字节计账、标量
能力降级、locator 精确覆盖和各 metric 选簇规则。覆盖持久边界崩溃、源变化及 CAS
竞争。Reduce 不得读取源 Parquet；无重试路径在采样外仅有一次全量扫描。查询回退
不能重复源行。以扫描 oracle 测召回，报告吞吐、内存/临时盘峰值、staging 放大、
segment/Chunk 大小与查询扇出。

另外覆盖采样、编码、归并、上传、恢复及最后一次校验到 CAS 之间的 Source/Mount
变化，包括凭证/缓存策略变更、相同 spec no-op、修改后改回、删除重建及 catalog
读取失败。验证 `invalidated` 终态与迟到 worker 产物拒绝；新配置查询拒绝迟到旧
meta，已固定的在途查询可完成。无 catalog 变更的快照推进保持独立语义。

## 14 首次实现时需要冻结的选择

静态归属、整文件接受、持久 shuffle、有界 Reduce、覆盖和发布不变量已经确定。
实现和测量仍需选择：

- trainer/旋转库、各 metric 规则、初始化、停止条件、采样概率/预算、seed 与小样本
  策略；
- 源身份，以及计划、训练、spill header/record、任务/接受/完成清单的精确版本化编码；
- `S_max`、资源上限、segment/Chunk 目标调优、标量能力策略、候选预算和有界上传实现；
- 源快照新鲜度策略、revision 校验间隔、质量门槛、保留/恢复窗口和用户构建 API。

这些选择须保持单一冻结参数集与路由计划，每条索引行唯一归属一个簇和 segment，
完整文件覆盖，以及原子发布。

Stage 0→1 实现已把其中一部分随测试冻结：训练器（`LLOYDS_V1`）、旋转生成
（`GAUSS_GRAM_SCHMIDT_V1`）、各 metric 的分配规则、采样策略
（`ROW_GROUP_PRIORITY_V1`）与 driver 层预算旋钮（默认值已文档化）、
attempt/产物身份方案（逐 attempt 完成记录 + generation 作用域训练 key），以及
用户入口（`tarn index-build` / `tarn index-resume`）。Map 实现冻结了它的部分：
分配规则（`WHOLE_FILE_CONTIGUOUS_V1`，由 driver 参数打包并持久化为独立记录）、
spill key 布局
（`indexes/<index_id>/staging/<generation>/seg_<ordinal>/from_task_<task>_<attempt>_<part>.spill`）、
task 记录与接受清单的 JSON schema（版本 1），以及 MapBudget 旋钮
（`max_buffered_records`、`max_part_bytes`、`max_inflight_uploads`、
`max_inflight_decode_bytes`、`check_every_row_groups` —— 默认值已文档化，
driver 层）。Reduce 实现冻结了它的部分：逐 ordinal 的 task/record/output 身份
方案（`reduce-results/<ordinal>/<attempt>.json`、`completed-outputs.json`、
`generations/<generation>/segments/<segment_id>.tidx`）、reduce 记录与输出清单的
JSON schema（版本 1）、本地排序 run 格式（`TRUN` v1、固定宽度记录、可丢弃的
本地临时盘）、segment-local file-id 规则（贡献文件按 `input_file_id` 升序，
名次即本地 id，URI 兼作内容身份），以及 ReduceBudget 旋钮（`max_run_bytes`、
`merge_read_buffer_bytes`、`max_fan_in`、`upload_chunk_bytes`、
`upload_concurrency`、`temp_dir`、`check_every_parts` —— 默认值已文档化，
driver 层）。Stage-4 实现冻结了它的份额：审计 run 格式（`TAUD` v1，12 字节固定
宽度身份记录，可丢弃本地磁盘）与 `AuditBudget` 旋钮（`max_run_bytes`、
`run_buffer_bytes`、`max_fan_in`、`temp_dir`、`check_every_objects`）、index-meta
JSON schema（`meta_version` 1，确定性字节）、publish intent/result 记录 schema
（版本 1）及其对象键、判定分类（`published`/`conflict`/`unknown`，含新建 intent 与
resume 的区分），以及 §11 的核对规则。仍未决：默认值之外的实测预算、质量门槛、
保留窗口，以及消费已发布 meta 的 ANN 查询路径。

## 15 实现分期与验收条件

按五个可独立评审的里程碑推进。早期可以限制支持的配置，但须如实声明能力，并保持
最终身份、覆盖和发布契约。首个执行模型使用单进程 Driver，不降低文件接受或持久化
要求。

| 阶段 | 交付内容 | 验收条件 |
| --- | --- | --- |
| 1. 规划与格式（2026-11 已实现） | 参数规划、不可变身份、静态路由、训练/spill 编码，以及最小纯向量 TIDX 读写 —— 已在 `tarn-index` 交付（`plan`、`routing`、`identity`、`training`、`spill`、`tidx` 模块），fixtures 提交于 `tests/fixtures/`，第一期实验结果见 `crates/tarn-index/docs/feasibility.md` | 读写 fixtures、损坏/截断检查；覆盖任意支持维度、溢出、空代/分区/簇；明确标量能力声明与未知版本处理 |
| 2. 单进程完整构建 | 有预算的采样/训练、Map 持久 Spill、接受清单、有界 Reduce、校验与 CAS，以及持久边界恢复 —— Stage 0→1 链路（2026-11）、Map 阶段（2026-11）与直到冻结输出清单的 Reduce 阶段（2026-11）已在 `tarn-index-build` 实现：有预算的 row-group 采样、带 seed 的训练器、冻结训练产物 + 逐 attempt 完成记录、冻结的整文件 Map 分配、一次全量扫描与有界 spill 持久化、基于持久记录的逐 task attempt 选择、不可变接受清单，以及 Reduce——按接受清单对每个 ordinal 的有界归并、流式组装不可变 TIDX 与显式空结果、带 worker 侧有界回读的有界上传、逐 ordinal 完成记录与冻结输出清单——以及 Stage 4：整代校验（产物重新核验、精确的逐行 spill↔locator 身份审计）与 index meta 的 CAS 发布（publish intent/result 记录及其核对规则）——全部由单进程 Driver（revision 门禁、有界周期检查、协作取消、记录驱动恢复）推进，根二进制提供 `tarn index-build`/`tarn index-resume` | 固定小快照每条合格行恰好一个 locator；末尾回退、重复 attempt、进程重启、revision 变化、CAS 冲突与不可证的发布结果均正确；倾斜且大于内存的 segment 仍可有界完成 |
| 3. ANN 查询接入 | Meta 绑定、选簇、算术路由、Chunk 读取/缓存、RaBitQ 候选、Parquet 精排与补扫合并 | 与扫描 oracle 比较行身份、精排与回退；召回单独报告；产物损坏、绑定过期或不支持谓词时丢弃全部 ANN 并完整扫描固定快照 |
| 4. 标量过滤 | 完整字典、Dense postings、NULL/NaN 掩码、三值谓词执行和可选簇剪枝 | 候选截断前执行完整谓词并做差分验收；高基数数据按实际 payload 和内存预算处理，能力降级显式声明 |
| 5. 多机与性能 | 将已有 task 契约运行在多机上，优化有界调度/传输及实测热点 | 跨机重试/崩溃保持唯一覆盖与不可变输出；测量吞吐、请求数、I/O 放大、尾延迟和资源峰值 |

第一期同时做小规模可行性实验，验证 Page 采样真实 I/O、metric/旋转/质心正确性、
训练质量和 Dense 位图大小增长。在生产 ANN 服务接入前先用离线精确查询对比，让
结果能及时影响调优和实现选择。精确 header/record fixtures 随可工作的 reader/writer
落地，不预建占位 crate，也不提前承诺格式兼容。

固定格式测试样本保存确定的字节和独立指定的预期解析值，防止同版本布局或语义变化
被同时修改的 writer/reader 掩盖。当前没有已部署 TIDX 文件需要迁移，第一期不要求
多版本兼容层。已发布持久格式保持其声明版本的含义；Spill/构建恢复可以拒绝软件
版本变化，除非明确支持该恢复兼容性。

第二期已经包含整文件原子接受、唯一 attempt 选择、不可变 Reduce 输出、有界内存
及 revision/CAS 防护；若拖到多机阶段才补，会改变核心协议。持久边界恢复可以重跑
整个 task，无需提前引入分布式租约或细粒度 checkpoint。暂存从一开始走 storage
抽象，小测试可用本地 backend，并完成对象存储集成验证。

第二、三期可先支持明确 metric 范围的纯向量构建。依赖未提供标量索引的查询执行
完整扫描，不能先 ANN 截断再应用该谓词。第四期在既有查询语义下增加过滤加速。
硬件专用 SIMD、更激进的范围合并、缓存调优与多机调度围绕实测瓶颈推进，不放宽
前期正确性与资源验收条件。
