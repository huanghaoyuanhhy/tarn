# TIDX 伴生索引格式设计

[English](tidx.md)

文件后缀为 .tidx，魔数为 ASCII TIDX。
TIDX 是 Tarn 写入对象存储的不可变伴生索引，与源 Parquet 文件解耦，提供基于
物理行号定位的 IVF 与 RaBitQ 向量检索，以及评分前的精确标量过滤。
NVMe 保存可丢弃缓存，对象存储保存权威索引。

本文定义 TIDX 的持久格式和读取契约。固定结构给出精确字节布局，变长组件给出逻辑
字段和编码约束，具体 record 编码随组件 version 冻结并用固定格式测试样本验证。
[索引构建设计](index-build.zh-CN.md) §15 的第一期已在
[tarn-index](../crates/tarn-index/README.md) 实现本文的纯向量切片：尾部双锚点
（§3）、纯向量 Chunk 布局（§4）、`VectorConfig`/`FileManifest`/
`ClusterDirectory`/`ChunkDirectory`（§6.4、§5、§8）、流式 segment
writer 与完整校验 reader，并由已提交的固定格式测试样本钉住。查询路径已于
2026-11 接入（有界范围读取 + 共享校验逻辑，见 [search 设计](search.zh-CN.md) §14.3
与 `tarn-index::tidx::bounded`）。格式 major 2 删除了 per-segment 的
Centroids/Transform section——共享 training 产物成为质心与旋转的唯一权威——
并将 section kind 密集重编号，同时给每个 Chunk 增加 SQ8 refine 区段
（§6.5、§8.2）。从未部署过 TIDX 文件，无需迁移。

## 1 核心设计原则与规格边界

### 1.1 核心边界表

| 维度 | 规格决策与约束 |
| --- | --- |
| 文件定位模式 | 尾部自描述结构：16 B Prefix、64 B Trailer，根入口在 Footer |
| 不可变性契约 | .tidx 发布后禁止原地修改；快照变更、Compaction、重训练或布局变化分配新 index_generation 和对象 key |
| 发布入口 | 不可变 meta 版本链：原子创建下一版本提交完整的一代索引 |
| Cluster 归属 | 每个非空 Cluster 完整归属一个 segment，禁止跨 segment；多个完整 Cluster 可共用一个 segment |
| 读取与缓存单元 | Chunk 是 I/O、CRC32C 和 Foyer 数据缓存单元；非空 Cluster 可包含多个 Chunks |
| 对齐规范 | Chunk 绝对起点按 4 KiB 对齐；热点数组相对 Chunk 起点按 64 B 对齐；每个 Chunk 的 SQ8 refine 区段独立落在自己的 4 KiB 边界上；内存基址另行保证 |
| 标量过滤语义 | 沿用查询层三值逻辑；精确支持 =、!= 和 AND/OR/NOT，保留 NULL 与 NaN 掩码 |
| 不支持的谓词 | 丢弃本次 ANN 候选并扫描完整请求快照，完整谓词在 Top-K 前执行 |
| 向量量化模型 | RaBitQ 1-bit，每向量两个 f32 因子 b、m，块内 SoA；每个 Chunk 另有一个 SQ8 refine 区段（每维一个有符号 8-bit 残差 code 加每向量一个 scale），对反量化重建向量重打分 |
| 正确性保证 | 标量精筛精确，簇级粗筛允许假阳性；向量 Top-K 近似，refine 重打分不能补回未召回候选 |

Chunk 大小和 compute tile 大小是带单位的独立调优参数。Chunk payload 默认目标
为 2 MiB，32 条向量 tile 仍是实验起点；两者都不是 reader 依赖的格式常量。
精确全局 Top-K 查询保留现有扫描路径，执行接口与 [Search 设计](search.zh-CN.md)
衔接。

### 1.2 身份与快照覆盖

每次构建分配新的 index_generation，冻结的共享索引参数分配 training_id，每个
.tidx 对象分配 segment_id，三者均为 16 字节 UUIDv4。重新训练或改变行序、量化
参数、分块方式必须使用新的产物身份。global_cluster_id:u32 在 training_id 内
标识一个质心；cluster_id、chunk_id、file_id 仍只在当前 segment 内有效，term_id
进一步限定到字段。第 8 章定义局部簇到全局簇的一对一映射及其 Chunk 范围。

所有扫描任务使用同一套冻结的质心、旋转、metric、预处理和分配规则。每条可搜索
源行只分配到一个全局簇。源 Parquet 决定扫描任务和整文件资格边界。编码前冻结
K 个全局簇和 S 个逻辑 segment 分区，满足 1 <= S <= K。簇 c 属于
segment_ordinal = floor(c*S/K)；ordinal 标识分区，segment_id 标识不可变输出
对象。禁止在任何位置跨 segment 拆簇，包括 Chunk 边界。静态分配均衡的是质心
数量，不是行数或字节数。segment 字节目标只是规划估算：超目标大簇仍与同分区
其他簇共存，通过多个有界 Chunk 流式写入，不再通过装箱移动簇。有界外部归并、
spill 和背压约束工作集，不限制 segment 总大小。源行不复制到多个簇或 segment。

index meta 保存整代的 indexed_files 和 scan_files：两者互不相交，并集等于
固定快照的全部数据文件。每个索引文件的可搜索行在所有 segments 的并集中恰好
出现一次。构建器应用目标快照的 position deletes，locator 保留原文件物理行号；
NULL 向量沿用扫描路径的排除语义。仅核对行数总和不能证明唯一性和完整性。

segment 保存 referenced_files，允许与其他 segment 的引用集合重叠。它表示文件
引用，不表示完整文件覆盖。同一源文件的行可以分布到多个 segment，但每条行记录
仍只出现一次。没有可搜索行的文件可出现在 indexed_files 中而没有 segment 引用。
无法正确编码或无法证明完整贡献的文件整体进入 scan_files；必须在最终归并前
撤回其全部暂存记录，不得静默丢行。源数据无法读取、损坏或删除语义不支持时保持
明确错误，包括当前 Iceberg reader 拒绝的 equality deletes 和 v3 deletion vectors。

index meta 的 binding 记录构建捕获的 source_name、source_revision、mount_path、
mount_revision，以及源与表身份、表格式、快照、schema、字段 ID/类型、覆盖规则及
已应用删除语义。这四个配置字段必须匹配本次请求新鲜解析并固定的 Source/Mount。
配置 revision 不是物理数据身份；revision 相同不能代替快照、schema 和文件身份
验证。Iceberg snapshot 为 i64，其他格式使用带类型版本。第一版不跨快照复用
segment；快照不匹配时扫描请求快照，不把旧 locator 用于 compaction 重写后的文件。

Source 或 Mount 的任何实际 revision 变化，包括凭证与缓存策略变化，都会使使用
旧绑定的构建 invalidated，并让已发布的旧索引不再适用于新解析的配置。No-op PUT
保持 revision，删除后重建则不会。无需保存历史 Source/Mount 记录或引入 MVCC。
已经固定旧配置的在途查询仍可沿固定的 view 完成。

对象大小不是内容身份。Iceberg 依赖不可变文件和快照绑定；裸 Parquet 必须使用
不可变 key 或可验证的对象版本。路径覆写使旧索引失效。必需产物或精筛能力失败时，
第一版丢弃本次全部 ANN 候选并扫描固定快照（第 10 章）；不能只补扫坏 segment
引用的文件，同时保留这些文件在其他 segment 中的候选。

### 1.3 全局编码规则

- 固定宽度整数使用小端编码；f32 使用 IEEE 754 位表示的小端编码。
- 不直接序列化 repr(C)、usize、指针或 Rust enum 的内存布局。
- 字节范围采用左闭右开形式，长度、乘法和偏移加法都检查溢出。
- 保留字节和 padding 写零；第一版未定义的保留位不表示可自行解释的新功能。
- .tidx 外层 codec 第一版为 NONE。Roaring 等内部编码由组件类型与版本规定。
  未来压缩需新的 codec、明确的解压后长度和内存上限。
- CRC32C 用于检测损坏，不充当内容身份或密码学认证。完整 payload 内部 padding
  参与校验，payload 后的尾部 padding 不参与校验。

### 1.4 Index meta JSON 与 TIDX 的职责

每个逻辑索引的发布入口是**一个不可变的 meta 版本链**：每个版本一个完整的
index meta JSON 快照，通过原子创建下一个版本对象提交（与 catalog 每租户链
同一协议；版本对象名是 `u64::MAX - version` 的 Lance V2 命名，升序 listing
的第一个 key 就是 head）。index_id 来自 Mount 首次创建时系统铸造的写后不变
身份（`MountEntity.index_id`，UUIDv7；删除重建更换身份），发布前缀为 Tarn
自有存储中的 `_tarn/v1/tenants/<tenant>/indexes/<index_id>/meta/versions/`，
key 由 `tarn-index::meta` 的共享 helper 推导，不需要给 Mount 增加索引引用。
发布通过创建链的下一个版本切换索引代，保持计划捕获的 Mount revision 不变；
同路径删除重建拿到新 index_id，旧链不再与新请求相关。构建中的状态不写成
当前可查询的半份 segment 清单。（早期"稳定 index-meta.json + 覆盖式 CAS"
的布局描述已过时；当前构建侧 `tarn-index-build::publish` 与查询侧都按版本
链实现。）

| 信息 | 权威位置 | 原因 |
| --- | --- | --- |
| index_id、当前 index_generation、已发布 segment 列表 | index meta JSON | 描述整代发布状态并原子切换 |
| 源、表、快照、schema、删除语义、完整覆盖与补扫集合 | index meta JSON | 查询规划和可见性属于整代契约 |
| 共享训练描述符与内联 cluster_routing | index meta JSON | 绑定冻结参数和确定性的簇到分区映射 |
| segment_ordinal、segment_id、对象 key、字节长度、referenced_files、可选 footer 范围提示 | index meta JSON | 将非空分区映射到不可变对象并核对局部文件引用 |
| 向量字段、metric、维度、标量索引字段等逻辑配置 | index meta JSON | 表达用户请求构建的逻辑索引 |
| 当前文件的 index_generation、segment_id | .tidx Footer，同时在 JSON 中登记 | 校验加载的是预期对象，约束缓存身份 |
| 物理 VectorConfig 与 codec/layout | .tidx | 解码该 segment 必须使用其实际构建参数；质心与旋转不在其中（见下） |
| file_id 到文件身份/路径的局部映射、字典、簇和块目录、CRC | .tidx | 文件内编号与字节解释自描述 |

JSON 的逻辑配置与 .tidx 中重复的字段 ID、metric、维度和预处理规则必须一致，
不能覆盖物理解码参数。不可变 training 产物——由 VectorConfig.training_id 与
已发布 meta 的 training 描述符共同引用——是全局质心表 C[K,D] 与旋转 R[D,D] 的
唯一权威：自格式 major 2 起，.tidx 不再携带任何质心或旋转字节。segment 解码时
使用其簇区间选中的 training 行，以 training_id 绑定，因此所需参数仍然冻结且
可恢复。标量字典和 file_id 编号保持 segment 局部作用域。FileManifest 的文件
集合与身份必须等于该 segment 的 referenced_files，且每个引用属于 indexed_files。
不同 segment 的引用可以重叠，行记录不能重复。

training 描述符包含 version、object_key、file_len、crc32c 和 training_id。
crc32c 用八位十六进制字符串表示，覆盖完整产物字节。带版本的 payload 重复
index_generation 和 training_id，使用前与 meta 核对。training payload 包含
向量逻辑配置、分配/数值约定、全局簇数、实际质心和旋转（第 6.4 节）。内联
cluster_routing 见第 8.4 节，不再生成独立路由产物。解析元数据和 training 产物前
检查边界和资源上限。CRC 只用于完整性
校验，不充当身份。第一期实现冻结了 `VectorConfig` 与 `FileManifest` 的精确
字节布局（见 §6.4 与 §5 的布局表），固定格式测试样本随其落地。

整代绑定由 index meta 保存。孤立 .tidx 可检查结构和解码，但查询表时还须验证外部
源绑定、共享参数、路由与覆盖。记录本身由索引构建的发布阶段写入
（`tarn-index-build::meta`，`meta_version` 1：即下述布局，u64 长度与快照 id 使用
十进制字符串、字节确定性、segment 描述符的 footer 提示取自校验过的 trailer）；消费
它的查询侧仍是后续的 ANN 接入（§15 第三期），因此除构建侧校验外，这些描述符仍不
表示现有 reader 已经支持这些产物。

JSON 的逻辑结构如下，尖括号字符串为示意值：

~~~json
{
  "meta_version": 1,
  "index_id": "<mount path key component>",
  "index_generation": "<uuid>",
  "binding": {
    "source_name": "<source name>",
    "source_revision": "<source revision>",
    "mount_path": "<mount path>",
    "mount_revision": "<mount revision>",
    "source_identity": "<source identity>",
    "table_identity": "<table identity>",
    "snapshot": { "format": "iceberg", "id": "<decimal i64>" },
    "schema_identity": "<schema identity>",
    "delete_policy": "position_deletes_applied"
  },
  "query_config": {
    "vector_field_id": 4,
    "dimension": 768,
    "metric": "cosine",
    "normalization": "unit_l2",
    "zero_vector_policy": "RAW_SCAN_FALLBACK",
    "scalar_field_ids": [7, 8]
  },
  "training": {
    "training_id": "<uuid>",
    "version": 1,
    "object_key": "<immutable training artifact key>",
    "file_len": "<decimal u64>",
    "crc32c": "<8 hex digits>"
  },
  "cluster_routing": {
    "version": 1,
    "strategy": "RANGE_UNIFORM",
    "num_clusters": 4096,
    "num_segments": 1,
    "empty_segment_ordinals": []
  },
  "indexed_files": [
    {
      "uri": "<source file URI>",
      "object_identity": "<immutable identity>",
      "indexed_row_count": "<decimal u64>"
    }
  ],
  "segments": [
    {
      "segment_ordinal": 0,
      "segment_id": "<uuid>",
      "object_key": "<immutable object key>",
      "file_len": "<decimal u64>",
      "footer_offset": "<decimal u64>",
      "footer_len": "<decimal u64>",
      "referenced_files": [
        { "uri": "<source file URI>", "object_identity": "<immutable identity>" }
      ]
    }
  ],
  "scan_files": []
}
~~~

schema_identity 必须能绑定并验证字段 ID 和类型；snapshot 同时绑定删除可见性。
示例为 cosine，故显式声明单位长度归一化和零向量回退；普通 L2/IP 的
normalization 必须为 none，不能沿用 cosine 的预处理配置。
对象长度、偏移等 u64 和 snapshot 的 i64 在 JSON 中用十进制字符串表达，避免
经过只支持精确 53 位整数的 JSON 消费者时丢失精度。indexed_files、scan_files、
referenced_files 使用相同的源文件身份记录。indexed_files 另含十进制 u64 的
indexed_row_count，记录删除与 NULL 处理后实际编码的可搜索行数；referenced_files
不重复整文件计数。meta_version 定义 JSON schema，未知
版本禁用索引路径。没有索引可搜索行的代使用 segments = []、training = null、
cluster_routing = null；仍明确记录文件覆盖，查询只执行声明的补扫。非空代必须
提供 training 描述符与内联路由。segments 只列非空分区，其唯一 ordinal 与
empty_segment_ordinals 必须互不相交且恰好覆盖 [0,S)。

所有被引用的共享参数和 segment 完成写入及验证，内联路由也通过验证后才能
提交链的下一个版本；零行代
遵循上述 null 产物规则。读者每次查询只读取并固定一份
完整 JSON，以它决定全部 segment 和补扫集合。版本的提交条件是链槽位上的
原子创建（`create_new`），不依赖 JSON 字段本身。发布、冲突及旧代保留见
第 9.4 节。

### 1.5 参数化规划与载荷预算

D 为非零向量维度，第一版位宽 B = 1，K 为全局质心数，S 为冻结的逻辑分区数。
读取器从已验证元数据取得实际值，不能使用编译期 profile 常量隐式推断。

~~~text
code_len(D) = ceil(D*B/8) = ceil(D/8)
refine_code_len(D) = D                        // SQ8 refine 平面，§6.5
row_base_bytes(D) = code_len(D) + refine_code_len(D) + 4 + 4 + 4 + 8
K_recommended = clamp(next_power_of_two(ceil(4*sqrt(N_plan))), 256, 16384)
K = min(K_recommended, floor_power_of_two(N_sample_accepted))
S = clamp(ceil(N_plan*row_base_bytes(D)/T_seg), 1, min(S_max,K))
~~~

N_plan 是从元数据得到的规划估算，不是可见且可编码向量的精确行数；删除、NULL
和后续整文件回退都会改变最终计数。以上是规划输入和已接受样本均为正时的默认
构建启发式，实际 K 还受 trainer 约束。小样本可令 K 低于 256，默认仍保持 2 的幂；
reader 对其他受支持的显式配置不强加幂次条件，而是核对实际 K 与路由。编码前冻结
实际 K/S。空输入/样本按构建设计处理，不计算 log2(0)，不捏造质心。
T_seg 通常取 256–512 MiB，Chunk payload 目标可调，通常为 512 KiB–2 MiB；
两者都不保证实际文件大小。质心表占 K*D*4 字节，限制 K 不能保证适配特定 CPU 缓存。

对 n 行 Chunk，字段 f 有 t_f 个已存 term posting 时，仅位图就占
(t_f+2)*ceil(n/8) 字节，包含定长 NULL/NaN 掩码，还未计目录、字典及 padding。
因此每标量字段通常并非每行只占 1/8 字节。8192 行唯一值字段的 postings 本身
就需要 8 MiB。可按 row_base_bytes 与实测标量成本估算容量，但必须按实际完整
payload 大小切 Chunk，计入 header、目录、掩码、全部数组和内部对齐；segment
预算还需包含字典与共享元数据。高基数字段可按第 7.4 节显式禁用索引能力，不能
截断后声明完整覆盖。stored_len = align_up(payload_len,4096)，尾部 padding
不进入 CRC 或缓存值。所有算术检查溢出，工作集保持有界。

## 2 文件整体物理存储布局

构建器顺序输出 Data Chunks、Metadata Sections、Footer，最后写入固定 Trailer，
无需回写文件开头。已知 file_len 时，一次读取末尾 min(file_len, 64 KiB) 可以
取得完整根目录；共享 training 产物的质心表、字典和大型目录仍按引用单独加载。

~~~text
offset 0
Prefix 16 B                           TIDX + version
Zero Padding                          To the first Chunk's 4 KiB boundary
Data Chunks Region                    Each Chunk starts independently aligned
  Cluster 0 / Chunk 0                  coarse payload + refine extent + padding
  Cluster 0 / Chunk 1                  coarse payload + refine extent + padding
  Cluster 1 / Chunk ...
Metadata Sections Region              Independent addressing and checksums
  VectorConfig             kind=1     Dimension, metric, quantization config
  FileManifest             kind=2     Segment-local file_id → Parquet path
  ClusterDirectory         kind=3     Cluster → Chunks
  ChunkDirectory           kind=4     Chunk → offsets / lengths / CRCs (v2)
  ScalarFieldDir           kind=5     Reserved, not written
  ScalarDicts              kind=6     Reserved, not written
  ClusterEquality          kind=7     Reserved, optional coarse pruning
  ClusterMinMax            kind=8     Reserved, optional
  ChunkMinMax              kind=9     Reserved, optional
  ScalarValues             kind=10    Reserved future exact-filtering component
Footer                                64 B header + SectionEntry[N]
Trailer 64 B                          Footer range, CRC, final TIDX
EOF
~~~

图中是推荐物理顺序，reader 按目录寻址，不依赖 metadata sections 的排列。
Footer 是当前 .tidx 的完整字节目录入口，大型表放在独立 section 中。所有
metadata sections 使用 8 B 对齐，Footer 起点也按 8 B 对齐；原先的 64 B
热点 section 对齐只服务于已删除的 Centroids/Transform section。Chunk 内部的
热点子段保持 64 B 对齐（§4）。

文件级 section 和 chunk 目录使用文件绝对偏移；Chunk 子段目录使用相对 Chunk
起点的偏移。其他嵌套目录的偏移基址由所属组件明确规定。
“文件级元数据”只表示一个 segment 文件内共享。全局簇身份显式绑定到 training_id，
局部目录下标不在 segment 之间共享。

## 3 尾部双锚点协议

### 3.1 Trailer 二进制规范

Trailer 固定占文件末尾 64 字节。正常打开流程先取末尾窗口，再从窗口末尾解析
Trailer 并校验 Footer。若选择只读末尾 64 B 的策略，通常还需第二次请求读取
Footer，不能将该策略称为一次尾读获得根目录。

| 偏移 | 字段 | 类型 | 说明 |
| ---: | --- | --- | --- |
| 0 | format_major | u16 | 本版为 2；major 1 从未发布 |
| 2 | format_minor | u16 | 本版为 0 |
| 4 | trailer_len | u32 | 固定为 64 |
| 8 | footer_offset | u64 | Footer 文件绝对偏移 |
| 16 | footer_len | u64 | Footer 字节数 |
| 24 | file_len | u64 | 总字节数，含 Trailer |
| 32 | footer_crc32c | u32 | Footer 全部有效字节的 CRC32C |
| 36 | trailer_crc32c | u32 | Trailer CRC32C，计算时本字段清零 |
| 40 | flags | u64 | 第一版为 0 |
| 48 | reserved | u8[12] | 写零 |
| 60 | magic | u8[4] | TIDX，即 0x54 0x49 0x44 0x58 |

~~~text
file_len >= 144
footer_offset >= 16
footer_offset % 8 == 0
footer_offset + footer_len == file_len - 64
footer_len == 64 + 64 * section_count
footer_len + 64 <= 65536
~~~

Trailer CRC 覆盖完整 64 字节；Footer CRC 覆盖恰好 footer_len 字节。Footer 与
Trailer 之间没有间隙，Trailer 后没有附加数据。实际必需 sections 还会使合法
文件大于最低的 144 字节包络，最小长度检查不能代替组件检查。

### 3.2 Footer Header 二进制规范

固定 64 字节，紧随其后为 section_count 个 64 字节 SectionEntry。

| 偏移 | 字段 | 类型 | 说明 |
| ---: | --- | --- | --- |
| 0 | index_generation | u8[16] | 构建代号 UUIDv4 |
| 16 | segment_id | u8[16] | 当前 .tidx 对象 UUIDv4 |
| 32 | required_features | u64 | 第一版为 0 |
| 40 | optional_features | u64 | 第一版为 0 |
| 48 | section_count | u32 | 不超过 1022 |
| 52 | section_entry_size | u16 | 固定为 64 |
| 54 | footer_header_len | u16 | 固定为 64 |
| 56 | reserved | u8[8] | 写零 |

大型逐字段、逐簇、逐 chunk 目录放在对应的独立 section 中，不能靠扩大 Footer
突破 64 KiB 尾读窗口。

### 3.3 SectionEntry 二进制规范

| 偏移 | 字段 | 类型 | 说明 |
| ---: | --- | --- | --- |
| 0 | section_id | u32 | 文件内唯一 |
| 4 | kind | u16 | 组件类型 |
| 6 | version | u16 | 组件格式版本 |
| 8 | flags | u32 | bit 0 为 REQUIRED，其余第一版写零 |
| 12 | codec | u16 | 第一版为 0，即 NONE |
| 14 | alignment_log2 | u8 | 本版只接受 3（8 B）；64 B 取值属于已删除的 Centroids/Transform section |
| 15 | reserved_0 | u8 | 写零 |
| 16 | offset | u64 | 文件绝对偏移 |
| 24 | payload_len | u64 | 有效字节数 |
| 32 | stored_len | u64 | 包含尾部 padding 的占用跨度 |
| 40 | item_count | u64 | 含义由组件定义 |
| 48 | payload_crc32c | u32 | 不含尾部 padding |
| 52 | reserved_1 | u8[12] | 写零 |

固定长度为 64 字节。先验证 alignment_log2，再计算对齐：

~~~text
alignment = 2^alignment_log2
offset % alignment == 0
stored_len = align_up(payload_len, alignment)
~~~

第一版每个 kind 至多一个 section，且 kind 编码密集：`ALL[i].code() == i + 1`，
从 VectorConfig = 1 到 ScalarValues = 10。VectorConfig、FileManifest、
ClusterDirectory 和 ChunkDirectory 必需；声明标量索引
时 ScalarFieldDir、ScalarDicts 也必需。ClusterEquality 是可选粗筛。
kind 5–10 保留上表编号但本版不写出：标量 section 与粗筛组件仍停留在设计，
ClusterMinMax、ChunkMinMax、ScalarValues 则完全预留。未来使用时遵循对应版本
和能力声明。

格式 major 2 在删除 per-segment 的 Centroids/Transform section 后重编号了
这些 kind 编码。若不升 major，旧文件的 kind-3 section（旧 Centroids）会被
静默解码为新的 ClusterDirectory；major 版本让这个时代切换变得响亮，major-1
文件在包络处直接拒绝。

### 3.4 Prefix 二进制规范

| 偏移 | 字段 | 类型 | 说明 |
| ---: | --- | --- | --- |
| 0 | magic | u8[4] | ASCII TIDX |
| 4 | format_major | u16 | 本版为 2；major 1 从未发布 |
| 6 | format_minor | u16 | 本版为 0 |
| 8 | prefix_len | u32 | 固定为 16 |
| 12 | reserved | u32 | 写零 |

Prefix 用于格式探测，正常尾读流程不额外请求它。完整文件验证时核对其版本与
Trailer 一致。未知 major 版本在包络层拒绝：major 1 写出的文件不会按新的 kind
编号重新解释。内部组件通过 kind 和 version 识别。

### 3.5 打开校验与版本兼容

从请求固定的 index meta JSON 获取对象身份和 file_len，避免每次打开先 stat；孤立文件没有
长度信息时才需要 stat 或支持 suffix range 的存储接口。当前 ObjectStore::read_range
使用已知 start/end，因此不能把未知长度的尾读当作已有接口能力。

打开时要求 Trailer.file_len 等于外部已知长度，Footer 的 index_generation 和
segment_id 等于 index meta 中的预期值。所有范围以外部长度为界，缓存填充和恢复
量化上下文前完成验证；CRC 正确也可能读到另一份完整文件。

Section 与 Chunk 的占用区间 [offset, offset + stored_len)、每个 Chunk 的粗排
payload 以及其 SQ8 refine 区段（§8.2）必须在 Prefix 之后、
Footer 之前，互不重叠。验证 checked arithmetic、目录长度、重复 ID、对齐值和
资源上限后再分配和解析。子段与数组检查见第 4、8 章。

未知 major、required feature、必需组件版本或必要 codec 使对应索引不可用。
未知的可选优化组件可跳过，缺失统计表示没有剪枝证据。Minor 版本增加不能替代
逐组件能力判断。未来精确过滤依赖的组件不能通过标为 optional 来绕过能力检查；
无法完整执行的谓词仍需扫描回退。

每个独立读取的完整 metadata section 都要校验自身 CRC。第一版大表可整段读取；
未来若分页，每页必须有独立目录和校验值，不能用整段 CRC 验证任意切片。

## 4 数据块深度解析与物理排布

### 4.1 为什么要切分 Chunk

- 职责分离：Cluster 是 IVF 选簇单元，Chunk 是读取、校验和缓存单元；CPU 的
  compute tile 则是计算批次，三者不共用一个没有单位的 block_size。
- 限制倾斜影响：大簇可以拆成多个有界 Chunk，避免一次载入整个簇；其全部 Chunks
  仍保存在同一个 segment。
- 适配缓存：writer 配置的最大 Chunk 应在部署的 Foyer 单条 entry 预算以内，
  并计入 key 和编码开销。reader 遇到超过本机缓存策略上限的合法 Chunk 可以
  绕过缓存；缓存拒绝入盘不代表索引损坏。
- 隔离缓存损坏：每个 payload 独立计算 CRC32C。NVMe 缓存条目损坏时，只丢弃并
  回源读取对应 Chunk；源 .tidx 损坏的错误或完整补扫行为见第 10 节。
- 支持块级剪枝：预留的 ChunkMinMax 可在发起对象存储 GET 前排除整个 Chunk。

有效 payload 的默认目标为 2 MiB（2,097,152 字节），不是格式常量。基准应比较
1、2、4 MiB Chunks 及整簇方案。目标大小包含 header、子段目录、局部标量索引、
codes、两个因子、locators 和内部 padding，不含尾部对齐 padding，也不含独立的
SQ8 refine 区段——后者按自己的派生长度单独预算（§8.2）。
小簇允许小块，不为凑大小填充无效行；Chunk 的实际长度始终以目录为准。

### 4.2 Chunk 内部物理布局

设 N = row_count，D = dimension。有效 payload 为 [0, payload_len)，物理占用
跨度为 stored_len = align_up(payload_len, 4096)，文件起点按 4 KiB 对齐。
内部 padding 属于 payload 并参与 CRC；payload 之后的尾部 padding 不参与 CRC，
也不进入 Foyer value。

~~~text
Chunk 文件起点按 4 KiB 对齐
+------------------------------------------------------------------------+
| ChunkHeader                         固定 64 B                         |
+------------------------------------------------------------------------+
| SubsectionDirectory                 subsection_count × 32 B           |
+------------------------------------------------------------------------+
| 1. LocalScalarIndex                 局部 postings、NULL/NaN 掩码       |
+------------------------------------------------------------------------+
| Zero padding                        下个子段相对 Chunk 按 64 B 对齐   |
+------------------------------------------------------------------------+
| 2. Codes                            N × ceil(D / 8) B，64 B 对齐      |
+------------------------------------------------------------------------+
| Zero padding                        下个子段相对 Chunk 按 64 B 对齐   |
+------------------------------------------------------------------------+
| 3. Bias                             N × 4 B，64 B 对齐                |
+------------------------------------------------------------------------+
| Zero padding                        下个子段相对 Chunk 按 64 B 对齐   |
+------------------------------------------------------------------------+
| 4. Multiplier                       N × 4 B，64 B 对齐                |
+------------------------------------------------------------------------+
| Zero padding                        下个子段相对 Chunk 按 64 B 对齐   |
+------------------------------------------------------------------------+
| 5. Locators                         N × 8 B，64 B 对齐                |
+------------------------------------------------------------------------+
| 可选扩展子段                                                         |
+------------------------------------------------------------------------+ payload_len
| Zero padding                        尾部填充到 4 KiB 的整数倍         |
+------------------------------------------------------------------------+ stored_len
~~~

这是推荐写出顺序；读取器按子段目录定位。声明标量覆盖时 LocalScalarIndex 必需，
否则可以没有该子段。64 字节偏移对齐与读回 buffer 的内存地址对齐分别处理，见
第 6 节。

自格式 major 2 起，每个 Chunk 在 `payload_len` 之外还有第二个区段：SQ8 refine
块（§6.5、§8.2）。它不是子段，没有目录项；其文件绝对偏移与 CRC32C 保存在 v2
ChunkDirectoryEntry 中，长度由 row_count 和 dimension 推导，其 4 KiB 尾部
padding 不参与 CRC。Chunk 的缓存 value 仍只含有效粗排 payload；refine 块按
自己的范围独立寻址和读取。

### 4.3 ChunkHeader 结构

ChunkHeader 固定为 64 字节。

| 偏移 | 字段 | 类型 | 说明 |
| ---: | --- | --- | --- |
| 0 | chunk_id | u32 | 当前 segment 内连续分配的块编号 |
| 4 | cluster_id | u32 | 所属完整簇在 segment 内的编号 |
| 8 | row_count | u32 | 块内向量条数 N，必须大于 0 |
| 12 | subsection_count | u16 | 子段数量；包含局部标量索引且没有扩展时为 5 |
| 14 | header_version | u16 | 第一版为 1 |
| 16 | cluster_row_start | u64 | 本块首行在所属完整簇内的偏移 |
| 24 | payload_len | u64 | 有效 payload 长度，不含末尾 4 KiB 补齐 |
| 32 | directory_offset | u32 | 子段目录相对 Chunk 起点的偏移，第一版为 64 |
| 36 | directory_entry_size | u16 | 第一版为 32 |
| 38 | header_len | u16 | 第一版为 64 |
| 40 | reserved | u8[24] | 保留字节，写零 |

chunk_id、cluster_id、row_count、cluster_row_start、payload_len 必须与已校验的
ChunkDirectoryEntry 一致；header_version 必须与目录中的 chunk_version 一致。

### 4.4 SubsectionEntry 结构

SubsectionEntry 固定为 32 字节。

| 偏移 | 字段 | 类型 | 说明 |
| ---: | --- | --- | --- |
| 0 | kind | u16 | 子段类型，见下表 |
| 2 | version | u16 | 子段自己的格式版本 |
| 4 | flags | u32 | bit 0 为 REQUIRED，其余第一版写零 |
| 8 | offset | u64 | 相对当前 Chunk 起点的偏移 |
| 16 | length | u64 | 子段有效字节长度 |
| 24 | item_count | u32 | 含义由 kind 定义；Codes、Bias、Multiplier、Locators 均为 N |
| 28 | codec | u16 | 外层 codec，第一版 0 = NONE |
| 30 | alignment_log2 | u8 | 第一版只接受 3 或 6；热点向量子段固定为 6，即 64 B |
| 31 | reserved | u8 | 保留字节，写零 |

| kind | 子段 | 必需性 |
| ---: | --- | --- |
| 1 | LocalScalarIndex | 声明标量覆盖时必需 |
| 2 | Codes | 必需 |
| 3 | Bias | 必需 |
| 4 | Multiplier | 必需 |
| 5 | Locators | 必需 |
| 6 | LocalMinMax | 预留，可选 |
| 7 | ScalarValues | 预留，未来精筛组件 |

每种 kind 至多出现一次。子段 kind 与文件级 SectionEntry 的 kind 属于不同目录，
不得混用编号。未知必需组件、版本或 codec 的处理遵循第 3.5 节；未知可选优化组件
可以跳过，不能把缺失的精确过滤能力当成没有匹配行。

### 4.5 块内五个子段的详细定义

所有子段共享 local_id ∈ [0, N) 这一行号域。Codes、Bias、Multiplier 和 Locators
各有 N 个按 local_id 一一对应的条目。局部标量索引是覆盖该行号域的集合表示，
其字段数、term 数和单个位图的基数不要求等于 N。所属完整簇内的行号为
cluster_row_start + local_id，不能把该行号直接作为块内数组下标。

1. **LocalScalarIndex。** 保存本块被索引字段的局部 postings，以及各字段的
   null_bitmap 和 nan_bitmap。所有位图采用带版本的 PLAIN_DENSE_LSB codec，
   长度严格为 ceil(N/8) 字节，空掩码也保持该长度。字节 floor(local_id/8) 的
   第 local_id%8 位标识匹配行；最后一字节的无效高位为零。字段与 posting 目录
   为每个位图记录 offset 和 length。完整覆盖、缺失 term 和三值逻辑见第 7 节。
2. **Codes。** RaBitQ 1-bit 符号码，采用 ROW_MAJOR_LSB 紧凑布局，每行占
   ceil(D / 8) 字节；768 维为 96 字节。正残差置 1，零或负残差置 0；每字节
   从最低位开始，末字节未使用的位必须为 0。
3. **Bias。** 连续 f32 数组，长度 N × 4 字节。令旋转空间中的残差
   r = x_rot - c_rot；L2 保存 b = ||r||²，IP 保存 b = ||r||² - ||x_rot||²。
   度量与归一化契约见第 6.1 节。
4. **Multiplier。** 连续 f32 数组，长度 N × 4 字节。非零残差保存
   m = ||r||² × sqrt(D) / ||r||₁；零残差取 m = 0，不能执行 0/0。
   IP 中 m = 0 的专门评分路径及数值约定见第 6.1 节。
5. **Locators。** 定长数组，长度 N × 8 字节，每项由两个小端 u32 组成：

~~~text
ParquetLocator = { file_id: u32, physical_row_offset: u32 }
~~~

Codes、Bias、Multiplier、Locators 的起点都相对 Chunk 按 64 字节对齐。数组起点
对齐不要求每条 96 字节 code 都对齐，不对每条向量单独补齐到 128 字节。

### 4.6 Chunk 验证

读取器先校验 ChunkDirectory 所在元数据段，再按目录读取并验证整个 payload 的
CRC32C。CRC 通过后仍须检查以下结构约束：

- 所有长度乘法、偏移加法和对齐计算都检查溢出；先验证 alignment_log2 再移位。
- header、子段目录及所有子段均完整位于 [0, payload_len)；子段不能覆盖 header、
  目录或其他子段。row_count 大于 0，重复字段与已校验目录一致。
- Codes.length = N × ceil(D / 8)，Bias.length = Multiplier.length = N × 4，
  Locators.length = N × 8；对应 item_count 均为 N。维度和长度先验证再分配。
- 每个位图的 local_id 小于 N；locator 的 file_id 和 physical_row_offset 在其
  文件清单与物理行数范围内；量化位模式、有限因子及上下文满足第 6.1 节契约。
- Chunk 的 SQ8 refine 区段（§8.2）按 4 KiB 对齐，起点不早于粗排跨度末尾，
  恰好容纳 row_count × (D + 4) 字节、按 codes-then-factors SoA 排布，并通过
  自身 CRC32C；其占用跨度参与文件级互不重叠检查。

实现遵守第 1.3 节的端序和字节编解码规则。不得将未经验证的字节直接转为 Rust
结构体或数值切片；读取资源上限与失败回退遵循第 10 节。

## 5 FileManifest 与块内 Locators 的区别

FileManifest 在一个 .tidx 文件内共享，不是整代覆盖清单。它与 Locators 分别
解决文件身份解析和逐向量物理行定位，职责如下：

| 对比项 | FileManifest | 块内 Locators |
| --- | --- | --- |
| 所在目录 | 文件级 SectionEntry，kind = 2 | Chunk 的 SubsectionEntry，kind = 5 |
| 份数 | 每个 segment 一份 | 每个 Chunk 一份 |
| 内容 | canonical URI 或源内 key、对象身份、文件字节数、物理行数及必要的 sequence number | 每行的 file_id 与 physical_row_offset |
| 索引方式 | file_id 是从 0 开始的文件表数组下标 | local_id 是当前 Chunk 内的向量下标 |
| 字符串 | 文件路径在文件表中保存一次 | 不保存字符串，每条向量固定 8 字节 |
| 加载与缓存 | 打开 segment 后加载并缓存，驻留受元数据预算约束 | 随对应 Chunk payload 一起读取和缓存 |

发布的 index meta JSON 保存源文件覆盖等查询规划信息；FileManifest 位于各个
segment 内，将局部 file_id 解码为源文件路径及对象身份。这样每个 segment 可以
独立编号，不能用 index meta 文件集合中的序号代替该 segment 的 file_id。同一源文件
可以出现在多份局部 FileManifest 中，每份只声明本 segment 的引用，不声明整文件
覆盖；覆盖由整代 indexed_files 和逐行唯一性约束确定。

FileManifest 位于文件尾部的独立元数据段，由 footer 引用；字符串采用 u32 长度
前缀的 UTF-8 编码，文件数量为 u32，file_id 为 u32。路径或 key 通过请求固定的
index meta 中的源身份解析，路径对应的对象身份必须满足第 1.2、1.4 节的快照
及版本约束。
不能只以路径或文件大小判断旧 locator 是否仍然有效。

例如同一 segment 内的映射为：

| file_id | 源内文件 key |
| ---: | --- |
| 0 | data/part-0000.parquet |
| 1 | data/part-0001.parquet |

一个命中 local_id 对应 locator (1, 123) 时，先从 FileManifest[1] 找到
data/part-0001.parquet，再定位其从 0 开始的第 123 号物理行。文件表已缓存时，
路径查找是内存数组访问，不为每条命中单独向对象存储查询路径。另一个 segment
中的 file_id = 1 可以指向其他文件，查询必须保留命中的 segment 上下文。

physical_row_offset 是原文件的物理行号，删除过滤和聚类重排不改变它。每个
file_id 必须小于文件数量，physical_row_offset 必须小于该文件的物理行数。
第一版单个源文件最多允许 2^32 个物理行，合法行号为 0 至 2^32 - 1；超过上限
的文件整体回退扫描，不得截断行号。未来可通过新的 locator_codec 支持 u64 行号。

物理行号不是字节偏移。回表先根据 Parquet 元数据定位 row group，再利用可用的
page index 定位页面；缺少 page index 时回退到 row group 或 column chunk 读取。
页面压缩、字典页和嵌套列仍由 Parquet reader 处理。多个命中可以按文件及页面
合并读取；FileManifest 的内存查找并不意味着整次回表不需要 I/O。

## 6 SIMD 计算适配与 RaBitQ 批量打分

### 6.1 数学公式与坐标空间

对原始向量 v，先按 metric 定义预处理 P，再应用旋转矩阵 R：

~~~text
P(v) = v                    for L2 / IP
P(v) = v / ||v||             for cosine, when ||v|| > 0

x_rot = R * P(x)
q_rot = R * P(q)
c_rot = C[global_cluster_id]    // 来自共享 training 产物（§6.4）
r = x_rot - c_rot
u = q_rot - c_rot

s[j] = +1 if r[j] > 0 else -1
z = dot(s, u) / sqrt(D)
m = ||r||² * sqrt(D) / ||r||₁       if r != 0
m = 0                              if r == 0

L2:
  b = ||r||²
  Dist ~= max(0, b + ||u||² - 2 * m * z)

IP / cosine:
  b = ||r||² - ||x_rot||²
  Sim ~= -0.5 * (b + ||u||² - 2 * m * z - ||q_rot||²)
  if m == 0: Sim = dot(q_rot, c_rot)
~~~

普通 L2/IP 不做单位长度归一化，否则会改变目标距离或内积。质心本来就以旋转空间
形式保存，从 training 产物取出的 c_rot 不能再乘 R。因子、查询范数和点积都使用
上面同一坐标约定；cosine 采用归一化后的 IP 路径。

第一版 cosine 的 zero_vector_policy 为 RAW_SCAN_FALLBACK：含无法按该规则编码
的向量的源文件整体补扫；零范数查询整体回退，保留现有 cosine 零分数语义。
其他量化无法处理而源扫描能够处理的数值，也不能通过静默丢行解决。

每条向量保存自己的 b、m，各为 f32；同一查询和同一簇共用查询项。
内核保留现有 f32 主路径、f64 求和与最终评分、极端数值 fallback 和溢出检查。
IP 零残差直接使用 dot(q_rot, c_rot)，避免通用公式的抵消误差。
[量化语义](../crates/tarn-index/README.md)

### 6.2 批量计算流水线

compute tile 是 CPU 批次，例如 32 条向量；Chunk 是读取和缓存单元。
一次读入 Chunk 带回 codes、两个因子、标量索引和 locators；Chunk 的 SQ8 refine
区段是独立的有界范围（§8.2）。因子在每次候选评分
中使用一次，不在逐维循环里反复加载，也不产生逐向量 I/O。

~~~text
query_state = prepare_once_per_cluster(q_rot, c_rot)
SelectedMask = evaluate_complete_scalar_filter(chunk)
for tile in chunk:
    selected = SelectedMask restricted to tile
    if selected is empty:
        continue
    Z = score_codes_for_tile_or_selected_rows(query_state, codes)
    B = load_biases()
    M = load_multipliers()
    scores = finalize_for_metric(query_state, B, M, Z)
    offer_only_selected_rows_to_candidates(scores, candidate_limit)
~~~

稠密命中可连续处理整个 tile，再屏蔽未选中的结果；稀疏命中比较按 local_id
取值、gather 与整 tile 扫描的成本。32 不是固定协议参数，也不等于 SIMD 通道数。
末尾不足 tile 或加载宽度时使用有界尾部路径或安全临时缓冲，禁止先越界加载再
屏蔽结果。无效行不得进入候选堆。

稠密路径中未选中行的临时非有限结果或评分溢出不得使查询失败，也不得影响选中
行的分数。Selection mask 必须在传播评分数值错误前生效；无法隔离错误的内核
回退到只计算选中行的路径。该规则不跳过整个 payload 的 CRC 和结构校验。

现有内核在一条向量的多个维度上 SIMD 累加；batch 接口可进一步并行处理多条
向量的因子和最终评分。L2 的批量表达式为 max(0, B + A - 2*M*Z)，其中 A 为
广播的查询项；IP 使用第 6.1 节的不同公式及零残差分支。

8/16 是 AVX2/AVX-512 的 f32 通道数，不是整批 32 条的执行宽度。保留 f64
收尾时对应计算宽度为 4/8。FMA 是否采用须验证数值行为；本设计不保证整批评分
单周期完成，也不把允许重排运算视为默认精度契约。

候选堆上限 candidate_limit 与最终输出 k 分离，见第 9.2 节。当前近似分数没有
可用于安全排除真近邻的误差界，不能仅凭它声称精确全局 Top-K。

### 6.3 内存对齐实现注意项

| 层次 | 约束 | 实现职责 |
| --- | --- | --- |
| 文件 Chunk | 起点与 stored_len 为 4 KiB 倍数 | writer |
| 热点子段 | 相对 Chunk 偏移为 64 B 倍数 | writer |
| 内存 payload | 对齐访问内核要求基址也按 64 B 对齐 | 安全 buffer 与 kernel adapter |

768 维 code 的行长为 96 B，数组首地址对齐不会让每条向量都按 64 B 对齐。
第一版不强制补到 128 B；使用合法的非对齐访问或未来版本定义的 tile packing。
非对齐访问的代价取决于处理器和实际访存模式，需通过基准测试决定。

S3 Vec/Bytes 和 Foyer 解码结果不自动保证 64 B 基址。需要对齐的快速路径由安全
buffer adapter 提供，否则使用允许非对齐输入的安全内核。仓库禁止 unsafe_code，
不能直接调用要求 unsafe 的指针转换或把 &[u8] 强转为结构体、f32 切片。
边界、端序、位模式和上下文校验仍不可省略。

### 6.4 可恢复的向量配置

VectorConfig 至少记录以下字段，不能从 reader 编译选项隐式推断：

| 字段 | 含义 |
| --- | --- |
| training_id | 整代冻结共享索引参数的 UUIDv4 |
| vector_field_id、dimension | 稳定字段 ID、非零原始维度 |
| metric、normalization、zero_vector_policy | metric 与预处理规则 |
| quantizer_kind、quantizer_version | 量化算法与语义版本 |
| bits_per_dim | 第一版为 1 |
| code_layout、code_layout_version | 第一版为 ROW_MAJOR_LSB |
| factor_codec | 第一版为 F32_BIAS_MULTIPLIER_SOA |
| locator_codec | 第一版为 FILE_U32_ROW_U32 |
| refine_encoding | 1 = Sq8ResidualScale：Chunk 的 SQ8 refine 区段每维携带一个有符号 8-bit 残差 code 加每向量一个 scale；0 非法 |
| transform_kind、transform_version | 旋转表示与应用约定 |
| global_num_clusters、num_segments、segment_ordinal | 冻结的 K、S 和本对象逻辑分区，须与 meta 一致 |
| num_clusters、total_vectors | u32 分配簇数量（包含空簇）、u64 segment 行数 |

这些字段描述当前文件的实际物理表示。重复的字段 ID、metric、维度和预处理规则
须与请求固定的 index meta 逻辑配置一致；本地参数不能覆盖外部源绑定。
尤其不能删除本地 metric，L2 与 IP 的 b 具有不同含义。

质心不保存在 segment 内。格式 major 2 删除了 kind=3 的 Centroids section：
以 training_id 命名的共享 training 产物是构建时实际使用的 c_rot 的唯一权威。
segment 的局部 cluster_id j 解码时使用 training 的 start(j) + j 行（第 8.4 节），
包括空簇，因此有效表形状为 [num_clusters, dimension]，其中
num_clusters = end(j)-start(j)，不是整代 K。ClusterDirectory 将每个局部条目映射到
global_cluster_id；禁止独立
重训 segment。完整全局表位于共享 training 产物，供查询选簇和逐簇恢复上下文；
segment 只读取该表自己区间内的切片。完整的 4096 × 768 f32 表占 12 MiB。不能编码后才
把质心降成 f16；编码前固定最终参数，查询使用同一组值。

旋转同样不保存在 segment 内；kind=4 的 Transform section 已删除。
training 产物的行优先 f32 矩阵 R 是唯一权威。
应用顺序为先 P 再 R，
y[i] = sum_j R[i,j]*v[j] 的数值实现约定由 `tarn-index` 的共享 kernel 固定。
仅保存 seed 不足以跨随机数
生成器和库版本恢复同一变换。测试可使用显式 IDENTITY 类型，但不能由此宣称随机
旋转的统计性质。结构化旋转、FastScan tile 重排、查询量化和因子压缩分别通过
新组件版本或 code_layout/codec 扩展并验证精度。

Reader 为每簇恢复共享的量化上下文，查询与 codes 必须使用同一上下文。
现有 EncodedVector 的 Arc 身份检查不能靠直接反序列化 Rust 对象绕过；批量接口
可在已验证的批次入口做上下文校验，避免逐向量分配。
Faiss 也支持分离保存符号码与因子，见
[RaBitQUtils 定义](https://raw.githubusercontent.com/facebookresearch/faiss/v1.15.1/faiss/impl/RaBitQUtils.h)。

第一期实现冻结了 `VectorConfig`（kind=1, version=1）为固定 72 字节小端布局：

~~~text
  0  training_id u8[16]
 16  vector_field_id i32
 20  dimension u32
 24  metric u8                     // 0=SquaredL2 1=InnerProduct
 25  normalization u8              // 0=none 1=unit_l2
 26  zero_vector_policy u8         // 0=RAW_SCAN_FALLBACK
 27  quantizer_kind u8             // 0=RaBitQ 1-bit
 28  quantizer_version u16         // 1
 30  code_layout u8                // 0=ROW_MAJOR_LSB
 31  bits_per_dim u8               // 1
 32  code_layout_version u16       // 1
 34  factor_codec u16              // 0=F32_BIAS_MULTIPLIER_SOA
 36  locator_codec u16             // 0=FILE_U32_ROW_U32
 38  transform_kind u8             // 0=IDENTITY 1=DENSE_F32_ROW_MAJOR
 39  refine_encoding u8            // 1=Sq8ResidualScale; 0 is invalid
 40  transform_version u16         // 1
 42  reserved_1 u16 = 0
 44  global_num_clusters u32
 48  num_segments u32
 52  segment_ordinal u32
 56  num_clusters u32              // 本地簇数 = end(j)-start(j)
 60  reserved_2 u32 = 0
 64  total_vectors u64
~~~

`FileManifest`（kind=2, version=1）冻结为 `file_count u32`、`reserved u32=0`，
之后每文件一条：`uri_len u32` + UTF-8 bytes、`object_identity_len u32` +
UTF-8 bytes、`byte_len u64`、`physical_row_count u64`、`sequence_number i64`。
`ClusterDirectory` 条目为 `global_cluster_id u32`、`first_chunk_id u32`、
`chunk_count u32`、`reserved u32=0`、`vector_count u64`（24 B，§8.1）；目录
节以 `count u32` + `reserved u32=0` 开头。`ChunkDirectory` 条目升级到
version 2（§8.2）：原 12 个保留字节改为保存 SQ8 refine 区段的
`refine_offset` 与 `refine_crc32c`。上述布局由 `tarn-index` 的固定格式测试样本冻结。

### 6.5 SQ8 refine 平面

除 1-bit code 与两个因子 b、m 之外，每条编码向量还携带一个 SQ8 refine 行：
旋转残差 r = x_rot − c_rot 每维一个有符号 8-bit code（二补码字节）加一个
f32 scale s = max|residual_d| / 127。幅值最大的维度按构造恰好量化到 ±127，
永远不会触发截断。零残差退化为哨兵值：s = 0 且 code 字节全零，与粗排零残差
乘数 m = 0 的约定一致。

格式不保存 Σq8²。查询侧在评分时从 code 字节以 f64 推导；若保存 s²·Σq8²
因子，在非规格化 scale 下会发生 f32 下溢，因此不存在第二个 refine 因子。

refine 阶段对反量化重建向量 x̂ = c + s·q8 计算精确 metric。对平方 L2，
‖r̂‖² + ‖u‖² − 2·s·⟨q8, u⟩ 就是到重建向量的真实平方距离；对 IP 与 cosine
为 ⟨q_rot, c_rot⟩ + s·(⟨q8, u⟩ + ⟨q8, c_rot⟩)。因此排名噪声只有
‖x̂ − x‖：返回的 ANN 分数是对真实 metric 的估计，不是对源向量的精确 f32
距离。粗排 1-bit 分数仅用于候选生成，从不对外返回。refine 阶段对保留的候选
池重打分（§9.2 第 7 步）；每 Chunk refine 区段的磁盘布局见 §8.2。

## 7 标量过滤语义（三值逻辑）

对已按字段类型编译、且可比较的常量 v，在当前字段和 Chunk 内定义：

~~~text
R = [0, row_count)
X = null_bitmap ∪ nan_bitmap
V = R \ X
E = posting(field_id, term_id(v))
~~~

查找缺项只有在字典或局部目录完整时，才能解释为 E 为空；缺少过滤所需组件时按
第 7.4 节回退。比较 NULL 常量沿用现有查询编译器的拒绝规则；其他不可比较
常量沿用编译拒绝或 UNKNOWN 规则，不套用可比较常量公式。NULL 与 NaN 分别记录，避免把
IS NULL 错当成 IS NULL OR NaN；第一版不支持的谓词仍走第 9 节扫描路径。

### 7.1 谓词求值表

| 谓词表达式 | 评估为 TRUE 的行 | 评估为 FALSE 的行 | 评估为 UNKNOWN 的行 |
| --- | --- | --- | --- |
| field = v | E | V \ E | X |
| field != v | V \ E | E | X |

### 7.2 复合谓词规则

- NOT 交换 TRUE 与 FALSE 集合，保持 UNKNOWN 不变。
- AND 的 TRUE 取交集，FALSE 取并集。
- OR 的 TRUE 取并集，FALSE 取交集。
- UNKNOWN 是 R 中除去 TRUE 与 FALSE 后的剩余集合。

完整标量谓词的掩码在向量评分前确定，只有最终结果为 TRUE 的行作为有效候选
进入 Top-K。这与现有 [filter.rs](../crates/tarn-query/src/filter.rs) 的三值逻辑一致。
不能先选出 Top-K，再补做尚未执行的标量条件。

### 7.3 粗筛约束

ClusterEquality（kind=7）按当前 segment 的 field_id、term_id 指向 cluster_id
位图，表示“该簇至少存在一条等于此值的行”。它只提供候选集合的上界：AND 可
取交集，OR 可取并集，但多个条件分别在簇中出现，不保证它们命中同一行，仍须
Chunk 内精筛。这里的局部 cluster_id 标识一个完整全局簇，因此完整的存在性摘要
缺项可以排除该簇。第一版在全局选簇和路由后载入所属 segment 的摘要并应用粗筛；
该摘要未载入前不能用于全局选簇。选簇前剪枝需要另行提供可访问的完整摘要。

严禁对存在性位图直接取反实现 != 或 NOT。同一簇可能同时包含 red 和 blue，
过滤 != red 时必须保留 blue。第一版遇到 != 或一般 NOT 时保守保留全部簇，
再执行局部精筛；可选的未来 singleton 统计可排除没有可比较行，或所有可比较值
都等于 v 的簇。粗筛组件缺失时保留候选，不得制造假阴性。

### 7.4 类型化字典、局部目录与完整性

ScalarFieldDir（kind=5）以稳定的 field_id:i32 标识字段，记录逻辑类型、比较
语义版本、覆盖状态及各组件在对应 section 内的 offset、length、version。
字段重命名不改变身份；字符串名称只用于展示，不使用 category:electronics
形式的拼接键。

本地字段类型与比较语义版本必须匹配请求固定的 index meta 中的 schema 和查询
契约，不能由 segment 的局部字段记录覆盖外部绑定。

每个被索引字段在当前 segment 中拥有完整的 ScalarDicts（kind=6）字典。
term_id:u32 的作用域为 segment_id + field_id，不同 segment 或字段不得复用
其含义。查询先编译为保留运算符结构的类型化 AST，再分别查询每个 segment 的
字典，绑定 term_id；不能把一个 segment 的 term_id 直接传给另一个 segment。

字典记录 term_count:u32，值按其逻辑类型的比较顺序排序，term_id 为从 0 开始
的序号。定宽值采用连续数组；变长字符串采用 u64 offsets[term_count + 1]
和 UTF-8 payload。第一版支持 Boolean、Int32、Int64、Float32、Float64、String。
整数保持精确比较，不能统一转为 f64；小端编码的字节序不是数值排序键。
字符串沿用查询层的比较规则。浮点 +0 和 -0 规范为同一 term，NaN 不入字典，
正负无穷仍按现有标量比较语义处理。

LocalScalarIndex 包含逐字段目录和 bitmap payload。每个字段记录 field_id、
完整覆盖标志、posting_count:u32，以及 null_bitmap、nan_bitmap 的 offset 和
length。非浮点字段的 NaN 集为空。posting 目录按 term_id 排序，每项记录：

~~~text
{ term_id: u32, reserved: u32, offset: u64, length: u64 }
~~~

这些 bitmap 的 offset 均相对 LocalScalarIndex 子段起点，范围必须完整位于该
子段内，不覆盖字段目录、posting 目录或其他位图。每个位图采用带明确 codec/version
的 PLAIN_DENSE_LSB，长度严格为 ceil(row_count/8)。字节 floor(local_id/8) 的
第 local_id%8 位标识行，末字节无效高位为零。空 NULL/NaN 掩码及已存的空 posting
仍保持定长且全零，零长度编码无效。完整 posting 目录可省略未出现的 term，表示
空集合而不存位图。reader 可直接定位并执行有界位运算，无需 Roaring 解码。
NOT 等补集运算必须清除 [0,row_count) 以外的位，SIMD 尾部不能越界读取。本次
codec 变化仅适用于 LocalScalarIndex；ClusterEquality 保留其独立版本的簇域位图 codec。

完整覆盖的字段满足：每条可比较行恰好属于一个 term posting；各 posting 两两
不交，并集等于 V；NULL、NaN 掩码两两不交，且均不与 postings 相交。因此
postings、NULL、NaN 共同且不重叠地覆盖 R。posting 引用的 term_id 必须存在于
当前 segment 和字段的字典中。

缺项与缺能力必须区分：完整字典没有 v，或完整局部目录没有相应 term，表示 E
为空，此时 = v 不命中任何行，!= v 命中 V。字段未索引、过滤所需组件缺失、
必要版本未知或覆盖不完整不能解释为空 posting，应按第 3.5 节和第 10 节禁用相关索引路径，
丢弃本次 ANN 候选并对完整固定快照执行完整谓词扫描。索引只覆盖配置字段；高基数字典不得截断后仍宣称
完整覆盖，可禁用该字段的索引能力。字典和目录的内存驻留受预算约束。

### 7.5 MinMax 扩展契约

MinMax 采用独立可选组件，第一版只预留类型，不生成空表占位：

| 组件 | 统计域 | 用途 |
| --- | --- | --- |
| ClusterMinMax，section kind=8 | field_id、局部 cluster_id | 对已路由的完整簇剪枝 |
| ChunkMinMax，section kind=9 | field_id、chunk_id | 读取 Chunk 前剪枝 |
| LocalMinMax，subsection kind=6 | field_id、local_id_start、row_count | Chunk 读入后的更细粒度剪枝 |

这些 ID 均在当前 segment 内解释，LocalMinMax 的行范围还必须位于当前 Chunk。
每条统计记录与字段同类型的 min、max，以及 row_count、null_count、nan_count、
bounds_valid。只有可比较值进入边界；全部为 NULL 或 NaN 时不伪造 min/max。
缺失、不可比较或不可靠的边界都不构成剪枝证据，整数边界不得通过有损 f64
转换保存。

例如 price < 100 只有在有效 min >= 100 时才可据此排除整个统计域；其余情况
仍需逐行精筛。MinMax 不直接产生精确行位图。未来范围精筛可二分排序字典得到
term 区间并合并 postings，或读取可选 ScalarValues（section kind=10，局部
subsection kind=7）执行比较。缺少精筛能力时，即使存在 MinMax，也必须回退
完整扫描，不得在 Top-K 之后补过滤。

组件各自声明 version 和 codec，并遵守第 3.5 节的必需与可选规则。支持 MinMax
的新 reader 可以读取旧文件并放弃该项剪枝；旧 reader 可以跳过新文件的可选
MinMax，但尚不支持的范围谓词仍走扫描。增加统计须发布新对象或新代，不能
原地追加修改已发布的不可变文件。

## 8 拓扑元数据段

### 8.1 ClusterDirectory

ClusterDirectory（kind=3）按 segment 内连续的 cluster_id:u32 索引，包含分区
所分配区间内的全部簇，包括空簇。每项表示一个完整全局簇，记录：

- global_cluster_id:u32，冻结 training 产物中的质心下标。
- first_chunk_id:u32，该簇首个 Chunk 在 ChunkDir 中的下标。
- chunk_count:u32，该簇拥有的连续 Chunk 数量。
- vector_count:u64，该完整全局簇的向量数。

每个非空 global_cluster_id 在整代所有 segment 中恰好有一个局部条目。
chunk_id 在 segment 内连续分配，同一簇的 Chunks 连续排列。Chunk 的
cluster_row_start 是**完整簇内偏移**，从 0 开始无缝覆盖。行在全局簇确定性归并
行序中的位置为 cluster_row_start + local_id；该重排位置不能替代源物理行号
locator。各簇 vector_count 之和等于 segment 的 total_vectors。空局部簇使用
vector_count = chunk_count = first_chunk_id = 0，不输出 Chunk。整个分区为空
时不生成 TIDX，只在 meta 记录该 ordinal（第 8.4 节）。

### 8.2 ChunkDirectoryEntry

ChunkDir（kind=4）每项为 version 2，固定 64 字节：

| 偏移 | 字段 | 类型 | 说明 |
| ---: | --- | --- | --- |
| 0 | chunk_id | u32 | 当前 segment 内的 Chunk ID |
| 4 | cluster_id | u32 | 当前 segment 内的所属 Cluster ID |
| 8 | cluster_row_start | u64 | 所属完整簇内的行偏移 |
| 16 | row_count | u32 | 块内向量条数 |
| 20 | chunk_version | u16 | 2；v1 布局随格式 major 1 一并废弃 |
| 22 | flags | u16 | 第一版为 0 |
| 24 | offset | u64 | 文件绝对偏移，offset % 4096 == 0 |
| 32 | payload_len | u64 | 粗排 payload 有效长度，不含 refine 区段 |
| 40 | stored_len | u64 | 粗排占位跨度，align_up(payload_len, 4096) |
| 48 | payload_crc32c | u32 | 有效载荷 CRC32C |
| 52 | refine_offset | u64 | SQ8 refine 区段的文件绝对偏移；按 4096 对齐，不早于 offset + stored_len |
| 60 | refine_crc32c | u32 | refine 区段派生长度上的 CRC32C |

粗排块保留 version-1 字段；writer 把 refine 区段紧接在粗排块的对齐 padding
之后，落在独立的 4 KiB 边界上。SQ8 refine 区段（§6.5）没有 header，长度是
推导值，不落盘：

~~~text
refine_region_len = row_count * (D + 4)
~~~

区段按 codes-then-factors SoA 组织 Chunk 的各行：先保存全部 row_count 个有符号
SQ8 code 块（每维一个 i8 二补码字节，共 rows × D 字节），再保存 row_count 个
小端 f32 refine scale。CRC 恰好覆盖派生长度；补齐到 4 KiB 的尾部 padding 在
其之外。读取 offset 起的 payload_len 字节即可完成该 Chunk 的精筛、粗排评分和
定位；refine 重打分（§9.2 第 7 步）还要把 refine 区段作为独立有界范围读取。
区段的占用跨度 [refine_offset, refine_offset + align_up(refine_region_len, 4096))
与 section、粗排 payload 一样参与互不重叠和 Footer 边界检查（§3.5、§10.2）。
ChunkDirectory 自身作为 metadata section 校验，不能
用被引用的 Chunk payload 校验替代目录校验。

### 8.3 拓扑与容量校验

发布校验检查全部 segment，并证明整代源行唯一且完整。查询读取器验证固定 meta 的
文件集合划分和完整路由，再对实际载入的 segment 元数据与 payload 执行以下检查，
以及第 3.5 节的校验。整代源行审计依赖已经验证的不可变发布结果；查询不为重复该
审计而读取未选中的 segment 或源数据行。

- cluster_id、chunk_id 无重复、无越界，chunk_id 与其目录下标一致。
- 本地 FileManifest 的文件集合及对象身份与 index meta 为该 segment 声明的
  referenced_files 一致，且引用都属于 indexed_files；该集合与 scan_files 的划分
  满足第 1.2 节。
- 局部簇的 global_cluster_id 必须等于 interval_start + cluster_id；segment 不
  保存质心或旋转字节，冻结数值通过已验证的 training 产物绑定（§6.4）。目录完整
  包含第 8.4 节分配的区间，空条目使用约定零值。
  跨 segment 的源文件引用可重叠，簇归属和行记录不可重复。
- 每个 Chunk 恰好属于一个 Cluster；各 first_chunk_id、chunk_count 范围完整，
  互不重叠，合起来覆盖当前 segment 的全部 Chunks。
- 每个 Chunk 的 row_count > 0；同一完整簇的 cluster_row_start 无缺口、无重叠，
  row_count 之和等于该簇 vector_count，所有簇的总和等于 total_vectors。
- ChunkHeader 中重复的 chunk_id、cluster_id、cluster_row_start、row_count、
  payload_len 与目录一致；所有局部位图及数组使用同一 [0, row_count) 行域。
- offset 按 4096 字节对齐，stored_len = align_up(payload_len, 4096)，各 Chunk
  的占位范围——粗排跨度与其 refine 区段（§8.2）——不与其他 Chunk、metadata
  section、Prefix 或 Footer/Trailer 重叠。

cluster_id、chunk_id、chunk_count、file_id 的 u32 容量及行范围的 u64 容量均不得
回绕。writer 保持冻结的算术分区归属，大簇仍与同分区其他簇共存，其 Chunks 在
同一对象内流式输出。K 与 S 冻结后不再通过重打包改变簇归属。内存、字典、临时存储
与上传缓冲预算约束工作集，以流式处理、spill 和背压控制，不转化为 segment
大小硬阈值。实际格式字段无法表示或后端无法写入时明确失败，不能通过跨 segment
拆簇绕过。现有 FILE_U32_ROW_U32 仍要求超过 2^32 个物理行的源文件整体进入补扫
集合；把行分到多个 segment 不能扩大原文件物理行偏移的表示范围。

### 8.4 整代静态簇路由

index meta 内联 cluster_routing，包含 version = 1、strategy = RANGE_UNIFORM、
num_clusters = K、num_segments = S 和 empty_segment_ordinals。K 必须匹配
training，且 1 <= S <= K。K 与 S 在 Map 编码前冻结，不随倾斜或整文件回退变化。
未知路由版本或策略禁用索引路径，不再生成独立的簇路由对象。

~~~text
segment_ordinal(c) = floor(c*S/K), 0 <= c < K
start(j) = ceil(j*K/S)
end(j) = ceil((j+1)*K/S)
cluster_id(c) = c-start(segment_ordinal(c))
~~~

乘法和向上取整除法使用检查溢出的宽整数运算。分区 j 恰好拥有 [start(j),end(j))。
对应 TIDX 的 num_clusters = end(j)-start(j)，ClusterDirectory
按顺序包含整个区间，包括空簇。质心数值不保存在 segment 内：reader 按
[start(j), end(j)) 切片共享 training 产物的表（§6.4）。非空簇 vector_count、chunk_count 都大于零，全部
Chunks 无缺口、无重叠地覆盖 [0,vector_count)。空局部条目的 vector_count、
chunk_count、first_chunk_id 均为零，不输出 Chunk。

segments 只列 total_vectors 为正的分区。每个描述符把唯一 segment_ordinal 绑定到
唯一 segment_id UUID、不可变 key、长度和文件引用。empty_segment_ordinals 中的
ordinal 唯一且不越界，与 segments 中的 ordinal 互不相交并完整覆盖 [0,S)。
空分区不生成 TIDX。缺失或重复 ordinal、与空列表重叠、目录缺簇或多簇、分配不匹配
均无效。整代零行则使用第 1.4 节的 null training/routing 契约。

发布时证明空分区没有已接受行，核对所有 segment 总行数等于 indexed_files 中
indexed_row_count 之和，并另做逐行覆盖审计。查询验证完整内联分区清单，只对
实际打开的对象校验本地目录（第 8.3 节）。

nprobe 统计全局簇数，与 S 或 Chunk 数无关。计算每个选中簇的 ordinal，若分区
已声明为空则无需打开对象；非空分区只打开一次，再通过本地目录确认选中空簇，
空簇无需读取 Chunk。非空选中簇的所有 Chunks 都必须搜索，除非被可靠剪枝排除；
簇或 segment 过大不能成为截去行的理由。

## 9 Foyer 缓存与端到端检索时序

### 9.1 缓存键与缓存边界

数据缓存的一条 value 对应一个 Chunk 的有效 Payload，只保存 payload_len 个字节。
省略的是每个 Chunk 在 Payload 之后的尾部 padding；内部 SoA padding 属于 Payload，
必须保留。

~~~text
CacheKey = (
    storage_namespace: u64,
    index_generation:  u8[16],
    segment_id:        u8[16],
    chunk_id:          u32,
    cache_repr_version:u16
)
~~~

storage_namespace 在共享缓存范围内唯一标识规范化的存储身份，其分配必须稳定且
能够跨进程和重启恢复。不能直接使用未经碰撞检测的 64 位路径或配置哈希代替身份。
index_generation 与 segment_id 绑定不可变对象；同快照重建也使用新身份。
chunk_id 仅在当前 segment 内有效，cache_repr_version 区分缓存 adapter 的表示。
持久格式不记录 NVMe 地址或 Foyer 内部位置。旧代可自然淘汰，缓存丢失不能丢失
权威数据。

元数据和数据使用不同的内存预算。Footer、目录及共享 training 产物的质心表优先
缓存；小字典和簇级
摘要可预热，大字典与 FileManifest 按预算加载和保留。SQ8 refine 区段是其 Chunk
的第二个范围（§8.2）；若缓存，必须以该 Chunk 的身份为键，不能并入 payload
value。第一版大表可整段读取并
校验；后续若分页，每页必须有独立目录和 checksum，不能用整段 CRC 验证任意切片。

统一通过 get_or_fetch 查询内存、NVMe 和源对象，同 key 并发请求利用 Foyer 的
请求去重。相邻缺失 Chunks 的 S3 range 合并由上层有界调度器处理；合并读取后仍
逐 Chunk 校验并填充缓存。请求去重不等于多 key 请求合并。
[Foyer API 说明](https://github.com/foyer-rs/foyer/releases/tag/v0.21.0)

### 9.2 端到端检索流水线

[查询设计](search.zh-CN.md) §5 定义基于规则的 planner，§14 定义 ANN 执行及
请求级回退。默认 `auto` 模式根据绑定和能力检查选择 `Scan` 或 `Ann`，不引入
成本模型；显式 `exact` 模式直接使用 `Scan`，不读取索引产物。`Ann` 计划内的
`scan_files` 补齐同一固定快照的覆盖，不另设 `Hybrid` 计划或请求模式。首个纯向量
实现对带过滤的查询使用 `Scan`，直到能在候选截断前执行完整标量谓词。以下流水线
描述 ANN 路径及后续标量、缓存扩展。

1. **绑定查询并固定 meta。** 新鲜解析并固定本次请求的 Source/Mount 记录与源快照，
   绑定并校验请求（包括完整类型化标量 AST），再读取一份完整 index-meta.json。
   信任任何索引覆盖之前，先将
   source_name/source_revision、mount_path/mount_revision 与请求 view 比较；
   不得让过期 catalog 缓存掩盖配置变化。不匹配时禁用 ANN，扫描本次请求独立固定的
   快照；解析失败保持既有错误。还需核对源/表身份、schema、删除语义、向量配置及
   整代覆盖。经验证的零索引行代跳过 ANN 步骤 2–6，只执行
   声明的补扫。非空代中，索引无法精确执行的谓词走第 10 章完整快照回退；否则按
   描述符和身份读取、验证不可变 training 产物，并验证内联路由和完整 ordinal 划分。不得重新读取
   current meta 来替换固定代的任何部分。
2. **统一选择全局 IVF 簇。** 使用冻结共享参数，按第 6.1 节的 metric 预处理、
   旋转和数值约定处理查询，按冻结的 metric 专属选簇规则从完整质心表选择
   nprobe 个 global_cluster_id。L2 最小化平方距离，等价于最大化
   2*dot(q,c)-dot(c,c)，通常不能只最大化 dot(q,c)；IP 与 cosine 使用各自声明
   的训练及选簇规则。
   nprobe 统计逻辑簇，不统计 segment 或 Chunk。首版保持计划中的探测数量，即使
   候选不足也不自动扩大。面向高选择性过滤的自适应探测属于后续策略，且不保证
   全局精确召回。局部 ClusterEquality 在所属 segment 元数据载入后使用。
3. **路由并打开所属 segment。** 按第 8.4 节计算选中簇的 ordinal，跳过已声明
   为空的分区，按 ordinal 分组。其余每个 TIDX 只打开一次，按第 3.5 节核对
   UUID、长度、training_id 及算术目录映射；校验局部条目后跳过
   选中的空簇。
   每个 segment 使用自己的标量字典绑定类型化常量，不跨 segment 传递 term_id。
   对完整簇应用可用 ClusterEquality，再经 ClusterDirectory、ChunkDirectory
   定位 Chunks；未来局部 MinMax 可剪枝簇或 Chunk。所有未被剪枝的 Chunks 都必须
   搜索，缺少所属 segment、簇或必需精筛组件时走第 10 章回退。
4. **调度与载入。** 通过 Foyer 获取 Payload，未命中时并发、有界地回源。分别限制
   并发任务数、在途字节数和缓存写入带宽；range 合并与单 key 去重分别处理。
   相邻缺失 Chunks 的有界合并范围是 [first.offset,last.offset+last.payload_len)，
   包括中间 padding 与 refine 区段；随后逐块切出 payload、校验和缓存，尾部对齐
   padding 不入缓存。
5. **校验与完整标量精筛。** 验证 Payload CRC32C 和第 10 章结构约束，按第 7 章
   三值逻辑计算完整谓词，仅最终 TRUE 行进入候选集；过滤先于候选 Top-K 截断。
6. **批量评分与候选维护。** 使用第 6 章有界 Tile 路径，跳过无命中 Tile。第一版
   每个 segment 对其全部选中簇中的命中行保留最多 candidate_limit 条候选。
   这是候选预算，不表示 segment 独立训练；重打分前不按估计分数做全局截断。
   candidate_limit >= k，通常更大，由召回与延迟实测决定，格式不固定倍数。
   改变冻结分区数会改变该预算的实际召回行为，需要基准验证。候选保留
   segment、chunk、local_id、估计分数，以及入堆时捕获的 refine 行（code 与
   scale，§6.5）。
7. **refine 重打分与合并。** 在候选所属簇的 prepared query 下，用其捕获的
   SQ8 refine 行对每个 segment 的保留候选重打分（§6.5）；分数是对反量化重建
   向量的精确 metric，排名噪声只有 ‖x̂−x‖。跨 segment 并与 scan_files 的精确
   结果合并。只为最终 k
   行读取 ID 与投影字段。触发完整快照回退时，放弃本次 ANN 执行及其全部候选，
   包括可能被再次计数的已完成补扫结果。

ANN 路径返回的分数只对候选自身的 SQ8 重建向量 x̂（§6.5）精确：它们是对真实
metric 的估计，排名噪声为 ‖x̂−x‖，不是对源向量的精确 f32 距离。补扫保留精确
分数。candidate_limit 和 nprobe 的扩大只改变候选召回；未进入候选集的行仍可能
遗漏，重打分不会把近似检索变成全局精确 Top-K。现有 RaBitQ 内核没有可用于安全
剪枝的误差界，不能据“估计误差应当很小”跳过必要回表。精确查询继续走现有扫描
路径。

网络轮数取决于元数据是否预热、缓存命中、nprobe、range 合并和回表需求，不固定为
2 RTT。S3 并发多个 GET 也不等于一次请求。

### 9.3 Foyer 对齐与内存所有权

以 Foyer 0.22.6 为参考，BlockEngineConfig 会把磁盘 cache entry 向上对齐到
4 KiB；默认 16 MiB block 是回收单元，同时限制单条 entry 的大小。它不等于
TIDX Chunk 或 Compute Tile，相关配置不写入 TIDX 协议。
[BlockEngineConfig](https://docs.rs/foyer/latest/foyer/struct.BlockEngineConfig.html)

Foyer 会重新编码和安排 entry，源文件 offset 的 4 KiB 对齐不会传递成 cache value
的磁盘地址约束。TIDX 保留该布局用于独立范围读取及未来原样本地文件访问；真正的
direct I/O 还必须满足设备及文件系统对地址、长度和偏移的要求。

Foyer entry 包含自身 header、编码后的 key/value 和对齐开销，因此 4096 字节
Payload 可能占用 8192 字节。只缓存有效 Payload，保留内部 SoA padding，省略
Chunk 尾部 padding；不能按 Foyer 某个版本的内部 header 大小调整持久格式。
[entry 编码](https://github.com/foyer-rs/foyer/blob/v0.22.6/foyer-storage/src/engine/block/serde.rs)、
[对齐逻辑](https://github.com/foyer-rs/foyer/blob/v0.22.6/foyer-storage/src/engine/block/buffer.rs#L222-L235)

writer 配置的最大 Chunk 应适配部署的单条缓存 entry 上限，并考虑 key 与编码开销。
合法 Chunk 超出缓存策略上限时可以绕过缓存；拒绝入盘不是索引损坏。2 MiB 是
Chunk payload 的默认目标，不是固定长度或损坏恢复时的保证读取量。

文件对齐不保证返回 buffer 的内存对齐。S3 返回的 Vec/Bytes 或 Foyer 解码结果不
自动满足 64 字节基址约束；需要对齐的内核由安全 buffer adapter 提供保证，或使用
允许非对齐输入的安全内核。仓库禁止 unsafe_code，不得直接强转字节切片。

Foyer 的 Code::decode 从 Read 构造持有自身内存的 value，接口不承诺将内部 I/O
buffer 借给调用方。默认 Bytes 解码会分配并读取，磁盘命中不能宣称端到端零拷贝。
可自定义 Code 将数据读入安全的对齐 Payload 容器，随后内存命中共享该容器，避免
每次扫描重新分配或拆成逐向量对象。
[Code 接口](https://docs.rs/foyer/latest/foyer/trait.Code.html)、
[Bytes 解码](https://github.com/foyer-rs/foyer/blob/v0.22.6/foyer-common/src/code.rs)

若未来直接对本地 .tidx 使用 O_DIRECT，64 字节 Trailer 也必须通过符合设备要求的
外围读取再切片，不能因其逻辑长度为 64 字节就提交一次 64 字节 direct read。

### 9.4 产物完成与原子发布契约

本节定义格式产物何时对读者可见；训练、排序、资源分配和恢复流程见
[索引构建设计](index-build.zh-CN.md)。

1. 发布目标固定 source_name/source_revision、mount_path/mount_revision、源快照、
   schema、删除可见性、索引配置及完整文件覆盖。
   发布条件是链槽位上的原子创建：首次发布创建版本 1（槽位必须为空），替换发布
   使用计划捕获时记录的链头版本的下一槽位；条件永不刷新。
2. 每个 TIDX 对象完成 Prefix、Chunks、Metadata Sections、Footer 和 Trailer
   的写入，并通过计数、覆盖、身份、长度、CRC 和结构验证。被引用的共享参数产物也
   完成上传和验证；零行代按第 1.4 节省略它。验证内联路由和完整非空/空 ordinal
   划分。核对逐行唯一/完整、
   indexed_files/scan_files 的整文件划分，以及
   路由对所有局部簇的唯一完整覆盖。未完成或未发布的对象不构成可查询索引。
3. 所有引用对象完成并验证后，按第 1.4 节构造完整 index-meta.json，包含整代
   绑定、逻辑配置、共享参数描述符、内联 cluster_routing、完整 segments、indexed_files、scan_files；
   禁止发布部分清单或 building 状态。
4. 发布前重新读取两个当前 catalog 记录，核对名称/路径和 revision 与捕获的绑定
   一致。revision 改变、删除或删除后重建使构建结束为 invalidated，不得发布已知
   失效的计划。Catalog 读取失败应重试或报错，既不算匹配，也不能证明已经失效。
   构建阶段边界与恢复时同样检查；有效恢复继续使用原先固定的源快照，不自动跟随
   最新快照。
5. 使用预期 ETag/revision 条件替换完整 JSON；首次发布使用仅当对象不存在时
   创建的条件。CAS 成功是新一代完整产物集合的可见性边界，不证明 Source/Mount
   revision 此刻仍为当前值。CAS 冲突时保留当前发布代，
   本次发布尝试结束为 conflict。新发布计划必须重新核对配置、快照和覆盖关系；
   不能刷新令牌后继续自动覆盖循环。

   已由 tarn-index-build::publish（2026-11）实现，顺序为 intent → 门禁 → CAS →
   result：不可变的 publish intent 在写入前绑定候选长度/CRC32C 与原始条件；result
   记录在确定性成功后落盘；不明确的 CAS 按当前 meta 核对（候选字节精确相等即确认
   成功；当前是另一代则结果不可证；create 条件下 meta 缺失是可证的可重试失败，
   replace 条件下则是令牌已死的冲突），携带既有 intent 的 resume 重试仍失败时报告
   未知——崩溃窗口使最初尝试的历史无法证明。

Source/Mount 检查与 index-meta CAS 涉及不同对象。最终检查到 CAS 之间发生配置
变化，仍可能让旧 meta 晚到写入；单对象 CAS 无法关闭这个窗口。该 meta 保留旧绑定，
按新配置解析的查询会拒绝它。取消在检查时被发现，不保证每个 worker 即刻停止。
JSON 的原子替换不是多对象事务，因此所有引用对象必须先完成。旧对象仍可能受
保留快照保护，或被在途读者及已缓存的旧 meta 引用，回收不能只依据当前 meta 清单。
查询固定一份完整 meta，失败时沿同一请求快照补扫，不混用新旧索引代。

## 10 异常降级处理矩阵与验收

### 10.1 异常处理矩阵

| 异常场景 | 处理行为 |
| --- | --- |
| 标量谓词含未索引字段、不支持的操作或缺失必要组件 | 丢弃本次 ANN 候选，对完整固定快照执行包含完整谓词的扫描 |
| 可选 MinMax 或粗筛组件缺失 | 跳过该项剪枝，保留候选并继续精确局部过滤 |
| Source/Mount 名称、路径或 revision 与请求新鲜解析的 view 不同，或快照、源文件身份、schema、量化参数不兼容 | 禁用索引，扫描请求已独立固定的快照 |
| 请求解析时 Source/Mount 缺失或 catalog 无法读取 | 保持解析错误，不能凭空制造成功的扫描回退 |
| 未知 major、required feature 或必需组件版本 | 不使用该索引，选择可用扫描路径 |
| index-meta.json 缺失、不合法或覆盖验证失败 | 不使用该索引；能独立固定请求快照时完整扫描，否则返回明确错误 |
| NVMe 缓存损坏或 Payload CRC 校验失败 | 丢弃缓存条目，回源并重新校验；源数据仍不合法时按源索引损坏处理 |
| 合法 Chunk 超出缓存策略上限或被缓存拒绝入盘 | 绕过缓存，在执行器资源上限内读取；不视为索引损坏 |
| 必需 training、内联路由、选中簇条目、Chunk 的 SQ8 refine 区段或远端 .tidx 缺失、损坏、截断或不一致 | 丢弃本次混合索引/扫描的全部候选并扫描完整固定快照；无法扫描时明确报错 |
| 链槽位的条件创建失败（已有人提交） | 保留当前发布代，不盲目覆盖；重新核对配置、快照和覆盖后再决定重试 |
| 构建检查发现 Source/Mount revision 改变或记录缺失、删除、重建 | 构建结束为 invalidated；其未发布工作不得复用或发布，按构建清理规则回收 |
| 构建无法读取当前 Source/Mount 记录 | 重试或报错；不可用状态既不算匹配，也不算确认失效 |
| 源 Parquet 无法读取或删除语义不受支持 | 返回显式错误，不报告成功的空结果 |
| 请求取消、deadline 到期或请求资源预算耗尽 | 停止执行，不启动回退扫描 |

失败回退必须保证完整覆盖且不重复计数，不能忽略坏 Chunk 后继续返回部分结果。
同一源文件可能同时贡献给健康和故障 segment，因此不能只补扫坏 segment 的
referenced_files 并保留其他候选。第一版重启为完整源扫描；未来若做局部回退，必须
先从全部 segment 中排除回退文件的贡献，再完整扫描这些文件。
重启前停止仍在运行的 ANN 和补扫任务，复用已绑定的查询和固定源 view，不重新解析
catalog；已消耗时间、I/O 和剩余 deadline、资源预算继续累计。
所有读取和回退沿用查询固定的 meta 与请求快照，不能在错误处理时换入新代的一部分。
缓存命中、回源、校验失败、拒绝入盘和扫描回退分别记录指标，避免性能退化被隐藏。

### 10.2 读取验证

按第 3.5 节完成打开阶段的外部长度和身份核对。每个被独立读取的完整 Section 或
Chunk 都有自己的 CRC；CRC 验证后仍须对已载入对象执行以下结构与语义检查。
整代发布审计和查询按需校验的不同范围见第 8.3 节：

- 所有长度、偏移、乘法和 align_up 计算使用溢出检查；先验证 alignment_log2
  允许值再计算对齐。以外部已知对象长度为界，不信任文件自报长度。
- Section 和 Chunk 的占用区间 [offset, offset + stored_len) 不越过 Prefix 或
  Footer，且彼此不重叠；子段位于有效 Payload 内，不覆盖 Header、目录或其他子段。
- 固定头、目录项长度和版本正确；ID 不重复，必需组件存在，计数与实际内容一致。
  ChunkHeader 与 ChunkDirectory 中的重复字段必须相同。
- 同簇行范围完整且不重叠，bitmap ID 小于 row_count，数组长度与维度、行数和
  codec 一致；代码末字节未使用位、保留字节和 padding 满足格式约定。
- 共享参数版本、身份、长度、CRC 与 meta 一致；内联路由验证完整 ordinal 划分，
  本地配置与目录符合算术映射，包括规范的空条目。segment 不携带质心或旋转字节，
  冻结参数通过已验证的 training 产物绑定（§6.4）。每个 Chunk 的 refine 区段
  匹配其派生长度与 CRC，每个非空簇的 Chunk 范围及向量计数匹配。
- field_id、term_id、cluster_id、file_id 和 locator 行号落在对应 segment 的合法
  范围内；量化参数、上下文及覆盖关系满足各自约束。

读取器设置可配置的资源上限，先验证维度和长度再分配内存。格式合法但超出执行器
资源预算时不能无限分配；应采用可用的扫描回退或返回明确资源错误。

### 10.3 正确性验收

格式与语义验收应覆盖：

- 构建阶段之间、恢复时、发布前的 Source/Mount 变化使旧计划 invalidated，包括
  凭证、缓存策略及删除后重建；no-op PUT 保持有效。Revision 匹配的恢复仍固定
  原源快照，并继续验证数据身份。
- 最终配置检查后、index-meta CAS 前发生变化，可能产生晚到的旧 meta；按新
  revision 解析的查询必须拒绝它并扫描自己的固定快照，固定旧 revision 的在途
  查询仍可完成。验证过期 catalog 缓存不能掩盖变化，catalog 故障既不能让构建
  验证通过，也不能产生成功的部分查询结果。
- 固定结构长度和偏移、前后版本、大小端、CRC、截断、溢出、区间重叠、未知必需
  组件与未知可选组件，以及外部长度和身份不匹配。
- 含 red/blue 的同簇 !=、字典缺 term、全 NULL、NaN、正负零、正负无穷、大整数、
  类型化常量和复合 NOT/AND/OR，与现有扫描过滤结果逐行一致。
- 一簇多 Chunk、空簇、末尾不足一个 Tile、非 8 倍数维度、locator 物理行号与
  position deletes、同快照重建、快照切换、部分覆盖及故障补扫。
- 多扫描任务共享参数；同一源文件被多个 segment 引用但行不重复；多个簇静态分配
  到同一分区，超目标大簇仍与其分配的其他簇共存。拒绝跨对象拆簇、ordinal 重复或
  缺失、错误空分区声明、目录区间缺簇和计数不匹配。覆盖 S <= K、K/S 不能整除、
  零字段空局部簇及整个空分区。nprobe 始终统计全局簇。零行代使用 null
  training/routing，仍可保留零行 indexed_files。
- Dense Bitset 的定长、LSB 位序、尾部零位、空掩码、缺失 term 与高基数容量；
  标量载荷大于向量字节数时，精确过滤和有界 Chunk 形成仍须正确。
- 局部 ClusterEquality 覆盖完整簇，完整摘要缺项可剪枝该簇，摘要缺失则保守保留；
  部分候选产生后必需产物失败会重启完整快照扫描，已完成补扫结果不重复计数。
- index meta 的首次条件创建、更新 CAS 冲突、完整代原子切换，以及在途查询和
  meta 缓存仍引用旧代时的对象保留；失败补扫不混用新旧代。
- 每簇恢复相同量化上下文；L2/IP 因子语义、cosine 回退、零残差和极端数值。
- refine 区段的对齐、派生长度、CRC 与 codes-then-factors SoA 布局；由旋转
  残差推导的每向量 scale 与 ±127 argmax 维度、零残差哨兵，以及查询侧 f64 的
  Σq8²；refine 故障按第 10.1 节走完整扫描回退。
- 稠密 Tile 中被过滤行的评分溢出不会影响命中行或查询成功状态。
- 每个 segment 的 candidate_limit 与输出 k 的分离、先 refine 重打分再跨
  segment 及补扫
  合并，以及近似候选集之外的漏召回不会被描述为精确结果。
- 内存命中、NVMe 命中、回源、同 key 并发去重、范围合并、缓存身份隔离，以及
  丢弃缓存后的结果一致性。

### 10.4 性能验收

性能基准比较整簇与 1/2/4 MiB Chunks、不同 Compute Tile、稀疏与稠密过滤、
不同 nprobe 和 candidate_limit；同一冻结参数下还比较 segment 软目标、每文件簇数、
每簇 Chunk 数、包含超大簇的倾斜分区和静态 S 的不同取值，分别测量冷启动与预热查询。
记录 p50/p95/p99、候选召回、有效扫描行数、S3 请求数和字节数、NVMe 实际读写量、缓存命中率、
padding 比例、复制字节数和 CPU 时间。

在数据集和硬件测量完成前，不把固定 Chunk 或 Tile 大小、非对齐加载或 FMA 路径
称为最高性能配置，也不承诺单周期完成整批评分。
