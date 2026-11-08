# TIDX 伴生索引格式设计

[English](tidx.md)

文件后缀为 .tidx，魔数为 ASCII TIDX。
TIDX 是 Tarn 写入对象存储的不可变伴生索引，与源 Parquet 文件解耦，提供基于
物理行号定位的 IVF 与 RaBitQ 向量检索，以及评分前的精确标量过滤。
NVMe 保存可丢弃缓存，对象存储保存权威索引。

本文定义 TIDX 的持久格式和读取契约。固定结构给出精确字节布局，变长组件给出逻辑
字段和编码约束，具体 record 编码随组件 version 冻结并用兼容性样本验证。
现有 [tarn-index](../crates/tarn-index/README.md) 仅实现量化原语，本文所述持久化
读写与缓存接入仍是设计。构建任务的调度、训练、资源管理与恢复流程单独设计。

## 1 核心设计原则与规格边界

### 1.1 核心边界表

| 维度 | 规格决策与约束 |
| --- | --- |
| 文件定位模式 | 尾部自描述结构：16 B Prefix、64 B Trailer，根入口在 Footer |
| 不可变性契约 | .tidx 发布后禁止原地修改；快照变更、Compaction、重训练或布局变化分配新 index_generation 和对象 key |
| 发布入口 | 独立 index meta JSON 通过 CAS 原子切换完整的一代索引 |
| 读取与缓存单元 | Chunk 是 I/O、CRC32C 和 Foyer 数据缓存单元；非空 Cluster 可包含多个 Chunks |
| 对齐规范 | Chunk 绝对起点按 4 KiB 对齐；热点数组相对 Chunk 起点按 64 B 对齐；内存基址另行保证 |
| 标量过滤语义 | 沿用查询层三值逻辑；精确支持 =、!= 和 AND/OR/NOT，保留 NULL 与 NaN 掩码 |
| 不支持的谓词 | 对相应覆盖范围完整回退扫描，完整谓词在 Top-K 前执行 |
| 向量量化模型 | RaBitQ 1-bit，每向量两个 f32 因子 b、m，块内 SoA |
| 正确性保证 | 标量精筛精确，簇级粗筛允许假阳性；向量 Top-K 近似，精排不能补回未召回候选 |

Chunk 大小和 compute tile 大小是带单位的独立调优参数。128 KiB payload 和
32 条向量 tile 是实验起点，不是 reader 依赖的格式常量。
精确全局 Top-K 查询保留现有扫描路径，执行接口与 [Search 设计](search.zh-CN.md)
衔接。

### 1.2 身份与快照覆盖

每次构建分配新的 index_generation，每个 .tidx 对象分配新的 segment_id，均为
16 字节 UUIDv4。同一快照重新训练或改变行序、量化参数和分块方式也必须换身份。
chunk_id、cluster_id、file_id 都只在当前 segment 内有效，term_id 进一步限定到字段。

独立的 index meta JSON 保存源和表身份、schema、目标快照、向量字段和检索配置，
以及每个 segment 的 UUID、对象 key、字节长度、覆盖文件集合和可选 footer 范围提示。
索引覆盖与补扫覆盖共同构成完整且不重叠的源文件集合。第一版以完整源文件为覆盖
单位，不能让同一文件同时被多个 segment 声明覆盖。

构建器应用目标快照的 position deletes，再索引可搜索行；locator 保留原文件物理
行号。无法正确编码或无法证明完整覆盖的文件整体进入扫描集合，不静默丢行。
源格式尚不支持的删除语义保持已有错误行为，例如当前 Iceberg reader 拒绝的
equality deletes 和 v3 deletion vectors。

这些绑定信息的权威记录位于 index meta JSON 的 binding 中，包括源身份、表格式
和表身份、快照、schema、字段 ID 与类型、覆盖规则及已应用的删除语义。
Iceberg snapshot 的逻辑类型为 i64；其他格式使用带类型的版本标识。
查询固定同一请求快照并核对这些约束。第一版不跨快照复用旧 segment；快照不匹配
时扫描请求快照，不把旧 locator 用于 compaction 后的新文件。

对象大小不是内容身份。Iceberg 依赖不可变文件和快照绑定；裸 Parquet 必须使用
不可变 key 或可验证的对象版本。路径覆写使旧索引失效。发布引用的 CAS 和覆盖
失败后的补扫规则见第 9、10 章。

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

每个逻辑索引有一个稳定的 index-meta.json 对象 key。该 JSON 同时保存已发布的
manifest 和当前代引用，通过一次 CAS 原子替换完整内容。Mount 只需引用稳定的
index_id 或 meta key；重建通过 CAS 更新这个 JSON 切换索引代。
构建中的状态不写成当前可查询的半份 segment 清单。

| 信息 | 权威位置 | 原因 |
| --- | --- | --- |
| index_id、当前 index_generation、已发布 segment 列表 | index meta JSON | 描述整代发布状态并原子切换 |
| 源、表、快照、schema、删除语义、完整覆盖与补扫集合 | index meta JSON | 查询规划和可见性属于整代契约 |
| segment 对象 key、字节长度、可选 footer 范围提示 | index meta JSON | 找到不可变对象并完成首次尾读 |
| 向量字段、metric、维度、标量索引字段等逻辑配置 | index meta JSON | 表达用户请求构建的逻辑索引 |
| 当前文件的 index_generation、segment_id | .tidx Footer，同时在 JSON 中登记 | 校验加载的是预期对象，约束缓存身份 |
| 物理 VectorConfig、实际质心、旋转、codec/layout | .tidx | 解码该 segment 必须使用其实际构建参数 |
| file_id 到文件身份/路径的局部映射、字典、簇和块目录、CRC | .tidx | 文件内编号与字节解释自描述 |

JSON 的逻辑配置与 .tidx 中重复的字段 ID、metric、维度和预处理规则必须一致；
JSON 不能覆盖文件里的物理解码参数。每个 segment 可保存自己的质心和字典。
FileManifest 位于 .tidx，避免引入跨 segment 的 file_id 协议；它的源文件集合
必须与 JSON 为该 segment 声明的 covered_files 一致，文件身份也要匹配。

整代绑定由 index meta JSON 保存。.tidx 可以独立检查结构和解码数据；
用于查询某个表时，必须验证外部 index meta
的快照与覆盖绑定。

JSON 的逻辑结构如下，尖括号字符串为示意值：

~~~json
{
  "meta_version": 1,
  "index_id": "<uuid>",
  "index_generation": "<uuid>",
  "binding": {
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
  "segments": [
    {
      "segment_id": "<uuid>",
      "object_key": "<immutable object key>",
      "file_len": "<decimal u64>",
      "footer_offset": "<decimal u64>",
      "footer_len": "<decimal u64>",
      "covered_files": [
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
经过只支持精确 53 位整数的 JSON 消费者时丢失精度。scan_files 使用与 covered_files
相同的源文件身份记录。meta_version 定义 JSON schema，未知版本禁用该索引路径。

所有 segment 完成写入和验证后才能 CAS 更新 JSON；读者每次查询只读取并固定一份
完整 JSON，以它决定全部 segment 和补扫集合。CAS 的预期版本来自存储端的 ETag
或等价条件写令牌；JSON 字段本身不能代替条件写。发布、冲突及旧代保留见第 9.4 节。

## 2 文件整体物理存储布局

构建器顺序输出 Data Chunks、Metadata Sections、Footer，最后写入固定 Trailer，
无需回写文件开头。已知 file_len 时，一次读取末尾 min(file_len, 64 KiB) 可以
取得完整根目录；质心、字典和大型目录仍按引用单独加载。

~~~text
offset 0
Prefix 16 B                           TIDX + version
Zero Padding                          至首个 Chunk 的 4 KiB 边界
Data Chunks Region                    每个 Chunk 独立起始对齐
  Cluster 0 / Chunk 0                  payload + trailing padding
  Cluster 0 / Chunk 1                  payload + trailing padding
  Cluster 1 / Chunk ...
Metadata Sections Region              各段独立寻址和校验
  VectorConfig             kind=1     维度、metric、量化配置
  FileManifest             kind=2     segment 内 file_id → Parquet 路径
  Centroids                kind=3     旋转空间 f32 质心 [K, D]
  Transform                kind=4     f32 旋转矩阵 [D, D]
  ScalarFieldDir           kind=5     字段与标量组件目录
  ScalarDicts              kind=6     segment 内各字段的排序字典
  ClusterEquality          kind=7     簇级等值存在性位图
  ClusterDirectory         kind=8     Cluster → Chunks
  ChunkDirectory           kind=9     Chunk → offset / lengths / CRC
  ClusterMinMax            kind=10    预留可选
  ChunkMinMax              kind=11    预留可选
  ScalarValues             kind=12    预留未来精筛组件
Footer                                64 B header + SectionEntry[N]
Trailer 64 B                          Footer 范围、CRC、末尾 TIDX
EOF
~~~

图中是推荐物理顺序，reader 按目录寻址，不依赖 metadata sections 的排列。
Footer 是当前 .tidx 的完整字节目录入口，大型表放在独立 section 中。Centroids 和 Transform
使用 64 B 对齐；其他 metadata sections 使用 8 B 对齐，Footer 起点也按 8 B 对齐。

文件级 section 和 chunk 目录使用文件绝对偏移；Chunk 子段目录使用相对 Chunk
起点的偏移。其他嵌套目录的偏移基址由所属组件明确规定。
“全局元数据”只表示一个 segment 文件内共享，不表示跨 segment 共用编号。

## 3 尾部双锚点协议

### 3.1 Trailer 二进制规范

Trailer 固定占文件末尾 64 字节。正常打开流程先取末尾窗口，再从窗口末尾解析
Trailer 并校验 Footer。若选择只读末尾 64 B 的策略，通常还需第二次请求读取
Footer，不能将该策略称为一次尾读获得根目录。

| 偏移 | 字段 | 类型 | 说明 |
| ---: | --- | --- | --- |
| 0 | format_major | u16 | 第一版为 1 |
| 2 | format_minor | u16 | 第一版为 0 |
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
| 14 | alignment_log2 | u8 | 第一版只接受 3 或 6 |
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

第一版每个 kind 至多一个 section。VectorConfig、FileManifest、
Centroids、Transform、ClusterDirectory 和 ChunkDirectory 必需；声明标量索引
时 ScalarFieldDir、ScalarDicts 也必需。ClusterEquality 是可选粗筛。
kind 10、11、12 只预留，第一版不写出；未来使用时遵循对应版本和能力声明。

### 3.4 Prefix 二进制规范

| 偏移 | 字段 | 类型 | 说明 |
| ---: | --- | --- | --- |
| 0 | magic | u8[4] | ASCII TIDX |
| 4 | format_major | u16 | 第一版为 1 |
| 6 | format_minor | u16 | 第一版为 0 |
| 8 | prefix_len | u32 | 固定为 16 |
| 12 | reserved | u32 | 写零 |

Prefix 用于格式探测，正常尾读流程不额外请求它。完整文件验证时核对其版本与
Trailer 一致。内部组件通过 kind 和 version 识别。

### 3.5 打开校验与版本兼容

从请求固定的 index meta JSON 获取对象身份和 file_len，避免每次打开先 stat；孤立文件没有
长度信息时才需要 stat 或支持 suffix range 的存储接口。当前 ObjectStore::read_range
使用已知 start/end，因此不能把未知长度的尾读当作已有接口能力。

打开时要求 Trailer.file_len 等于外部已知长度，Footer 的 index_generation 和
segment_id 等于 index meta 中的预期值。所有范围以外部长度为界，缓存填充和恢复
量化上下文前完成验证；CRC 正确也可能读到另一份完整文件。

Section 与 Chunk 的占用区间 [offset, offset + stored_len) 必须在 Prefix 之后、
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
- 限制倾斜影响：大簇可以拆成多个有界 Chunk，避免一次载入几十 MiB 的簇数据。
- 适配缓存：writer 配置的最大 Chunk 应在部署的 Foyer 单条 entry 预算以内，
  并计入 key 和编码开销。reader 遇到超过本机缓存策略上限的合法 Chunk 可以
  绕过缓存；缓存拒绝入盘不代表索引损坏。
- 隔离缓存损坏：每个 payload 独立计算 CRC32C。NVMe 缓存条目损坏时，只丢弃并
  回源读取对应 Chunk；源 .tidx 损坏的错误或完整补扫行为见第 10 节。
- 支持块级剪枝：预留的 ChunkMinMax 可在发起对象存储 GET 前排除整个 Chunk。

约 128 KiB 的有效 payload 是分块实验起点，应与 64、128、256 KiB 及整簇方案
比较，不是格式常量。目标大小包含局部标量索引、codes、两个因子和 locators。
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

### 4.3 ChunkHeader 结构

ChunkHeader 固定为 64 字节。

| 偏移 | 字段 | 类型 | 说明 |
| ---: | --- | --- | --- |
| 0 | chunk_id | u32 | 当前 segment 内连续分配的块编号 |
| 4 | cluster_id | u32 | 所属 IVF Cluster 编号 |
| 8 | row_count | u32 | 块内向量条数 N，必须大于 0 |
| 12 | subsection_count | u16 | 子段数量；包含局部标量索引且没有扩展时为 5 |
| 14 | header_version | u16 | 第一版为 1 |
| 16 | cluster_row_start | u64 | 本块首行在所属簇内的逻辑行号 |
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
其字段数、term 数和单个位图的基数不要求等于 N。簇内行号为
cluster_row_start + local_id，不能把簇内行号直接作为块内数组下标。

1. **LocalScalarIndex。** 保存本块被索引字段的局部 postings，以及各字段的
   null_bitmap 和 nan_bitmap。位图采用有明确 codec/version 的 portable Roaring
   32 位序列化，表示匹配 term 的 local_id；字段与 posting 目录为每个位图记录
   offset 和 length。完整覆盖、缺失 term 和三值逻辑的约束见第 7 节。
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

实现遵守第 1.3 节的端序和字节编解码规则。不得将未经验证的字节直接转为 Rust
结构体或数值切片；读取资源上限与失败回退遵循第 10 节。

## 5 全局 FileManifest 与块内 Locators 的区别

这里的“全局”仅指当前 segment，也就是当前 .tidx 文件。FileManifest 与 Locators
分别解决文件身份解析和逐向量物理行定位，职责如下：

| 对比项 | 全局 FileManifest | 块内 Locators |
| --- | --- | --- |
| 所在目录 | 文件级 SectionEntry，kind = 2 | Chunk 的 SubsectionEntry，kind = 5 |
| 份数 | 每个 segment 一份 | 每个 Chunk 一份 |
| 内容 | canonical URI 或源内 key、对象身份、文件字节数、物理行数及必要的 sequence number | 每行的 file_id 与 physical_row_offset |
| 索引方式 | file_id 是从 0 开始的文件表数组下标 | local_id 是当前 Chunk 内的向量下标 |
| 字符串 | 文件路径在文件表中保存一次 | 不保存字符串，每条向量固定 8 字节 |
| 加载与缓存 | 打开 segment 后加载并缓存，驻留受元数据预算约束 | 随对应 Chunk payload 一起读取和缓存 |

发布的 index meta JSON 保存源文件覆盖等查询规划信息；FileManifest 位于各个
segment 内，将局部 file_id 解码为源文件路径及对象身份。这样每个 segment 可以
独立编号，不能用 index meta 文件集合中的序号代替该 segment 的 file_id。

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
c_rot = Centroids[cluster_id]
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

普通 L2/IP 不做单位长度归一化，否则会改变目标距离或内积。Centroids 已经处于
旋转空间，不能对读出的 c_rot 再乘 R。因子、查询范数和点积都使用上面同一坐标
约定；cosine 采用归一化后的 IP 路径。

第一版 cosine 的 zero_vector_policy 为 RAW_SCAN_FALLBACK：含无法按该规则编码
的向量的源文件整体补扫；零范数查询整体回退，保留现有 cosine 零分数语义。
其他量化无法处理而源扫描能够处理的数值，也不能通过静默丢行解决。

每条向量保存自己的 b、m，各为 f32；同一查询和同一簇共用查询项。
内核保留现有 f32 主路径、f64 求和与最终评分、极端数值 fallback 和溢出检查。
IP 零残差直接使用 dot(q_rot, c_rot)，避免通用公式的抵消误差。
[量化语义](../crates/tarn-index/README.md)

### 6.2 批量计算流水线

compute tile 是 CPU 批次，例如 32 条向量；Chunk 是读取和缓存单元。
一次读入 Chunk 带回 codes、两个因子、标量索引和 locators。因子在每次候选评分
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
| vector_field_id、dimension | 稳定字段 ID、非零原始维度 |
| metric、normalization、zero_vector_policy | metric 与预处理规则 |
| quantizer_kind、quantizer_version | 量化算法与语义版本 |
| bits_per_dim | 第一版为 1 |
| code_layout、code_layout_version | 第一版为 ROW_MAJOR_LSB |
| factor_codec | 第一版为 F32_BIAS_MULTIPLIER_SOA |
| locator_codec | 第一版为 FILE_U32_ROW_U32 |
| transform_kind、transform_version | 旋转表示与应用约定 |
| num_clusters、total_vectors | u32 簇数、u64 segment 行数 |

这些字段描述当前文件的实际物理表示。重复的字段 ID、metric、维度和预处理规则
须与请求固定的 index meta 逻辑配置一致；本地参数不能覆盖外部源绑定。
尤其不能删除本地 metric，L2 与 IP 的 b 具有不同含义。

Centroids 是独立 kind=3 段，保存构建时实际使用的 c_rot，按
[num_clusters, dimension] 行优先连续存储 f32，占 num_clusters × dimension × 4 B。
4096 簇、768 维时为 12 MiB。查询加载并缓存此表用于选簇和 q_rot-c_rot，
Chunk 只引用 cluster_id。不能编码后才把质心降成 f16；低精度质心必须先固定
最终值，再用同一组值编码和查询。

Transform 是独立 kind=4 段。第一版保存行优先 f32 矩阵，应用顺序为先 P 再 R，
并固定 y[i] = sum_j R[i,j]*v[j] 的数值实现约定。仅保存 seed 不足以跨随机数
生成器和库版本恢复同一变换。测试可使用显式 IDENTITY 类型，但不能由此宣称随机
旋转的统计性质。结构化旋转、FastScan tile 重排、查询量化和因子压缩分别通过
新组件版本或 code_layout/codec 扩展并验证精度。

Reader 为每簇恢复共享的量化上下文，查询与 codes 必须使用同一上下文。
现有 EncodedVector 的 Arc 身份检查不能靠直接反序列化 Rust 对象绕过；批量接口
可在已验证的批次入口做上下文校验，避免逐向量分配。
Faiss 也支持分离保存符号码与因子，见
[RaBitQUtils 定义](https://raw.githubusercontent.com/facebookresearch/faiss/v1.15.1/faiss/impl/RaBitQUtils.h)。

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
Chunk 内精筛。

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
子段内，不覆盖字段目录或 posting 目录。每个变长 bitmap 都有独立长度，reader
可直接查找目标 term，不依赖顺序扫描前面的全部位图。位图采用带明确 codec/version
的 portable Roaring 32 位序列化；空位图可用零长度表示，其他位图必须按其 codec
完整解码。所有位图元素均为当前 Chunk 的 local_id，且小于 row_count。

完整覆盖的字段满足：每条可比较行恰好属于一个 term posting；各 posting 两两
不交，并集等于 V；NULL、NaN 掩码两两不交，且均不与 postings 相交。因此
postings、NULL、NaN 共同且不重叠地覆盖 R。posting 引用的 term_id 必须存在于
当前 segment 和字段的字典中。

缺项与缺能力必须区分：完整字典没有 v，或完整局部目录没有相应 term，表示 E
为空，此时 = v 不命中任何行，!= v 命中 V。字段未索引、过滤所需组件缺失、
必要版本未知或覆盖不完整不能解释为空 posting，应按第 3.5 节和第 10 节禁用相关索引路径，
对相应覆盖执行完整谓词扫描。索引只覆盖配置字段；高基数字典不得截断后仍宣称
完整覆盖，可禁用该字段的索引能力。字典和目录的内存驻留受预算约束。

### 7.5 MinMax 扩展契约

MinMax 采用独立可选组件，第一版只预留类型，不生成空表占位：

| 组件 | 统计域 | 用途 |
| --- | --- | --- |
| ClusterMinMax，section kind=10 | field_id、cluster_id | 选簇前剪枝 |
| ChunkMinMax，section kind=11 | field_id、chunk_id | 读取 Chunk 前剪枝 |
| LocalMinMax，subsection kind=6 | field_id、local_id_start、row_count | Chunk 读入后的更细粒度剪枝 |

这些 ID 均在当前 segment 内解释，LocalMinMax 的行范围还必须位于当前 Chunk。
每条统计记录与字段同类型的 min、max，以及 row_count、null_count、nan_count、
bounds_valid。只有可比较值进入边界；全部为 NULL 或 NaN 时不伪造 min/max。
缺失、不可比较或不可靠的边界都不构成剪枝证据，整数边界不得通过有损 f64
转换保存。

例如 price < 100 只有在有效 min >= 100 时才可据此排除整个统计域；其余情况
仍需逐行精筛。MinMax 不直接产生精确行位图。未来范围精筛可二分排序字典得到
term 区间并合并 postings，或读取可选 ScalarValues（section kind=12，局部
subsection kind=7）执行比较。缺少精筛能力时，即使存在 MinMax，也必须回退
完整扫描，不得在 Top-K 之后补过滤。

组件各自声明 version 和 codec，并遵守第 3.5 节的必需与可选规则。支持 MinMax
的新 reader 可以读取旧文件并放弃该项剪枝；旧 reader 可以跳过新文件的可选
MinMax，但尚不支持的范围谓词仍走扫描。增加统计须发布新对象或新代，不能
原地追加修改已发布的不可变文件。

## 8 拓扑元数据段

### 8.1 ClusterDirectory

ClusterDirectory（kind=8）按当前 segment 内连续的 cluster_id:u32 索引，
每项记录：

- first_chunk_id:u32，该簇首个 Chunk 在当前 segment 的 ChunkDir 中的下标。
- chunk_count:u32，该簇拥有的连续 Chunk 数量。
- vector_count:u64，该簇包含的向量总条数。

chunk_id 在当前 segment 内连续分配；同簇 Chunks 连续排列。各 Chunk 的
cluster_row_start 从 0 开始无缝覆盖所属簇，所有簇行数之和等于 total_vectors。
空簇的 chunk_count 和 vector_count 均为 0，不写空 Chunk。

### 8.2 ChunkDirectoryEntry

ChunkDir（kind=9）每项固定 64 字节：

| 偏移 | 字段 | 类型 | 说明 |
| ---: | --- | --- | --- |
| 0 | chunk_id | u32 | 当前 segment 内的 Chunk ID |
| 4 | cluster_id | u32 | 当前 segment 内的所属 Cluster ID |
| 8 | cluster_row_start | u64 | 簇内累计行偏移 |
| 16 | row_count | u32 | 块内向量条数 |
| 20 | chunk_version | u16 | 第一版为 1 |
| 22 | flags | u16 | 第一版为 0 |
| 24 | offset | u64 | 文件绝对偏移，offset % 4096 == 0 |
| 32 | payload_len | u64 | Chunk 有效载荷长度 |
| 40 | stored_len | u64 | 占位跨度，align_up(payload_len, 4096) |
| 48 | payload_crc32c | u32 | 有效载荷 CRC32C |
| 52 | reserved | u8[12] | 保留位，填 0 |

读取 offset 开始的 payload_len 个字节即可完成该 Chunk 的精筛、评分和定位。
CRC 覆盖有效 payload，包括内部 padding，不含尾部 padding；stored_len 只用于
确定占位区间与验证布局。ChunkDirectory 自身作为 metadata section 校验，不能
用被引用的 Chunk payload 校验替代目录校验。

### 8.3 拓扑与容量校验

Reader 在第 3.5 节的区间、溢出与版本检查之外，还必须验证：

- cluster_id、chunk_id 无重复、无越界，chunk_id 与其目录下标一致。
- 本地 FileManifest 的文件集合及对象身份与 index meta 为该 segment 声明的
  covered_files 一致；跨 segment 覆盖与 scan_files 满足第 1.2 节。
- 每个 Chunk 恰好属于一个 Cluster；各 first_chunk_id、chunk_count 范围完整，
  互不重叠，合起来覆盖当前 segment 的全部 Chunks。
- 每个 Chunk 的 row_count > 0；同簇的 cluster_row_start 无缺口、无重叠，
  row_count 之和等于该簇 vector_count，所有簇的总和等于 total_vectors。
- ChunkHeader 中重复的 chunk_id、cluster_id、cluster_row_start、row_count、
  payload_len 与目录一致；所有局部位图及数组使用同一 [0, row_count) 行域。
- offset 按 4096 字节对齐，stored_len = align_up(payload_len, 4096)，各 Chunk
  的占位范围不与其他 Chunk、metadata section、Prefix 或 Footer/Trailer 重叠。

cluster_id、chunk_id、chunk_count 的 u32 容量及簇行数的 u64 容量均不得回绕。
容量不足时，writer 按第 1.2 节在完整源文件边界划分新的 segment，不让同一文件
出现在多个 segment 的覆盖集合中；单个源文件无法容纳时整体回退扫描。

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

元数据和数据使用不同的内存预算。Footer、目录及常用质心优先缓存；小字典和簇级
摘要可预热，大字典与 FileManifest 按预算加载和保留。第一版大表可整段读取并
校验；后续若分页，每页必须有独立目录和 checksum，不能用整段 CRC 验证任意切片。

统一通过 get_or_fetch 查询内存、NVMe 和源对象，同 key 并发请求利用 Foyer 的
请求去重。相邻缺失 Chunks 的 S3 range 合并由上层有界调度器处理；合并读取后仍
逐 Chunk 校验并填充缓存。请求去重不等于多 key 请求合并。
[Foyer API 说明](https://github.com/foyer-rs/foyer/releases/tag/v0.21.0)

### 9.2 端到端检索流水线

1. **固定 index meta、打开索引并编译完整谓词。** 在读取 TIDX 之前，读取并固定
   一份完整的 index-meta.json。按第 1 章的覆盖规则固定请求快照，核对 meta 中
   的源、表、snapshot、schema、删除语义及逻辑查询配置，确定索引覆盖与补扫覆盖。
   按第 3.5 节打开所需 TIDX、验证 UUID 和外部对象长度，并加载校验根目录及必需
   元数据。将标量 AST 编译为保留字段类型及类型化常量的表达式，按每个 segment
   的字段字典解析 term_id；不能把某个 segment 的 term_id 直接用于另一 segment。
   完整谓词必须可执行，未索引字段、索引未支持的谓词或缺失必要组件按第 10 章回退，
   不得静默删去条件。无效查询仍由原编译器拒绝。查询中不重新读取 current meta
   来替换部分 segments。
2. **IVF 粗筛与选簇。** 按第 6.1 节对应 metric 的归一化、旋转及数值约定处理
   查询，在可用的 ClusterEquality 粗筛之后选择 nprobe 个簇；未来可叠加
   ClusterMinMax。高选择性过滤可扩大 nprobe，但扩大策略不保证全局精确召回。
3. **定位 Chunks。** 查 ClusterDirectory 和 ChunkDirectory 得到目标簇的块范围。
   未来可用 ChunkMinMax 在读取前跳过部分 Chunks。始终保留 segment 上下文。
4. **调度与载入。** 通过 Foyer 获取 Payload，未命中时并发、有界地回源。分别限制
   并发任务数、在途字节数和缓存写入带宽；range 合并与单 key 去重分别处理。
5. **校验与完整标量精筛。** 验证 Payload CRC32C 及第 10 章的结构约束，按第 7 章
   计算完整谓词的三值逻辑，仅最终 TRUE 行进入候选集。标量过滤必须发生在候选
   Top-K 截断之前，而不是取出若干近邻后再丢弃不匹配行。
6. **批量评分与候选维护。** 使用第 6 章的有界 Tile 计算路径，跳过无命中 Tile。
   每个 segment 独立维护其所有选中且过滤命中的行中最多 candidate_limit 条候选，
   不按不同 segment 的估计分数提前全局截断。输出数量 k 与 candidate_limit 是
   不同参数，要求 candidate_limit >= k；通常取大于 k 的值，并用召回和延迟基准
   决定，不在格式中固定倍数。候选保留 segment、chunk、local_id 及估计分数。
7. **回表精排与合并。** 按 local_id 提取每条候选的 ParquetLocator，结合其
   segment 的 FileManifest 解析路径，按文件、RowGroup 和 Page 合并读取原始向量
   及所需投影列。按与扫描路径一致的 metric 和数值规则重算每个 segment 的候选
   分数，随后跨 segment 并与补扫覆盖的精确候选合并，输出最终 k 条结果。

第一版混合路径对 ANN 候选进行原始向量精排，使其分数与扫描结果可比。
candidate_limit 和 nprobe 的扩大只改变候选召回；未进入候选集的行仍可能遗漏，
精排不会把近似检索变成全局精确 Top-K。现有 RaBitQ 内核没有可用于安全剪枝的
误差界，不能据“估计误差应当很小”跳过必要回表。精确查询继续走现有扫描路径。
仅要求近似分数时，省略精排需要另行定义 API 契约。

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
合法 Chunk 超出缓存策略上限时可以绕过缓存；拒绝入盘不是索引损坏。128 KiB 只是
初始分块实验目标，不是固定长度或损坏恢复时的保证读取量。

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

本节定义格式产物何时对读者可见；构建任务如何训练、排序、分配资源及恢复不属于
格式协议。

1. 发布目标固定源快照、schema、删除可见性、索引配置及完整文件覆盖。
   发布使用构建开始前读取的 index-meta.json ETag/revision；首次创建确认对象不存在。
2. 每个 TIDX 对象完成 Prefix、Chunks、Metadata Sections、Footer 和 Trailer
   的写入，并通过计数、覆盖、身份、长度、CRC 和结构验证。未完成或未发布的对象
   不构成可查询索引。
3. 所有引用对象完成并验证后，按第 1.4 节构造完整 index-meta.json，包含整代
   绑定、逻辑配置、完整 segments 和 scan_files；禁止发布部分清单或 building 状态。
4. 使用预期 ETag/revision 条件替换完整 JSON；首次发布使用仅当对象不存在时
   创建的条件。CAS 成功是新一代索引的可见性边界。CAS 失败时保留当前发布代，
   重新核对配置、快照和覆盖关系后才能决定重试，不能盲目覆盖。

JSON 的原子替换不是多对象事务，因此所有引用对象必须先完成。旧对象仍可能受
保留快照保护，或被在途读者及已缓存的旧 meta 引用，回收不能只依据当前 meta 清单。
查询固定一份完整 meta，失败时沿同一请求快照补扫，不混用新旧索引代。

## 10 异常降级处理矩阵与验收

### 10.1 异常处理矩阵

| 异常场景 | 处理行为 |
| --- | --- |
| 标量谓词含未索引字段、不支持的操作或缺失必要组件 | 对相应覆盖执行包含完整谓词的原始扫描 |
| 可选 MinMax 或粗筛组件缺失 | 跳过该项剪枝，保留候选并继续精确局部过滤 |
| 快照、源文件身份、schema 或量化参数不兼容 | 禁用相关索引，扫描请求已经固定的快照 |
| 未知 major、required feature 或必需组件版本 | 不使用该索引，选择可用扫描路径 |
| index-meta.json 缺失、不合法或覆盖验证失败 | 不使用该索引；能独立固定请求快照时完整扫描，否则返回明确错误 |
| NVMe 缓存损坏或 Payload CRC 校验失败 | 丢弃缓存条目，回源并重新校验；源数据仍不合法时按源索引损坏处理 |
| 合法 Chunk 超出缓存策略上限或被缓存拒绝入盘 | 绕过缓存，在执行器资源上限内读取；不视为索引损坏 |
| 远端 .tidx 缺失、损坏或截断 | 显式报错，或丢弃该覆盖已产生的索引候选后完整补扫对应源文件集合 |
| index-meta.json 条件发布失败 | 保留当前发布代，不盲目覆盖；重新核对配置、快照和覆盖后再决定重试 |
| 源 Parquet 无法读取或删除语义不受支持 | 返回显式错误，不报告成功的空结果 |

失败回退必须保证完整覆盖且不重复计数，不能忽略坏 Chunk 后继续返回部分结果。
所有读取和回退沿用查询固定的 meta 与请求快照，不能在错误处理时换入新代的一部分。
缓存命中、回源、校验失败、拒绝入盘和扫描回退分别记录指标，避免性能退化被隐藏。

### 10.2 读取验证

按第 3.5 节完成打开阶段的外部长度和身份核对。每个被独立读取的完整 Section 或
Chunk 都有自己的 CRC；CRC 验证后仍须执行以下结构与语义检查：

- 所有长度、偏移、乘法和 align_up 计算使用溢出检查；先验证 alignment_log2
  允许值再计算对齐。以外部已知对象长度为界，不信任文件自报长度。
- Section 和 Chunk 的占用区间 [offset, offset + stored_len) 不越过 Prefix 或
  Footer，且彼此不重叠；子段位于有效 Payload 内，不覆盖 Header、目录或其他子段。
- 固定头、目录项长度和版本正确；ID 不重复，必需组件存在，计数与实际内容一致。
  ChunkHeader 与 ChunkDirectory 中的重复字段必须相同。
- 同簇行范围完整且不重叠，bitmap ID 小于 row_count，数组长度与维度、行数和
  codec 一致；代码末字节未使用位、保留字节和 padding 满足格式约定。
- field_id、term_id、cluster_id、file_id 和 locator 行号落在对应 segment 的合法
  范围内；量化参数、上下文及覆盖关系满足各自约束。

读取器设置可配置的资源上限，先验证维度和长度再分配内存。格式合法但超出执行器
资源预算时不能无限分配；应采用可用的扫描回退或返回明确资源错误。

### 10.3 正确性验收

格式与语义验收应覆盖：

- 固定结构长度和偏移、前后版本、大小端、CRC、截断、溢出、区间重叠、未知必需
  组件与未知可选组件，以及外部长度和身份不匹配。
- 含 red/blue 的同簇 !=、字典缺 term、全 NULL、NaN、正负零、正负无穷、大整数、
  类型化常量和复合 NOT/AND/OR，与现有扫描过滤结果逐行一致。
- 一簇多 Chunk、空簇、末尾不足一个 Tile、非 8 倍数维度、locator 物理行号与
  position deletes、同快照重建、快照切换、部分覆盖及故障补扫。
- index meta 的首次条件创建、更新 CAS 冲突、完整代原子切换，以及在途查询和
  meta 缓存仍引用旧代时的对象保留；失败补扫不混用新旧代。
- 每簇恢复相同量化上下文；L2/IP 因子语义、cosine 回退、零残差和极端数值。
- 稠密 Tile 中被过滤行的评分溢出不会影响命中行或查询成功状态。
- 每个 segment 的 candidate_limit 与输出 k 的分离、先精排再跨 segment 及补扫
  合并，以及近似候选集之外的漏召回不会被描述为精确结果。
- 内存命中、NVMe 命中、回源、同 key 并发去重、范围合并、缓存身份隔离，以及
  丢弃缓存后的结果一致性。

### 10.4 性能验收

性能基准比较整簇与 64/128/256 KiB Chunks、不同 Compute Tile、稀疏与稠密过滤、
不同 nprobe 和 candidate_limit，分别测量冷启动与预热查询。记录 p50/p95/p99、
候选召回、有效扫描行数、S3 请求数和字节数、NVMe 实际读写量、缓存命中率、
padding 比例、复制字节数和 CPU 时间。

在数据集和硬件测量完成前，不把固定 Chunk 或 Tile 大小、非对齐加载或 FMA 路径
称为最高性能配置，也不承诺单周期完成整批评分。
