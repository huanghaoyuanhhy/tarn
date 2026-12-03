# ANN 召回与性能评测

`examples/evaluate_ann.rs` 复用 [Search 正确性评测](SEARCH_EVAL.md) 的 suite，
通过真实 `BuildDriver` 完成训练、Map、Reduce、审计和发布，再调用真实
`SearchExecutor` 查询。评测目录放在 Git 忽略的 `target/ann-eval/` 下。

参考评测数据为完整 GIST1M（1,000,000 条 960 维向量、L2，配 1,000 条独立查询），
并以完整 SIFT1M（1,000,000 条 128 维向量、L2）作为低维对照。本文档描述复现工具、
本地工作目录约定与测量口径；所有生成的数据集、索引和评测输出均保存在本地 Git 忽略
的 `target/ann-eval/` 下，不提交到仓库。

## 输入与构建

准备 suite 的格式、Python 依赖、公开数据来源和精确 oracle 见
[SEARCH_EVAL.md](SEARCH_EVAL.md)。下方示例命令假设已按 `SEARCH_EVAL.md` 在本地
准备了对应的数据集 suite、独立查询集（含精确 Top-K ground truth）以及可选的
RG512 对照目录，例如放在如下本地路径：

| 数据 | 基准 suite（本地生成） | 查询及 Top-10 ground truth（本地生成） | 相同行的 RG512 对照目录（可选） |
| --- | --- | --- | --- |
| GIST1M | `target/ann-eval/gist/suite.json` | `target/ann-eval/gist-queries.json` | `target/ann-eval/gist-rg512/` |
| SIFT1M | `target/search-eval/sift/suite.json` | `target/ann-eval/sift-queries.json` | `target/ann-eval/sift-rg512/` |

`--queries` 接受 JSON 数组，每个元素为
`{"vector": [0.1, ...], "neighbors": ["123", ...]}`。ID 对应 Parquet 中的
字符串 `id` 列；`neighbors` 是相同完整 base、相同 metric 的精确 Top-K，按名次排列。
需要更多 Top-K 时，ground truth 至少包含对应数量的邻居。没有 `--queries` 时，
runner 使用 suite 中相同 metric、无过滤、相同 Top-K 的查询，召回字段为 null。

```bash
mkdir -p target/ann-eval target/tmp
cargo build --release --example evaluate_ann
```

`--clusters`、`--segments`、`--sample-rows` 决定构建参数；训练 seed 固定为 0。
工作目录中的 `inputs.json` 绑定 suite 的绝对路径、内容 CRC、metric 和构建参数。
重复调用会复用已发布索引；参数或 suite 变更必须使用新的工作目录。`build.json`
记录构建时间、generation 和实际路由信息。构建时间不计入查询延迟。
下文参考评测配置对两套索引均采用 **K=1024、S=8、sample_rows=32768**；
开展正式评测时，建议在本地工作目录中同步记录数据集校验信息、构建参数与执行日志，
便于历史结果归档与复核。

先分别完成构建，再开始查询测量：

```bash
TMPDIR="$PWD/target/tmp" target/release/examples/evaluate_ann \
  --suite target/ann-eval/gist/suite.json \
  --queries target/ann-eval/gist-queries.json \
  --work-dir target/ann-eval/gist-index-k1024-s8 \
  --output target/ann-eval/gist-build.jsonl \
  --clusters 1024 --segments 8 --sample-rows 32768 --build-only

TMPDIR="$PWD/target/tmp" target/release/examples/evaluate_ann \
  --suite target/search-eval/sift/suite.json \
  --queries target/ann-eval/sift-queries.json \
  --work-dir target/ann-eval/sift-index-k1024-s8 \
  --output target/ann-eval/sift-build.jsonl \
  --clusters 1024 --segments 8 --sample-rows 32768 --build-only
```

可以先做小规模扫参，再选择正式运行配置。以下是建议的 pilot 参数范围；
pilot 的查询数和参数组合不等于正式测量：

```bash
TMPDIR="$PWD/target/tmp" target/release/examples/evaluate_ann \
  --suite target/ann-eval/gist/suite.json \
  --queries target/ann-eval/gist-queries.json \
  --work-dir target/ann-eval/gist-index-k1024-s8 \
  --output target/ann-eval/gist-pilot.jsonl \
  --clusters 1024 --segments 8 --sample-rows 32768 \
  --nprobes 1,4,16,64 --candidate-limits 32,256,1024 \
  --limit 32 --warmup 5
```

每次使用新的 `--output` 文件；runner 和汇总工具均拒绝覆盖已有输出。

`candidate_limit` 是**每个参与 segment 的候选上限**。比较不同参数时保持
segment 数固定，并同时查看 `segments_opened` 和 `candidates_kept`。
ANN 自动回退、存在 supplement scan 或命中不足 Top-K 都会使 runner 报错，
避免把完整扫描算成 ANN 性能。加 `--exact` 可以测相同输入和布局的精确扫描。

## 参考正式运行

以下命令保持默认 8 个 Tokio worker、`max_file_tasks=8`，并将进程固定在逻辑
CPU 0–7。`/usr/bin/time -v` 记录进程资源使用；`.jsonl` 保存逐查询数据。
各命令串行执行，开始时两套索引均已构建完成。

GIST 使用 nprobe=64、每 segment R=32。RG8192 baseline 测 200 条查询；
同一索引的 RG512 对照测 1,000 条查询：

```bash
/usr/bin/time -v taskset -c 0-7 target/release/examples/evaluate_ann \
  --suite target/ann-eval/gist/suite.json \
  --queries target/ann-eval/gist-queries.json \
  --work-dir target/ann-eval/gist-index-k1024-s8 \
  --output target/ann-eval/gist-baseline-200.jsonl \
  --clusters 1024 --segments 8 --sample-rows 32768 \
  --nprobes 64 --candidate-limits 32 --limit 200 --warmup 5 \
  > target/ann-eval/gist-baseline-200.log 2> target/ann-eval/gist-baseline-200.time

/usr/bin/time -v taskset -c 0-7 target/release/examples/evaluate_ann \
  --suite target/ann-eval/gist/suite.json \
  --queries target/ann-eval/gist-queries.json \
  --work-dir target/ann-eval/gist-index-k1024-s8 \
  --output target/ann-eval/gist-rg512-1000.jsonl \
  --source-root-override target/ann-eval/gist-rg512 \
  --clusters 1024 --segments 8 --sample-rows 32768 \
  --nprobes 64 --candidate-limits 32 --limit 1000 --warmup 5 \
  > target/ann-eval/gist-rg512-1000.log 2> target/ann-eval/gist-rg512-1000.time
```

SIFT 使用 nprobe=64，R=32 和 R=256 各测 200 条查询：

```bash
/usr/bin/time -v taskset -c 0-7 target/release/examples/evaluate_ann \
  --suite target/search-eval/sift/suite.json \
  --queries target/ann-eval/sift-queries.json \
  --work-dir target/ann-eval/sift-index-k1024-s8 \
  --output target/ann-eval/sift-baseline-200.jsonl \
  --clusters 1024 --segments 8 --sample-rows 32768 \
  --nprobes 64 --candidate-limits 32,256 --limit 200 --warmup 5 \
  > target/ann-eval/sift-baseline-200.log 2> target/ann-eval/sift-baseline-200.time
```

GIST 和 SIFT 的 exact 基线各取同一查询列表的前 20 条：

```bash
/usr/bin/time -v taskset -c 0-7 target/release/examples/evaluate_ann \
  --suite target/ann-eval/gist/suite.json \
  --queries target/ann-eval/gist-queries.json \
  --work-dir target/ann-eval/gist-index-k1024-s8 \
  --output target/ann-eval/gist-exact-20.jsonl \
  --clusters 1024 --segments 8 --sample-rows 32768 \
  --exact --limit 20 --warmup 5 \
  > target/ann-eval/gist-exact-20.log 2> target/ann-eval/gist-exact-20.time

/usr/bin/time -v taskset -c 0-7 target/release/examples/evaluate_ann \
  --suite target/search-eval/sift/suite.json \
  --queries target/ann-eval/sift-queries.json \
  --work-dir target/ann-eval/sift-index-k1024-s8 \
  --output target/ann-eval/sift-exact-20.jsonl \
  --clusters 1024 --segments 8 --sample-rows 32768 \
  --exact --limit 20 --warmup 5 \
  > target/ann-eval/sift-exact-20.log 2> target/ann-eval/sift-exact-20.time
```

baseline 的 200-query p99 只是初步尾延迟观察，约对应 2 条尾部样本；20-query
exact 只作扫描成本和正确性抽查，不能解释稳定的 p95/p99。比较布局时，先对齐
前 200 条共同查询；RG512 的其余 800 条用于补充召回与尾延迟估计。

## 索引内 refine（SQ8）配置

当前索引为格式 v2：段内不再携带 Centroids/Transform 段（training artifact
是质心与旋转的唯一权威），每个 chunk 在 payload 之外带第二个 4096 对齐的
refine extent（每行 `q8[D]` 有符号字节 + `s f32` 的逐向量 ∞-范数 scale）。
ANN 的候选池改用索引内 SQ8 refine 重打分——精确距离打在重构
`x̂ = c + s·q8` 上，Parquet 回表不再出现在 ANN 路径上（`fetch_vectors`
计时为 0）；`rerank_rows`/`rerank_row_groups` 两个计数的含义相应变为
refine 池的行数与行组数。返回的 ANN 分数是估计值，正确性 oracle 按命中
ID 集合比对（`src/ann_e2e.rs`、e2e 脚本同此口径）。

refine 配置沿用同一测量矩阵（nprobe=64；GIST RG8192 R=32 200 条、RG512
R=32 1,000 条、SIFT R=32 与 R=256 各 200 条）。索引格式或量化器变更后
必须换新工作目录重建（后缀区分版本，如 `-sq8nc`）：

```bash
TMPDIR="$PWD/target/tmp" taskset -c 0-7 target/release/examples/evaluate_ann \
  --suite target/ann-eval/gist/suite.json \
  --queries target/ann-eval/gist-queries.json \
  --work-dir target/ann-eval/gist-index-k1024-s8-sq8nc \
  --output target/ann-eval/gist-sq8nc-8192-200.jsonl \
  --clusters 1024 --segments 8 --sample-rows 32768 \
  --nprobes 64 --candidate-limits 32 --limit 200 --warmup 5
```

## 延迟与召回汇总

```bash
python3 scripts/summarize-ann.py \
  target/ann-eval/gist-baseline-200.jsonl \
  target/ann-eval/gist-rg512-1000.jsonl \
  target/ann-eval/sift-baseline-200.jsonl \
  target/ann-eval/gist-exact-20.jsonl \
  target/ann-eval/sift-exact-20.jsonl \
  --output-prefix target/ann-eval/formal-summary
```

输出包括 JSON 与 CSV。各输入文件分别汇总，再按 execution、metric、generation、
Top-K、nprobe、candidate_limit 和物理布局分组，避免把不同数据集混成一个分位数。

- `recall_mean`：每条查询的 `|ANN Top-K ∩ ground truth Top-K| / K` 的均值；
  同距离边界上的不同 ID 仍记为不同邻居，需要结合精确 oracle 检查解释。
- `p50_ms`、`p95_ms`、`p99_ms`：nearest-rank 分位数。32 条查询适合扫参，
  不能据此给出稳定 p99；1,000 条查询的 p99 也只有约 10 条尾部样本。
- `serial_qps`：单请求串行吞吐 `查询数 / 累计查询墙钟时间`，不代表并发压测吞吐。
- source/index bytes 和 GETs：真实存储 adapter 计数。已解析 meta 由 runner 提供，
  因此 index I/O 不含每请求 meta-chain 发现与读取。
- `call_time_sum_ms`：并发 scanner/index 调用的 elapsed time 总和，可能大于
  查询墙钟时间，包含等待，不能当 CPU 时间或互斥的阶段占比。

计时覆盖规划、索引读取与打分、rerank、Top-K 和 ID 投影；不含 HTTP、catalog、
Iceberg snapshot 解析、结果 JSON 序列化及输出落盘。默认每组预热 5 条查询，
再顺序执行测量查询，使用 8 个 Tokio worker 和 `max_file_tasks=8`。
只投影 ID，不附带业务 payload。更改线程数可用 `--worker-threads` 和
`--max-file-tasks`，需记录在结果报告中。

这是本地 FS、OS 页缓存预热后的测量。没有清除页缓存，也没有模拟 S3 RTT；
不能据此推断远程对象存储延迟或服务端高并发 p99。测量时不要并行构建索引、
运行其他 benchmark 或编译。CPU profiler 和阶段日志使用单独运行，避免混入
正式延迟样本。

## 阶段墙钟分析

给 runner 加 `--profile`，stderr 输出 `tarn::ann_profile` 阶段事件：
planning、training、routing、segments、rerank、projection。每个 profile 文件
最好只运行一组参数，方便明确跳过最前面的预热请求：

```bash
TMPDIR="$PWD/target/tmp" target/release/examples/evaluate_ann \
  --suite target/ann-eval/gist/suite.json \
  --queries target/ann-eval/gist-queries.json \
  --work-dir target/ann-eval/gist-index-k1024-s8 \
  --output target/ann-eval/gist-profile.jsonl \
  --clusters 1024 --segments 8 --sample-rows 32768 \
  --nprobes 64 --candidate-limits 32 --limit 30 --warmup 5 --profile \
  2> target/ann-eval/gist-profile.log

python3 scripts/summarize-ann.py target/ann-eval/gist-profile.jsonl \
  --phase-log target/ann-eval/gist-profile.log --phase-skip 5 \
  --output-prefix target/ann-eval/gist-profile-summary
```

阶段百分比以所有已测阶段的总墙钟时间为分母；各阶段之间未打点的工作不在分母中。
exact 路径没有 scan 阶段事件，因此 exact 的阶段日志不能解释完整扫描耗时。
汇总器要求每个请求从 planning 开始、projection 结束，拒绝缺失或重复事件。

## 相同索引的物理布局对照

`--source-root-override` 仅替换查询 scanner 的文件根目录，继续使用相同索引、
训练结果、候选和逻辑绑定。必须先验证替代数据的文件路径、schema、行内容、
文件内顺序、行号和 ID 全部一致；该参数只用于受控实验，不是生产配置。
准备 RG8192 与 RG512 对照数据时，需做逐文件 decoded-table 等值校验。

在原命令上加入以下参数，并使用新输出文件：

```text
--source-root-override target/ann-eval/gist-rg512
--output target/ann-eval/gist-rg512-results.jsonl
```

同时汇总 baseline 与 override 结果：

```bash
python3 scripts/summarize-ann.py \
  target/ann-eval/gist-baseline-200.jsonl \
  target/ann-eval/gist-rg512-1000.jsonl \
  --output-prefix target/ann-eval/gist-layout-comparison
```

汇总器按相同 generation、查询序号、metric、Top-K、nprobe、candidate_limit
比对完整有序 hit 列表（ID、score 和投影字段）。不一致返回非零退出码；没有匹配
baseline 的 override 行会单独计数。查询序号的含义依赖同一查询文件，调用者必须
使用完全相同的查询列表。通过布局对照后再解释 rerank 读取放大、row-group 数量、
内存和延迟的变化，避免重新训练产生的候选差异混入结论。

## 索引读缓存（foyer）

`evaluate_ann` 支持给索引平面的读路径（TIDX 设计 §9）加读穿透缓存：整对象读
（training artifact，含质心表）与 ≤64 KiB 的小段读走内存层，chunk 大段（1-bit
code 与 SQ8 refine）走数据层。三种布局：

- `mem`：两层全在进程内存；
- `hybrid`：元数据内存、chunk 大段放本地 SSD（foyer hybrid，psync/uring 引擎）；
- `disk_all`：元数据也放 SSD（内存层压到 8 MiB），用于度量"热元数据不驻内存"的代价。

缓存键绑定对象键与字节区间；发布物不可变，无需失效。hybrid 层进程重启后从
SSD 恢复（`RecoverMode::Quiet`），进程退出前显式 `close()` 刷盘。

典型用法（GIST，SSD 容量须盖住索引工作集，GIST 索引约 2.1 GB）：

```bash
target/release/examples/evaluate_ann \
  --suite target/ann-eval/gist/suite.json \
  --queries target/ann-eval/gist-queries.json \
  --work-dir target/ann-eval/gist-index-k1024-s8-sq8nc \
  --output target/ann-eval/gist-hybrid-psync.jsonl \
  --clusters 1024 --segments 8 --sample-rows 32768 \
  --nprobes 64 --candidate-limits 32 --limit 200 --warmup 200 \
  --cache-layout hybrid --cache-engine psync \
  --cache-dir target/ann-eval/cache/gist-hybrid-psync \
  --cache-disk-bytes 3221225472
```

- `--warmup` 设为查询总数即可把整个查询集先过一遍缓存（warmup 不计延迟），
  200 条被测查询读到的基本全是命中；JSONL 每行带 `cache` 计数
  （meta/data 命中与未命中、`fetched_bytes`、`stored_bytes`），可与
  `index_io` 对照看命中率。
- `--cache-direct` 打开 O_DIRECT（Linux）：缓存文件绕过 page cache，
  暖读变成真实设备读；本地 NVMe + 充足内存时通常比不开更慢。
- `--cache-engine uring` 用 io_uring 引擎；内核不支持时构建报错，不回退。
- 如需对比完整的缓存矩阵，可依次组合 `--cache-layout`（`mem`、`hybrid`、`disk_all`）
  与 `--cache-engine`（`psync`、`uring`）运行上述命令；对 `hybrid` / `disk_all`
  复用同一 `--cache-dir` 重新启动进程即可复测暖启动恢复。
