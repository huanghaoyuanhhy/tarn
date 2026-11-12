# Search 正确性评测

这套工具将公开向量数据集转换为带字段 ID 的 Parquet 文件，用独立的
NumPy float64 暴力计算生成预期结果，再调用 Tarn 的真实 Parquet search
执行管线进行比较。准备好的向量、查询、预期结果和实际结果都保存在本地，
可以重复运行和排查具体查询。

以下命令在仓库根目录执行。数据和报告放在已被 Git 忽略的 `target/search-eval/`
下，不需要提交大文件。

## 安装与构建

需要 Rust 工具链和 `uv`：

```bash
uv venv target/search-eval-venv
uv pip install --python target/search-eval-venv/bin/python \
  -r scripts/search-eval-requirements.txt
cargo build --release --example evaluate_search
```

Python 依赖只用于评测，不会加入服务端依赖。

## 先运行合成数据

合成数据使用固定种子，默认包含 2,048 条 17 维向量，覆盖零向量、重复向量、
全体同分查询，以及 L2、cosine、IP 三种距离。下列布局会产生多个文件和
row group；运行时的小 morsel 也会覆盖批次边界。

```bash
target/search-eval-venv/bin/python scripts/search-eval.py prepare \
  --dataset synthetic \
  --output target/search-eval/synthetic \
  --queries 10 \
  --file-rows 512 \
  --row-group-rows 128

target/search-eval-venv/bin/python scripts/search-eval.py run \
  --suite target/search-eval/synthetic/suite.json \
  --results target/search-eval/synthetic/actual.jsonl \
  --report target/search-eval/synthetic/report.json \
  --max-file-tasks 3 \
  --morsel-rows 31
```

`run` 会执行 Rust runner 并检查结果；查询执行错误或结果不符都会返回非零退出码。
某个查询失败时，runner 仍会尝试执行其余查询，方便一次看到完整结果。

## SIFT1M 与 GloVe-100

先用 SIFT1M 验证 L2，再用 GloVe 验证 cosine 和未归一化向量上的 IP。
以下命令保留完整 base，选取前 100 个查询，并为前 3 个查询附加过滤用例。
`--queries` 的 CLI 默认值是 10；这里显式设为 100。

```bash
target/search-eval-venv/bin/python scripts/search-eval.py prepare \
  --dataset sift-128-euclidean \
  --output target/search-eval/sift-128-euclidean \
  --queries 100 \
  --filtered-queries 3

target/search-eval-venv/bin/python scripts/search-eval.py run \
  --suite target/search-eval/sift-128-euclidean/suite.json \
  --results target/search-eval/sift-128-euclidean/actual.jsonl \
  --report target/search-eval/sift-128-euclidean/report.json

target/search-eval-venv/bin/python scripts/search-eval.py prepare \
  --dataset glove-100-angular \
  --output target/search-eval/glove-100-angular \
  --queries 100 \
  --filtered-queries 3 \
  --metrics cosine ip

target/search-eval-venv/bin/python scripts/search-eval.py run \
  --suite target/search-eval/glove-100-angular/suite.json \
  --results target/search-eval/glove-100-angular/actual.jsonl \
  --report target/search-eval/glove-100-angular/report.json
```

首次准备公开数据集时会自动从 ANN-Benchmarks 下载 HDF5，缓存至
`target/search-eval/downloads/`。已有文件可以用
`--input /absolute/path/sift-128-euclidean.hdf5` 指定；`--dataset` 必须与文件对应。
输入需包含 `train`、`test`、`neighbors`、`distances` 四个 HDF5 dataset。
工具会记录输入文件的 SHA-256，便于确认两次评测是否使用相同输入。

还支持 `fashion-mnist-784-euclidean` 和 `gist-960-euclidean`。
可用数据及规模见 [ANN-Benchmarks 数据集列表](https://github.com/erikbern/ann-benchmarks#data-sets)。

不传 `--limit` 时保留完整 base。需要更快的本地试跑时，可以加
`--limit 10000`，并为这份子集选择新的输出目录。**截取 base 后会重新计算所有
预期结果，不复用原完整数据集的 Top-100。** 查询数减少不会改变被搜索的 base。

## 过滤与数值语义

每条数据保留原始行号作为字符串 `id`，并增加确定性的标量列：

| 字段 | 值 | 用途 |
| --- | --- | --- |
| `ordinal` | 原始行号 | 范围过滤与文件、row-group 剪枝 |
| `tenant_id` | 行号模 10 | 等值与 IN 过滤 |
| `label` | `alpha`、`beta` 或 NULL | 字符串比较和 SQL 三值逻辑 |

默认无过滤查询使用 `top_k=1/10/100`；过滤查询使用所选 k 中的最大值。
过滤用例包含等值、范围、IN、AND、OR、NOT、IS NULL、IS NOT NULL、零命中，
以及命中不足 k。预期答案始终先对全部数据应用独立过滤掩码，再计算 Top-K。
特别是 `NOT(label = 'alpha')` 不会选中 NULL 行。

Parquet 中的标量字段、向量字段及 list 元素都有稳定字段 ID；向量存为标准
三层 `list<float32>`。因此导入会经过 Tarn 按字段 ID 解析列的真实路径。

分数统一采用 Tarn API 的口径：

| Metric | Tarn 分数 | 排序方向 | ANN-Benchmarks 原始距离转换 |
| --- | --- | --- | --- |
| `l2` | 平方欧氏距离 | 越小越好 | `distance ** 2` |
| `cosine` | 余弦相似度 | 越大越好 | `1 - distance` |
| `ip` | 内积 | 越大越好 | 在实际向量上重新计算 |

原始定义见 [ANN-Benchmarks 距离实现](https://github.com/erikbern/ann-benchmarks/blob/main/ann_benchmarks/distance.py)。
完整 base 的原生 metric 会先将公开 Top-100 与独立 oracle 交叉核对，结果写入
`provenance.published_ground_truth`。GloVe 的公开答案用于 cosine；IP 使用独立
计算结果，不会对向量额外归一化。

Oracle 对实际写入的 float32 输入分块使用 float64 计算。L2 使用逐元素差的平方和，
cosine 对零范数按 Tarn 契约返回 0。比较使用 `rtol=2e-6`、`atol=2e-6`，允许
float32 累加和 float64 参考值的微小差异。

检查器会重新计算实际返回 ID 对应向量的分数，验证命中数、唯一 ID、过滤条件、
投影字段、分数和各排名的预期分数。等距或容差内的边界邻居可以替换 ID，
全零查询则严格检查 Tarn 的确定性同分顺序。检查器还核对选中行数，并要求
不可能成立的 `ordinal < 0` 在文件级全部剪枝。

## 结果与重复运行

每个准备目录包含：

| 文件 | 内容 |
| --- | --- |
| `data/*.parquet` | 带字段 ID 和统计信息的数据文件 |
| `base.npy` | 检查器用于独立计算的原始 float32 向量 |
| `suite.json` | 数据来源、schema、文件统计、查询和参数 |
| `expected.json` | 每个查询的预期 ID、分数和满足过滤条件的行数 |
| `actual.jsonl` | Rust 执行结果、耗时和扫描计数器 |
| `report.json` | 检查汇总、逐查询差异和失败原因 |

重点查看报告中的 `failed`，应为 0。`exact_id_recall` 是全部用例中实际与预期
ID 集合的重合率，缺失结果按零命中计；同分边界允许替代邻居，因此它小于 1
不必然表示评测失败，等于 1 也不能替代分数、过滤和投影检查。
`numerical_ranking_cases` 单独统计被数值容差接受的排名分数差异，
`max_score_absolute_error` 记录通过用例中返回分数的最大绝对误差。
这些指标应与失败列表、容差和数据规模一起阅读。

工具不会覆盖已有准备目录、结果文件或报告。重复运行同一套输入时，为结果和报告
选择新名字，例如 `actual-serial.jsonl`、`report-serial.json`，并用
`--max-file-tasks 1` 比较串行扫描行为。已有结果也可以单独复查：

```bash
target/search-eval-venv/bin/python scripts/search-eval.py check \
  --suite target/search-eval/synthetic/suite.json \
  --results target/search-eval/synthetic/actual.jsonl \
  --report target/search-eval/synthetic/report-recheck.json
```

`run --runner /absolute/path/evaluate_search` 可以切换不同构建的 runner，
其余输入保持不变。

评测工具自身的回归测试覆盖错误结果拒绝、SQL NULL、同分边界、子集重新计算
以及 Parquet 布局，可以单独运行：

```bash
target/search-eval-venv/bin/python -m unittest discover -s scripts -p test_search_eval.py -v
```

## 覆盖范围

这套评测覆盖真实的本地文件读取、Parquet 解码、文件和 row-group 剪枝、过滤、
距离计算、跨文件 Top-K 归并和延迟投影。suite 直接提供已解析的数据视图，
因此不覆盖 HTTP、catalog、Iceberg snapshot 解析和 position deletes；
这些路径仍由仓库现有集成测试覆盖。

`took_ms` 是本机文件系统下的查询耗时，会受到 CPU、构建模式和文件系统缓存影响。
它用于观察本地运行情况，不能作为 S3 延迟、吞吐或生产性能结论。
