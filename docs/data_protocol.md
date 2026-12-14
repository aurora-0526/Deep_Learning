# 数据协议（MMLongBench-Doc / LongDocURL）

本文档记录**已核对**的真实字段与处理约定。写代码或写报告时以此为准。

## 1. MMLongBench-Doc

来源：https://huggingface.co/datasets/yubo2333/MMLongBench-Doc

字段：

| 字段 | 说明 |
|---|---|
| `doc_id` | 文档文件名，如 `PH_2016.06.08_Economy-Final.pdf` |
| `doc_type` | 文档类别（Research report / Tutorial 等） |
| `question` | 问题 |
| `answer` | 标准答案；不可回答题为 `"Not answerable"` |
| `evidence_pages` | 证据页码，字符串形式如 `"[5]"`（需解析） |
| `evidence_sources` | 证据模态，字符串形式如 `"['Chart']"` |
| `answer_format` | `Str` / `Int` / `Float` / `List` / `None` |

PDF 位于仓库 `documents/` 目录，由 `src/data/download.py` 一并拉取。

### 三个坑

1. **字面量字符串**：`evidence_pages`、`evidence_sources` 是 Python 字面量字符串，必须 `ast.literal_eval`，不能直接 `int()`。
2. **不可回答题判据**：`answer == "Not answerable"`（且 `answer_format == "None"`）。
   **不能**用 `evidence_pages == "[]"` 判断——存在可回答但证据页为空的题（例如 `answer_format == "Int"` 的表格数值题）。
3. **答案格式多样**：`Str/Int/Float/List`，匹配逻辑必须按格式分派；`None` 走拒答逻辑。

## 2. LongDocURL

来源：https://huggingface.co/datasets/dengchao/LongDocURL

字段（已核对首个样本）：

| 字段 | 说明 |
|---|---|
| `question_id` | 题目 id |
| `doc_no` | 文档编号 |
| `total_pages` | 文档总页数 |
| `start_end_idx` | 页码范围（含义待在 2–3 个样本上核对） |
| `question_type` | extract 等 |
| `question` / `answer` | 问答 |
| `detailed_evidences` | 详细证据文本 |
| `evidence_pages` | 证据绝对页码 |
| `evidence_sources` | 证据模态（Layout/Table/Chart/...） |
| `answer_format` | `String` 等（需映射到 `Str`） |
| `task_tag` / `subTask` | 任务标签 |
| `images` | 本题窗口内页面 PNG 路径（不是全文档） |
| `pdf_path` | 原始 PDF 路径 |

注意：
- `answer_format` 写作 `String`，适配器 `src/data/longdocurl.py` 会映射为 `Str`。
- `images` 只是题目相关的页面窗口；证据页码是文档绝对页码。渲染时应对整篇文档渲染，页码才能对齐。
- 图片打包（`png_files_p1.tar.gz` ≈ 3 GB、`png_files_p2.tar.gz` ≈ 2.1 GB）与 `pdf_files.tar.gz`（≈ 2.6 GB）体积大，**不要全量下载**：先按 §3 抽子集，再只取所需文档。

## 3. 子集抽样协议（必须写进报告）

全量成本过高，因此两个数据集均**抽取子集**，且必须可复现：

```bash
# 主数据集：MMLongBench-Doc，抽 300 题
python scripts/01_download_data.py --kind mmlongbench \
  --out data/raw/mmlongbench --subset 300 --seed 42

# 辅助数据集：LongDocURL，抽 120 题（先只下 JSONL）
python scripts/01_download_data.py --kind longdocurl \
  --out data/raw/longdocurl --subset 120 --seed 42
```

抽样规则（`src/data/subset.py`）：
- 分层键：`is_answerable` × `doc_type`；组内打乱后轮转抽样，保证各层覆盖。
- 每篇文档最多 `doc_cap=3` 题，提高文档多样性；不足时放宽 cap 补满。
- 固定 `seed=42`；输出 `subset/examples.jsonl` 与 `subset/report.json`（含 qids、分布统计）。

**报告里必须写明**：子集规模、分层分布、每文档题数上限、seed，以及相对全量的代表性风险（尤其不能只抽可回答题，否则拒答指标失效）。

## 4. 建议的子集规模（两周预算内）

| 数据集 | 题量 | 说明 |
|---|---|---|
| MMLongBench-Doc | 300（全量 1082 的 ~28%） | 保留全部不可回答题比例；Full Context 只用其中 120 题做配对比较 |
| LongDocURL | 120 | 按文档抽，避免跨数据集泛化结论被少数文档主导 |

> 注意：Full Context 与检索方法的对比必须在**同一批题**上做配对统计（逐题比较 + 符号检验/配对 bootstrap），不要拿不同子集的均值直接比。
