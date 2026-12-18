# 数据协议（MMLongBench-Doc / LongDocURL）

> **命名说明**：主数据集是 **MMLongBench-Doc**（Ma et al., NeurIPS 2024）。
> 它与另一个基准 *MMLongBench*（Wang et al., NeurIPS 2025，视觉语言长上下文）是不同数据集。
> 仓库中 `--kind mmlongbench-doc`（旧别名 `--kind mmlongbench`）、目录 `data/raw/mmlongbench-doc/` 均指 **MMLongBench-Doc**；
> 报告与论文中统一使用全称 **MMLongBench-Doc**。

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

## 3. 子集抽样协议（按文档，必须写进报告）

瓶颈不是题目，而是 PDF：单篇 MMLongBench-Doc 平均 47.5 页，整包渲染 + 视觉编码很慢。
因此**以文档为单位**抽子集：抽中 N 篇 PDF，保留这些文档的**全部**题目。

```bash
# 主数据集：抽 30 篇文档
python scripts/01_download_data.py --kind mmlongbench-doc \
  --out data/raw/mmlongbench-doc --n-docs 30 --seed 42

# 辅助数据集：抽 20 篇文档（先只下 JSONL）
python scripts/01_download_data.py --kind longdocurl \
  --out data/raw/longdocurl --n-docs 20 --seed 42
```

规则（`src/data/subset.py::document_subset`）：
- 抽样单位 = 文档；文档按 `doc_type` 分层轮转，保证类别覆盖。
- 抽中文档的**全部题目**都保留，不单独抽题。
- 固定 `seed=42`；输出 `subset/examples.jsonl` 与 `subset/report.json`（doc_ids、每文档题数分布、doc_type 分布、可回答/不可回答数量）。
- MMLongBench-Doc 第二步用 `download_documents` **只下载被抽中的 PDF**；LongDocURL 用 `scripts/01b_extract_archives.py` 从 tar.gz 里只解出抽中的文档。

**报告里必须写明**：抽中的文档数、doc_id 列表（或附录）、题目总数、每文档题数分布、doc_type 分布、可回答性分布、seed。
代表性风险：抽 30 篇文档时题目数不少，但文档类型若偏斜，结论的外部效度受限——所以分层是必须的。

## 4. 建议的子集规模（两周预算内）

| 数据集 | 文档数 | 预计题量 | 预计页数 |
|---|---|---|---|
| MMLongBench-Doc | 30 | 约 200–260 | 约 1400 页 |
| LongDocURL | 20 | 约 100–160 | 按文档总页数，高于 1000 页 |

> 注意：Full Context 与检索方法的对比必须在**同一批题**上做配对统计（逐题比较 + 符号检验/配对 bootstrap），不要拿不同子集的均值直接比。

> 备选：若推理预算仍不够，可用 `stratified_subset` 再按题抽样，但它是第二层抽样，
> 需在报告中说明它只作用于"抽中文档内部的题目"，不能替代文档抽样。
