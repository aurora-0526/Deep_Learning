# 多模态长文档问答中的证据选取与拒答行为研究

Deep Learning 课程大作业代码仓库。

**课题**：在 MMLongBench-Doc / LongDocURL 上研究「直接长上下文 vs 检索增强」的证据选取与拒答行为，
并实现一个基于反事实数据训练的**证据补充价值排序器**，用于在有限页面预算下选出完整、有效、低冗余的证据集合。

---

## 1. 目录结构

```
.
├─ configs/default.json          全局配置
├─ src/
│  ├─ config.py                  配置加载
│  ├─ utils.py                   种子、日志、jsonl 工具
│  ├─ data/
│  │  ├─ download.py             下载 MMLongBench-Doc（CSV + documents/）
│  │  ├─ dataset.py              字段解析、不可回答题判定
│  │  └─ render.py               PDF → 144 DPI 页面 PNG + 页面文本
│  ├─ retrieval/
│  │  ├─ bm25.py                 BM25 文本检索（纯 numpy 实现）
│  │  └─ visual.py               ColQwen / ColPali 视觉检索包装
│  ├─ qa/
│  │  ├─ prompts.py              QA 提示词（含拒答指令）
│  │  └─ client.py               OpenAI 兼容多模态问答客户端
│  ├─ selector/
│  │  ├─ features.py             5 维证据补充价值特征
│  │  ├─ counterfactual.py       反事实样本构造（核心创新）
│  │  ├─ train.py                成对排序损失训练
│  │  └─ infer.py                迭代证据选取
│  └─ eval/
│     ├─ answer_match.py         按 answer_format 的答案归一化与匹配
│     ├─ metrics.py              Recall@k / AllHit / Acc / 拒答率 / 成本
│     └─ runner.py               统一实验执行与结果落盘
├─ scripts/                      按序号执行的 CLI 入口
├─ tests/                        可在纯 CPU、无外部模型下运行的单测
├─ docs/                         设计文档、数据协议、计划、AI 使用说明
└─ report/main.tex               中文 LaTeX 报告骨架
```

## 2. 环境准备

```bash
# 本地 CPU（数据、指标、反事实、选择器）：只装核心依赖
pip install -r requirements-core.txt

# NVIDIA GPU / 通用环境：全套依赖（含 torch）
pip install -r requirements.txt
```

> **重要**：不要在 MindSpore 镜像里跑本仓库的视觉检索/QA 部分（PyTorch 生态）。
> 数据与指标模块只依赖 numpy/pandas，任何镜像都能跑。

### 昇腾 ModelArts 镜像专用（非常重要）

**不要在昇腾镜像里运行 `pip install -r requirements.txt`。** 镜像自带配套的
`torch 2.7.1` + `torch_npu 2.7.1.post2`；pip 可能把它降级成 `torch 2.6.0`，
导致 `import torch` 段错误。正确做法是保留镜像的 torch/torch_npu/torchvision，
只用 `requirements-ascend.txt`，并先用当前环境的版本生成约束：

```bash
pip freeze | grep -E '^(torch|torch-npu|torchvision)==' > constraints-ascend.txt
pip install -c constraints-ascend.txt -r requirements-ascend.txt
python -c "import torch, torch_npu; print(torch.__version__, torch_npu.__version__, torch.npu.is_available())"
```

**如果 torch 已经被降级、`import torch` 段错误**：最省事是删掉实例、重建成同一个
PyTorch 镜像再按上面做；临时恢复可先试 `pip install --no-deps torch==2.7.1`，
成功后再验证 `torch_npu`。

**Windows 上的两条提示**
- 若 `pip install -r requirements.txt` 报 `UnicodeDecodeError`/`gbk`，说明读到旧版含中文注释的文件；仓库现在的 requirements 已是纯 ASCII。仍报错时可先 `set PYTHONUTF8=1`。
- 只跑数据准备（01–03、05–07）不需要 PyTorch：先 `pip install -r requirements-core.txt`，视觉检索的依赖放到昇腾/GPU 主机上装。

## 3. 快速开始（按顺序）

```bash
# 0. 环境自检（会打印当前可用能力）
python scripts/00_check_env.py

# 1. 下载数据集并按文档抽子集（抽 N 篇 PDF，保留其全部题目）
python scripts/01_download_data.py --kind mmlongbench-doc --out data/raw/mmlongbench-doc --n-docs 50

# 2. PDF → 页面 PNG（144 DPI）+ 页面文本 + 模态标签
python scripts/02_render_docs.py --pdf-dir data/raw/mmlongbench-doc/documents --out data/pages

# 2b. 可选：给已经渲染过、但缺少 modality 字段的旧数据补标签
# python scripts/02b_label_modalities.py --pages data/pages --pdf-dir data/raw/mmlongbench-doc/documents

# 3. 构建文本检索索引
python scripts/03_build_bm25.py --pages data/pages --out data/index/bm25.json

# 4. （可选）构建 ColQwen 视觉检索索引
python scripts/04_build_visual_index.py --pages data/pages --out data/index/colqwen

# 5. 构造反事实证据样本（有视觉索引就加 --embeddings，没有会用文本向量代替）
python scripts/05_build_counterfactual.py \
  --subset-file data/raw/mmlongbench-doc/subset/examples.jsonl \
  --pages data/pages --bm25 data/index/bm25.json \
  --embeddings data/index/colqwen --out data/cf

# 6. 训练证据选取器
python scripts/06_train_selector.py --samples data/cf/samples.jsonl --out runs/selector

# 7. 跑问答实验（需要 QA API 或本地 LVLM）
python scripts/07_run_qa.py \
  --subset-file data/raw/mmlongbench-doc/subset/examples.jsonl \
  --pages data/pages --bm25 data/index/bm25.json \
  --method text_rag --limit 20

# 8. 汇总指标
python scripts/08_aggregate.py --runs runs
```

**消融 A1（Standard Supervised RAG）**：同一套流程，只是构造样本时加 `--no-counterfactual`，只保留常规相关性负样本：

```bash
python scripts/05_build_counterfactual.py \
  --subset-file data/raw/mmlongbench-doc/subset/examples.jsonl \
  --pages data/pages --bm25 data/index/bm25.json \
  --no-counterfactual --out data/cf_a1
python scripts/06_train_selector.py --samples data/cf_a1/samples.jsonl --out runs/selector_a1
python scripts/07_run_qa.py --subset-file ... --pages data/pages --bm25 data/index/bm25.json \
  --method selector_bm25 --weights runs/selector_a1/weights.json --limit 20
```

**消融 A2（去掉已选集合 S 建模）**：构造样本时把依赖 S 的特征列置零：

```bash
python scripts/05_build_counterfactual.py \
  --subset-file data/raw/mmlongbench-doc/subset/examples.jsonl \
  --pages data/pages --bm25 data/index/bm25.json \
  --disable-features max_sim_cS,mean_sim_cS,modality_gap --out data/cf_a2
python scripts/06_train_selector.py --samples data/cf_a2/samples.jsonl --out runs/selector_a2
```

**消融 A3（去掉成对排序损失，只留 BCE）**：

```bash
python scripts/06_train_selector.py --samples data/cf/samples.jsonl --no-pairwise --out runs/selector_a3
```

**消融 A4（不做迭代，一次性打分取 Top-k）**：

```bash
python scripts/07_run_qa.py --subset-file ... --pages data/pages --bm25 data/index/bm25.json \
  --method selector_bm25 --weights runs/selector/weights.json --no-iterate --limit 20
```

**Full Context 的页面上限**默认 60，可用 `--max-images` 覆盖：

```bash
python scripts/07_run_qa.py ... --method full_context --max-images 40
```

**误差分析**：先抽 100 条失败案例，人工填 `manual_type` 后汇总：

```bash
python scripts/09_error_analysis.py --records runs/<run>/records.jsonl --n 100 --out error_cases.csv
python scripts/09_error_analysis.py --mode summarize --labels error_cases.csv --out error_summary.json
```

`records.jsonl` 现在额外记录 `doc_pages`、`evidence_sources`、`n_gold_pages`，可直接用于分层统计。

**`04` 的视觉索引用在哪**（重要）：
1. `07 --method visual_rag`：用 ColQwen 检索页面；
2. `05 --embeddings data/index/colqwen`：计算选择器的冗余特征（`max_sim_cS` / `mean_sim_cS`）；
3. `07` 的 `selector_bm25` / `mmr` 推理也读取同一份页面向量算冗余特征。

**训练（05）和推理（07）必须传同一个 `--embeddings` 目录**（都不传则两边都退回文本向量）；否则特征来源不一致，结果无效。

## 3.1 子集抽取（按文档，不是按题）

> **命名说明**：本仓库使用的数据集是 **MMLongBench-Doc**（NeurIPS 2024，135 篇文档 / 1082 题）。
> 另有一个不同的基准叫 *MMLongBench*（Wang et al., NeurIPS 2025，面向视觉语言长上下文），**不是**本仓库的数据集。
> 命令行用 `--kind mmlongbench-doc`（旧别名 `--kind mmlongbench` 仍兼容）；数据目录为 `data/raw/mmlongbench-doc/`。
> 写报告时统一写全称 **MMLongBench-Doc**。

PDF 体积大、渲染与视觉编码慢，所以**以文档为单位抽子集**：抽中 N 篇 PDF，保留这些文档的**全部**题目。

```bash
# 主数据集：抽 50 篇文档（约 414 题）
python scripts/01_download_data.py --kind mmlongbench-doc --out data/raw/mmlongbench-doc --n-docs 50 --seed 42

# 辅助数据集：抽 20 篇文档（01 只下 JSONL，不下载 PDF，见下）
python scripts/01_download_data.py --kind longdocurl --out data/raw/longdocurl --n-docs 20 --seed 42
```

产出：`{out}/subset/examples.jsonl` 与 `{out}/subset/report.json`（含 doc_ids、每文档题数分布）。
MMLongBench-Doc 第二步会**只下载被抽中的 PDF**，不会拉全量 `documents/`。

**LongDocURL 注意：`01` 只下载题目 JSONL，不下载 PDF。** 它的 PDF 在仓库的
`pdf_files.tar.gz`（约 2.6 GB）里，需要单独下载一次：

```powershell
python -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('dengchao/LongDocURL','pdf_files.tar.gz',repo_type='dataset',local_dir='data/raw/longdocurl'))"
```

然后用 `01b` 只解出抽中的文档。`02` 渲染的是 PDF，所以用 `--match pdf`（不要用 PNG 包）：

```bash
python scripts/01b_extract_archives.py \
  --subset data/raw/longdocurl/subset/examples.jsonl \
  --archive data/raw/longdocurl/pdf_files.tar.gz \
  --out data/raw/longdocurl/pdfs --match pdf
```

规模参考：MMLongBench-Doc 抽 50 篇（414 题，约 2400 页）；LongDocURL 抽 20 篇。
渲染 + ColQwen 编码 ~0.3-0.8 s/页，50 篇约 25-60 分钟，可在一次 2 小时会话内完成。

## 4. 数据协议（务必先读）

`docs/data_protocol.md` 写了已核对的真实字段与三个坑，摘要：

1. `evidence_pages` / `evidence_sources` 在 CSV 里是 **Python 字面量字符串**（如 `"[5]"`、`"['Chart']"`），必须解析。
2. **不可回答题判据是 `answer == "Not answerable"`**（`answer_format == "None"`）。
   **不能**用 `evidence_pages == "[]"` 判定——存在可回答但证据页为空的题。
3. 证据指标只在「可回答且 `evidence_pages` 非空」的题上计算，拒答指标分母单独定义。

## 5. 实验指标

| 指标 | 分母 / 定义 |
|---|---|
| `accuracy` | 可回答题，官方匹配 score 的均值（Str/List 用 ANLS，可为 0~1） |
| `overall_accuracy` | 全部题，官方匹配 score 的均值 |
| `answer_f1` | 官方 F1（sample 级 recall/precision） |
| `accuracy_binary_answerable` / `answer_f1_macro` | 旧的二值/宏平均口径，仅参考 |
| `recall@k` / `all_evidence_hit@k` | 可回答且 `evidence_pages` 非空的题 |
| `correct_abstention_rate` | 不可回答题 |
| `false_abstention_rate` | 可回答题 |
| `avg_tokens` / `p50_latency_s` / `p95_latency_s` | 全部题 |

答案匹配规则已对齐 MMLongBench-Doc 官方 `eval/eval_score.py`：`Int` 精确、`Float` 允许 %/$ 与 ×100/÷100、`Str/None` 使用 ANLS(阈值 0.5)、`List` 长度一致且逐元素比较。可用 `scripts/08b_rescore.py --run-dir <run>` 对已有 `records.jsonl` 重算官方口径（不重跑 QA）。

## 6. 当前状态

- [x] 数据下载、解析、渲染
- [x] 页面模态检测（Text/Image/Table/Chart/Layout，启发式）
- [x] BM25 文本检索
- [x] 反事实样本构造（含消融 A1：`--no-counterfactual`；A2：`--disable-features`）
- [x] 证据选取器（numpy 逻辑回归；A3：`--no-pairwise`；A4：`--no-iterate`）
- [x] 误差分析辅助（`09_error_analysis.py`：分层抽样 + 自动归类 + 汇总）
- [x] 指标与答案匹配
- [x] 测试（纯 CPU 可跑）
- [ ] 在昇腾环境跑通 ColQwen 索引
- [ ] 接入真实 QA API 跑全量实验

## 7. 复现要求

- 所有随机性使用 `configs/default.json` 中的 `seed`（默认 42）。
- 每次运行写到 `runs/{timestamp}_{method}_{tag}/`，含：
  - `config.json`：本次生效配置（QA model/base_url、retrieval、selector、eval 等）；
  - `run_meta.json`：`--tag`、`--weights` 路径、权重 SHA256、git commit、`sys.argv`、创建时间；
  - `weights_used.json`：使用选择器时，本次权重的快照；
  - `records.jsonl` / `metrics.json`；逐题检查点 `records.partial.jsonl`。
- **运行中断**（网络、403、额度等）后不会丢已完成记录：之后重跑同一条命令加 `--resume` 即可（自动找 `--out` 下最新未完成的同 method+tag 目录），或用 `--resume-dir <dir>` 显式指定。续跑会跳过 partial 中已完成的 qid，并校验 method、tag、QA model、权重哈希，避免把不同实验混在一起。
  - 注意：`403 Forbidden` 通常是 Matpool token 权限/账户/额度问题，不是上下文窗口问题；新版会在报错里附上响应体，请先检查控制台余额和 token 权限。
- 同一方法的消融请用 `--tag` 区分，例如：
  ```bash
  python scripts/07_run_qa.py ... --method selector_bm25 \
    --weights models/mmlongbench/selector/weights.json --tag a0 --out runs/mmlongbench
  python scripts/07_run_qa.py ... --method selector_bm25 \
    --weights models/mmlongbench/selector_a1/weights.json --tag a1 --out runs/mmlongbench
  ```
- 不要把数据集、模型权重、页面图片提交到 Git（见 `.gitignore`）。

## 8. 许可与来源

- MMLongBench-Doc: https://huggingface.co/datasets/yubo2333/MMLongBench-Doc （NeurIPS 2024）
- LongDocURL: https://huggingface.co/datasets/dengchao/LongDocURL （ACL 2025）
请以各数据集页面的许可声明为准。
