# 项目进度记录

更新时间：**2026-12-18 19:49（Asia/Shanghai）**
维护方式：手动更新本文件；目录/权重/结果均已 gitignore，不随仓库提交。

## 环境与数据

- 数据集：MMLongBench-Doc 子集，**50 篇文档 / 414 题**（335 可回答 + 79 不可回答），共 **2461 页**。
- 本地数据：`data/pages`、`data/index/bm25.json`、`data/index/colqwen`（50 个 npz）。
- QA API：`Qwen3-VL-Plus` @ `https://token.matpool.com/v1`，配置在 `configs/matpool.json`。
- 华为云昇腾实例：04 已完成；实例已停止，EVS 保留。只在补跑 LongDocURL 的视觉实验时才需要再启动。

## 05 / 06 选择器（特征已改为 5 维）

| 产物 | 路径 | 说明 |
|---|---|---|
| 主样本 | `data/cf/samples.jsonl` | 26,800 条；flip_rate=0.0053；vector_source visual=414 |
| 主权重 | `models/mmlongbench/selector/weights.json` | test recall@5 0.4427 / all_hit 0.2519 |
| 消融 A1 样本 | `data/cf_a1/samples.jsonl` | `--no-counterfactual` |
| A1 权重 | `models/mmlongbench/selector_a1/weights.json` | test recall@5 0.4456 / all_hit 0.2756 |
| 消融 A2 样本 | `data/cf_a2/samples.jsonl` | 置零 max_sim/mean_sim/modality_gap |
| A2 权重 | `models/mmlongbench/selector_a2/weights.json` | test recall@5 0.3839 |
| A3 权重 | `models/mmlongbench/selector_a3/weights.json` | `--no-pairwise`；test recall@5 0.3358 |

已知问题（报告里要如实写）：
- `flip_rate` 只有 0.0053，反事实信号弱；A0 与 A1 的离线指标基本持平，A1 略高。
- `modality_gap` 权重为负，说明数据不支持“跨模态互补”假设。
- A4 不需要单独训练，07 用主权重 + `--no-iterate`。

## 07 已完成（均为 414 题）

| 方法 | run 目录（`runs/mmlongbench/`） | accuracy | overall | F1 | recall@5 | all_hit@5 | correct abst | false abst |
|---|---|---|---|---|---|---|---|---|
| visual_rag | `20261218_143147_visual_rag` | 0.3718 | 0.3854 | 0.3712 | 0.7290 | 0.6364 | 0.4557 | 0.1254 |
| text_rag | `20261218_185406_text_rag_main` | 0.2080 | 0.2891 | 0.2423 | 0.4594 | 0.3848 | 0.6456 | 0.3672 |
| selector_bm25 (A0) | `20261218_190858_selector_bm25_a0` | 0.2337 | 0.3147 | 0.2705 | 0.4310 | 0.3545 | 0.6835 | 0.3463 |

> text_rag 之前因为 `--out runs\mmlongbenc` 拼错停在了错误目录，已移回 `runs/mmlongbench`；错误空目录已删除。
> visual_rag 是修复 tag 之前跑的，方法名本身可区分，无需 run_meta。

## 下一步

1. **先跑 A1 全量**（明确记录：截至 19:49 还没跑）：
   ```powershell
   python scripts\07_run_qa.py --config $C --subset-file $S --pages $P --bm25 $B --embeddings $E --method selector_bm25 --weights models\mmlongbench\selector_a1\weights.json --tag a1 --limit 0 --out runs\mmlongbench
   ```
2. 再依次跑：`mmr`、`full_context`（先 5 题冒烟，`--max-images` 视 API 限制调整）、A2、A3、A4（主权重 + `--no-iterate`）。
3. `python scripts\08_aggregate.py --runs runs --stratify doc_type`
4. `python scripts\09_error_analysis.py --records <A0 run>/records.jsonl --n 100 --out error_cases.csv`，人工填 `manual_type` 后再 summarize。
5. 第二数据集 LongDocURL：**尚未开始**（本地暂无 `data/raw/longdocurl` 与 `data/pages_ldu`）；见 README 3.1。
6. 报告、参考文献/图表、`docs/ai_usage.md`、`docs/contribution.md`、PPT。

## 常用变量（PowerShell）

```powershell
$C = "configs/matpool.json"
$S = "data/raw/mmlongbench-doc/subset/examples.jsonl"
$P = "data/pages"
$B = "data/index/bm25.json"
$E = "data/index/colqwen"
```
