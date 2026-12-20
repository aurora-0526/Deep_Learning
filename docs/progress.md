# 项目进度记录

更新时间：**2026-12-20 13:25（Asia/Shanghai）**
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
- `flip_rate` 只有 0.0053，反事实信号弱；离线指标 A0 与 A1 基本持平，A1 略高。
- `modality_gap` 权重为负，说明数据不支持“跨模态互补”假设。
- A4 不需要单独训练，07 用主权重 + `--no-iterate`。

## 07 已完成（均为 414 题）

| 方法 | run 目录（`runs/mmlongbench/`） | accuracy | overall | F1 | recall@5 | all_hit@5 | correct abst | false abst |
|---|---|---|---|---|---|---|---|---|
| visual_rag | `20261218_143147_visual_rag` | 0.3718 | 0.3854 | 0.3712 | 0.7290 | 0.6364 | 0.4557 | 0.1254 |
| text_rag | `20261218_185406_text_rag_main` | 0.2080 | 0.2891 | 0.2423 | 0.4594 | 0.3848 | 0.6456 | 0.3672 |
| selector_bm25 A0 | `20261218_190858_selector_bm25_a0` | 0.2337 | 0.3147 | 0.2705 | 0.4310 | 0.3545 | 0.6835 | 0.3463 |
| selector_bm25 A1 | `20261219_215728_selector_bm25_a1` | 0.2387 | 0.3260 | 0.2767 | 0.4412 | 0.3636 | 0.7089 | 0.3433 |
| mmr | `20261219_223340_mmr_main` | 0.2513 | 0.3241 | 0.2839 | 0.4995 | 0.4152 | 0.6709 | 0.3075 |
| full_context | `20261219_233807_full_context_main` | 0.3612 | 0.3599 | 0.3559 | 0.9396 | 0.9242 | 0.3671 | 0.1194 |

其他结果：
- `full_context` **已全量完成 414/414**（`runs/mmlongbench/20261219_233807_full_context_main`）。
  - max_images=60，126/414 题被截断（30.4%）；avg_tokens=64,975，p50=29.7s，p95=66.0s。
  - 过程：第一次跑到 60 题因 403 额度不足且旧代码未落盘丢失；修复后第二次在 382 题再因 `insufficient_user_quota` 中断（充值后继续），最终用 `--resume` 补完。
  - 结论：`full_context` accuracy 0.3612，**略低于 visual_rag 的 0.3718**；整体 recall@5 0.9396（受 60 页截断影响）。这是 RQ1 的重要现象。
- 5 题 full_context 冒烟：`D:\深度学习\archive_runs\20261219_231852_full_context_smoke`（45 页全发，未截断；avg 85,965.6 tokens）。

## 当前结论/现象

- 目前 `mmr`（accuracy 0.2513）略高于 A1（0.2387）和 A0（0.2337）；A0 与 A1 很接近。
- `visual_rag`（0.3718）略高于 `full_context`（0.3612），但 full_context 受 60 页截断限制（30.4% 题目）；需要结合截断讨论。
- A0 的 recall@5 比 text_rag 低，但问答准确率略高；后面可结合 RQ2 分析。

## 下一步

1. **跑 A2、A3、A4 全量**（每族 414 题，带 `--tag`，约各 30 分钟、约 ¥3.1）：
   ```powershell
   python scripts\07_run_qa.py --config $C --subset-file $S --pages $P --bm25 $B --embeddings $E --method selector_bm25 --weights models\mmlongbench\selector_a2\weights.json --tag a2 --limit 0 --out runs\mmlongbench
   python scripts\07_run_qa.py --config $C --subset-file $S --pages $P --bm25 $B --embeddings $E --method selector_bm25 --weights models\mmlongbench\selector_a3\weights.json --tag a3 --limit 0 --out runs\mmlongbench
   python scripts\07_run_qa.py --config $C --subset-file $S --pages $P --bm25 $B --embeddings $E --method selector_bm25 --weights models\mmlongbench\selector\weights.json --tag a4 --no-iterate --limit 0 --out runs\mmlongbench
   ```
2. `python scripts\08_aggregate.py --runs runs --stratify doc_type`
3. 误差分析：`09_error_analysis.py`，以 A0 为主。
4. 第二数据集 LongDocURL：**尚未开始**（本地暂无 `data/raw/longdocurl` 与 `data/pages_ldu`）。
5. 报告、参考文献/图表、`docs/ai_usage.md`、`docs/contribution.md`、PPT。

## 常用变量（PowerShell）

```powershell
$C = "configs/matpool.json"
$S = "data/raw/mmlongbench-doc/subset/examples.jsonl"
$P = "data/pages"
$B = "data/index/bm25.json"
$E = "data/index/colqwen"
```
