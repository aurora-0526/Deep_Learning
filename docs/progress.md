# 项目进度记录

更新时间：**2026-12-20 12:55（Asia/Shanghai）**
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

其他结果：
- `full_context` 5 题冒烟成功：`D:\深度学习\archive_runs\20261219_231852_full_context_smoke`（45 页全发、未截断；avg 85,965.6 tokens，p50 29.3s）。
  - 冒烟 5 题 accuracy=0.75、overall=0.6、F1=0.6667（样本极小，仅用于确认 API 可用）。
- ⚠️ `full_context` 全量（`runs/mmlongbench/20261219_233807_full_context_main`）：
  - 第一次尝试跑到 60/414 时 403；旧代码未逐题落盘，**前 60 题结果丢失**；
  - 修复后第二次（`--resume`）已成功逐题落盘 **382/414** 到 `records.partial.jsonl`，跑到 382 时再次中断；
  - 第二次的响应体明确为：`insufficient_user_quota`，**剩余额度 ¥-39.127410**（用户额度不足，不是上下文/权限问题）；
  - Matpool 按后付费从**模力豆**扣费（1 模力豆=1 元），**账户资金余额不能直接用于 API**；需先充值模力豆。
  - 根据本地 records 的 usage 估算：已完成/已落盘消耗约 **¥44.3**（其中 full_context 382 题约 ¥29.6），加上丢失的 60 题约 **¥4.7**，合计约 **¥49**；若初始模力豆约 ¥10，余额正好约 -¥39.13。
  - **已落盘的 382 题不会丢**；充值后加 `--resume` 只补剩余 32 题。

## 当前结论/现象

- 目前 `mmr`（accuracy 0.2513）略高于 A1（0.2387）和 A0（0.2337）；A0 与 A1 很接近。
- `visual_rag`（0.3718）明显强于所有基于文本候选的方法。
- A0 的 recall@5 比 text_rag 低，但问答准确率略高；后面可结合 RQ2 分析。

## 下一步

1. **先处理额度**：在 Matpool 用户中心查看**模力豆余额**（不要只看账户资金/API Key 配置额度或旧余额），并核对[消费日志](https://www.matpool.com/user/llm/logs)；充值模力豆。按记录估算，清掉 -¥39.13 并完成剩余实验至少需约 **¥51**（清欠 39.13 + 剩余 32 题约 2.5 + A2/A3/A4 约 9.5），建议充 ¥60–70 留缓冲。
2. **续跑 full_context 全量**（已有 382 条 partial，只补 32 题）：
   ```powershell
   python scripts\07_run_qa.py --config $C --subset-file $S --pages $P --bm25 $B --method full_context --tag main --limit 0 --out runs\mmlongbench --resume
   ```
   这次若中断，再加 `--resume` 可继续；会使用已有目录 `20261219_233807_full_context_main` 和 `records.partial.jsonl`。
3. 再跑 A2、A3、A4（都全量 414 题，带 `--tag`）。
4. `python scripts\08_aggregate.py --runs runs --stratify doc_type`
5. 误差分析：`09_error_analysis.py`，以 A0 为主。
6. 第二数据集 LongDocURL：**尚未开始**（本地暂无 `data/raw/longdocurl` 与 `data/pages_ldu`）。
7. 报告、参考文献/图表、`docs/ai_usage.md`、`docs/contribution.md`、PPT。

## 常用变量（PowerShell）

```powershell
$C = "configs/matpool.json"
$S = "data/raw/mmlongbench-doc/subset/examples.jsonl"
$P = "data/pages"
$B = "data/index/bm25.json"
$E = "data/index/colqwen"
```
