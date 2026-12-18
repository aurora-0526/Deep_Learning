# 研究设计摘要

## 1. 研究问题（聚焦为两条主线）

- **RQ1（证据选取）**：长文档问答中，检索增强是否优于直接长上下文？优势/劣势在什么条件下翻转（文档长度、证据模态、是否跨页）？
- **RQ2（拒答可靠性）**：证据不足或证据高相关但无效时，模型是否会被诱导强答？不同证据选取方式如何影响拒答？

> 原始提案的四个 RQ 中，RQ3/RQ4 的反事实训练作为方法层（见 §3）并入；两周内以 RQ1+RQ2 的诊断性结论为主。

## 2. 基线（4 个）

| 编号 | 方法 | 输入 |
|---|---|---|
| M1 | Full Context | 全部页面图像（超窗时截断并报告截断率） |
| M2 | Text RAG (BM25) | Top-k 页面文本 |
| M3 | Visual RAG (ColQwen2.5) | Top-k 页面图像 |
| M4 | Standard Supervised RAG | 用常规相关性负样本训练的重排序器（= 消融 A1） |

## 3. 方法：反事实证据选取

### 3.1 符号
- `q`：问题
- `E`：标注的黄金证据页集合
- `S`：已选证据集合
- `c`：候选页
- `y(c|q,S)`：在已有 S 的条件下，c 是否提供**新的必要信息**

### 3.2 反事实样本构造（`src/selector/counterfactual.py`）

对每道可回答题，枚举 `|S| ∈ {0,1,2}` 且 S 取自检索候选池（更贴近推理分布）：

| 类型 | 构造 | 标签 |
|---|---|---|
| Pos-New | `c ∈ E`，且 c 未被 S 覆盖 | 1 |
| Neg-Redundant | c 与 S 某页相似度 ≥ 阈值（含黄金页被重复页覆盖） | 0 |
| Neg-Related-Useless | `c ∉ E` 且检索 Top-k | 0 |
| Neg-Irrelevant | `c ∉ E` 且检索分低 | 0 |

**标签翻转**是本方法的关键：同一黄金页在 `S=∅` 时为正样本，当 S 已包含其近似重复页时变为负样本——模型必须学"互补性"，不能只学"相关性"。

### 3.3 特征（5 维，`src/selector/features.py`）

`sim_qc`、`max_sim_cS`、`mean_sim_cS`、`modality_gap`、`page_pos`。

> 不单独使用 `novelty = 1 - max_sim_cS`：它与 `max_sim_cS` 完全共线，
> 线性模型的权重会互相抵消且无法解释，故只保留冗余代理 `max_sim_cS`。

> 若没有视觉索引，冗余特征用页面文本的哈希 TF-IDF 向量（`src/retrieval/textvec.py`）近似；这是可复现的降级路径。
>
> `modality_gap` 的页面类型来自 `src/data/modality.py` 的启发式检测（Text/Image/Table/Chart/Layout），
> 渲染时自动写入页面 JSON；旧数据可用 `scripts/02b_label_modalities.py` 补写。
> 该检测是启发式，需人工抽查 20-30 页并在报告中说明其准确率。

### 3.4 训练

成对排序损失 + BCE：

```
L = L_pairwise + λ·L_BCE
L_pairwise = -mean log σ( w·f(q,S,c⁺) − w·f(q,S,c⁻) )
```

输出权重可解释：`max_sim_cS` 应为负、`sim_qc` 应为正（单测已锁定这一性质）。

### 3.5 推理

迭代选取：`S ← S ∪ argmax_c w·f(q,S,c)`，预算 `budget=5`。

## 4. 消融

| 编号 | 配置 | 实现 |
|---|---|---|
| A1 | 去掉反事实负样本（只用常规相关性负样本） | `05 --no-counterfactual` |
| A2 | 去掉已选集合 S 建模（特征中不含 max/mean sim） | `05 --disable-features max_sim_cS,mean_sim_cS,modality_gap` |
| A3 | 去掉成对排序损失（只留 BCE） | `06 --no-pairwise` |
| A4 | 不迭代（一次性打分取 Top-k） | `07 --no-iterate` |

## 5. 指标与分母

见 `src/eval/metrics.py` 顶部注释与 `docs/data_protocol.md`。要点：

- Accuracy / F1 → 可回答题
- Recall@k / AllEvidenceHit → 可回答且 `evidence_pages` 非空
- Correct Abstention → 不可回答题
- False Abstention → 可回答题

## 6. 已知严谨性风险（报告里必须交代）

1. **Full Context 截断**：长文档超窗时的截断率必须报告，否则对比不公平。
2. **子集代表性**：子集必须按可回答性与文档类型分层。
3. **MMR 是强基线**：合成实验中特征级学习器与 MMR 接近（见 `selector_ref.py` 演示），说明纯相似度特征有信息上限；这本身就是需要报告的发现。
4. **答案匹配是启发式**：宏 F1 基于归一化字符串，需报告解析失败率。
