"""反事实证据样本构造。

核心思想（研究问题 RQ2 / RQ4）：
对同一道题，改变"已选证据集合 S"，同一候选页 c 的标签会翻转——
在 S 为空时 c 是必须补充的证据（y=1），在 S 已包含 c 的互补页时 c 可能变成
重复冗余（y=0）。因此模型无法仅凭"页面与问题是否相关"走捷径，必须学习
页面之间的互补性与冗余性。

四类样本：
  Pos-New              c ∈ 黄金证据 E 且 c ∉ S           y=1
  Neg-Irrelevant       c ∉ E，且检索得分低                y=0
  Neg-Related-Useless  c ∉ E，但检索得分 Top-k（高相关却无证据价值）y=0
  Neg-Redundant        c ∉ E，且与已选集合 S 某页高度相似  y=0
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .features import FEATURE_DIM, FEATURE_NAMES, compute_features, page_similarity


@dataclass
class PageContext:
    qid: str
    question: str
    is_answerable: bool
    n_pages: int
    gold: List[int]
    page_scores: Dict[int, float] = field(default_factory=dict)
    page_vectors: Optional[Dict[int, np.ndarray]] = None
    modalities: Optional[Dict[int, int]] = None

    @property
    def pages(self) -> List[int]:
        return list(range(1, self.n_pages + 1))


def _rank_of(page_scores: Dict[int, float], n_pages: int) -> Dict[int, int]:
    ordered = sorted(range(1, n_pages + 1), key=lambda p: -page_scores.get(p, 0.0))
    return {p: i for i, p in enumerate(ordered)}


def build_samples_for_question(
    ctx: PageContext,
    sizes: Sequence[int] = (0, 1, 2),
    n_s_per_size: int = 5,
    top_k_related: int = 5,
    redundant_sim: float = 0.90,
    n_neg_per_type: int = 4,
    candidate_k: int = 20,
    use_counterfactual: bool = True,
    rng: Optional[np.random.Generator] = None,
) -> List[Dict[str, Any]]:
    """为一道可回答题构造反事实样本。

    use_counterfactual=False 时为消融 A1（Standard Supervised RAG）：
    不构造"覆盖/冗余"类反事实负样本，也不做覆盖导致的标签翻转，
    即模型只能学到相关性，不能学到互补性。
    """
    rng = rng or np.random.default_rng(0)
    if not ctx.is_answerable or not ctx.gold:
        return []

    pages = ctx.pages
    gold = [g for g in ctx.gold if 1 <= g <= ctx.n_pages]
    rank = _rank_of(ctx.page_scores, ctx.n_pages)
    # S 从检索候选池中抽（更贴近推理阶段的选择分布：可能包含重复页/无关页）
    pool = sorted(pages, key=lambda p: -ctx.page_scores.get(p, 0.0))[: min(candidate_k, len(pages))]
    samples: List[Dict[str, Any]] = []

    for size in sizes:
        if size >= len(gold):
            continue
        for _ in range(n_s_per_size):
            S = (
                list(rng.choice(pool, size=size, replace=False))
                if size > 0
                else []
            )
            S_set = set(int(s) for s in S)
            rest = [p for p in pages if p not in S_set]

            def max_sim_to_S(c: int) -> float:
                if not S or not ctx.page_vectors or c not in ctx.page_vectors:
                    return 0.0
                sims = [
                    page_similarity(ctx.page_vectors[c], ctx.page_vectors[s])
                    for s in S
                    if s in ctx.page_vectors
                ]
                return max(sims) if sims else 0.0

            positives: List[tuple] = []      # (c, label_type, y)
            negatives: List[tuple] = []
            for c in rest:
                covered = use_counterfactual and max_sim_to_S(c) >= redundant_sim
                if c in gold:
                    # 关键：黄金证据页若其内容已被 S 覆盖，则不再是"必要的新信息"
                    # → 同一候选页在不同 S 下标签翻转（y=1 → y=0）
                    if covered:
                        negatives.append((c, "Neg-Redundant", 0))
                    else:
                        positives.append((c, "Pos-New", 1))
                else:
                    if covered:
                        negatives.append((c, "Neg-Redundant", 0))
                    elif rank.get(c, 10**9) < top_k_related:
                        negatives.append((c, "Neg-Related-Useless", 0))
                    else:
                        negatives.append((c, "Neg-Irrelevant", 0))

            # 正样本全保留；负样本按类型限量采样，避免组合爆炸
            chosen = list(positives)
            for neg_type in ("Neg-Redundant", "Neg-Related-Useless", "Neg-Irrelevant"):
                lst = [c for c, t, _ in negatives if t == neg_type]
                if lst:
                    idx = rng.choice(len(lst), size=min(n_neg_per_type, len(lst)), replace=False)
                    chosen.extend((lst[i], neg_type, 0) for i in idx)

            for c, neg_type, y in chosen:
                feats = compute_features(
                    page=c,
                    page_scores=ctx.page_scores,
                    page_vectors=ctx.page_vectors,
                    selected=S,
                    all_pages=pages,
                    modalities=ctx.modalities,
                )
                samples.append(
                    {
                        "qid": ctx.qid,
                        "S": [int(s) for s in S],
                        "c": int(c),
                        "y": int(y),
                        "neg_type": neg_type,
                        "features": feats.astype(float).tolist(),
                    }
                )
    return samples


def build_dataset(
    contexts: Sequence[PageContext],
    sizes: Sequence[int] = (0, 1, 2),
    n_s_per_size: int = 5,
    top_k_related: int = 5,
    redundant_sim: float = 0.90,
    n_neg_per_type: int = 4,
    candidate_k: int = 20,
    use_counterfactual: bool = True,
    disabled_features: Sequence[str] = (),
    seed: int = 42,
) -> Dict[str, Any]:
    """批量构造，返回 {samples, stats}。

    disabled_features：把这些特征列置零（用于消融 A2：去掉已选集合 S 的建模）。
    置零后训练时对应权重梯度恒为 0，推理时即使特征非零也乘 0，等价于移除该特征。
    """
    rng = np.random.default_rng(seed)
    all_samples: List[Dict[str, Any]] = []
    skipped = 0
    for ctx in contexts:
        s = build_samples_for_question(
            ctx,
            sizes=sizes,
            n_s_per_size=n_s_per_size,
            top_k_related=top_k_related,
            redundant_sim=redundant_sim,
            n_neg_per_type=n_neg_per_type,
            candidate_k=candidate_k,
            use_counterfactual=use_counterfactual,
            rng=rng,
        )
        if not s:
            skipped += 1
        all_samples.extend(s)

    disabled = [f for f in disabled_features if f in FEATURE_NAMES]
    if disabled:
        idxs = [FEATURE_NAMES.index(f) for f in disabled]
        for s in all_samples:
            for i in idxs:
                s["features"][i] = 0.0

    type_counts: Dict[str, int] = {}
    for s in all_samples:
        type_counts[s["neg_type"]] = type_counts.get(s["neg_type"], 0) + 1
    pos = sum(1 for s in all_samples if s["y"] == 1)
    stats = {
        "questions": len(contexts),
        "skipped_questions": skipped,
        "samples": len(all_samples),
        "positives": pos,
        "positive_rate": round(pos / len(all_samples), 4) if all_samples else 0.0,
        "by_type": type_counts,
        "feature_dim": FEATURE_DIM,
        "use_counterfactual": bool(use_counterfactual),
        "disabled_features": disabled,
    }
    return {"samples": all_samples, "stats": stats}


def label_flip_report(samples: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """验证"同一候选页在不同 S 下标签不同"的成立比例。

    对每个 (qid, c)，若它既出现过 y=1 又出现过 y=0，记为发生翻转。
    """
    seen: Dict[tuple, set] = {}
    for s in samples:
        key = (s["qid"], s["c"])
        seen.setdefault(key, set()).add(s["y"])
    multi = [k for k, v in seen.items() if len(v) > 1]
    return {
        "unique_qc_pairs": len(seen),
        "flipped_pairs": len(multi),
        "flip_rate": round(len(multi) / len(seen), 4) if seen else 0.0,
    }
