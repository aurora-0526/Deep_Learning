"""迭代证据选取（推理阶段）。

输入：问题 q、候选页（检索 top candidate_k）、页面向量（用于冗余计算）。
输出：按预算选出的证据页集合 S。

两种模式：
  learned=True  用训练好的权重 w 打分为 score = w·f(q,S,c)
  learned=False MMR 贪心（无学习基线）：score = rel(c) - lam * max_sim(c, S)

注意：learned 模式若未显式提供 weights，会使用 DEFAULT_WEIGHTS（合成数据演示用的
占位值）。正式实验请始终传入训练得到的权重；scripts/07_run_qa.py 已强制要求 --weights。
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from .counterfactual import PageContext
from .features import compute_features

# 训练好的默认权重（来自 selector_ref 合成数据演示，仅作占位默认值）
DEFAULT_WEIGHTS = np.array([6.291, -1.252, -0.687, 1.252, 0.077, -0.098], dtype=np.float32)


class EvidenceSelector:
    def __init__(
        self,
        weights: Optional[np.ndarray] = None,
        budget: int = 5,
        candidate_k: int = 20,
        mode: str = "learned",
        mmr_lambda: float = 0.6,
        iterative: bool = True,
    ):
        self.weights = np.asarray(weights if weights is not None else DEFAULT_WEIGHTS, dtype=np.float32)
        self.budget = budget
        self.candidate_k = candidate_k
        self.mode = mode
        self.mmr_lambda = mmr_lambda
        self.iterative = iterative

    def _select_oneshot(self, ctx: PageContext, cands: List[int]) -> List[int]:
        """消融 A4：不做迭代，S 恒为空，一次性打分取前 budget 个。"""
        if self.mode == "learned":
            scores = {
                c: float(
                    compute_features(
                        page=c,
                        page_scores=ctx.page_scores,
                        page_vectors=ctx.page_vectors,
                        selected=[],
                        all_pages=ctx.pages,
                        modalities=ctx.modalities,
                    )
                    @ self.weights
                )
                for c in cands
            }
        else:
            scores = {c: ctx.page_scores.get(c, 0.0) for c in cands}
        ranked = sorted(scores, key=lambda c: -scores[c])
        return ranked[: self.budget]

    def _candidates(self, ctx: PageContext) -> List[int]:
        ranked = sorted(ctx.pages, key=lambda p: -ctx.page_scores.get(p, 0.0))
        return ranked[: min(self.candidate_k, len(ranked))]

    def select(self, ctx: PageContext) -> List[int]:
        cands = self._candidates(ctx)
        if not self.iterative:
            return self._select_oneshot(ctx, cands)
        S: List[int] = []
        while len(S) < self.budget and len(S) < len(cands):
            rest = [c for c in cands if c not in S]
            if not rest:
                break
            if self.mode == "learned":
                scores = {
                    c: float(
                        compute_features(
                            page=c,
                            page_scores=ctx.page_scores,
                            page_vectors=ctx.page_vectors,
                            selected=S,
                            all_pages=ctx.pages,
                            modalities=ctx.modalities,
                        )
                        @ self.weights
                    )
                    for c in rest
                }
                best = max(scores, key=scores.get)
            else:  # mmr / relevance
                best, best_score = None, -1e18
                for c in rest:
                    rel = ctx.page_scores.get(c, 0.0)
                    if self.mode == "relevance" or not S:
                        score = rel
                    else:
                        sims = []
                        if ctx.page_vectors:
                            from .features import page_similarity

                            sims = [
                                page_similarity(ctx.page_vectors[c], ctx.page_vectors[s])
                                for s in S
                                if c in ctx.page_vectors and s in ctx.page_vectors
                            ]
                        score = rel - self.mmr_lambda * (max(sims) if sims else 0.0)
                    if score > best_score:
                        best, best_score = c, score
            if best is None:
                break
            S.append(best)
        return S
