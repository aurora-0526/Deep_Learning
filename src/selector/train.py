"""训练证据补充价值打分器。

损失（与提案一致："结合监督分类损失与成对排序损失"）：
    L = L_BCE + λ · L_pairwise
其中 pairwise 项对同一 (q, S) 分组内的 (正样本, 负样本) 对计算：
    L_pairwise = -mean( log σ( w·f(q,S,c⁺) − w·f(q,S,c⁻) ) )
实现上用纯 numpy 的线性打分器（可完全复现、CPU 秒级）；
如需更强表达力，可将 `train` 中的模型换成 LightGBM 的 rank:pairwise，特征与样本格式不变。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from ..utils import log, write_json
from .features import FEATURE_NAMES


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def split_xy(samples: Sequence[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray, List[Tuple[str, tuple]]]:
    X = np.asarray([s["features"] for s in samples], dtype=np.float32)
    y = np.asarray([s["y"] for s in samples], dtype=np.float32)
    groups = [(s["qid"], tuple(s["S"])) for s in samples]
    return X, y, groups


def train(
    X: np.ndarray,
    y: np.ndarray,
    groups: Sequence[Any],
    lr: float = 5.0,
    epochs: int = 300,
    l2: float = 1e-3,
    bce_weight: float = 0.1,
    pairwise_weight: float = 1.0,
    verbose: bool = True,
) -> np.ndarray:
    """返回权重向量 w（维度 = X.shape[1]）。

    pairwise_weight=0 且 bce_weight>0 即消融 A3（只留 BCE，无成对排序损失）。
    """
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    if pairwise_weight <= 0 and bce_weight <= 0:
        raise ValueError("pairwise_weight 与 bce_weight 不能同时为 0")
    w = np.zeros(X.shape[1], dtype=np.float32)

    pairs_arr = None
    if pairwise_weight > 0:
        # 按 (q, S) 分组，取正负对
        by_group: Dict[Any, Dict[str, List[int]]] = {}
        for i, g in enumerate(groups):
            d = by_group.setdefault(g, {"pos": [], "neg": []})
            d["pos" if y[i] == 1 else "neg"].append(i)
        pairs: List[Tuple[int, int]] = []
        for d in by_group.values():
            if d["pos"] and d["neg"]:
                for p in d["pos"]:
                    for n in d["neg"]:
                        pairs.append((p, n))
        if not pairs:
            raise RuntimeError("没有可用的正负样本对，请检查反事实样本构造")
        pairs_arr = np.asarray(pairs, dtype=np.int64)
        if verbose:
            log(f"训练样本 {len(X)}，正负对 {len(pairs_arr)}，特征 {X.shape[1]} 维")

    for ep in range(epochs):
        grad = l2 * w

        if pairs_arr is not None:
            d = X[pairs_arr[:, 0]] - X[pairs_arr[:, 1]]
            s = _sigmoid(d @ w)
            grad = grad + pairwise_weight * (-(d * (1.0 - s)[:, None]).mean(axis=0))

        if bce_weight > 0:
            s_bce = _sigmoid(X @ w)
            grad = grad + bce_weight * ((s_bce - y)[:, None] * X).mean(axis=0)

        w = w - lr * grad

        if verbose and ep in (0, 1, 10, 50, 100, epochs - 1):
            if pairs_arr is not None:
                loss = -np.mean(np.log(_sigmoid(d @ w) + 1e-9))
            else:
                s_bce = _sigmoid(X @ w)
                loss = -np.mean(
                    y * np.log(s_bce + 1e-9) + (1 - y) * np.log(1 - s_bce + 1e-9)
                )
            log(f"  epoch {ep:3d} loss={loss:.4f}")
    return w


def evaluate_ranking(
    samples: Sequence[Dict[str, Any]],
    w: np.ndarray,
    budget: int = 5,
    seed: int = 42,
) -> Dict[str, float]:
    """在样本上做简单排序评测（仅用样本内的候选，不等价于完整迭代选取）。"""
    rng = np.random.default_rng(seed)
    by_qs: Dict[tuple, List[Dict[str, Any]]] = {}
    for s in samples:
        by_qs.setdefault((s["qid"], tuple(s["S"])), []).append(s)

    recs, hits, ndcgs = [], [], []
    for _, items in by_qs.items():
        pos = [i for i in items if i["y"] == 1]
        if not pos:
            continue
        scores = np.asarray([np.dot(i["features"], w) for i in items])
        top = np.argsort(-scores)[:budget]
        got = sum(1 for i in top if items[i]["y"] == 1)
        rec = got / len(pos)
        recs.append(rec)
        hits.append(1.0 if got == len(pos) else 0.0)
        # ndcg
        order = np.argsort(-scores)
        dcg = sum((2 ** items[j]["y"] - 1) / np.log2(k + 2) for k, j in enumerate(order[:budget]))
        ideal = sum(1.0 / np.log2(k + 2) for k in range(min(len(pos), budget)))
        ndcgs.append(dcg / ideal if ideal > 0 else 0.0)
    return {
        "queries": len(recs),
        "recall@k": float(np.mean(recs)) if recs else 0.0,
        "all_hit@k": float(np.mean(hits)) if hits else 0.0,
        "ndcg@k": float(np.mean(ndcgs)) if ndcgs else 0.0,
    }


def save_weights(path: str | Path, w: np.ndarray, meta: Dict[str, Any] | None = None) -> None:
    payload = {
        "feature_names": FEATURE_NAMES,
        "weights": [float(x) for x in w],
        "meta": meta or {},
    }
    write_json(path, payload)


def load_weights(path: str | Path) -> np.ndarray:
    import json

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return np.asarray(payload["weights"], dtype=np.float32)
