"""证据补充价值特征（5 维）。

对每个候选页 c，在给定问题 q 与已选集合 S 下计算：
  sim_qc        问题-候选检索相关度（BM25 或 ColQwen 分数，归一化）
  max_sim_cS    c 与 S 中各页的最大相似度（冗余代理）
  mean_sim_cS   c 与 S 中各页的平均相似度
  modality_gap  c 的元素类型是否不在 S 已覆盖类型中（模态互补）
  page_pos      c 在文档中的相对位置（0..1）

注意：
  - 不再单独放入 `novelty = 1 - max_sim_cS`：它与 max_sim_cS 完全共线，
    线性模型无法识别两项权重（实测会出现符号互相抵消），保留冗余代理即可。
  - `modality` 是文档页面的元素类型（Text/Image/Chart/Table/Map/Layout）。
    真实数据需由解析器启发式给出；缺省时全部为同一种类型，modality_gap ≈ 0。
  - 若 S 为空，max_sim_cS = 0。
"""
from __future__ import annotations

from typing import Optional, Sequence, Dict, Any

import numpy as np

FEATURE_NAMES = [
    "sim_qc",
    "max_sim_cS",
    "mean_sim_cS",
    "modality_gap",
    "page_pos",
]
FEATURE_DIM = len(FEATURE_NAMES)


def _norm_scores(scores: Dict[int, float], pages: Sequence[int]) -> Dict[int, float]:
    vals = {p: float(scores.get(p, 0.0)) for p in pages}
    mx = max(vals.values()) if vals else 0.0
    if mx > 0:
        vals = {p: v / mx for p, v in vals.items()}
    return vals


def page_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """余弦相似度（输入为单页向量）。"""
    a = np.asarray(vec_a, dtype=np.float32).ravel()
    b = np.asarray(vec_b, dtype=np.float32).ravel()
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0 or nb == 0:
        return 0.0
    return float(a @ b / (na * nb))


def compute_features(
    page: int,
    page_scores: Dict[int, float],
    page_vectors: Optional[Dict[int, np.ndarray]],
    selected: Sequence[int],
    all_pages: Sequence[int],
    modalities: Optional[Dict[int, int]] = None,
) -> np.ndarray:
    """计算单页特征向量（长度为 FEATURE_DIM）。"""
    pages = list(all_pages)
    n = max(len(pages), 1)
    scores = _norm_scores(page_scores, pages)
    sim_qc = scores.get(page, 0.0)

    if selected and page_vectors is not None:
        sims = [
            page_similarity(page_vectors[page], page_vectors[s])
            for s in selected
            if s in page_vectors and page in page_vectors
        ]
        max_s = max(sims) if sims else 0.0
        mean_s = float(np.mean(sims)) if sims else 0.0
    else:
        max_s, mean_s = 0.0, 0.0

    if modalities is not None and selected:
        mods_selected = {modalities.get(s, 0) for s in selected}
        gap = 0.0 if modalities.get(page, 0) in mods_selected else 1.0
    elif modalities is not None and not selected:
        gap = 1.0
    else:
        gap = 0.0

    pos = 0.0
    if page in pages:
        pos = pages.index(page) / n

    return np.array(
        [sim_qc, max_s, mean_s, gap, pos], dtype=np.float32
    )
