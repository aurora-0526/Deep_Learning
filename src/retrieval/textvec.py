"""轻量文本向量（Hashing TF-IDF），用于在没有视觉索引时计算页面冗余度。

为什么需要它：
  反事实构造里的 Neg-Redundant / 内容覆盖判定需要页面间相似度。
  在没有 ColQwen 索引（或纯 CPU 环境）时，用页面文本的哈希向量作为替代。
  它是近似（512 维哈希可能碰撞），但足以支撑 P0/P1 的消融，并保证流程可运行。
"""
from __future__ import annotations

import math
import zlib
from typing import Dict, List, Sequence

import numpy as np

from .bm25 import tokenize


def _hash_token(tok: str, dim: int) -> int:
    return zlib.crc32(tok.encode("utf-8")) % dim


class HashingTfidf:
    def __init__(self, dim: int = 512):
        self.dim = dim
        self.df: np.ndarray | None = None
        self.n_docs = 0

    def fit(self, texts: Sequence[str]) -> "HashingTfidf":
        df = np.zeros(self.dim, dtype=np.float64)
        self.n_docs = len(texts)
        for text in texts:
            seen = set()
            for tok in tokenize(text):
                h = _hash_token(tok, self.dim)
                if h not in seen:
                    seen.add(h)
                    df[h] += 1
        self.df = df
        return self

    def transform(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        if self.df is None:
            self.fit([text])
        for tok in tokenize(text):
            vec[_hash_token(tok, self.dim)] += 1.0
        # tf-idf
        idf = np.log((1.0 + self.n_docs) / (1.0 + self.df)) + 1.0
        vec *= idf.astype(np.float32)
        n = float(np.linalg.norm(vec))
        return vec / n if n else vec

    def transform_many(self, texts: Sequence[str]) -> List[np.ndarray]:
        return [self.transform(t) for t in texts]


def build_text_vectors(page_texts: Dict[int, str], dim: int = 512) -> Dict[int, np.ndarray]:
    """把 {page: text} 转成 {page: 归一化向量}。"""
    pages = sorted(page_texts)
    texts = [page_texts[p] for p in pages]
    model = HashingTfidf(dim=dim).fit(texts)
    vecs = model.transform_many(texts)
    return {p: v for p, v in zip(pages, vecs)}
