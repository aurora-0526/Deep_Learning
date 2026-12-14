"""BM25 文本检索（纯 numpy 实现，不依赖 rank_bm25）。

分词策略：
  - 拉丁字母数字：正则 [a-z0-9]+
  - 中日韩字符：字符二元组（bigram），避免中文无空格问题
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

_LATIN = re.compile(r"[a-z0-9]+")
_CJK = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff]")


def tokenize(text: str) -> List[str]:
    text = (text or "").lower()
    tokens = _LATIN.findall(text)
    cjk = _CJK.findall(text)
    tokens.extend(a + b for a, b in zip(cjk, cjk[1:]))
    return tokens


class BM25Index:
    """标准 BM25（Okapi）。docs 与 ids 一一对应。"""

    def __init__(self, docs: List[str], ids: List[str] | None = None, k1: float = 1.5, b: float = 0.75):
        self.ids = ids or [str(i) for i in range(len(docs))]
        if len(self.ids) != len(docs):
            raise ValueError("ids 与 docs 长度不一致")
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize(d) for d in docs]
        self.doc_tf = [Counter(t) for t in self.doc_tokens]
        self.doc_len = [len(t) for t in self.doc_tokens]
        self.N = len(docs)
        self.avgdl = (sum(self.doc_len) / self.N) if self.N else 0.0
        df: Counter = Counter()
        for tf in self.doc_tf:
            df.update(tf.keys())
        self.idf = {
            term: math.log(1.0 + (self.N - n + 0.5) / (n + 0.5)) for term, n in df.items()
        }

    def scores(self, query: str) -> Dict[str, float]:
        q_tokens = tokenize(query)
        out: Dict[str, float] = {}
        for idx, tf in enumerate(self.doc_tf):
            s = 0.0
            dl = self.doc_len[idx]
            for q in q_tokens:
                f = tf.get(q)
                if not f:
                    continue
                idf = self.idf.get(q, 0.0)
                denom = f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1.0))
                s += idf * f * (self.k1 + 1) / denom
            if s > 0:
                out[self.ids[idx]] = s
        return out

    def topk(self, query: str, k: int = 5) -> List[Tuple[str, float]]:
        sc = self.scores(query)
        return sorted(sc.items(), key=lambda x: -x[1])[:k]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "ids": self.ids,
            "k1": self.k1,
            "b": self.b,
            "avgdl": self.avgdl,
            "N": self.N,
            "doc_tf": [dict(tf) for tf in self.doc_tf],
            "doc_len": self.doc_len,
            "idf": self.idf,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BM25Index":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        obj = cls.__new__(cls)
        obj.ids = payload["ids"]
        obj.k1 = payload["k1"]
        obj.b = payload["b"]
        obj.avgdl = payload["avgdl"]
        obj.N = payload["N"]
        obj.doc_tf = [Counter(tf) for tf in payload["doc_tf"]]
        obj.doc_len = payload["doc_len"]
        obj.idf = payload["idf"]
        return obj


def build_from_pages(pages_dir: str | Path, out_path: str | Path, k1: float = 1.5, b: float = 0.75) -> BM25Index:
    """从渲染后的 docs/*.json 构建全局 BM25 索引，id = "{doc_id}::p{page}"。"""
    pages_dir = Path(pages_dir)
    docs: List[str] = []
    ids: List[str] = []
    for jf in sorted((pages_dir / "docs").glob("*.json")):
        meta = json.loads(jf.read_text(encoding="utf-8"))
        for page in meta["pages"]:
            ids.append(f"{meta['doc_id']}::p{page['page']}")
            docs.append(page.get("text", ""))
    index = BM25Index(docs, ids, k1=k1, b=b)
    index.save(out_path)
    return index


def search_doc(
    index: BM25Index, doc_id: str, query: str, k: int = 5
) -> List[Tuple[int, float]]:
    """在单篇文档范围内检索，返回 (页码, 分数)。"""
    prefix = f"{doc_id}::p"
    sc = index.scores(query)
    items = []
    for pid, s in sc.items():
        if pid.startswith(prefix):
            try:
                items.append((int(pid[len(prefix):]), s))
            except ValueError:
                continue
    return sorted(items, key=lambda x: -x[1])[:k]
