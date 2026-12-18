"""可复现的子集抽样。

**默认且推荐：按文档抽样（document_subset）**
    抽中 N 篇文档 → 保留这些文档的**全部**题目。
    这样才解决真实瓶颈：PDF 体积大、渲染与视觉编码慢。
    题目数随之确定，不再单独抽题。

**保留的备选：按题抽样（stratified_subset）**
    仅在需要进一步限制推理预算时使用；会打散文档结构，不建议作为主协议。

两种方式都固定 seed，并把抽样结果写入 manifest 供复现。
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Sequence

import numpy as np


def document_subset(
    examples: Sequence[Any],
    n_docs: int,
    seed: int = 42,
    stratify_key: str = "doc_type",
) -> Dict[str, Any]:
    """按文档抽样：抽 n_docs 篇文档，保留其全部题目。

    返回 {examples, report}。n_docs<=0 或 >=文档总数时返回全集。
    """
    items = list(examples)
    docs: Dict[str, List[Any]] = {}
    for e in items:
        docs.setdefault(str(getattr(e, "doc_id", "")), []).append(e)
    doc_ids = sorted(docs)

    if n_docs <= 0 or n_docs >= len(doc_ids):
        return {
            "examples": items,
            "report": {
                "unit": "document",
                "requested_docs": n_docs,
                "selected_docs": len(doc_ids),
                "selected_questions": len(items),
                "full": True,
                "seed": seed,
                "stratify_key": stratify_key,
                "doc_ids": doc_ids,
            },
        }

    rng = np.random.default_rng(seed)

    # 文档维度分层：以文档内第一题的 doc_type 作为该文档的类别
    doc_group: Dict[str, str] = {}
    for did in doc_ids:
        doc_group[did] = str(getattr(docs[did][0], stratify_key, "unknown"))

    groups: Dict[str, List[str]] = {}
    for did in doc_ids:
        groups.setdefault(doc_group[did], []).append(did)
    group_order = sorted(groups, key=lambda g: (-len(groups[g]), g))
    for g in group_order:
        perm = rng.permutation(len(groups[g]))
        groups[g] = [groups[g][i] for i in perm]

    # 轮转抽样，保证每个类别都有覆盖
    selected_docs: List[str] = []
    while len(selected_docs) < n_docs:
        progressed = False
        for g in group_order:
            if len(selected_docs) >= n_docs:
                break
            if groups[g]:
                selected_docs.append(groups[g].pop())
                progressed = True
        if not progressed:
            break
    selected_docs = sorted(selected_docs)

    chosen: List[Any] = []
    for did in selected_docs:
        chosen.extend(docs[did])

    report = {
        "unit": "document",
        "requested_docs": n_docs,
        "selected_docs": len(selected_docs),
        "selected_questions": len(chosen),
        "full": False,
        "seed": seed,
        "stratify_key": stratify_key,
        "doc_genres": dict(Counter(doc_group[d] for d in selected_docs)),
        "questions_per_doc": {
            "min": min((len(docs[d]) for d in selected_docs), default=0),
            "max": max((len(docs[d]) for d in selected_docs), default=0),
            "mean": round(
                sum(len(docs[d]) for d in selected_docs) / max(1, len(selected_docs)), 2
            ),
        },
        "answerable": dict(
            Counter(str(getattr(e, "is_answerable", "")) for e in chosen)
        ),
        "doc_ids": selected_docs,
    }
    return {"examples": chosen, "report": report}


def stratified_subset(
    examples: Sequence[Any],
    n: int,
    seed: int = 42,
    keys: Sequence[str] = ("is_answerable", "doc_type"),
    doc_cap: int = 3,
) -> Dict[str, Any]:
    """返回 {examples, report}。n<=0 或 n>=len 时返回全集。"""
    items = list(examples)
    if n <= 0 or n >= len(items):
        return {
            "examples": items,
            "report": {
                "requested": n,
                "selected": len(items),
                "full": True,
                "seed": seed,
                "keys": list(keys),
                "doc_cap": doc_cap,
            },
        }

    rng = np.random.default_rng(seed)

    groups: Dict[tuple, List[Any]] = {}
    for e in items:
        key = tuple(str(getattr(e, k, "unknown")) for k in keys)
        groups.setdefault(key, []).append(e)

    # 组内打乱；组按规模降序，保证大层先被抽到
    group_order = sorted(groups, key=lambda g: (-len(groups[g]), g))
    for g in group_order:
        perm = rng.permutation(len(groups[g]))
        groups[g] = [groups[g][i] for i in perm]

    selected: List[Any] = []
    chosen_ids = set()
    doc_counts: Counter = Counter()

    def one_pass(cap: int) -> None:
        progressed = True
        while len(selected) < n and progressed:
            progressed = False
            for g in group_order:
                if len(selected) >= n:
                    return
                pool = groups[g]
                i = 0
                while i < len(pool):
                    cand = pool[i]
                    if id(cand) in chosen_ids:
                        pool.pop(i)
                        continue
                    doc_id = getattr(cand, "doc_id", "")
                    if cap and doc_counts[doc_id] >= cap:
                        i += 1        # 该文档满额，保留在池中，换下一个候选
                        continue
                    pool.pop(i)
                    selected.append(cand)
                    chosen_ids.add(id(cand))
                    doc_counts[doc_id] += 1
                    progressed = True
                    break

    one_pass(doc_cap)     # 第一轮：遵守每文档上限
    one_pass(0)           # 第二轮：放宽上限，补满题目数

    report = {
        "requested": n,
        "selected": len(selected),
        "full": False,
        "seed": seed,
        "keys": list(keys),
        "doc_cap": doc_cap,
        "genres": dict(Counter(str(getattr(e, "doc_type", "")) for e in selected)),
        "answerable": dict(
            Counter(str(getattr(e, "is_answerable", "")) for e in selected)
        ),
        "documents": len({getattr(e, "doc_id", "") for e in selected}),
        "qids": [getattr(e, "qid", "") for e in selected],
    }
    return {"examples": selected, "report": report}
