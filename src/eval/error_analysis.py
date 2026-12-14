"""误差分析辅助：自动归类、分层抽样、汇总。

自动类型（auto_type）：
  correct                               正确（可回答题答对 / 不可回答题正确拒答）
  unanswerable_answered                 不可回答题却作答
  over_abstain_with_full_evidence       可回答题、证据齐全却拒答
  over_abstain_missing_evidence         可回答题、证据不全而拒答
  evidence_complete_answer_wrong        证据齐全但答错
  evidence_partial_answer_wrong         证据只找到一部分且答错
  answer_wrong_no_evidence_selected     未选中任何黄金证据且答错
  answer_wrong_no_evidence_annotation   该题无证据页标注且答错

自动类型只是打标初稿，最终类型以人工 `manual_type` 为准。
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Sequence

import numpy as np

CORRECT = "correct"

ERROR_TYPES = [
    "unanswerable_answered",
    "over_abstain_with_full_evidence",
    "over_abstain_missing_evidence",
    "evidence_complete_answer_wrong",
    "evidence_partial_answer_wrong",
    "answer_wrong_no_evidence_selected",
    "answer_wrong_no_evidence_annotation",
]


def classify_error(rec: Dict[str, Any]) -> str:
    """按记录字段给出自动错误类型（不修改输入）。"""
    is_ans = bool(rec.get("is_answerable", True))
    abstain = bool(rec.get("abstain", False))
    gold = list(rec.get("gold_evidence") or [])
    selected = list(rec.get("selected_pages") or [])

    if not is_ans:
        return CORRECT if abstain else "unanswerable_answered"

    if abstain:
        if gold and set(gold).issubset(set(selected)):
            return "over_abstain_with_full_evidence"
        return "over_abstain_missing_evidence"

    if rec.get("correct"):
        return CORRECT
    if not gold:
        return "answer_wrong_no_evidence_annotation"

    hit = len(set(gold) & set(selected))
    if hit == len(set(gold)):
        return "evidence_complete_answer_wrong"
    if hit == 0:
        return "answer_wrong_no_evidence_selected"
    return "evidence_partial_answer_wrong"


def sample_for_labeling(
    records: Sequence[Dict[str, Any]],
    n: int = 100,
    seed: int = 42,
    include_correct: bool = False,
) -> List[Dict[str, Any]]:
    """按自动类型分层轮转抽样，默认只抽错误样本。返回带 auto_type 的副本。"""
    pool: List[Dict[str, Any]] = []
    for r in records:
        t = classify_error(r)
        if include_correct or t != CORRECT:
            rr = dict(r)
            rr["auto_type"] = t
            pool.append(rr)

    groups: Dict[str, List[Dict[str, Any]]] = {}
    for r in pool:
        groups.setdefault(r["auto_type"], []).append(r)
    rng = np.random.default_rng(seed)
    for g in groups:
        rng.shuffle(groups[g])

    order = sorted(groups)
    selected: List[Dict[str, Any]] = []
    while len(selected) < n:
        progressed = False
        for t in order:
            if len(selected) >= n:
                break
            if groups[t]:
                selected.append(groups[t].pop())
                progressed = True
        if not progressed:
            break
    return selected


def summarize(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """统计类型分布；优先 manual_type，其次 auto_type，都没有则现场归类。"""
    counts: Counter = Counter()
    for r in rows:
        t = str(r.get("manual_type") or "").strip() or str(r.get("auto_type") or "").strip()
        if not t:
            t = classify_error(r)
        counts[t] += 1
    total = sum(counts.values())
    return {
        "total": total,
        "counts": dict(counts),
        "share": {k: round(v / total, 4) for k, v in counts.items()} if total else {},
    }
