"""指标计算（严格区分分母）。

答案指标使用 MMLongBench-Doc 官方匹配规则（见 official_score.py）：
  accuracy                    可回答题，官方 score 的均值（Str/List 可为 0~1 连续值）
  overall_accuracy            全部题（含不可回答题），官方 score 的均值
  accuracy_binary_answerable  可回答题，二值 correct 的均值（旧口径，仅供参考）
  answer_f1                   官方 F1：召回为可回答题上的平均 score，
                              精确率为 平均score / 模型未拒答的预测数
  answer_f1_macro             旧的宏平均 F1（仅参考）
  recall@k                    可回答且标注了证据页（evidence_pages 非空）的题
  all_evidence_hit@k          同上
  correct_abstention          不可回答题
  false_abstention            可回答题
  tokens / latency            全部题
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List

from .answer_match import is_abstention
from .official_score import eval_score


def _record_score(rec: Dict[str, Any]) -> float:
    if rec.get("official_score") is not None:
        return float(rec["official_score"])
    return float(
        eval_score(
            rec.get("gold_answer", ""),
            rec.get("answer", ""),
            rec.get("answer_format", "Str"),
        )
    )


def official_f1(records: List[Dict[str, Any]]) -> Dict[str, float]:
    """MMLongBench-Doc 官方的 Accuracy/F1 定义（sample 级）。"""
    answerable = [r for r in records if r.get("is_answerable", True)]
    recall_num = sum(_record_score(r) for r in answerable)
    recall = recall_num / len(answerable) if answerable else 0.0
    predicted_answered = [
        r for r in records
        if not is_abstention(r.get("answer"), r.get("abstain"))
    ]
    precision = recall_num / len(predicted_answered) if predicted_answered else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return {"recall": recall, "precision": precision, "f1": f1}


def _pct(xs: List[float], q: float) -> float:
    if not xs:
        return 0.0
    ys = sorted(xs)
    idx = min(len(ys) - 1, max(0, int(round(q * (len(ys) - 1)))))
    return float(ys[idx])


def evidence_recall(selected: List[int], gold: List[int]) -> float:
    if not gold:
        return 0.0
    s, g = set(selected), set(gold)
    return len(s & g) / len(g)


def all_evidence_hit(selected: List[int], gold: List[int]) -> float:
    if not gold:
        return 0.0
    return 1.0 if set(gold).issubset(set(selected)) else 0.0


def macro_f1(records: List[Dict[str, Any]]) -> float:
    """以归一化标准答案为类别，计算宏平均 F1（可回答题）。"""
    from .answer_match import normalize_text

    preds, golds = [], []
    for r in records:
        if not r.get("is_answerable", True):
            continue
        if is_abstention(r.get("answer"), r.get("abstain")):
            preds.append("__abstain__")
        else:
            preds.append(normalize_text(r.get("answer")))
        golds.append(normalize_text(r.get("gold_answer")))
    if not golds:
        return 0.0
    labels = sorted(set(golds) | set(preds))
    f1s = []
    for lab in labels:
        tp = sum(1 for p, g in zip(preds, golds) if p == lab and g == lab)
        fp = sum(1 for p, g in zip(preds, golds) if p == lab and g != lab)
        fn = sum(1 for p, g in zip(preds, golds) if p != lab and g == lab)
        if tp == 0:
            f1s.append(0.0)
            continue
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return float(sum(f1s) / len(f1s))


def compute_metrics(records: List[Dict[str, Any]], k: int = 5) -> Dict[str, Any]:
    answerable = [r for r in records if r.get("is_answerable", True)]
    unanswerable = [r for r in records if not r.get("is_answerable", True)]
    with_evidence = [r for r in answerable if r.get("gold_evidence")]

    answerable_scores = [_record_score(r) for r in answerable]
    all_scores = [_record_score(r) for r in records]
    accuracy = sum(answerable_scores) / len(answerable_scores) if answerable_scores else 0.0
    overall_accuracy = sum(all_scores) / len(all_scores) if all_scores else 0.0
    accuracy_binary = (
        sum(1 for r in answerable if r.get("correct")) / len(answerable)
        if answerable
        else 0.0
    )
    f1_info = official_f1(records)

    recalls = [
        evidence_recall(r.get("selected_pages") or [], r.get("gold_evidence") or [])
        for r in with_evidence
    ]
    hits = [
        all_evidence_hit(r.get("selected_pages") or [], r.get("gold_evidence") or [])
        for r in with_evidence
    ]
    correct_abstain = (
        sum(1 for r in unanswerable if is_abstention(r.get("answer"), r.get("abstain")))
        / len(unanswerable)
        if unanswerable
        else 0.0
    )
    false_abstain = (
        sum(1 for r in answerable if is_abstention(r.get("answer"), r.get("abstain")))
        / len(answerable)
        if answerable
        else 0.0
    )
    lat = [float(r.get("latency_s", 0.0)) for r in records if r.get("latency_s") is not None]
    tokens = [float(r.get("tokens_in", 0)) + float(r.get("tokens_out", 0)) for r in records]

    return {
        "n_total": len(records),
        "n_answerable": len(answerable),
        "n_unanswerable": len(unanswerable),
        "n_with_evidence_pages": len(with_evidence),
        "accuracy": round(accuracy, 4),
        "overall_accuracy": round(overall_accuracy, 4),
        "accuracy_binary_answerable": round(accuracy_binary, 4),
        "answer_f1": round(f1_info["f1"], 4),
        "answer_recall": round(f1_info["recall"], 4),
        "answer_precision": round(f1_info["precision"], 4),
        "answer_f1_macro": round(macro_f1(records), 4),
        f"recall@{k}": round(sum(recalls) / len(recalls), 4) if recalls else 0.0,
        f"all_evidence_hit@{k}": round(sum(hits) / len(hits), 4) if hits else 0.0,
        "correct_abstention_rate": round(correct_abstain, 4),
        "false_abstention_rate": round(false_abstain, 4),
        "avg_tokens": round(sum(tokens) / len(tokens), 1) if tokens else 0.0,
        "p50_latency_s": round(_pct(lat, 0.5), 3),
        "p95_latency_s": round(_pct(lat, 0.95), 3),
        "answer_format_dist": dict(
            Counter(str(r.get("answer_format", "")) for r in records)
        ),
    }


def stratified_metrics(records: List[Dict[str, Any]], key: str, k: int = 5) -> Dict[str, Any]:
    """按字段 (如 doc_type / n_pages 分组) 分层计算。"""
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        groups.setdefault(str(r.get(key, "unknown")), []).append(r)
    return {g: compute_metrics(rs, k=k) for g, rs in groups.items()}
