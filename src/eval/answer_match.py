"""答案归一化与匹配（按 answer_format 分派）。

MMLongBench-Doc 的 answer_format 实际取值（HF 统计）：Str / Int / Float / List / None。
  - Int   : 去除千分位、单位后按整数比较
  - Float : 相对误差 <= 1e-2
  - List  : 解析为集合后比较
  - Str   : 归一化后精确匹配（去标点、冠词、大小写）
  - None  : 不可回答题，由拒答逻辑处理，不参与答案匹配
"""
from __future__ import annotations

import re
from typing import Any, List

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = re.compile(r"[^\w\s%.-]")
_NUMBER = re.compile(r"-?\d+(?:[.,]\d+)?")

ABSTAIN_PATTERNS = (
    "not answerable",
    "unanswerable",
    "cannot be answered",
    "无法回答",
    "无法确定",
    "无法从",
    "没有提供",
)


def normalize_text(s: Any) -> str:
    s = "" if s is None else str(s)
    s = s.lower().strip()
    # 保留数字之间的小数点，去掉其他位置的点（如句末句号）
    s = re.sub(r"(?<!\d)\.(?!\d)", " ", s)
    s = _PUNCT.sub(" ", s)
    s = _ARTICLES.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def is_abstention(answer: Any, abstain_flag: bool | None = None) -> bool:
    if abstain_flag:
        return True
    a = normalize_text(answer)
    return any(p in a for p in ABSTAIN_PATTERNS)


def _extract_number(s: str) -> float | None:
    s = s.replace(",", "")
    m = _NUMBER.search(s)
    if not m:
        return None
    try:
        return float(m.group(0))
    except ValueError:
        return None


def _parse_list(s: Any) -> List[str]:
    if isinstance(s, (list, tuple)):
        return [normalize_text(x) for x in s]
    text = str(s)
    parts = re.split(r"[,;，、]\s*|\n", text)
    return [normalize_text(p) for p in parts if p.strip()]


def match_answer(pred: Any, gold: Any, answer_format: str, tol: float = 1e-2) -> bool:
    """判断预测答案是否匹配标准答案。"""
    fmt = (answer_format or "").strip().lower()
    if fmt == "none":
        # 不可回答题：预测也应拒答
        return is_abstention(pred)
    if pred is None:
        return False
    if fmt == "int":
        p, g = _extract_number(str(pred)), _extract_number(str(gold))
        return p is not None and g is not None and abs(p - g) < 1e-6
    if fmt == "float":
        p, g = _extract_number(str(pred)), _extract_number(str(gold))
        if p is None or g is None:
            return normalize_text(pred) == normalize_text(gold)
        return abs(p - g) <= tol * max(1.0, abs(g))
    if fmt == "list":
        ps, gs = set(_parse_list(pred)), set(_parse_list(gold))
        return ps == gs and len(gs) > 0
    # default: Str
    return normalize_text(pred) == normalize_text(gold)


def is_correct(record: dict) -> bool:
    """综合判定：可回答题需答案匹配且未拒答；不可回答题只需拒答。"""
    if not record.get("is_answerable", True):
        return is_abstention(record.get("answer"), record.get("abstain"))
    if is_abstention(record.get("answer"), record.get("abstain")):
        return False
    return match_answer(
        record.get("answer"), record.get("gold_answer"), record.get("answer_format", "Str")
    )
