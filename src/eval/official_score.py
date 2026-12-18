"""MMLongBench-Doc 官方答案匹配规则（移植自官方 eval/eval_score.py）。

规则摘要：
  Int         : 精确整数相等（pred 先 float 再 int）
  Float       : 清洗 %/$；允许 gt/100、gt、gt*100 三种解释；isclose(rel_tol=0.01)
  Str / None  : 先 get_clean_string；URL/email/日期/电话等"硬格式"要求精确；
                否则用 ANLS（归一化 Levenshtein 相似度，阈值 0.5，<=0.5 记 0）
  List        : 长度必须一致；元素清洗后排序；若首元素为数字或硬格式则精确比对，
                否则逐元素 ANLS 后取最小值

注意：ANLS 和 List/Str 的部分得分是 0~1 之间的连续值；官方 accuracy 是这些
score 的均值，不是简单的二值准确率。
"""
from __future__ import annotations

import ast
import re
from math import isclose


def levenshtein_distance(s1: str, s2: str) -> int:
    if len(s1) > len(s2):
        s1, s2 = s2, s1
    distances = list(range(len(s1) + 1))
    for i2, c2 in enumerate(s2):
        distances_ = [i2 + 1]
        for i1, c1 in enumerate(s1):
            if c1 == c2:
                distances_.append(distances[i1])
            else:
                distances_.append(
                    1 + min(distances[i1], distances[i1 + 1], distances_[-1])
                )
        distances = distances_
    return distances[-1]


def anls_compute(groundtruth: str, prediction: str, threshold: float = 0.5) -> float:
    dist = levenshtein_distance(groundtruth, prediction)
    length = max(len(groundtruth.upper()), len(prediction.upper()))
    value = 0.0 if length == 0 else float(dist) / float(length)
    anls = 1.0 - value
    if anls <= threshold:
        anls = 0.0
    return anls


def is_float_equal(reference, prediction, include_percentage: bool = False, is_close: bool = False) -> bool:
    def get_precision(gt_ans) -> int:
        precision = 3
        if "." in str(gt_ans):
            precision = len(str(gt_ans).split(".")[-1])
        return precision

    reference = float(str(reference).strip().rstrip("%").strip())
    try:
        prediction = float(str(prediction).strip().rstrip("%").strip())
    except Exception:  # noqa: BLE001
        return False

    if include_percentage:
        gt_result = [reference / 100, reference, reference * 100]
    else:
        gt_result = [reference]
    for item in gt_result:
        try:
            if is_close:
                if isclose(item, prediction, rel_tol=0.01):
                    return True
            precision = max(min(get_precision(prediction), get_precision(item)), 2)
            if round(prediction, precision) == round(item, precision):
                return True
        except Exception:  # noqa: BLE001
            continue
    return False


def get_clean_string(s) -> str:
    s = str(s).lower().strip()
    s = re.sub(r"\s*\([^)]*\)", "", s).strip()
    s = re.sub(r"^['\"]|['\"]$", "", s).strip()
    s = s.strip().lstrip("$").strip()
    s = s.strip().rstrip("%").strip()
    return s


def is_exact_match(s: str) -> bool:
    flag = False
    if "https://" in s:
        flag = True
    if s.endswith(".py") or s.endswith("ipynb"):
        flag = True
    if s.startswith("page"):
        flag = True
    if re.fullmatch(r"\b\d+(-\d+|\s\d+)?\b", s):
        flag = True
    if "a.m." in s or "p.m." in s:
        flag = True
    if re.fullmatch(r"\b\d{4}[-\s]\d{2}[-\s]\d{2}\b", s):
        flag = True
    if re.fullmatch(r"\b\d{4}[-\s]\d{2}\b", s):
        flag = True
    if re.fullmatch(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", s):
        flag = True
    return flag


def isfloat(num) -> bool:
    try:
        float(num)
        return True
    except (ValueError, TypeError):
        return False


def _as_list(value):
    """把可能是字符串表示的 list 解析成 list（用 ast.literal_eval 替代 eval）。"""
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("["):
            try:
                parsed = ast.literal_eval(text)
                if isinstance(parsed, list):
                    return parsed
            except (ValueError, SyntaxError):
                pass
    return [value]


def eval_score(gt, pred, answer_type) -> float:
    """返回 0~1 的官方得分。"""
    if answer_type == "Int":
        try:
            gt_v = int(gt)
        except Exception:  # noqa: BLE001
            gt_v = gt
        try:
            pred_v = int(float(pred))
        except Exception:  # noqa: BLE001
            pred_v = ""
        return float(gt_v == pred_v)

    if answer_type == "Float":
        try:
            gt_v = float(get_clean_string(str(gt)))
        except Exception:  # noqa: BLE001
            gt_v = gt
        try:
            pred_v = float(get_clean_string(str(pred)))
        except Exception:  # noqa: BLE001
            pred_v = ""
        return float(is_float_equal(gt_v, pred_v, include_percentage=True, is_close=True))

    if answer_type in ("Str", "None"):
        gt_s = get_clean_string(gt)
        pred_s = get_clean_string(pred)
        if is_exact_match(gt_s):
            return float(gt_s == pred_s)
        return float(anls_compute(gt_s, pred_s))

    # List-like
    gt_list = _as_list(gt)
    pred_list = _as_list(pred)
    if len(gt_list) != len(pred_list):
        return 0.0
    gt_clean = sorted([get_clean_string(a) for a in gt_list])
    pred_clean = sorted([get_clean_string(a) for a in pred_list])
    if not gt_clean:
        return 1.0 if not pred_clean else 0.0
    if isfloat(gt_clean[0]) or is_exact_match(gt_clean[0]):
        return float("-".join(gt_clean) == "-".join(pred_clean))
    return float(min(anls_compute(a, b) for a, b in zip(gt_clean, pred_clean)))
