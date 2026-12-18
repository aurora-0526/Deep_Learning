"""MMLongBench-Doc 数据集读取与标准化。

已核对 Hugging Face 真实字段（2026-12）：
    doc_id, doc_type, question, answer, evidence_pages, evidence_sources, answer_format

三个坑（详见 docs/data_protocol.md）：
  1. evidence_pages / evidence_sources 在 CSV 中是 Python 字面量字符串，
     例如 "[5]"、"[5, 7]"、['Chart']，必须解析而非直接 int()。
  2. 不可回答题的判据是 answer == "Not answerable"（answer_format == "None"）。
     不能只看 evidence_pages 是否为空——存在可回答但 evidence_pages=[] 的题
     （如 answer_format == "Int" 的数值题）。
  3. 答案格式多样：Str / Int / Float / List / None，匹配逻辑必须按格式分派。
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

NOT_ANSWERABLE = "not answerable"


def parse_list_field(value: Any) -> List[Any]:
    """把 CSV 里的 Python 字面量字符串解析成 list。

    支持:
        "[5]" -> [5]
        "[5, 7]" -> [5, 7]
        "['Chart']" -> ['Chart']
        "[]" / "None" / "" -> []
        已是 list 的输入原样返回
    """
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, float) and value != value:  # NaN
        return []
    s = str(value).strip()
    if s == "" or s.lower() in ("none", "nan", "null", "[]"):
        return []
    try:
        parsed = ast.literal_eval(s)
        if isinstance(parsed, (list, tuple)):
            return list(parsed)
        return [parsed]
    except (ValueError, SyntaxError):
        pass
    # 兜底：正则提取引号内容或数字
    items: List[Any] = []
    for quoted, num in re.findall(r"'([^']*)'|\"([^\"]*)\"|(-?\d+(?:\.\d+)?)", s):
        items.append(quoted or num)
    return items


def _to_int_list(values: List[Any]) -> List[int]:
    """把证据页统一成 int 列表（丢弃无法转换的项）。"""
    out: List[int] = []
    for v in values:
        try:
            out.append(int(str(v).strip()))
        except (ValueError, TypeError):
            continue
    return out


def _is_answerable(answer: Any, answer_format: Any) -> bool:
    """不可回答题判据：answer 为 'Not answerable' 或 answer_format 为 'None'。"""
    a = "" if answer is None else str(answer).strip().lower()
    f = "" if answer_format is None else str(answer_format).strip().lower()
    if a in ("not answerable", "none", ""):
        return False
    if f == "none":
        return False
    return True


def normalize_doc_id(doc_id: Any) -> str:
    """统一文档 id：去掉 MMLongBench-Doc 的 .pdf 后缀。

    数据集里的 doc_id 形如 "...Final.pdf"，但 02 渲染时用 PDF 文件名 stem 作为
    doc_id（保存为 "...Final"）。05/07 若不去后缀，会找不到已渲染文档。
    LongDocURL 的 doc_no 本身无后缀，此函数对其无影响。
    """
    s = "" if doc_id is None else str(doc_id).strip()
    if s.lower().endswith(".pdf"):
        s = s[:-4]
    return s


@dataclass
class Example:
    qid: str
    doc_id: str
    doc_type: str
    question: str
    answer: str
    answer_format: str
    evidence_pages: List[int] = field(default_factory=list)
    evidence_sources: List[str] = field(default_factory=list)

    @property
    def is_answerable(self) -> bool:
        return _is_answerable(self.answer, self.answer_format)

    @property
    def has_evidence_pages(self) -> bool:
        return len(self.evidence_pages) > 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "qid": self.qid,
            "doc_id": self.doc_id,
            "doc_type": self.doc_type,
            "question": self.question,
            "answer": self.answer,
            "answer_format": self.answer_format,
            "evidence_pages": self.evidence_pages,
            "evidence_sources": self.evidence_sources,
            "is_answerable": self.is_answerable,
        }


def row_to_example(row: Dict[str, Any], idx: int = 0) -> Example:
    """把原始一行标准化为 Example。"""
    evidence_pages = _to_int_list(parse_list_field(row.get("evidence_pages")))
    evidence_sources = [str(x) for x in parse_list_field(row.get("evidence_sources"))]
    answer_format = row.get("answer_format")
    answer_format = "" if answer_format is None else str(answer_format)
    ans = row.get("answer")
    ans = "" if ans is None else str(ans)
    return Example(
        qid=str(row.get("qid") or row.get("id") or f"q{idx:04d}"),
        doc_id=normalize_doc_id(row.get("doc_id", "")),
        doc_type=str(row.get("doc_type", "")),
        question=str(row.get("question", "")),
        answer=ans,
        answer_format=answer_format,
        evidence_pages=evidence_pages,
        evidence_sources=evidence_sources,
    )


def load_examples(path: str | Path) -> List[Example]:
    """读取 .parquet / .csv / .jsonl / .json 中的题目。"""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"找不到数据文件: {path}")

    rows: List[Dict[str, Any]]
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        rows = [__import__("json").loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    elif suffix == ".json":
        rows = __import__("json").loads(path.read_text(encoding="utf-8"))
    elif suffix == ".csv":
        import pandas as pd

        rows = pd.read_csv(path).to_dict("records")
    elif suffix == ".parquet":
        import pandas as pd

        rows = pd.read_parquet(path).to_dict("records")
    else:
        raise ValueError(f"不支持的格式: {suffix}")

    examples = [row_to_example(r, i) for i, r in enumerate(rows)]
    # 无 qid 时，用 行号 + doc_id 稳定生成
    for i, ex in enumerate(examples):
        if ex.qid.startswith("q"):
            ex.qid = f"{ex.doc_id}::{i}"
    return examples


def stats(examples: List[Example]) -> Dict[str, Any]:
    """数据统计：用于校验是否 1082 题、不可回答比例是否约 20.6%。"""
    total = len(examples)
    unanswerable = sum(1 for e in examples if not e.is_answerable)
    with_pages = sum(1 for e in examples if e.is_answerable and e.has_evidence_pages)
    return {
        "total": total,
        "answerable": total - unanswerable,
        "unanswerable": unanswerable,
        "answerable_with_evidence_pages": with_pages,
        "multi_page_evidence": sum(
            1 for e in examples if e.is_answerable and len(e.evidence_pages) > 1
        ),
        "documents": len({e.doc_id for e in examples}),
    }
