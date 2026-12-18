"""LongDocURL（ACL 2025）适配器。

仓库：https://huggingface.co/datasets/dengchao/LongDocURL
文件：
    LongDocURL_public_with_subtask_category.jsonl   （题目 + 证据 + 图片路径）
    LongDocURL_public.jsonl
    pdf_files.tar.gz        （PDF，约 2.6 GB）
    png_files_p1.tar.gz     （页面 PNG 分卷，合计约 5 GB）

真实字段（已核对第一个样本）：
    question_id, doc_no, total_pages, start_end_idx, question_type, question,
    answer, detailed_evidences, evidence_pages, evidence_sources, answer_format,
    task_tag, images, pdf_path, subTask

注意：
  - answer_format 取值为 "String"（MMLongBench-Doc 里叫 "Str"），适配器会统一。
  - `images` 是本题相关页面的 PNG 路径列表（仅窗口内），不是全文档；
    证据页码 evidence_pages 是文档绝对页码（样本中 images 从 40 开始、证据为 67 页）。
  - `start_end_idx` 的含义需在 2-3 个样本上人工核对后再用于截断，本适配器只原样保留到 meta。
  - 图片需要从 png_files_p*.tar.gz 解包或用 pdf_files.tar.gz 自行渲染，故默认只下载 JSONL。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from .dataset import Example, _is_answerable, normalize_doc_id, parse_list_field, _to_int_list


def _norm_format(fmt: Any) -> str:
    """把 LongDocURL 的格式名映射到 MMLongBench-Doc 的约定。"""
    f = ("" if fmt is None else str(fmt)).strip().lower()
    mapping = {
        "string": "Str",
        "str": "Str",
        "text": "Str",
        "int": "Int",
        "integer": "Int",
        "float": "Float",
        "number": "Float",
        "list": "List",
        "none": "None",
    }
    return mapping.get(f, "Str")


def load_longdocurl(path: str | Path) -> List[Example]:
    """读取 LongDocURL JSONL，返回统一 Example 列表（额外字段放在 qid 前缀/meta 里）。"""
    path = Path(path)
    examples: List[Example] = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            ans = row.get("answer")
            ans = "" if ans is None else str(ans)
            fmt = _norm_format(row.get("answer_format"))
            ex = Example(
                qid=str(row.get("question_id", f"ldu_{i:05d}")),
                doc_id=normalize_doc_id(row.get("doc_no", "")),
                doc_type=str(row.get("task_tag", "") or (row.get("subTask") or [""])[0]),
                question=str(row.get("question", "")),
                answer=ans,
                answer_format=fmt,
                evidence_pages=_to_int_list(parse_list_field(row.get("evidence_pages"))),
                evidence_sources=[str(x) for x in parse_list_field(row.get("evidence_sources"))],
            )
            examples.append(ex)
    return examples


def doc_page_ranges(path: str | Path) -> Dict[str, Dict[str, Any]]:
    """返回 doc_no -> {total_pages, pdf_path, image_count}，供渲染文档时对齐。"""
    out: Dict[str, Dict[str, Any]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            doc = str(row.get("doc_no", ""))
            out[doc] = {
                "total_pages": int(row.get("total_pages", 0) or 0),
                "pdf_path": row.get("pdf_path", ""),
                "image_count": len(row.get("images") or []),
                "start_end_idx": row.get("start_end_idx"),
            }
    return out
