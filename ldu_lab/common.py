"""Shared paths and reproducibility checks. Always run from the repository root."""
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from src.utils import read_json, read_jsonl, git_commit
from src.data.dataset import Example

HOME = Path(__file__).resolve().parent
CFG = read_json(HOME / "matpool.json")
RAW = Path("data/raw/longdocurl")
CACHE = Path("data/ldu_lab")
PAGES = CACHE / "pages"
RUNS = Path("runs/ldu_lab")
LABEL = "LongDocURL_public_with_subtask_category.jsonl"
PDF = "pdf_files.tar.gz"
PDF_SHA = "0cfc0984417f7a3d309c68a9afd9243768bf5767b1132860846ab4a5d940d8ab"


def need(ok, msg):
    if not ok:
        raise ValueError(msg)


def key(x):
    need(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,60}", x), "名称仅限字母、数字、横线、下划线")
    return x


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for buf in iter(lambda: f.read(2**20), b""):
            h.update(buf)
    return h.hexdigest()


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
    os.replace(f.name, path)


def save(path, obj):
    atomic(path, (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode())


def lines(path, rows):
    atomic(path, "".join(json.dumps(x, ensure_ascii=False)+"\n" for x in rows).encode())


def freeze(path, obj):
    if path.exists():
        need(read_json(path) == obj, f"{path} 与本次设置不一致，请保留旧实验并换个名称。")
    else:
        save(path, obj)


def load(name):
    root = CACHE / "sets" / key(name)
    p = root / "examples.jsonl"
    need(p.is_file(), f"请先运行 plan {name}")
    meta = read_json(root / "report.json")
    need(sha(p) == meta["sha256"], "题单发生变化，请检查")
    qs = [Example(**{k:r[k] for k in Example.__dataclass_fields__}) for r in read_jsonl(p)]
    return root, qs, meta


def get_doc(d):
    return read_json(PAGES / "docs" / (d + ".json"))


def grouped(qs):
    groups = {}
    for x in qs:
        groups.setdefault(x.doc_id, []).append(x)
    return groups


def spec(doc, qs):
    return {"id":doc["doc_id"], "images":[p["sha256"] for p in doc["pages"]],
            "questions":[[x.qid,x.question] for x in qs], "model":CFG["retrieval"]["visual_model"]}
