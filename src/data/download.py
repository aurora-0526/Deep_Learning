"""下载 MMLongBench-Doc（题目 CSV/parquet + documents/ PDF）。

数据仓库结构（已核对）：
    yubo2333/MMLongBench-Doc
      ├─ data/            题目数据
      ├─ documents/       PDF 文档
      └─ README.md
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from ..utils import log


def download_dataset(
    out_dir: str | Path,
    repo_id: str = "yubo2333/MMLongBench-Doc",
    with_documents: bool = True,
    revision: str | None = None,
) -> Dict[str, Any]:
    """用 huggingface_hub 拉取数据集快照。

    需要先 `pip install huggingface-hub`，并保证能访问 huggingface.co。
    """
    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("请先 pip install huggingface-hub") from e

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    patterns = ["data/*", "README.md"] if not with_documents else ["data/*", "documents/*", "README.md"]
    log(f"开始下载 {repo_id} 到 {out_dir} ...")
    path = snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        allow_patterns=patterns,
        revision=revision,
        local_dir=str(out_dir),
    )
    log(f"下载完成: {path}")

    result = {
        "repo_id": repo_id,
        "local_dir": str(out_dir),
        "documents_included": with_documents,
    }
    # 统计已有文件
    for sub in ("data", "documents"):
        d = out_dir / sub
        if d.exists():
            files = [p for p in d.rglob("*") if p.is_file()]
            result[f"{sub}_files"] = len(files)
            if sub == "documents":
                result["documents_size_mb"] = round(
                    sum(p.stat().st_size for p in files) / 1024 / 1024, 2
                )
    return result


def download_longdocurl(
    out_dir: str | Path,
    repo_id: str = "dengchao/LongDocURL",
    files: tuple[str, ...] = ("LongDocURL_public_with_subtask_category.jsonl",),
) -> Dict[str, Any]:
    """只下载 LongDocURL 的题目 JSONL（图片/PDF 打包各自 2.6–5 GB，按需再取）。"""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("请先 pip install huggingface-hub") from e

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in files:
        log(f"下载 {repo_id}/{name} ...")
        p = hf_hub_download(
            repo_id=repo_id, repo_type="dataset", filename=name, local_dir=str(out_dir)
        )
        paths.append(str(p))
    return {"repo_id": repo_id, "files": paths}


def download_documents(
    out_dir: str | Path,
    doc_ids: list[str],
    repo_id: str = "yubo2333/MMLongBench-Doc",
) -> Dict[str, Any]:
    """只下载指定文档的 PDF（按抽中的 doc_id），避免拉取整个 documents/ 目录。"""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("请先 pip install huggingface-hub") from e

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    patterns = []
    for d in doc_ids:
        name = d if str(d).lower().endswith(".pdf") else f"{d}.pdf"
        patterns.append(f"documents/{name}")

    log(f"只下载 {len(patterns)} 个 PDF ...")
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        allow_patterns=patterns,
        local_dir=str(out_dir),
    )

    got = sorted((out_dir / "documents").glob("*.pdf"))
    size_mb = sum(p.stat().st_size for p in got) / 1024 / 1024
    log(f"已下载 {len(got)} 个 PDF，共 {size_mb:.1f} MB")
    return {
        "repo_id": repo_id,
        "requested": len(patterns),
        "downloaded": len(got),
        "size_mb": round(size_mb, 1),
    }
