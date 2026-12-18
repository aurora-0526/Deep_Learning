"""PDF → 页面 PNG（默认 144 DPI）+ 页面文本抽取。

设计要点（来自 MMLongBench-Doc 论文设置）：
  - 论文用 144 DPI 把页面转成图像，不要自行改高，否则视觉 token 数与基线不可比。
  - 支持断点续跑：已存在的页面文件跳过。
  - 页面文本用于 BM25 与 Text RAG；图像用于 LVLM 与视觉检索。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from ..utils import log


def render_pdf(
    pdf_path: str | Path,
    out_dir: str | Path,
    dpi: int = 144,
    image_format: str = "png",
    overwrite: bool = False,
) -> Dict[str, Any]:
    """渲染单个 PDF，返回 {doc_id, num_pages, pages:[{page,image,text}]}。"""
    try:
        import fitz  # PyMuPDF
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("请先 pip install PyMuPDF") from e

    pdf_path = Path(pdf_path)
    out_dir = Path(out_dir)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    doc_id = pdf_path.stem
    doc = fitz.open(pdf_path)
    pages: List[Dict[str, Any]] = []

    from .modality import detect_page_modality

    for i, page in enumerate(doc, start=1):  # 页码 1-based
        img_name = f"{doc_id}_p{i:04d}.{image_format}"
        img_path = img_dir / img_name
        if overwrite or not img_path.exists():
            pix = page.get_pixmap(dpi=dpi)
            pix.save(str(img_path))
        pages.append(
            {
                "page": i,
                "image": img_path.as_posix(),
                "text": page.get_text("text") or "",
                "modality": detect_page_modality(page),
            }
        )

    num_pages = doc.page_count
    doc.close()

    meta = {
        "doc_id": doc_id,
        "pdf": pdf_path.as_posix(),
        "num_pages": num_pages,
        "dpi": dpi,
        "pages": pages,
    }
    return meta


def render_all(
    pdf_dir: str | Path,
    out_dir: str | Path,
    dpi: int = 144,
    image_format: str = "png",
    overwrite: bool = False,
    limit: int | None = None,
) -> Dict[str, Any]:
    """批量渲染目录下所有 PDF，写入 out_dir/docs/{doc_id}.json 与 manifest.json。"""
    pdf_dir = Path(pdf_dir)
    out_dir = Path(out_dir)
    docs_dir = out_dir / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)

    pdfs = sorted(pdf_dir.rglob("*.pdf"))
    if limit:
        pdfs = pdfs[:limit]
    log(f"待渲染 PDF: {len(pdfs)} 个")

    manifest: List[Dict[str, Any]] = []
    for k, pdf in enumerate(pdfs, 1):
        try:
            meta = render_pdf(pdf, out_dir, dpi=dpi, image_format=image_format, overwrite=overwrite)
        except Exception as e:  # 单个文件失败不阻塞整体
            log(f"  [{k}/{len(pdfs)}] 失败 {pdf.name}: {e}")
            manifest.append({"doc_id": pdf.stem, "pdf": str(pdf), "error": str(e)})
            continue
        json_path = docs_dir / f"{meta['doc_id']}.json"
        json_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        manifest.append(
            {
                "doc_id": meta["doc_id"],
                "num_pages": meta["num_pages"],
                "pages_json": str(json_path),
            }
        )
        log(f"  [{k}/{len(pdfs)}] {pdf.name}: {meta['num_pages']} 页")

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps({"dpi": dpi, "docs": manifest}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    total_pages = sum(m.get("num_pages", 0) for m in manifest)
    return {
        "num_docs": len(manifest),
        "num_pages": total_pages,
        "manifest": str(manifest_path),
    }


def load_doc(pages_dir: str | Path, doc_id: str) -> Dict[str, Any]:
    """读取渲染后的单篇文档 JSON。"""
    p = Path(pages_dir) / "docs" / f"{doc_id}.json"
    return json.loads(p.read_text(encoding="utf-8"))
