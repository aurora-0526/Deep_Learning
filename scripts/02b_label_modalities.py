"""为已渲染的页面补写元素类型（Text/Image/Table/Chart/Layout）。

用于已跑过 02_render_docs.py、但 docs/*.json 里还没有 `modality` 字段的情况。
需要 PDF 仍在本地（meta["pdf"]）或通过 --pdf-dir 指定。

用法：
    python scripts/02b_label_modalities.py --pages data/pages --pdf-dir data/raw/mmlongbench-doc/documents
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.modality import detect_page_modality  # noqa: E402
from src.utils import log  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", default="data/pages")
    ap.add_argument("--pdf-dir", default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    try:
        import fitz
    except ImportError as e:  # pragma: no cover
        raise SystemExit("需要 PyMuPDF：pip install PyMuPDF") from e

    docs_dir = Path(args.pages) / "docs"
    files = sorted(docs_dir.glob("*.json"))
    log(f"待处理文档: {len(files)}")

    for k, jf in enumerate(files, 1):
        meta = json.loads(jf.read_text(encoding="utf-8"))
        pages = meta["pages"]
        if not args.overwrite and all(p.get("modality") for p in pages):
            continue

        pdf = Path(str(meta.get("pdf", "")).replace("\\", "/"))
        if not pdf.exists():
            if args.pdf_dir:
                cand = Path(args.pdf_dir) / f"{meta['doc_id']}.pdf"
                pdf = cand
            if not pdf.exists():
                log(f"  [{k}] 找不到 PDF，跳过 {meta['doc_id']}")
                continue

        doc = fitz.open(pdf)
        for p in pages:
            idx = int(p["page"]) - 1
            if 0 <= idx < doc.page_count:
                p["modality"] = detect_page_modality(doc[idx])
        doc.close()
        jf.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        if k % 10 == 0:
            log(f"  [{k}/{len(files)}] {meta['doc_id']}")
    log("完成")


if __name__ == "__main__":
    main()
