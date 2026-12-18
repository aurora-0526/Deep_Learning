"""构建 ColQwen2.5 / ColPali 视觉检索索引（每篇文档一个 .npz）。"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.retrieval.visual import VisualRetriever, save_embeddings  # noqa: E402
from src.utils import log, resolve_page_image  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", default="data/pages")
    ap.add_argument("--out", default="data/index/colqwen")
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit-docs", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=4, help="每批图片数；内存不足时调小")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    docs = sorted((Path(args.pages) / "docs").glob("*.json"))
    if args.limit_docs:
        docs = docs[: args.limit_docs]
    log(f"待编码文档: {len(docs)}")

    retriever = VisualRetriever(
        args.model or cfg["retrieval"]["visual_model"], device=args.device
    )

    spent = 0.0
    for i, jf in enumerate(docs, 1):
        meta = json.loads(jf.read_text(encoding="utf-8"))
        doc_id = meta["doc_id"]
        target = out / f"{doc_id}.npz"
        if target.exists():
            log(f"  [{i}/{len(docs)}] 跳过已存在: {doc_id}")
            continue
        images = [resolve_page_image(args.pages, p["image"]) for p in meta["pages"]]
        embs = retriever.encode_images(images, batch_size=args.batch_size)
        save_embeddings(target, doc_id, {p["page"]: e for p, e in zip(meta["pages"], embs)})
        spent += len(images)
        log(f"  [{i}/{len(docs)}] {doc_id}: {len(images)} 页")
    log(f"完成，共编码 {spent:.0f} 页")


if __name__ == "__main__":
    main()
