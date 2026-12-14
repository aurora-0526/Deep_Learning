"""构建 BM25 文本检索索引。"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.retrieval.bm25 import build_from_pages, search_doc  # noqa: E402
from src.utils import log  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", default="data/pages")
    ap.add_argument("--out", default="data/index/bm25.json")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    idx = build_from_pages(
        args.pages,
        args.out,
        k1=cfg["retrieval"]["bm25_k1"],
        b=cfg["retrieval"]["bm25_b"],
    )
    log(f"BM25 索引完成: {len(idx.ids)} 页, 平均长度 {idx.avgdl:.1f}")

    # 自检：用第一页文本的前 10 个词做查询
    if idx.ids:
        doc_id, _, page = idx.ids[0].rpartition("::p")
        q = " ".join(idx.doc_tokens[0][:10])
        log(f"自检查询: {q!r} -> {search_doc(idx, doc_id, q, k=3)}")


if __name__ == "__main__":
    main()
