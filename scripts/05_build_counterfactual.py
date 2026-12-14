"""构造反事实证据样本。

数据来源：
  --data/--subset-file   题目文件（csv/parquet/jsonl）
  --pages                渲染后的页面目录（docs/*.json）
  --bm25                 BM25 索引（检索相关度特征）
  --embeddings           可选，视觉索引目录（冗余度特征）；缺省时用页面文本的
                         哈希 TF-IDF 向量代替（textvec），保证无视觉模型也能跑通。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.data.dataset import load_examples  # noqa: E402
from src.data.modality import modality_id  # noqa: E402
from src.eval.runner import bm25_page_scores  # noqa: E402
from src.retrieval.bm25 import BM25Index  # noqa: E402
from src.selector.counterfactual import (  # noqa: E402
    PageContext,
    build_dataset,
    label_flip_report,
)
from src.utils import log, write_json, write_jsonl  # noqa: E402


def mean_pool(emb: np.ndarray) -> np.ndarray:
    v = np.asarray(emb, dtype=np.float32).mean(axis=0)
    n = np.linalg.norm(v)
    return v / n if n else v


def load_vectors(embeddings_dir: Path, doc_id: str):
    from src.retrieval.visual import load_embeddings

    p = embeddings_dir / f"{doc_id}.npz"
    if not p.exists():
        return None
    return {page: mean_pool(emb) for page, emb in load_embeddings(p).items()}


def load_text_vectors(pages_dir: Path, doc_id: str):
    from src.retrieval.textvec import build_text_vectors

    p = pages_dir / "docs" / f"{doc_id}.json"
    if not p.exists():
        return None
    meta = json.loads(p.read_text(encoding="utf-8"))
    return build_text_vectors({page["page"]: page.get("text", "") for page in meta["pages"]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--subset-file", default=None)
    ap.add_argument("--pages", default="data/pages")
    ap.add_argument("--bm25", default="data/index/bm25.json")
    ap.add_argument("--embeddings", default=None)
    ap.add_argument("--out", default="data/cf")
    ap.add_argument("--config", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument(
        "--no-counterfactual",
        action="store_true",
        help="消融 A1：只用常规相关性负样本，不做覆盖/冗余反事实",
    )
    ap.add_argument(
        "--disable-features",
        default="",
        help="消融 A2：要置零的特征列，逗号分隔（如 max_sim_cS,mean_sim_cS,novelty,modality_gap）",
    )
    args = ap.parse_args()

    cfg = load_config(args.config)
    data_path = args.subset_file or args.data
    if not data_path:
        raise SystemExit("需要 --data 或 --subset-file")
    examples = load_examples(data_path)
    if args.limit:
        examples = examples[: args.limit]
    log(f"题目数: {len(examples)}")

    bm25 = BM25Index.load(args.bm25)
    emb_dir = Path(args.embeddings) if args.embeddings else None
    pages_dir = Path(args.pages)

    page_counts = {}
    modality_by_doc = {}
    for jf in (pages_dir / "docs").glob("*.json"):
        m = json.loads(jf.read_text(encoding="utf-8"))
        page_counts[m["doc_id"]] = m["num_pages"]
        mods = {
            p["page"]: modality_id(p.get("modality"))
            for p in m["pages"]
            if p.get("modality")
        }
        if mods:
            modality_by_doc[m["doc_id"]] = mods

    contexts = []
    vec_mode = {"visual": 0, "text": 0, "none": 0}
    for ex in examples:
        n_pages = page_counts.get(ex.doc_id)
        if not n_pages:
            log(f"跳过（未渲染）: {ex.doc_id}")
            continue
        sc = bm25_page_scores(bm25, ex.doc_id, ex.question)
        vecs = load_vectors(emb_dir, ex.doc_id) if emb_dir else None
        if vecs is not None:
            vec_mode["visual"] += 1
        else:
            vecs = load_text_vectors(pages_dir, ex.doc_id)
            if vecs is not None:
                vec_mode["text"] += 1
            else:
                vec_mode["none"] += 1
        contexts.append(
            PageContext(
                qid=ex.qid,
                question=ex.question,
                is_answerable=ex.is_answerable,
                n_pages=n_pages,
                gold=[g for g in ex.evidence_pages if 1 <= g <= n_pages],
                page_scores=sc,
                page_vectors=vecs,
                modalities=modality_by_doc.get(ex.doc_id),
            )
        )

    s = cfg["selector"]
    out = build_dataset(
        contexts,
        sizes=tuple(s["sizes"]),
        n_s_per_size=s["n_s_per_size"],
        top_k_related=s["top_k_related"],
        redundant_sim=s["redundant_sim"],
        candidate_k=int(cfg["retrieval"]["candidate_k"]),
        use_counterfactual=not args.no_counterfactual,
        disabled_features=tuple(
            f.strip() for f in args.disable_features.split(",") if f.strip()
        ),
        seed=cfg["seed"],
    )
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "samples.jsonl", out["samples"])
    report = {**out["stats"], **label_flip_report(out["samples"]), "vector_source": vec_mode}
    write_json(out_dir / "stats.json", report)
    log(f"样本: {out['stats']}")
    log(f"标签翻转: {label_flip_report(out['samples'])}")
    log(f"向量来源: {vec_mode}")


if __name__ == "__main__":
    main()
