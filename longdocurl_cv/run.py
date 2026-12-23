"""Document-level CV and frozen-weight transfer for LongDocURL. Offline by default."""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import load_examples, stats
from src.eval.metrics import all_evidence_hit, evidence_recall
from src.eval.runner import ExperimentRunner, bm25_page_scores
from src.retrieval.bm25 import BM25Index
from src.selector.counterfactual import PageContext, build_dataset, label_flip_report
from src.selector.features import FEATURE_NAMES
from src.selector.infer import EvidenceSelector
from src.selector.train import load_weights, save_weights, split_xy, train
from src.utils import git_commit, read_json, read_jsonl, resolve_page_image, write_json, write_jsonl

SUBSET = Path("data/raw/longdocurl/subset/examples.jsonl")
PAGES = Path("data/pages_ldu")
INDEX = Path("data/index_ldu/bm25.json")
VECTORS = Path("data/index_ldu/colqwen")
CONFIG = Path(__file__).with_name("matpool.json")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split_docs(ids, seed):
    ids = sorted(set(ids))
    require(len(ids) >= 5, "五折至少需要 5 篇文档")
    shuffled = np.random.default_rng(seed).permutation(ids).tolist()
    return [sorted(shuffled[i::5]) for i in range(5)]


def check(visual, config):
    examples = load_examples(SUBSET)
    report = read_json(SUBSET.with_name("report.json"))
    docs = {x.doc_id for x in examples}
    require(len({x.qid for x in examples}) == len(examples), "qid 重复，请检查原标注")
    require(docs == set(report["doc_ids"]) and len(docs) == report["selected_docs"]
            and len(examples) == report["selected_questions"], "子集报告与题目不一致")
    require(docs == {p.stem for p in (PAGES / "docs").glob("*.json")}, "有缺失或额外的文档元数据")
    index = BM25Index.load(INDEX)
    expected = set()
    counts = {}
    empty = 0
    for doc in sorted(docs):
        m = read_json(PAGES / "docs" / (doc + ".json"))
        pages = list(range(1, m["num_pages"] + 1))
        require(pages and m["doc_id"] == doc and [p["page"] for p in m["pages"]] == pages,
                f"页码或文档 ID 异常 {doc}")
        require(m["dpi"] == config["data"]["render_dpi"], f"DPI 不匹配 {doc}")
        counts[doc] = len(pages)
        for p in m["pages"]:
            require(resolve_page_image(PAGES, p["image"]).is_file(), f"缺少图片 {p['image']}")
            empty += int(not p.get("text", "").strip())
            expected.add(f"{doc}::p{p['page']}")
        if visual:
            path = VECTORS / (doc + ".npz")
            require(path.is_file(), f"缺少 {path}，请先完成 04。离线试跑可用 pilot")
            with np.load(path, allow_pickle=False) as v:
                require(str(v["doc_id"]) == doc and v["pages"].tolist() == pages
                        and all(f"p{i}" in v.files for i in pages), f"视觉向量页码不匹配 {doc}")
    require(expected == set(index.ids) and len(index.ids) == len(expected), "BM25 索引与页面不匹配")
    for x in examples:
        require(all(1 <= p <= counts[x.doc_id] for p in x.evidence_pages), f"证据越界 {x.qid}")
    print("数据检查通过", stats(examples), "总页数", len(expected), "空文字页", empty)
    print("任务分布", dict(Counter(x.doc_type for x in examples)))
    return examples, index, counts


def fit(contexts, cfg, variant, path, metadata):
    s = cfg["selector"]
    data = build_dataset(contexts, sizes=s["sizes"], n_s_per_size=s["n_s_per_size"],
                         top_k_related=s["top_k_related"], redundant_sim=s["redundant_sim"],
                         candidate_k=cfg["retrieval"]["candidate_k"],
                         use_counterfactual=(variant == "a0"), seed=cfg["seed"])
    samples = data["samples"]
    require(samples, "训练折无可用证据标注")
    w = train(*split_xy(samples), lr=s["lr"], epochs=s["epochs"], l2=s["l2"],
              bce_weight=s["bce_weight"], pairwise_weight=s["pairwise_weight"], verbose=False)
    require(np.isfinite(w).all(), "权重存在非有限值")
    save_weights(path, w, meta={**metadata, "variant": variant, **data["stats"],
                                **label_flip_report(samples)})
    return w


def validate_weights(path):
    require(read_json(path).get("feature_names") == list(FEATURE_NAMES), "权重特征顺序不一致")
    w = load_weights(path)
    require(w.shape == (len(FEATURE_NAMES),) and np.isfinite(w).all(), "权重格式错误")
    return w


def score(rows, k):
    valid = [r for r in rows if r["is_answerable"] and r["gold_evidence"]]
    require(valid, "没有可评估的证据页")
    def mean(fn):
        return round(float(np.mean([fn(r["selected_pages"], r["gold_evidence"]) for r in valid])), 5)
    return {"n_total": len(rows), "n_scored": len(valid), f"recall@{k}": mean(evidence_recall),
            f"all_evidence_hit@{k}": mean(all_evidence_hit)}


def experiment(args, cfg, examples, index, counts):
    pilot = args.mode == "pilot"
    transfer = args.mode == "transfer"
    dest = Path("runs/ldu_selection") / args.tag / args.mode
    require(not dest.exists(), f"{dest} 已存在，请使用新的 --tag 以保留旧结果")
    source = {}
    if transfer:
        require(args.a0 is not None, "transfer 需要 --a0，--a1 可选")
        source = {"a0": args.a0}
        if args.a1:
            source["a1"] = args.a1
        for p in source.values():
            validate_weights(p)
    folds = split_docs(counts, cfg["seed"])
    meta = {"git": git_commit(), "mode": args.mode, "seed": cfg["seed"],
            "config": cfg, "subset_sha256": digest(SUBSET), "bm25_sha256": digest(INDEX),
            "vectors": "text-only pilot" if pilot else "visual",
            "bm25_corpus": "all unlabeled LongDocURL pages", "test_folds": folds,
            "external_weights": {v: digest(p) for v, p in source.items()}}
    other = dest.parent / ("train" if transfer else "transfer") / "manifest.json"
    if not pilot and other.exists():
        baseline = read_json(other)
        for key in ("subset_sha256", "bm25_sha256", "config", "test_folds"):
            require(baseline[key] == meta[key], f"跨实验对照不一致 {key}，请检查 --tag")
    dest.mkdir(parents=True)
    write_json(dest / "manifest.json", meta)
    runner = ExperimentRunner(PAGES, None, bm25_index=index, config=cfg,
                              embeddings_dir=None if pilot else VECTORS)
    contexts = {}
    for x in examples:
        d = x.doc_id
        # Use the exact pooling and modality routines of the shared inference code.
        vs = runner._page_vectors(d)
        require(len(vs) == counts[d] and all(np.isfinite(v).all() for v in vs.values()),
                f"向量缺失或包含非有限值 {d}")
        contexts[x.qid] = PageContext(x.qid, x.question, x.is_answerable, counts[d],
                                      x.evidence_pages, bm25_page_scores(index, d, x.question),
                                      vs, runner._page_modalities(d))
    k = cfg["retrieval"]["top_k"]
    require(k == cfg["selector"]["budget"], "请统一 Top-k 与选页预算")
    predictions = {}
    for i, held in enumerate(folds, 1):
        training = [contexts[x.qid] for x in examples if x.doc_id not in held]
        testing = [x for x in examples if x.doc_id in held]
        info = {"fold": i, "train_docs": sorted(set(counts) - set(held)), "test_docs": held,
                "n_train_questions": len(training), "n_test_questions": len(testing)}
        fold_path = dest / f"fold_{i}"
        write_jsonl(fold_path / "test.jsonl", [x.to_dict() for x in testing])
        if not transfer:
            write_json(fold_path / "split.json", info)
        models = {}
        for variant in (source.keys() if transfer else ["a0", "a1"]):
            path = dest / (variant + ".json") if transfer else fold_path / variant / "weights.json"
            if transfer:
                if i == 1:
                    path.write_bytes(source[variant].read_bytes())
                w = validate_weights(path)
            else:
                w = fit(training, cfg, variant, path, info)
            models[variant] = (EvidenceSelector(weights=w, budget=k,
                               candidate_k=cfg["retrieval"]["candidate_k"],
                               iterative=cfg["selector"]["iterative"]), digest(path))
        for x in testing:
            ctx = contexts[x.qid]
            # No reference pages or answerability labels are supplied at inference.
            blind = PageContext(x.qid, x.question, True, ctx.n_pages, [], ctx.page_scores,
                                ctx.page_vectors, ctx.modalities)
            selections = {v: (sel.select(blind), sha) for v, (sel, sha) in models.items()}
            if not transfer:
                selections["bm25"] = (sorted(ctx.page_scores, key=lambda p: -ctx.page_scores[p])[:k], None)
            for name, (pages, sha) in selections.items():
                predictions.setdefault(name, []).append(dict(
                    qid=x.qid, doc_id=x.doc_id, fold=i, weights_sha256=sha,
                    is_answerable=x.is_answerable, gold_evidence=x.evidence_pages, selected_pages=pages))
        print(f"第 {i}/5 组完成，测试 {len(testing)} 题")
    order = {x.qid: j for j, x in enumerate(examples)}
    summary = {}
    for name, rows in predictions.items():
        rows.sort(key=lambda r: order[r["qid"]])
        require([r["qid"] for r in rows] == list(order), "测试题有遗漏或重复")
        summary[name] = score(rows, k)
        write_jsonl(dest / (name + ".jsonl"), rows)
    write_json(dest / "retrieval.json", summary)
    print(dest, json.dumps(summary, indent=2))
    if pilot:
        print("文字特征试跑完成。仅检验流程，不参与视觉特征正式对比。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["check", "pilot", "train", "transfer"])
    parser.add_argument("--tag", default="v1")
    parser.add_argument("--a0", type=Path)
    parser.add_argument("--a1", type=Path)
    args = parser.parse_args()
    require(args.tag and Path(args.tag).name == args.tag and args.tag not in (".", ".."), "无效 tag")
    cfg = read_json(CONFIG)
    data = check(args.mode in ("train", "transfer"), cfg)
    if args.mode != "check":
        experiment(args, cfg, *data)


if __name__ == "__main__":
    main()
