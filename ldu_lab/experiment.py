"""Fit only on annotations from training PDFs. Keep joint corpus IDF as in the project."""
import numpy as np
from src.data.modality import modality_id
from src.eval.metrics import evidence_recall, all_evidence_hit
from src.eval.runner import bm25_page_scores
from src.retrieval.bm25 import BM25Index
from src.retrieval.textvec import build_text_vectors
from src.selector.counterfactual import PageContext, build_dataset, label_flip_report
from src.selector.features import FEATURE_NAMES
from src.selector.infer import EvidenceSelector
from src.selector.train import train, split_xy, save_weights, load_weights
from .bridge import vectors
from .common import (CFG, RUNS, need, get_doc, grouped, read_json, sha, save, lines, git_commit,
                     fingerprint, freeze, key)
from .data import ready


def split_docs(ids, seed):
    ids = sorted(set(ids))
    need(len(ids) >= 5, "五折至少需要 5 篇文档")
    shuffled = np.random.default_rng(seed).permutation(ids).tolist()
    return [sorted(shuffled[i::5]) for i in range(5)]


def fit(contexts, cfg, variant, path, metadata):
    s = cfg["selector"]
    data = build_dataset(contexts, sizes=s["sizes"], n_s_per_size=s["n_s_per_size"],
                         top_k_related=s["top_k_related"], redundant_sim=s["redundant_sim"],
                         candidate_k=cfg["retrieval"]["candidate_k"],
                         use_counterfactual=(variant == "a0"), seed=cfg["seed"])
    samples = data["samples"]
    need(samples, "训练折无可用证据标注")
    w = train(*split_xy(samples), lr=s["lr"], epochs=s["epochs"], l2=s["l2"],
              bce_weight=s["bce_weight"], pairwise_weight=s["pairwise_weight"], verbose=False)
    need(np.isfinite(w).all(), "权重存在非有限值")
    save_weights(path, w, meta={**metadata, "variant": variant, **data["stats"],
                                **label_flip_report(samples)})
    return w


def validate_weights(path):
    need(read_json(path).get("feature_names") == list(FEATURE_NAMES), "权重特征顺序不一致")
    w = load_weights(path)
    need(w.shape == (len(FEATURE_NAMES),) and np.isfinite(w).all(), "权重格式错误")
    return w


def score(rows, k):
    valid = [r for r in rows if r["is_answerable"] and r["gold_evidence"]]
    need(valid, "没有可评估的证据页")
    def mean(fn):
        return round(float(np.mean([fn(r["selected_pages"], r["gold_evidence"]) for r in valid])), 5)
    return {"n_total": len(rows), "n_scored": len(valid), f"recall@{k}": mean(evidence_recall),
            f"all_evidence_hit@{k}": mean(all_evidence_hit)}


def base_dir(a):
    return RUNS / key(a.name) / key(a.tag)


def experiment(a):
    root,qs,data_hash = ready(a.name)
    is_pilot = a.cmd=="pilot"
    is_transfer = a.cmd=="transfer"
    base = base_dir(a)
    folder = base/a.cmd
    if is_pilot:
        pooled, visual, source = {}, {}, {"source":"text only"}
    else:
        pooled,visual,source = vectors(a,qs)
    folds = split_docs(grouped(qs), CFG["seed"])
    signature = dict(data=data_hash,config=CFG,folds=folds,source=source)
    freeze(base/("pilot_protocol.json" if is_pilot else "protocol.json"),signature)
    sources = {}
    if is_transfer:
        sources["x0"] = a.a0
        if a.a1:
            sources["x1"] = a.a1
        for path in sources.values():
            validate_weights(path)
    freeze(folder/"manifest.json",dict(protocol=fingerprint(signature),
           sources={k:sha(p) for k,p in sources.items()},commit=git_commit(),numpy=np.__version__))
    index = BM25Index.load(root/"bm25.json")
    contexts = {}
    selected = {}
    def add(method,x,pages,fold=None,weights=None):
        selected.setdefault(method, {})[x.qid] = dict(qid=x.qid,doc_id=x.doc_id,
            task=x.doc_type,fold=fold,weights_sha256=weights,is_answerable=x.is_answerable,
            gold_evidence=x.evidence_pages,selected_pages=pages)
    k = CFG["retrieval"]["top_k"]
    args = dict(candidate_k=CFG["retrieval"]["candidate_k"], budget=CFG["selector"]["budget"],
                iterative=CFG["selector"]["iterative"])
    need(k==args["budget"],"Top-k 与预算不一致")
    for d,group in grouped(qs).items():
        doc = get_doc(d)
        if is_pilot:
            pooled[d] = build_text_vectors({p["page"]:p["text"] for p in doc["pages"]})
        mods = {p["page"]:modality_id(p["modality"]) for p in doc["pages"]}
        for x in group:
            sc = bm25_page_scores(index,d,x.question)
            contexts[x.qid] = PageContext(x.qid,x.question,x.is_answerable,doc["num_pages"],
                                          x.evidence_pages,sc,pooled[d],mods)
            if not is_transfer:
                add("bm25",x,sorted(sc,key=lambda p:-sc[p])[:k])
                if not is_pilot:
                    add("visual",x,visual[x.qid][:k])
    for i,held in enumerate(folds,1):
        train_ctx = [contexts[x.qid] for x in qs if x.doc_id not in held]
        test = [x for x in qs if x.doc_id in held]
        details = dict(fold=i,train_docs=sorted(set(grouped(qs))-set(held)),test_docs=held,
                       train_questions=len(train_ctx),test_questions=len(test))
        print(a.cmd, f"{i}/5", "留出题数",len(test), flush=True)
        for method in (sources.keys() if is_transfer else ["a0","a1"]):
            if is_transfer:
                path = sources[method]
                w = validate_weights(path)
                freeze(folder/(method+".json"),read_json(path))
            else:
                path = folder/f"fold_{i}"/method/"weights.json"
                w = fit(train_ctx, CFG, method, path, details)
            selector = EvidenceSelector(weights=w,**args)
            weight_sha = sha(path)
            for x in test:
                c = contexts[x.qid]
                blind = PageContext(x.qid,x.question,True,c.n_pages,[],c.page_scores,c.page_vectors,c.modalities)
                add(method,x,selector.select(blind),i,weight_sha)
    summary = {}
    for method,results in selected.items():
        rows = [results[x.qid] for x in qs]
        summary[method] = score(rows,k)
        lines(folder/(method+".jsonl"),rows)
    save(folder/"retrieval.json",summary)
    print(folder,summary)
    if is_pilot:
        print("文字特征试跑，仅作验证。不要并入视觉实验。")
