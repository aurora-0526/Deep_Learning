"""LongDocURL main300 自适应基线与选择器。放到原项目根目录，保留旧文件和旧实验。
python -u adaptive_lab.py fit --vectors "$HOME/Downloads/main300_vectors.zip"
python -u adaptive_lab.py plan
python -u adaptive_lab.py run all --limit 32
python -u adaptive_lab.py run selectors --scope all --limit 300
python -u adaptive_lab.py report
只有 run 显式加 --paid 才调用 API。热启动复用原 JPEG 1600 q85 同题、同模态、同页序请求。
fit 重训独立的 B5/A1/A0。A0 与 A1 共享训练行，仅 A0 对高相似度标注页改标签。
检索用训练折分数分布校准，目标均值约五页。第20名是分数参照，不限制候选数量。
选择器用全部正匹配 BM25 页重排，逐题共用 BM25 自适应预算。十页是上限。
"""
import argparse
import fcntl
import io
import zipfile
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import numpy as np
import auto_pages as ap
import jpeg_qa as jpg
import matched_qa as mq
from ldu_lab.common import CFG, need, sha, read_json, freeze, grouped, get_doc, save, lines
from ldu_lab.bridge import vectors
from ldu_lab.eval import paired
from src.eval.runner import bm25_page_scores
from src.retrieval.bm25 import BM25Index
from src.eval.metrics import compute_metrics, evidence_recall, all_evidence_hit
from src.data.modality import modality_id
from src.selector.counterfactual import PageContext, build_samples_for_question, label_flip_report
from src.selector.features import FEATURE_NAMES
from src.selector.infer import EvidenceSelector
from src.selector.train import split_xy, train

OLD = Path("runs/jpeg_qa/main300/v1_auto1_edge1600_q85")
PREV = Path("runs/adaptive_qa/main300/a1_edge1600_q85")
NEW = Path("runs/adaptive_lab/main300/v2_edge1600_q85")
BM, VIS = "bm25_adaptive", "visual_adaptive"
BASE = (VIS, BM, "text")
LEARN = ("b5", "a1", "a0")
SELECT = (BM,) + LEARN
RAG = BASE + LEARN
SHORT = ("full",) + RAG


def rel(scores):
    # 缺席第 20 位时以 0 补参照值，不加入无匹配页面。
    vals = list(scores[:20])
    need(vals and np.isfinite(vals).all(), "缺少有效相关度分数")
    return ap.ratios(vals + [0.] * (20 - len(vals)))


def budget(rank, ratio, threshold):
    if ratio is None:
        # 极小分差时保留并列页至上限，不退回固定 5 页。
        return min(len(rank), 10)
    return min(len(rank), max(1, sum(r > threshold for r in ratio)))


def load_pages(root, qs, file, protocol):
    pooled, vrank, source = vectors(SimpleNamespace(name="main300",vectors=file), qs)
    need(source == protocol["source"], "请使用原 v1 向量包")
    idx = BM25Index.load(root/"bm25.json")
    ranks = {VIS:vrank, BM:{}}
    ratios = {VIS:{}, BM:{}}
    ctx = {}
    with zipfile.ZipFile(file) as z:
        for d, group in grouped(qs).items():
            doc = get_doc(d)
            mod = {p["page"]:modality_id(p.get("modality")) for p in doc["pages"]}
            with np.load(io.BytesIO(z.read(d+".npz")), allow_pickle=False) as f:
                raw = f["scores"]
            for x, scores in zip(group, raw):
                q = x.qid
                ratios[VIS][q] = rel([float(scores[p-1]) for p in vrank[q][:20]])
                sc = bm25_page_scores(idx,d,x.question)
                rank = sorted((p for p in sc if sc[p] > 0), key=lambda p:(-sc[p],p))
                need(rank, f"{q} 无正匹配 BM25 页，请核对索引，未发送请求")
                ranks[BM][q] = rank
                ratios[BM][q] = rel([sc[p] for p in rank[:20]])
                # 推理上下文始终不含证据标注。仅训练函数为训练题追加标注。
                ctx[q] = PageContext(q, x.question, True, doc["num_pages"], [], sc, pooled[d], mod)
    return ctx, ranks, ratios


def samples_for(training, ctx, quota, fold):
    from dataclasses import replace
    s = CFG["selector"]
    rng = np.random.default_rng(CFG["seed"] + fold)
    data = {m:[] for m in LEARN}
    flips = 0
    for x in training:
        if not x.is_answerable or not x.evidence_pages:
            continue
        q = x.qid
        c = replace(ctx[q], gold=list(x.evidence_pages))
        n = len(c.page_scores)
        available = [k for k in s["sizes"] if k < min(quota[q], n+1)]
        need(0 in available, "需要空集合训练样本")
        # 常规采样一次，A1 与 A0 的 (问题, 已选集合, 候选) 严格相同。
        rows = build_samples_for_question(c, sizes=available, n_s_per_size=s["n_s_per_size"],
                top_k_related=quota[q], candidate_k=n, use_counterfactual=False, rng=rng)
        seen = set()
        for r in rows:
            if r["c"] not in c.page_scores:
                continue
            f = r["features"]
            if not r["S"] and r["c"] not in seen:
                # B5 用常规证据页监督，每个 (q,c) 一次，只用相关度和页位置。
                seen.add(r["c"])
                data["b5"].append(dict(r,features=[f[0],0.,0.,0.,f[4]]))
            data["a1"].append(r)
            flip = bool(r["y"] and r["S"] and f[1] >= s["redundant_sim"])
            flips += int(flip)
            data["a0"].append(dict(r,y=0,neg_type="Neg-Redundant") if flip else r)
    return data, flips


def fit_model(rows, method, fold, training, held, flips):
    s = CFG["selector"]
    need(rows and any(r["y"] for r in rows), f"{method} 训练折缺少正样本")
    opts = {k:s[k] for k in ("lr","epochs","l2","bce_weight","pairwise_weight")}
    w = train(*split_xy(rows), **opts, verbose=False)
    need(np.isfinite(w).all(), "训练失败，权重非有限")
    if method=="b5":
        need(np.all(w[1:4]==0) and all(not r["S"] for r in rows), "B5 存在集合特征")
    stats = dict(fold=fold,method=method,train_q=len(training),samples=len(rows),
                 positives=sum(r["y"] for r in rows),changed_rows=flips if method=="a0" else 0,
                 **label_flip_report(rows))
    obj = dict(feature_names=FEATURE_NAMES, weights=w.tolist(), meta=dict(**stats,options=opts,
        train_docs=sorted({x.doc_id for x in training}),test_docs=sorted(held)))
    return w, obj, stats


def fit(a, order, short, params, source):
    root, qs, digest = mq.ready("main300")
    protocol = mq.get_protocol(mq.BASE,digest)
    folds = protocol["folds"]
    docs = [d for held in folds for d in held]
    need(len(folds)==5 and len(docs)==len(set(docs)) and set(docs)=={x.doc_id for x in qs},
         "五折文档划分不完整")
    need(FEATURE_NAMES == ["sim_qc","max_sim_cS","mean_sim_cS","modality_gap","page_pos"],
         "特征顺序有变")
    print("读取本地 BM25 索引与已有视觉向量，按 PDF 五折离线训练。", flush=True)
    ctx, ranks, ratios = load_pages(root,qs,a.vectors,protocol)
    plans = {m:{} for m in RAG}
    plans["full"] = {x.qid:list(range(1,ctx[x.qid].n_pages+1)) for x in short}
    thresholds, stats, audit, weights = [], [], [], {}
    for fold,held in enumerate(folds,1):
        tr = [x for x in qs if x.doc_id not in held]
        te = [x for x in qs if x.doc_id in held]
        quota = {}
        for m in (BM,VIS):
            # 每折连训练题的预算也只用本折训练文档校准，避免间接使用留出折。
            t = ap.calibrate([ratios[m][x.qid] for x in tr])
            sizes = {q:budget(rank,ratios[m][q],t) for q,rank in ranks[m].items()}
            if m==BM:
                quota = sizes
            thresholds.append(dict(fold=fold,method=m,threshold=t,train_n=len(tr),test_n=len(te),
                train_mean=mean(sizes[x.qid] for x in tr),test_mean=mean(sizes[x.qid] for x in te),
                flat_test=sum(ratios[m][x.qid] is None for x in te)))
            for x in te:
                q = x.qid
                plans[m][q] = ranks[m][q][:sizes[q]]
        data, flips = samples_for(tr,ctx,quota,fold)
        print("fold",fold,"训练/留出题数",len(tr),len(te),"A0 改标签行数",flips,flush=True)
        for m in LEARN:
            w, obj, row = fit_model(data[m],m,fold,tr,held,flips)
            stats.append(row)
            weights[f"fold_{fold}/{m}/weights.json"] = obj
            for x in te:
                q = x.qid
                need(not ctx[q].gold, "推理上下文含标注")
                # 仅正匹配页进入重排。数量随问题变化，最终页数逐题对齐 BM25。
                model = EvidenceSelector(weights=w,budget=quota[q],candidate_k=len(ranks[BM][q]),
                                         iterative=m!="b5")
                ps = model.select(ctx[q])
                need(len(ps)==len(set(ps))==quota[q] and set(ps)<=set(ranks[BM][q]),"选页预算或候选异常")
                plans[m][q] = ps
        for x in te:
            q = x.qid
            plans["text"][q] = plans[source][q]
            audit.append(dict(qid=q,doc_id=x.doc_id,fold=fold,candidates=len(ranks[BM][q]),
                              **{m:len(plans[m][q]) for m in RAG}))
    need(all(len(plans[m])==len(order) for m in RAG),"五折选页不完整")
    record = dict(params=params,text_source=source,plans=plans,weights=weights,thresholds=thresholds,
                  training=stats,audit=audit)
    freeze(NEW/"plan.json",record)
    export(record,order)
    return record


def export(record,order):
    for path,obj in record["weights"].items():
        need(path in {f"fold_{i}/{m}/weights.json" for i in range(1,6) for m in LEARN},"权重路径异常")
        freeze(NEW/path,obj)
    for name in ["training","thresholds","audit"]:
        mq.table(NEW/(name+".csv"),record[name])
    groups = {}
    for m in RAG:
        groups[m] = [dict(qid=x.qid,doc_id=x.doc_id,is_answerable=x.is_answerable,
                          gold_evidence=x.evidence_pages,selected_pages=record["plans"][m][x.qid]) for x in order]
        lines(NEW/(m+".jsonl"),groups[m])
    contrasts = []
    for i,j in [("b5",BM),("a1","b5"),("a0","a1"),("a0",BM),(VIS,BM)]:
        a,b = groups[i],groups[j]
        for fn in [evidence_recall, all_evidence_hit]:
            contrasts.append(dict(comparison=i+" - "+j,metric=fn.__name__,
                changed_sets=sum(set(u["selected_pages"])!=set(v["selected_pages"]) for u,v in zip(a,b)),
                **paired(a,b,fn)))
    mq.table(NEW/"contrasts.csv",contrasts)


def setup(a):
    short, order, old, _ = mq.setup()
    conf = dict(plan=sha(mq.OUT/"plan.json"),script=sha(Path(jpg.__file__)),
                edge=1600,quality=85,subsampling=2,pillow=jpg.PIL_VERSION,jpeg=jpg.features.version("jpg"))
    need(read_json(OLD/"settings.json")==conf,"JPEG 条件不一致")
    params = dict(source=conf,script=sha(Path(__file__)),auto=sha(Path(ap.__file__)),
                  index=sha(Path("data/ldu_lab/sets/main300/bm25.json")))
    NEW.mkdir(parents=True,exist_ok=True)
    sources = [(OLD,old)]
    prev_text = VIS
    if (PREV/"inputs.json").exists():
        prev = read_json(PREV/"inputs.json")
        previous = read_json(PREV/"plan.json")["params"]
        need(previous["source"]==conf and previous["index"]==params["index"],"上一版输入条件不匹配")
        prev_text = prev["text_source"]
        p = prev["baselines"]
        sources.append((PREV,dict(p,text=p[prev_text])))
    path = NEW/"plan.json"
    source = a.text_source+"_adaptive" if a.text_source else None
    if path.exists():
        record = read_json(path)
        need(record["params"]==params and (not source or source==record["text_source"]),"冻结方案或文本配置变化")
        if a.action=="fit":
            export(record,order)
            print("已有冻结的五折结果，复用权重与选页记录。")
    else:
        need(a.action=="fit","请先执行 python -u adaptive_lab.py fit")
        record = fit(a,order,short,params,source or prev_text)
    plans = record["plans"]
    freeze(NEW/"plan_check.json",dict(digest=sha(path)))
    print("文本组选页来源",record["text_source"],"。B5、A1、A0 逐题共用 BM25 自适应页数。")
    byid = {x.qid:x for x in order}
    for x in order:
        q = x.qid
        lens = {len(plans[m][q]) for m in SELECT}
        need(len(lens)==1 and 1<=next(iter(lens))<=10,"逐题页数校验失败")
        need(plans["text"][q]==plans[record["text_source"]][q],"文本页码不一致")
    print("视觉组相对旧 Adaptive 变化的题数",sum(plans[VIS][x.qid]!=old["adaptive"][x.qid] for x in order))
    cache = {}
    for directory, mapping in sources+[(NEW,plans)]:
        for file in sorted((directory/"calls").glob("*.json")):
            item = read_json(file)
            r = item["row"]
            x = byid[r["qid"]]
            m = r["method"]
            ps = mapping[m][x.qid]
            need(item["condition"]==directory.name and r["question"]==x.question
                 and r["doc_id"]==x.doc_id and r["selected_pages"]==ps
                 and r["input_mode"]==mq.fmt(m) and not r["truncated"]
                 and r["qa_model"]==CFG["qa"]["model"] and mq.signature(x,m,ps)==file.stem,
                 f"缓存或输入不匹配 {file}")
            if file.stem not in cache or not cache[file.stem]["row"]["parsed"]:
                cache[file.stem] = item
    return short, order, plans, cache


def coverage(seq, method, plans):
    lengths = [len(plans[method][x.qid]) for x in seq]
    data = dict(n=len(seq), pages=sum(lengths), avg_pages=round(mean(lengths),4),
                min_pages=min(lengths), max_pages=max(lengths))
    valid = [x for x in seq if x.is_answerable and x.evidence_pages]
    def score(fn):
        if method != "full" and valid:
            return round(mean(fn(plans[method][x.qid], x.evidence_pages) for x in valid),6)
    return dict(**data, recall=score(evidence_recall), all_hit=score(all_evidence_hit))


def report(short, order, plans, cache, verbose):
    offline, summary, details = [], [], []
    for group, seq, methods in (("short",short,SHORT), ("all",order,RAG),
                                ("short_base",short,("full",)+BASE), ("base",order,BASE),
                                ("selectors",order,SELECT)):

        paired = []
        records = {m:[] for m in methods}
        for x in seq:
            keys = {m:mq.signature(x,m,plans[m][x.qid]) for m in methods}
            if not all(k in cache and cache[k]["row"]["parsed"] for k in keys.values()):
                continue
            paired.append(x)
            for m,k in keys.items():
                item = cache[k]
                r = item["row"]
                records[m].append(r)
                details.append(dict(group=group, method=m, qid=x.qid, doc_id=x.doc_id, key=k,
                                    source=item["condition"], original_method=r["method"],
                                    pages=r["selected_pages"], answer=r["answer"], score=r["official_score"],
                                    abstain=r["abstain"], cited=r["model_cited_pages"],
                                    tokens_in=r["tokens_in"], tokens_out=r["tokens_out"], latency_s=r["latency_s"]))
        for m in methods:
            row = dict(group=group, method=m, **coverage(seq,m,plans))
            if group in ("short","all"):
                offline.append(row)
            if verbose and group=="all":
                print(row)
            if paired:
                metrics = compute_metrics(records[m])
                summary.append(dict(group=group, method=m, docs=len({x.doc_id for x in paired}),
                                    **coverage(paired,m,plans), avg_score=metrics["accuracy"],
                                    project_f1=metrics["answer_f1"], abstain_rate=metrics["false_abstention_rate"],
                                    avg_tokens=metrics["avg_tokens"], p50_s=metrics["p50_latency_s"],
                                    p95_s=metrics["p95_latency_s"]))
        print(group, "各方法均解析成功", len(paired), "/", len(seq))
    mq.table(NEW/"coverage.csv", offline)
    mq.table(NEW/"summary.csv", summary)
    mq.table(NEW/"matched.csv", details)
    print("结果目录", NEW, "。各组有重叠。共用结果的 Token 和耗时按原调用记录统计。")


def run(a):
    short, order, plans, cache = setup(a)
    if a.action=="plan":
        print("短文档同题组剩余量")
        mq.preview(short,SHORT,plans,cache)
        print("完整检索组剩余量，包含短文档检索结果，勿相加")
        mq.preview(order,RAG,plans,cache)
    if a.action=="run":
        seq, methods = (short,SHORT) if a.scope=="short" else (order,RAG)
        need(a.method!="full" or a.scope=="short","全文仅限短文档组")
        modes = {"all":methods,"selectors":SELECT,"base":tuple(m for m in methods if m not in LEARN)}
        todo = mq.preview(seq[:a.limit],modes.get(a.method,(a.method,)),plans,cache)
        if todo and a.paid:
            for folder in (OLD,PREV):
                pending = folder/"pending.json"
                need(not pending.exists() or read_json(pending)["key"] in cache,
                     "旧 JPEG 实验有未确认请求，暂停新付费调用。请先核对旧记录。")
            jpg.issue(a, NEW, jpg.JpegPages(NEW,1600), todo, cache)
        else:
            print("没有发出请求。")
    report(short,order,plans,cache,a.action in ("fit","plan"))
    if a.action!="run":
        print("未调用 API。")


def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action",choices=["fit","plan","report","run"])
    p.add_argument("method",nargs="?",choices=SHORT+("all","base","selectors"),default="all")
    p.add_argument("--vectors",type=Path,default=Path.home()/"Downloads"/"main300_vectors.zip")
    p.add_argument("--text-source",choices=["visual","bm25"],help="首次 fit 冻结，默认继承已有设置或使用 visual")
    p.add_argument("--limit",type=int,default=1,help="每方法累计目标，默认 1")
    p.add_argument("--scope",choices=["short","all"],default="short")
    p.add_argument("--paid",action="store_true",help="真实发送问题和材料，产生费用")
    p.add_argument("--bill-checked",action="store_true",help="已核对原 PNG 账单")
    p.add_argument("--retry-after-check",action="store_true",help="核对后接受未决请求重发可能产生的额外费用")
    a = p.parse_args()
    need(1<=a.limit<=300 and (not a.paid or a.action=="run"),"检查 --limit 与 --paid")
    with (mq.OUT/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(a)


if __name__ == "__main__":
    main()
