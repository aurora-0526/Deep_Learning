"""Use identical QA budgets across methods and report paired retrieval differences by document."""
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
import numpy as np
from src.config import resolve_api_key
from src.eval.runner import ExperimentRunner
from src.eval.metrics import compute_metrics, evidence_recall, all_evidence_hit
from src.eval.error_analysis import classify_error
from src.selector.features import FEATURE_NAMES
from src.qa.client import QAClient
from .data import ready
from .experiment import base_dir
from .common import (CFG,PAGES,need,get_doc,read_json,read_jsonl,freeze,save,sha,git_commit,
                     fingerprint,grouped)

METHODS = ("text","bm25","visual","a0","a1","x0","x1","full")


def ranking(base,method):
    stage = "transfer" if method in ("x0","x1") else "train"
    return base/stage/(("bm25" if method=="text" else method)+".jsonl")


def get_protocol(base, data_hash):
    need((base/"protocol.json").exists(),"请先完成正式 train 或 transfer")
    protocol = read_json(base/"protocol.json")
    need(protocol["config"]==CFG and protocol["data"]==data_hash,"训练设置或数据不匹配")
    return protocol


def balanced(qs):
    """Shuffle by document, then visit one question per doc in each round."""
    rng = random.Random(CFG["seed"])
    groups = grouped(qs)
    ids = sorted(groups)
    rng.shuffle(ids)
    for group in groups.values():
        rng.shuffle(group)
    return [groups[d][j] for j in range(max(map(len,groups.values())))
            for d in ids if j<len(groups[d])]


class Reader(ExperimentRunner):
    def select(self,method,example):
        return {"input":"text" if method=="text" else "images",
                "pages":self.current,"truncated":False}


def qa(a):
    import fcntl
    root,qs,data_hash = ready(a.name)
    base = base_dir(a)
    protocol = get_protocol(base,data_hash)
    method = a.method
    need(1<=a.limit<=500,"--limit 必须为 1 至 500，表示本方法的累计题数")
    need(0<=a.max_pages<=60,"--max-pages 取值 1~60，不过滤可用 0")
    if method=="full":
        need(a.max_pages>0,"全文组请显式给出 --max-pages 1~60，只选完整放得下的文档")
    sizes = {d:get_doc(d)["num_pages"] for d in grouped(qs)}
    order = [x for x in balanced(qs) if not a.max_pages or sizes[x.doc_id]<=a.max_pages]
    need(order,"没有符合该页数上限的文档，请检查页数分布")
    if method!="full":
        src = ranking(base,method)
        need(src.exists(),f"缺少 {src}，请先完成相应的训练或迁移")
        plans = {r["qid"]:r for r in read_jsonl(src)}
        need(set(plans)=={x.qid for x in qs},"选页结果题单不一致")
    else:
        plans = {x.qid:dict(doc_id=x.doc_id,selected_pages=list(range(1,sizes[x.doc_id]+1))) for x in order}
    target = min(len(order),a.limit)
    out = base/"qa"/("max"+str(a.max_pages))/method
    out.mkdir(parents=True,exist_ok=True)
    with (out/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rec = out/"records.jsonl"
        meta = dict(method=method,protocol=fingerprint(protocol),order=[x.qid for x in order],
                    plan=fingerprint(plans),client=sha(Path("src/qa/client.py")),
                    prompt=sha(Path("src/qa/prompts.py")),qa=CFG["qa"])
        if (out/"settings.json").exists():
            need(read_json(out/"settings.json")==meta,"请求设置已改变，请勿混合结果")
        old = read_jsonl(rec) if rec.exists() else []
        need([r["qid"] for r in old]==meta["order"][:len(old)],"已有记录顺序不匹配")
        pending = order[len(old):target]
        print(f"{method} / 可选 {len(order)} 题 / 已有 {len(old)} 题 / 本次新增 {len(pending)} 题")
        image_count = 0
        cache = {}
        checked = set()
        for x in pending:
            plan = plans[x.qid]
            need(plan["doc_id"]==x.doc_id,"问题文档不一致")
            if x.doc_id not in cache:
                cache[x.doc_id] = get_doc(x.doc_id)["pages"]
            if not plan["selected_pages"]:
                print("BM25 未命中，将只发送问题",x.qid)
            for n in plan["selected_pages"]:
                p = cache[x.doc_id][n-1]
                if method!="text":
                    image_count+=1
                    if p["image"] not in checked:
                        need(sha(Path(p["image"]))==p["sha256"],"图片变化，请重新核对")
                        checked.add(p["image"])
        print("本次计划发送图片",image_count,"张。",out,flush=True)
        if not a.paid or not pending:
            print("未调用 API。真实调用需 --paid。")
            return
        c = CFG["qa"]
        need(c["base_url"]=="https://token.matpool.com/v1" and c["model"]=="Qwen3-VL-Plus",
             "请核对接口和模型")
        client = QAClient(base_url=c["base_url"], model=c["model"], api_key=resolve_api_key(CFG),
                          max_tokens=c["max_tokens"], temperature=c["temperature"], timeout_s=c["timeout_s"],
                          max_retries=0)
        reader = Reader(PAGES,client, config=CFG)
        freeze(out/"settings.json",meta)
        with rec.open("a",encoding="utf-8") as f:
            for x in pending:
                plan = plans[x.qid]
                reader.current = plan["selected_pages"]
                row, = reader.run([x],method)
                row.update(fold=plan.get("fold"),weights_sha256=plan.get("weights_sha256"),
                           run_tag=a.tag,commit=git_commit())
                f.write(json.dumps(row,ensure_ascii=False)+"\n")
                f.flush()
                old.append(row)
                print(len(old),x.qid,"parsed",row["parsed"],flush=True)
                if not row["parsed"]:
                    print("本题解析失败，已保留原记录并暂停。请先核查再续跑。")
                    break
        save(out/"metrics.json",qa_summary(old))


def qa_summary(rows):
    m = compute_metrics(rows)
    if not m["n_unanswerable"]:
        m["correct_abstention_rate"] = None
    if not m["n_answerable"]:
        for k in ("false_abstention_rate","accuracy","answer_f1"):
            m[k] = None
    if not m["n_with_evidence_pages"] or rows[0]["method"]=="full":
        m["recall@5"] = m["all_evidence_hit@5"] = None
    m["parse_errors"] = sum(not r["parsed"] for r in rows)
    fields = ("n_total","n_answerable","n_unanswerable","accuracy","answer_f1","recall@5","all_evidence_hit@5",
              "correct_abstention_rate","false_abstention_rate","avg_tokens","p50_latency_s",
              "p95_latency_s","parse_errors")
    return {k:m[k] for k in fields}


def table(path,rows):
    if not rows:
        return
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w = csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        for row in rows:
            # Preserve raw JSONL but prevent spreadsheet software interpreting text as formulas.
            def field(x):
                if x is None:
                    return "N/A"
                if isinstance(x,str) and x.lstrip().startswith(("=", "+", "-", "@")):
                    return "'"+x
                return x
            w.writerow({k:field(x) for k,x in row.items()})


def paired(A,B,metric):
    """Question-weighted difference with whole-PDF resampling, percentile interval."""
    docs = defaultdict(list)
    for x,y in zip(A,B):
        need((x["qid"],x["doc_id"])==(y["qid"],y["doc_id"]),"题单未对齐")
        if x["is_answerable"] and x["gold_evidence"]:
            gold = x["gold_evidence"]
            docs[x["doc_id"]].append(metric(x["selected_pages"],gold)-metric(y["selected_pages"],gold))
    sums = np.array([sum(v) for v in docs.values()])
    counts = np.array([len(v) for v in docs.values()])
    draws = np.random.default_rng(42).integers(0,len(docs),size=(2000,len(docs)))
    diffs = sums[draws].sum(axis=1)/counts[draws].sum(axis=1)
    low,high = np.percentile(diffs,[2.5,97.5])
    return dict(docs=len(docs),questions=int(counts.sum()),difference=round(float(sums.sum()/counts.sum()),5),
                low95=round(float(low),5),high95=round(float(high),5))


def report(a):
    _,qs,h = ready(a.name)
    base = base_dir(a)
    get_protocol(base,h)
    out = base/"tables"
    out.mkdir(parents=True,exist_ok=True)
    results,dr,cmp = {},[],[]
    for method in ("bm25","visual","a0","a1","x0","x1"):
        path = ranking(base,method)
        if not path.exists():
            continue
        rows = read_jsonl(path)
        need([r["qid"] for r in rows]==[x.qid for x in qs],"不完整的逐题选页结果")
        results[method] = rows
        groups = defaultdict(list)
        for r in rows:
            for name in ["all","task_"+r["task"],"evidence_"+str(min(2,len(set(r["gold_evidence"]))))]:
                groups[name].append(r)
        for group, values in groups.items():
            valid = [r for r in values if r["gold_evidence"] and r["is_answerable"]]
            def avg(fn):
                return round(sum(fn(r["selected_pages"],r["gold_evidence"]) for r in valid)/len(valid),5) if valid else None
            dr.append(dict(method=method,group=group,n_total=len(values),n_scored=len(valid),
                           recall5=avg(evidence_recall),all_hit5=avg(all_evidence_hit)))
    for m,n in [("a0","a1"),("a0","bm25"),("visual","bm25"),("x0","x1"),("a0","x0"),("x0","bm25")]:
        if m in results and n in results:
            for metric in [evidence_recall,all_evidence_hit]:
                cmp.append(dict(comparison=m+" - "+n,metric=metric.__name__,**paired(results[m],results[n],metric)))
    weights = []
    for path in sorted((base/"train").glob("fold_*/*/weights.json")):
        obj = read_json(path)
        m = obj["meta"]
        weights.append(dict(fold=m["fold"],variant=m["variant"],n_train_docs=len(m["train_docs"]),
                            n_test_docs=len(m["test_docs"]),n_train_questions=m["train_questions"],
                            n_test_questions=m["test_questions"],samples=m["samples"],flip_rate=m["flip_rate"],
                            **dict(zip(FEATURE_NAMES,obj["weights"]))))
    table(out/"weights.csv",weights)
    table(out/"retrieval.csv",dr)
    table(out/"paired.csv",cmp)
    qa_rows, errors = [],[]
    for bucket in sorted((base/"qa").glob("max*")):
        by = {}
        for path in sorted(bucket.glob("*/records.jsonl")):
            rows = read_jsonl(path)
            if not rows:
                continue
            method = path.parent.name
            by[method] = {row["qid"]:row for row in rows}
            qa_rows.append(dict(budget=bucket.name,method=method,group="observed",**qa_summary(rows)))
            groups = defaultdict(list)
            for r in rows:
                groups["task_"+r["doc_type"]].append(r)
                if r["gold_evidence"] and r["is_answerable"]:
                    hit = set(r["gold_evidence"])<=set(r["selected_pages"])
                    groups["complete" if hit else "missing"].append(r)
                if not r["correct"] or not r["parsed"] or r["official_score"]<1:
                    errors.append(dict(budget=bucket.name,method=method,auto_type=classify_error(r),
                        **{k:r[k] for k in ("doc_id","qid","question","gold_answer","answer","gold_evidence",
                            "selected_pages","model_cited_pages","official_score","parsed")}))
            for g,subset in groups.items():
                qa_rows.append(dict(budget=bucket.name,method=method,group=g,**qa_summary(subset)))
        if by:
            shared = set.intersection(*(set(x) for x in by.values()))
            if shared:
                for method,values in by.items():
                    qa_rows.append(dict(budget=bucket.name,method=method,group="matched",
                                        **qa_summary([values[qid] for qid in sorted(shared)])))
    table(out/"qa.csv",qa_rows)
    table(out/"review.csv",errors)
    print("结果目录",out,"，文件", sorted(p.name for p in out.iterdir()))
