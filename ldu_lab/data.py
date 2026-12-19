"""Freeze question lists, fetch a public archive and reuse rendered PDF pages."""
from collections import Counter
import random
import shutil
import subprocess
import tarfile
from pathlib import Path

from src.data.dataset import stats
from src.data.longdocurl import load_longdocurl
from src.data.render import render_pdf
from src.data.subset import document_subset
from src.retrieval.bm25 import BM25Index
from .common import (CACHE, CFG, LABEL, PAGES, PDF, PDF_SHA, RAW, fingerprint, get_doc,
                     grouped, key, lines, load, need, read_json, read_jsonl, save, sha)


def plan(a):
    name = key(a.name)
    root = CACHE / "sets" / name
    need(not root.exists(), f"题单 {name} 已冻结。查看用 python -m ldu_lab info {name}，重抽请另命名。")
    seed = CFG["seed"]
    raw = RAW / LABEL
    if a.reuse:
        src = RAW / "subset"
        report = read_json(src / "report.json")
        seed = report["seed"]
        rows = read_jsonl(src / "examples.jsonl")
        need(len(rows)==report["selected_questions"] and {r["doc_id"] for r in rows}==set(report["doc_ids"]),
             "旧题单不完整")
        from src.data.dataset import row_to_example
        qs = [row_to_example(row, i) for i,row in enumerate(rows)]
        mode = "reuse"
    else:
        need(raw.is_file(), f"扩样需原始标注，请把 {LABEL} 放在 {RAW}。已有子集可先用 --reuse。")
        allq = load_longdocurl(raw)
        if a.docs is not None:
            need(5 <= a.docs <= len(grouped(allq)), "文档数应至少 5 且不超过可用篇数")
            qs = document_subset(allq, a.docs, seed=seed)["examples"]
            mode = "whole_docs"
        else:
            n = a.questions
            need(5 <= n <= min(500, len(allq)), "精确题数应在 5 到 500 之间，且不超过可用题数")
            # Use nested prefixes of the original seeded document sampler.
            lo, hi = 5, len(grouped(allq))
            while lo < hi:
                mid = (lo + hi)//2
                if len(document_subset(allq, mid, seed=seed)["examples"]) >= n:
                    hi = mid
                else:
                    lo = mid+1
            qs = document_subset(allq, lo, seed=seed)["examples"]
            # At least one question per PDF, distribute the remaining cap using seeded sampling.
            rng = random.Random(seed)
            groups = grouped(qs)
            keep = [rng.choice(g) for g in groups.values()]
            must = {id(x) for x in keep}
            rest = [x for x in qs if id(x) not in must]
            keep += rng.sample(rest, n-len(keep))
            selected = {id(x) for x in keep}
            qs = [x for x in qs if id(x) in selected]
            mode = "exact_questions"
    need(len(qs) <= 500, f"共 {len(qs)} 题，超过上限，请改用 --questions 500 或减少篇数。")
    docs = grouped(qs)
    need(len(docs)>=5 and all(d.isdigit() for d in docs), "需至少 5 篇且 doc_no 为数字")
    need(len({x.qid for x in qs})==len(qs), "qid 重复，请核对原标注，暂未写出")
    counts = [len(g) for g in docs.values()]
    sizes = {}
    if raw.exists():
        for r in read_jsonl(raw):
            d = str(r.get("doc_no"))
            if d in docs and r.get("total_pages"):
                sizes[d] = int(r["total_pages"])
    details = {**stats(qs), "mode":mode, "seed":seed, "task_questions":dict(Counter(x.doc_type for x in qs)),
               "questions_per_doc":[min(counts), max(counts)], "estimated_pages":sum(sizes.values())
               if len(sizes)==len(docs) else None, "doc_ids":sorted(docs),
               "source_sha256":sha(RAW/"subset/examples.jsonl" if a.reuse else raw)}
    lines(root/"examples.jsonl", [x.to_dict() for x in qs])
    save(root/"report.json", {**details,"sha256":sha(root/"examples.jsonl")})
    info(a)


def info(a):
    root, qs, meta = load(a.name)
    print(root/"report.json")
    print(f"文档 {meta['documents']} 篇，问题 {len(qs)} 道，预计总页数 {meta['estimated_pages']}，seed {meta['seed']}")
    print("按题分布",meta["task_questions"],"每篇最少/最多题数",meta["questions_per_doc"])
    print("可回答",meta["answerable"],"不可回答",meta["unanswerable"],"跨页",meta["multi_page_evidence"])
    if not meta["unanswerable"]:
        print("正确拒答率 N/A（无不可回答题）")


def download(folder, filename, digest):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / filename
    if not path.exists():
        part = folder/(filename+".part")
        for host in ("hf-mirror.com", "huggingface.co"):
            print("从",host,"下载，断线后可重新运行",flush=True)
            command = ["curl","-q","-fL","--proto","=https","--connect-timeout","12",
                       "--speed-limit","512","--speed-time","60","-C","-","-o",str(part),
                       f"https://{host}/datasets/dengchao/LongDocURL/resolve/main/{filename}"]
            if subprocess.run(command).returncode==0:
                need(sha(part)==digest, f"{part} 校验失败，请核验来源和完整性，保留了临时文件")
                part.replace(path)
                return path
        raise ValueError(f"下载未完成。可重新执行，或把官方文件手动放到 {path}")
    print("校验本地 PDF 包…",flush=True)
    need(sha(path)==digest, f"{path} 与官方 SHA-256 不符，请先核验，未覆盖")
    return path


def extract(archive, docs):
    folder = CACHE/"pdfs"
    folder.mkdir(parents=True, exist_ok=True)
    missing = {d for d in docs if not (folder/(d+".pdf")).is_file()}
    if missing:
        with tarfile.open(archive, "r|gz") as tar:
            for entry in tar:
                leaf = Path(entry.name)
                if not entry.isfile() or leaf.suffix.lower()!=".pdf" or leaf.stem not in missing:
                    continue
                dest = folder/(leaf.stem+".pdf")
                tmp = dest.with_suffix(".part")
                with tar.extractfile(entry) as f, tmp.open("wb") as g:
                    shutil.copyfileobj(f,g)
                need(tmp.stat().st_size==entry.size, "PDF 不完整")
                tmp.replace(dest)
                missing.remove(leaf.stem)
                if not missing:
                    break
    need(not missing, f"压缩包缺少 {sorted(missing)}")


def prepare(a):
    root, qs, meta = load(a.name)
    docs = grouped(qs)
    archive = download(RAW, PDF, PDF_SHA)
    extract(archive,docs)
    texts, ids, hashes = [], [], {}
    for i,(d,g) in enumerate(docs.items(),1):
        print(f"[{i}/{len(docs)}] {d}",flush=True)
        pdf = CACHE/"pdfs"/(d+".pdf")
        dest = PAGES/"docs"/(d+".json")
        if dest.is_file():
            m = get_doc(d)
            need(m["pdf_sha256"]==sha(pdf) and m["dpi"]==CFG["data"]["render_dpi"],"缓存与 PDF 不匹配")
            for p in m["pages"]:
                need(sha(Path(p["image"]))==p["sha256"],f"{p['image']} 已变化")
        else:
            m = render_pdf(pdf,PAGES,dpi=CFG["data"]["render_dpi"],overwrite=True)
            m["pdf_sha256"] = sha(pdf)
            for p in m["pages"]:
                p["sha256"] = sha(Path(p["image"]))
            save(dest,m)
        need(m["num_pages"]>0 and all(1<=n<=m["num_pages"] for x in g for n in x.evidence_pages),
             f"PDF {d} 页码异常，请核对原标注及实际页数")
        hashes[d] = sha(dest)
        for p in m["pages"]:
            ids.append(f"{d}::p{p['page']}")
            texts.append(p["text"])
    r = CFG["retrieval"]
    BM25Index(texts, ids, k1=r["bm25_k1"], b=r["bm25_b"]).save(root/"bm25.json")
    lengths = {d:get_doc(d)["num_pages"] for d in docs}
    save(root/"ready.json",dict(subset=meta["sha256"],doc_hashes=hashes,index=sha(root/"bm25.json"),
                               lengths=lengths))
    for cap in (20,40,60):
        print(f"全文上限 {cap} 页时可完整输入",sum(len(g) for d,g in docs.items() if lengths[d]<=cap),"题")
    print("准备完成，总页数",len(ids),"空文本页",sum(not t.strip() for t in texts))


def ready(name):
    root, qs, meta = load(name)
    status = root/"ready.json"
    need(status.exists(), f"请先运行 prepare {name}")
    m = read_json(status)
    need(m["subset"]==meta["sha256"] and m["index"]==sha(root/"bm25.json"),"索引与题单不一致")
    for d in meta["doc_ids"]:
        need(m["doc_hashes"][d]==sha(PAGES/"docs"/(d+".json")),f"页面元数据发生变化 {d}")
    return root, qs, fingerprint(m)
