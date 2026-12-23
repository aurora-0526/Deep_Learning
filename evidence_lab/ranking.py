"""Fixed-budget retrieval. Never use answers, gold evidence or response results to rank."""
import io
import json
import os
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from src.retrieval.bm25 import BM25Index
from .common import (read, save, sha, digest, require, LDU_DIR, PROTOCOL, MM_INDEX,
                     RUN, ENCODER, pages_ok, rows, index)


def groups(qs):
    result = defaultdict(list)
    for q, x in qs.items():
        result[x['doc_id']].append([q,x['question']])
    return result


def ldu_visual(file, qs, docs):
    if PROTOCOL.exists():
        ref = read(PROTOCOL).get('source',{}).get('sha256')
        require(not ref or ref == sha(file),'向量包与 main300/v1 的 SHA256 不一致')
    result = {}
    with zipfile.ZipFile(file) as z:
        settings = json.loads(z.read('settings.json'))
        for d, questions in groups(qs).items():
            spec = dict(id=d,images=[p['sha256'] for p in docs[d]['pages']],
                        questions=questions,model=ENCODER)
            with np.load(io.BytesIO(z.read(d+'.npz')),allow_pickle=False) as data:
                require(str(data['spec'])==digest(spec) and str(data['settings'])==digest(settings),
                        f'{d} 题序、图片指纹或编码设置不匹配')
                scores = data['scores']
            require(scores.shape==(len(questions),len(spec['images'])) and np.isfinite(scores).all(),
                    f'{d} 视觉分数异常')
            for (q,_), row in zip(questions,scores):
                result[q] = row.astype(float).tolist()
    return result


def mm_visual(qs, docs, args):
    # Per-document caches can be copied from a machine with the local encoder.
    cache = RUN/'mm'/'visual_scores'
    if args.encode_mm:
        os.environ['HF_HUB_OFFLINE']='1'
        os.environ['TRANSFORMERS_OFFLINE']='1'
        from src.retrieval.visual import VisualRetriever, load_embeddings, late_interaction
        retriever=VisualRetriever(args.model,device=args.device)
    result={}
    for d, questions in groups(qs).items():
        vec = Path('data/index/colqwen')/(d+'.npz')
        path = cache/(digest(d)+'.json')
        n = docs[d]['num_pages']
        identity = digest([d,questions,n,ENCODER,[p.get('text','') for p in docs[d]['pages']]])
        if path.is_file():
            entry=read(path)
            require(entry['identity']==identity and entry['sha']==digest(entry['scores']),
                    f'{d} 视觉缓存与题单或文档不一致')
            if args.encode_mm and vec.exists():
                require(entry['vector_sha']==sha(vec),f'{d} 页向量已更换')
        elif args.encode_mm:
            print('本地重算问题向量',d,flush=True)
            with np.load(vec,allow_pickle=False) as f:
                require(str(f['doc_id'])==d, f'{d} 页向量文件不符')
            embs = load_embeddings(vec)
            require(set(embs)==set(range(1,n+1)),f'{d} 页向量不完整')
            scores={}
            for q, text in questions:
                query = retriever.encode_query(text)
                scores[q]=[float(late_interaction(query,embs[i])) for i in range(1,n+1)]
            del embs
            entry=dict(identity=identity,model=args.model,vector_sha=sha(vec),scores=scores,sha=digest(scores))
            save(path,entry)
        else:
            continue
        for q,_ in questions:
            s=entry['scores'][q]
            require(len(s)==n and np.isfinite(s).all(),'MM 视觉分数异常')
            result[q]=s
    return result


def validate(r,x):
    require(r['doc_id']==x['doc_id'] and set(r['gold_evidence'])==set(x['evidence_pages'])
            and pages_ok(r['selected_pages'],x['doc_pages']),f"旧结果文档或标注不一致 {x['qid']}")


def ranks(ds,qs,docs,old,args,notes):
    idx_file = LDU_DIR/'bm25.json' if ds=='ldu' else MM_INDEX
    if idx_file.exists():
        if ds=='ldu' and (LDU_DIR/'ready.json').exists():
            require(sha(idx_file)==read(LDU_DIR/'ready.json')['index'],'BM25 索引已变更')
        idx=BM25Index.load(idx_file)
        notes.append('BM25 索引 '+str(idx_file)+' '+sha(idx_file))
    else:
        ids = [(d,p) for d,doc in docs.items() for p in doc['pages']]
        idx=BM25Index([p.get('text','') for _,p in ids],[f"{d}::p{p['page']}" for d,p in ids])
        notes.append('缺少旧索引，已按当前文档页文本在内存重建 BM25。旧选页不一致时不复用。')
    expected = {f"{d}::p{p['page']}" for d,doc in docs.items() for p in doc['pages']}
    require(expected.issubset(set(idx.ids)) and len(set(idx.ids))==len(idx.ids),'BM25 页码不完整或重复')
    if len(expected)!=len(idx.ids):
        notes.append('BM25 IDF 来自更大索引，检索时仅保留本篇文档。')
    vs,previous={},{}
    if ds=='ldu':
        file = Path(args.vectors).expanduser() if args.vectors else Path.home()/'Downloads/main300_vectors.zip'
        if args.vectors or file.is_file():
            vs=ldu_visual(file,qs,docs)
            notes.append('LDU 完整视觉分数包 SHA256 '+sha(file))
        for name in ['visual','bm25']:
            src = PROTOCOL.parent/'train'/(name+'.jsonl')
            if src.exists():
                previous[name]=index(rows(src))
                require(set(previous[name])==set(qs),f'{src} 题单不一致')
        if not vs:
            notes.append('未见 main300_vectors.zip，优先复用 v1/train/visual.jsonl 的前五页。')
    else:
        vs=mm_visual(qs,docs,args)
    diff=defaultdict(int)
    result={}
    for q,x in qs.items():
        n,d=x['doc_pages'],x['doc_id']
        raw=idx.scores(x['question'])
        b=[float(raw.get(f'{d}::p{p}',0.)) for p in range(1,n+1)]
        require(np.isfinite(b).all(),'BM25 分数异常')
        def ranking(scores,positive):
            ids=sorted((i for i,s in enumerate(scores,1) if not positive or s>0),
                       key=lambda p:(-scores[p-1],p))
            return dict(pages=ids,scores=[scores[i-1] for i in ids],complete=True)
        result[q]={'bm25':ranking(b,True)}
        if q in vs:
            result[q]['visual']=ranking(vs[q],False)
        for name in ('visual','bm25'):
            r=previous.get(name,{}).get(q) or old.get((name,q))
            if r is None:
                continue
            validate(r,x)
            ps=r['selected_pages']
            if name=='visual':
                require(len(ps)==min(5,n),f'历史视觉检索并非固定 Top-5 {q}')
            if name in result[q]:
                if result[q][name]['pages'][:5]!=ps:
                    diff[name]+=1
            elif name=='visual':
                result[q][name]=dict(pages=ps,scores=None,complete=len(ps)==n)
    for name,k in diff.items():
        notes.append(f'{name} 有 {k} 题与旧 Top-5 不同，使用新排序，旧问答仅在实际有序输入一致时计入。')
    return result
