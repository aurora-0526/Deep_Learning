"""LongDocURL main300 v1：免人工标注的换页实验及 Visual 自适应页数分析。
放入项目根目录。复用 runs/cf_pages/main300/cf1/cases.json 和 v1 题单。
python auto_pages.py plan                         # 免费。生成标注页替换方案
python auto_pages.py budget                       # 免费。读取下载目录中的向量包
python auto_pages.py qa --limit 1                 # 免费预览。每道题有四个条件
python auto_pages.py qa --limit 1 --paid          # 真正调用，最多四次，有费用
python auto_pages.py report                       # 只汇总，不发请求
--limit 是本目录的累计题数。新目录不与旧目录共享请求。保留原有结果。
定义：只确认标注页是否在输入中。所有“干扰”均指非标注高排名页，不判断语义充分性。
"""
import argparse
import fcntl
import io
import json
from pathlib import Path
import random
from statistics import mean
import sys
import time
import zipfile

sys.path.insert(0,str(Path.cwd()))
import numpy as np
from ldu_lab.common import (CFG, need, key, sha, get_doc, fingerprint, read_json, read_jsonl,
                            save, lines, freeze)
from ldu_lab.data import ready
from ldu_lab.eval import table, get_protocol, paired
from ldu_lab.bridge import vectors
from src.eval.metrics import evidence_recall, all_evidence_hit
from src.eval.official_score import eval_score
from src.qa.client import QAClient
from src.config import resolve_api_key

ARMS=['E0','E1','E2','E4']
BASE=Path('runs/ldu_lab/main300/v1')
CF=Path('runs/cf_pages/main300/cf1')

def rng_for(*x):
    return random.Random(fingerprint([CFG['seed'],*x]))

def rows(path):
    return read_jsonl(path) if path.exists() else []

def eligible(c):
    if c['variant']!=1:
        return False
    g=set(c['gold'])
    v=c['visual']
    other=set(c['ordinary']+c['pad'])
    h=c['hard']
    k=c['key_page']
    if not (2<=len(g)<=4 and k in g and len(v)==5 and
            h==next((p for p in v if p not in g),None) and
            len(other)==6-len(g) and not other.intersection(set(v+c['bm25'])|g)):
        return False
    a=c['arms']
    u,w=c['ordinary']
    expected={'E0':g|{w},'E1':(g-{k})|{u,w},'E2':(g-{k})|{u,h},'E4':g|{h}}
    if set(a)!=set(ARMS) or any(len(ps)!=5 or len(set(ps))!=5 or
              set(ps)!=expected[m]|set(c['pad']) for m,ps in a.items()):
        return False
    return all(sum(x!=y for x,y in zip(a[b],a[d]))==1
               for b,d in [('E0','E1'),('E1','E2'),('E2','E4'),('E4','E0')])

def plan(out,qs,protocol):
    old=read_json(CF/'protocol.json')
    need(old['protocol']==fingerprint(protocol),'cf1 与 v1 来源不一致')
    lookup={x.qid:x for x in qs}
    ranks={}
    for m in ('visual','bm25'):
        p=BASE/'train'/(m+'.jsonl')
        need(sha(p)==old['ranks'][m],'检索文件发生变化')
        ranks[m]={r['qid']:r['selected_pages'] for r in rows(p)}
    pool=read_json(CF/'cases.json')
    selected=[]
    for c in pool:
        if not eligible(c): continue
        q=c['qid']
        x=lookup[q]
        need(x.doc_id==c['doc_id'] and set(x.evidence_pages)==set(c['gold']) and
             all(ranks[m][q]==c[m] for m in ranks),'与 v1 逐题数据不符')
        need(all(1<=p<=get_doc_size for get_doc_size in [get_doc(x.doc_id)['num_pages']]
                 for ps in c['arms'].values() for p in ps),'页码异常')
        selected.append(c)
    need(selected and len({c['qid'] for c in selected})==len(selected),'无可用题或同题重复')
    freeze(out/'auto_cases.json',selected)
    n=len(selected)
    miss=sum(c['visual_miss'] for c in selected)
    print('自动换页',n,'题，视觉漏标注页 / 找齐',miss,n-miss,'。仅验证标注页与排名，不判断能否回答。')
    print('前 30 题中视觉漏标注页',sum(c['visual_miss'] for c in selected[:30]),
          '题。方案见',out/'auto_cases.json')
    return selected

def ratios(scores):
    # 第一名定为 1，第 20 名为 0。分差极小时沿用固定五页。
    den=scores[0]-scores[19]
    if den<=1e-8*max(abs(scores[0]),1.):
        return None
    return [(v-scores[19])/den for v in scores[:10]]

def size(rel,t):
    if rel is None: return 5
    return max(1,sum(x>t for x in rel))

def calibrate(train):
    # 只用训练文档的分数分布，不用任何证据或问答标签。
    # 除第一名外最多再分配 4*n 个名额。遇并列保守截断。
    active=[r for r in train if r is not None]
    if not active: return 0.5
    extra=sorted((s for r in active for s in r[1:]),reverse=True)
    return extra[4*len(active)]

def budget(a,out,qs,protocol):
    need(a.vectors.exists(),'未找到向量包，使用 --vectors 指定 main300_vectors.zip 路径')
    _,ranking,source=vectors(a,qs)
    need(source==protocol['source'],'请使用原 v1 向量包')
    original={r['qid']:r['selected_pages'] for r in rows(BASE/'train/visual.jsonl')}
    rel={}
    with zipfile.ZipFile(a.vectors) as z:
        bydoc={}
        for x in qs: bydoc.setdefault(x.doc_id,[]).append(x)
        for d,group in bydoc.items():
            with np.load(io.BytesIO(z.read(d+'.npz')),allow_pickle=False) as f:
                for x,raw in zip(group,f['scores']):
                    rank=ranking[x.qid]
                    need(len(rank)>=20 and rank[:5]==original[x.qid],'v1 排名或文档长度不符')
                    rel[x.qid]=ratios([float(raw[p-1]) for p in rank[:20]])
    ks={}
    folds=[]
    for i,held in enumerate(protocol['folds'],1):
        tr=[rel[x.qid] for x in qs if x.doc_id not in held]
        te=[x for x in qs if x.doc_id in held]
        threshold=calibrate(tr)
        for x in te:
            need(x.qid not in ks,'重复的留出题')
            ks[x.qid]=size(rel[x.qid],threshold)
        folds.append(dict(fold=i,threshold=threshold,train_n=len(tr),test_n=len(te),
                          train_mean=mean(size(r,threshold) for r in tr),
                          test_mean=mean(ks[x.qid] for x in te)))
    need(len(ks)==len(qs),'留出题不完整')
    table(out/'thresholds.csv',folds)
    results={}
    summary=[]
    for k in (1,3,5,8,10,None):
        name='adaptive' if k is None else 'top'+str(k)
        rr=[dict(qid=x.qid,doc_id=x.doc_id,is_answerable=x.is_answerable,
                 selected_pages=ranking[x.qid][:(k or ks[x.qid])],gold_evidence=x.evidence_pages) for x in qs]
        results[name]=rr
        for group in ('all','single','multi'):
            v=[r for r in rr if r['is_answerable'] and r['gold_evidence'] and
               (group=='all' or (group=='single')==(len(set(r['gold_evidence']))==1))]
            if not v:continue
            def agg(fn):
                return round(mean(fn(r['selected_pages'],r['gold_evidence']) for r in v),6)
            row=dict(method=name,group=group,n=len(v),pages=sum(len(r['selected_pages']) for r in v),
                     avg_pages=round(mean(len(r['selected_pages']) for r in v),3),
                     recall=agg(evidence_recall),all_hit=agg(all_evidence_hit))
            summary.append(row)
            if group=='all':print(row)
    table(out/'budget.csv',summary)
    lines(out/'adaptive.jsonl',results['adaptive'])
    table(out/'adaptive_vs_5.csv',[dict(metric=fn.__name__,
          **paired(results['adaptive'],results['top5'],fn)) for fn in (evidence_recall,all_evidence_hit)])
    print('自适应比固定五页少 / 相同 / 多的题数',sum(k<5 for k in ks.values()),
          sum(k==5 for k in ks.values()),sum(k>5 for k in ks.values()))
    print('仅为选页实验。对照实际平均页数，答案、Token 和延迟尚未测量。详见',out/'budget.csv')

def validate_response(r,ps):
    # 原客户端会补字段默认值，额外检查实际返回的 JSON。
    try:
        raw=r['raw'].strip()
        if raw.startswith('```'):
            raw=raw.split('```')[1].strip()
            if raw.startswith('json'):raw=raw[4:].strip()
        obj=json.loads(raw)
        if not (r['parsed'] and isinstance(obj,dict) and type(obj.get('abstain')) is bool
                and isinstance(obj.get('evidence_pages'),list) and 'answer' in obj
                and obj['answer'] is not None and str(obj['answer']).strip()):
            return False
        return (all(type(p) is int for p in obj['evidence_pages']) and
                str(obj['answer']).strip()==str(r['answer']).strip() and
                obj['abstain']==(str(obj['answer']).strip().lower()=='not answerable'))
    except (ValueError,KeyError,IndexError,TypeError,AttributeError):
        return False

def qa(a,out,qs,accepted):
    need(1<=a.limit<=500,'累计题数应在 1 到 500 之间')
    lookup={x.qid:x for x in qs}
    requests=[]
    for c in accepted:
        arms=ARMS.copy()
        rng_for('order',c['qid']).shuffle(arms)
        for arm in arms:
            requests.append((c,arm))
    rec=out/'responses.jsonl'
    old=rows(rec)
    need([(r['id'],r['arm']) for r in old]==[(c['id'],arm) for c,arm in requests[:len(old)]],
         '已保存的记录不匹配')
    pending=requests[len(old):4*a.limit]
    print('自动入选题数',len(accepted),'累计目标题数',min(a.limit,len(accepted)),
          '已有请求',len(old),'新增请求',len(pending),'新增图片',len(pending)*5)
    images={}
    for c,arm in pending:
        d=c['doc_id']
        pages=get_doc(d)['pages']
        for p in c['arms'][arm]:
            if (d,p) in images:continue
            page=pages[p-1]
            path=Path(page['image'])
            need(p==page['page'] and sha(path)==page['sha256'],'图片或顺序变化')
            images[d,p]=path
    if not a.paid or not pending:
        print('未调用 API。加 --paid 将发送问题和图片，产生费用。')
        return
    cfg=CFG['qa']
    need(cfg['base_url']=='https://token.matpool.com/v1' and cfg['model']=='Qwen3-VL-Plus'
         and cfg['api_key_env']=='MATPOOL_API_KEY','请核对接口及配置')
    client=QAClient(base_url=cfg['base_url'],model=cfg['model'],api_key=resolve_api_key(CFG),
                    max_tokens=cfg['max_tokens'],temperature=cfg['temperature'],
                    timeout_s=cfg['timeout_s'],max_retries=0)
    marker=out/'pending.json'
    if marker.exists():
        m=read_json(marker)
        if old and (old[-1]['id'],old[-1]['arm'])==(m['id'],m['arm']):
            marker.unlink()
        else:
            need(a.retry_after_check,'上次请求未确定是否计费。查账后如接受可能重复收费，显式加 --retry-after-check')
    for c,arm in pending:
        x=lookup[c['qid']]
        ps=c['arms'][arm]
        save(marker,dict(id=c['id'],arm=arm))
        # 问答端只接收原问题、图片和原页码。标注、条件一律不入提示。
        t=time.monotonic()
        r=client.ask(x.question,page_images=[images[x.doc_id,p] for p in ps],page_numbers=ps)
        wall=time.monotonic()-t
        valid=validate_response(r,ps)
        abstain=bool(r.get('abstain'))
        try:
            score=0. if abstain else float(eval_score(x.answer,r['answer'],x.answer_format))
        except Exception:
            valid=False
            score=None
        cited=r.get('evidence_pages',[])
        row=dict(id=c['id'],qid=x.qid,doc_id=x.doc_id,arm=arm,selected_pages=ps,task=x.doc_type,
                 gold_answer=x.answer,valid=valid,wall_s=round(wall,3),
                 score=score if valid else None,citations_in_input=bool(valid and set(cited)<=set(ps)),
                 key_cited=bool(valid and c['key_page'] in cited),
                 hard_cited=bool(valid and c['hard'] in cited),
                 visual_miss=c['visual_miss'],**r)
        with rec.open('a',encoding='utf-8') as f:
            f.write(json.dumps(row,ensure_ascii=False)+'\n')
        marker.unlink()
        print(c['id'],arm,'格式有效',valid,'拒答',abstain,'tokens',r['tokens_in'],r['tokens_out'],flush=True)
        if not valid:
            print('格式异常，保留记录，整题不进入四组配对。')
    report(out)

def report(out):
    rr=rows(out/'responses.jsonl')
    print('请求记录',len(rr),'格式异常',sum(not r['valid'] for r in rr),
          '已记录 Token',sum((r.get(k) or 0) for r in rr for k in ('tokens_in','tokens_out')))
    groups={}
    for r in rr:
        case=groups.setdefault(r['id'],{})
        need(r['arm'] not in case,'同题重复记录')
        case[r['arm']]=r
    valid=[g for g in groups.values() if set(g)==set(ARMS) and all(r['valid'] for r in g.values())]
    print('四组均有效',len(valid),'题，未配齐或异常',len(groups)-len(valid),'题')
    if not valid: return
    def answered(r):return int(not r['abstain'])
    def full(r):return int(answered(r) and r['score']==1)
    result=[]
    for arm in ARMS:
        s=[g[arm] for g in valid]
        result.append(dict(arm=arm,n=len(s),answered=sum(map(answered,s)),
            abstained=sum(r['abstain'] for r in s),answer_rate=mean(map(answered,s)),
            exact_project_score_1=sum(map(full,s)),mean_score=mean(r['score'] for r in s),
            invalid_citation_count=sum(not r['citations_in_input'] for r in s),
            key_cited=sum(r['key_cited'] for r in s),hard_cited=sum(r['hard_cited'] for r in s),
            avg_tokens=mean((r['tokens_in'] or 0)+(r['tokens_out'] or 0) for r in s),
            avg_api_s=mean(r['latency_s'] for r in s)))
    table(out/'qa.csv',result)
    diffs=[]
    for x,y,fn in [('E1','E2',answered),('E0','E1',answered),('E2','E4',full),('E0','E4',full)]:
        d=[fn(g[y])-fn(g[x]) for g in valid]
        diffs.append(dict(before=x,after=y,measure=fn.__name__,n=len(d),zero_to_one=d.count(1),
                          one_to_zero=d.count(-1),unchanged=d.count(0),delta_pp=round(100*mean(d),3)))
    table(out/'paired.csv',diffs)
    table(out/'responses.csv',[{k:r[k] for k in ('id','qid','doc_id','arm','visual_miss','selected_pages',
           'gold_answer','answer','abstain','evidence_pages','score','valid','citations_in_input')} for r in rr])
    print('主比较',diffs[0],'见',out/'paired.csv')
    print('缺标注页时作答不代表无依据作答。score 仅为原项目答案评分。')

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('cmd',choices=['budget','plan','qa','report'])
    p.add_argument('--limit',type=int,default=1,help='累计问题数，每题4次')
    p.add_argument('--run',default='auto1')
    p.add_argument('--vectors',type=Path,default=Path.home()/'Downloads/main300_vectors.zip')
    p.add_argument('--paid',action='store_true',help='仅 qa 生效，发送图片到矩池云并产生费用')
    p.add_argument('--retry-after-check',action='store_true',help='允许重试未落盘的请求，可能重复扣费')
    a=p.parse_args()
    a.name='main300'
    need(not a.paid or a.cmd=='qa','仅 qa 接受 --paid')
    out=Path('runs/auto_pages/main300')/key(a.run)
    out.mkdir(parents=True,exist_ok=True)
    with (out/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.cmd=='report':
            report(out)
            return
        _,qs,h=ready(a.name)
        protocol=get_protocol(BASE,h)
        freeze(out/'protocol.json',dict(v1=fingerprint(protocol),code=sha(Path(__file__)),
            sources={str(f):sha(f) for f in sorted(Path('src').rglob('*.py'))},mode='automatic'))
        if a.cmd=='budget':
            budget(a,out,qs,protocol)
        else:
            cases=plan(out,qs,protocol)
            if a.cmd=='qa':qa(a,out,qs,cases)
        if a.cmd!='qa':print('未调用 API。')
if __name__=='__main__':
    main()
