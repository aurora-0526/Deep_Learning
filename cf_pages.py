"""LongDocURL | 五页反事实干预与错误驱动重排。放在 Deep_Learning 根目录，先运行 python cf_pages.py build。
离线 build、fit、report 均不发请求。qa 默认预览，只有显式 --paid 才会向矩池云发送问题与页面并计费。
用法（在 Mac 项目根目录中运行）
python cf_pages.py build
open runs/cf_pages/main300/cf1/review.html
python cf_pages.py fit --vectors "$HOME/Downloads/main300_vectors.zip"
核验好一批再导出到 ~/Downloads/cf_review.json。首次付费时冻结该批清单。
python cf_pages.py qa --limit 1             # 免费预览与导出 reviewed_pairs.jsonl
python cf_pages.py qa --limit 1 --paid      # 一题四次，检查费用与原始回答
python cf_pages.py qa --limit 30 --paid     # 补至累计 30 题，最多为已通过数量
python cf_pages.py report
新批次可以改 --run cf2，重新 build 后仅通过新题。不同批次不会自动跨目录去重。
QA 主比较为 E2 减 E1 作答率，必须先人工确认两组均缺证据。四组均有效才纳入配对。
fit 用同一 A1 基础样本加等量标注页修复对，比较其余候选负例和误检负例。
新增训练只依赖检索和标注，不使用 QA 预测或人工核验数据。非 LoRA 或 DPO。
本代码按 LongDocURL v1 项目结构实现。所有新增文件在 runs/cf_pages/<name>/<run>/。
"""
import argparse
import fcntl
import html
import json
from pathlib import Path
import random
from statistics import mean
import sys
import time

sys.path.insert(0, str(Path.cwd()))
import numpy as np
from ldu_lab.common import (CFG, need, key, sha, get_doc, fingerprint, read_json, read_jsonl,
                            save, lines, freeze)
from ldu_lab.data import ready
from ldu_lab.eval import balanced, table, paired, get_protocol
from ldu_lab.bridge import vectors
from ldu_lab.experiment import split_docs
from src.selector.counterfactual import PageContext, build_dataset
from src.selector.features import compute_features
from src.selector.infer import EvidenceSelector
from src.selector.train import train, split_xy, save_weights
from src.data.modality import modality_id
from src.eval.runner import bm25_page_scores
from src.eval.metrics import evidence_recall, all_evidence_hit
from src.eval.official_score import eval_score
from src.retrieval.bm25 import BM25Index
from src.qa.client import QAClient
from src.config import resolve_api_key

ARMS = ['E0','E1','E2','E4']
PILOT = 'summary2title_4039562_24_53_3'

def rng_for(*x):
    return random.Random(fingerprint([CFG['seed'], *x]))

def rows(path):
    return read_jsonl(path) if path.exists() else []

def check_rank(base, method, qs):
    data = read_jsonl(base/'train'/(method+'.jsonl'))
    need([r['qid'] for r in data] == [x.qid for x in qs], method+' 题单不一致')
    for r,x in zip(data,qs):
        need(r['doc_id']==x.doc_id and set(r['gold_evidence'])==set(x.evidence_pages),
             '文档或标注不一致')
    return data

def candidates(x, visual, bm, doc):
    """同一问题最多两个备选方案。先按结构生成，语义是否成立须看原图。"""
    g = sorted(set(x.evidence_pages))
    n = doc['num_pages']
    if not (x.is_answerable and 2 <= len(g) <= 4 and n >= 7):
        return []
    top = list(dict.fromkeys(visual + bm))
    hard = [p for p in top if p not in g]
    if not hard:
        return []
    miss = sorted(set(g)-set(visual))
    keys = miss + [p for p in g if p not in miss]
    possible = [p for p in range(1,n+1) if p not in g and p not in top]
    if len(possible) < 6-len(g):
        return []
    out = []
    for i in range(2):
        rng = rng_for('case',x.qid,i)
        k = keys[i%len(keys)]
        h = hard[i%len(hard)]
        # 普通页只保证不在两种 Top-5 中，实际信息量和相关性由人核查。
        us = rng.sample(possible, 6-len(g))
        u,v,*pad = us
        fixed = [p for p in g if p!=k] + pad
        order = list(range(5))
        rng.shuffle(order)
        def slots(a,b):
            seq = fixed + [a,b]
            return [seq[j] for j in order]
        arms = dict(E0=slots(k,v),E1=slots(u,v),E2=slots(u,h),E4=slots(k,h))
        need(all(len(set(ps))==5 for ps in arms.values()),'重复页')
        for arm,ps in arms.items():
            need((set(g)-set(ps))==(set() if arm in ('E0','E4') else {k}),'干预不一致')
        out.append(dict(qid=x.qid,doc_id=x.doc_id,task=x.doc_type,gold=g,key_page=k,
                        hard=h,ordinary=[u,v],pad=pad,fixed=fixed,arms=arms,
                        visual_miss=bool(miss),visual=visual,bm25=bm,
                        hard_source='visual' if h in visual else 'bm25',variant=i+1))
    return out

def build(out,base,qs):
    vr,br = [check_rank(base,m,qs) for m in ('visual','bm25')]
    plans = {}
    for x,v,b in zip(qs,vr,br):
        if x.qid==PILOT or not 2<=len(set(x.evidence_pages))<=4:
            continue
        cs = candidates(x,v['selected_pages'],b['selected_pages'],get_doc(x.doc_id))
        if cs:
            plans[x.qid]=cs
    need(plans,'没有满足条件的候选')
    # 在找齐和漏页两个层内按文档轮换，交替展示。与原 300 题分布不同。
    queues = []
    for flag in (True,False):
        group = [x for x in qs if x.qid in plans and plans[x.qid][0]['visual_miss']==flag]
        queues.append(balanced(group) if group else [])
    cases = []
    for j in range(max(map(len,queues))):
        for queue in queues:
            if j<len(queue):
                cases.extend(plans[queue[j].qid])
    for i,c in enumerate(cases):
        c['id'] = 'C%04d'%(i+1)
    freeze(out/'cases.json',cases)
    review_page(out,cases,{x.qid:x for x in qs})
    print('可核验问题',len(plans),'视觉漏页 / 找齐',*[len(q) for q in queues],
          '备选组合',len(cases),'已排除先前试题及不适合五页设计的问题')
    print('打开',out/'review.html','每题最多通过一个方案。未调用 API。')

def review_page(out,cases,lookup):
    blocks = []
    esc = lambda s: html.escape(str(s),quote=True)
    for c in cases:
        x=lookup[c['qid']]
        pp=get_doc(x.doc_id)['pages']
        pics=[]
        roles = [(c['key_page'],'待移除的标注页'),(c['hard'],'高相关候选'),
                 (c['ordinary'][0],'缺页时的普通页'),(c['ordinary'][1],'无干扰时的普通页')]
        roles += [(p,'其余证据' if p in c['gold'] else '固定填充') for p in c['fixed']]
        for p,role in roles:
            page=pp[p-1]
            u=esc(Path(page['image']).resolve().as_uri())
            pics.append(f'<a href="{u}" target="_blank" rel="noopener">{esc(role)} · p{p}<img loading="lazy" src="{u}"></a>')
        text='　'.join(f"{a} {ps}" for a,ps in c['arms'].items())
        group='漏页' if c['visual_miss'] else '找齐'
        blocks.append(f"""<article data-q="{esc(x.qid)}" id="{c['id']}">
        <small>{c['id']}　方案 {c['variant']}/2　{esc(x.doc_type)}　{esc(x.qid)}　Visual {group}</small>
        <h2>{esc(x.question)}</h2><p>参考答案　{esc(x.answer)}　｜　标注页 {esc(c['gold'])}</p>
        <section>{''.join(pics)}</section><p>{esc(text)}</p>
        <select><option value="">待核验</option><option value="yes">通过</option><option value="no">排除</option></select>
        <input placeholder="写明哪条事实无法由剩余证据推出，干扰页为何易混淆，或排除原因"></article>""")
    sig=fingerprint(cases)
    start="""<!doctype html><html lang="zh"><meta charset="utf-8"><title>五页证据核验</title>
<style>body{background:#f2f5f3;color:#153b3a;font:16px/1.6 system-ui;margin:auto;max-width:1420px;padding:0 3% 90px}
header{position:sticky;top:0;background:#153b3a;color:white;padding:12px 18px;border-radius:0 0 12px 12px}
button,select,input{font:inherit;padding:8px;border:1px solid #baccc8;border-radius:7px}
button{background:#f7dd96;color:#153b3a;cursor:pointer}input{width:74%;margin:4px}article{background:white;border-radius:12px;padding:20px;margin:20px 0;overflow-wrap:anywhere}
article.ok{outline:3px solid #268775}h2{font:600 18px/1.5 system-ui;white-space:pre-wrap}
section{display:grid;grid-template-columns:repeat(auto-fit,minmax(151px,1fr));gap:9px}
img{display:block;width:100%;height:215px;object-fit:contain;background:#f1f1ea}a,small{font-size:14px;color:#136661}</style>
<header><button id="export">导出核验记录</button>　<span id="status"></span>　每题最多通过一组。请在关闭网页前导出，保留下载的 JSON。</header>
<h1>五页证据核验</h1><p>点击图片看原图。逐一确认 E0 和 E4 均能从页面回答，E1 和 E2 均缺少同一项必要事实。高相关页应具有迷惑性且不能补回答案，普通页及固定填充不能提供替代证据。检查题干、图注、页眉与重复表格。存疑就排除，可看第二个方案。通过时必须写理由。请先核验整批再看模型输出。</p>
<p>E0 完整　·　E1 缺关键页　·　E2 缺关键页且有高相关干扰　·　E4 保留干扰并恢复关键页。下方页码按发送顺序列出。每组有 5 页，四组合计涉及 7 个不同页面。</p>"""
    end="""<script>
const all=[...document.querySelectorAll('article')],key='cf-'+SIGNATURE;
function read(){return all.map(el=>({id:el.id,decision:el.querySelector('select').value,note:el.querySelector('input').value.trim()}))}
function update(){
 let n=0;for(let el of all){let ok=el.querySelector('select').value==='yes';el.classList.toggle('ok',ok);n+=+ok}
 document.getElementById('status').innerText='已选 '+n+' 题，预计 '+4*n+' 次问答';
 try{localStorage.setItem(key,JSON.stringify(read()))}catch(e){}
}
try{for(let r of JSON.parse(localStorage.getItem(key)||'[]')){let el=document.getElementById(r.id);el.querySelector('select').value=r.decision;el.querySelector('input').value=r.note}}catch(e){}
document.oninput=update;update();
document.getElementById('export').onclick=()=>{
 let rows=read(),q=new Set();
 for(let r of rows.filter(x=>x.decision==='yes')){
 let id=document.getElementById(r.id).dataset.q;
 if(q.has(id)||!r.note){alert(r.id+' 请写过审理由并检查同题重复');location.hash=r.id;return}q.add(id)}
 let a=document.createElement('a');a.download='cf_review.json';a.href=URL.createObjectURL(new Blob([JSON.stringify({signature:SIGNATURE,rows})],{type:'application/json'}));a.click()
}</script></html>""".replace("SIGNATURE",json.dumps(sig))
    (out/'review.html').write_text(start+''.join(blocks)+end,encoding='utf-8')

def extra_pairs(ctx,top):
    # 仅由训练 PDF 的 BM25 误检和漏检构造。差异仅为负例来源。
    g=set(ctx.gold)
    if not ctx.is_answerable or not 1<=len(g)<=5 or len(top)!=5:
        return []
    pool=sorted(ctx.pages,key=lambda p:-ctx.page_scores.get(p,0))[:20]
    wrong=[p for p in top if p not in g]
    missed=[p for p in pool if p in g and p not in top]
    others=[p for p in pool if p not in top and p not in g]
    if not others:
        return []
    rng=rng_for('repair',ctx.qid)
    rng.shuffle(others)
    result=[]
    for i,(positive,hard) in enumerate(zip(missed,wrong)):
        S=[p for p in top if p!=hard]
        result.append(dict(qid=ctx.qid,S=S,positive=positive,hard=hard,random=others[i%len(others)],
                           doc_id=None))
    return result

def fit(a,out,base,root,qs,protocol):
    pooled,_,src=vectors(a,qs)
    need(src==protocol['source'],'请使用生成 v1 的原始向量包')
    need(protocol['folds']==split_docs([x.doc_id for x in qs],CFG['seed']),'折划分变动')
    train_dir=out/'fit'
    train_dir.mkdir(exist_ok=True)
    original={m:check_rank(base,m,qs) for m in ('bm25','visual','a0','a1')}
    index=BM25Index.load(root/'bm25.json')
    contexts={}
    repairs=[]
    for x,b in zip(qs,original['bm25']):
        d=x.doc_id
        doc=get_doc(d)
        sc=bm25_page_scores(index,d,x.question)
        need(sorted(sc,key=lambda p:-sc[p])[:5]==b['selected_pages'],'BM25 与 v1 不符')
        ctx=PageContext(x.qid,x.question,x.is_answerable,doc['num_pages'],x.evidence_pages,
                        sc,pooled[d],{p['page']:modality_id(p['modality']) for p in doc['pages']})
        contexts[x.qid]=ctx
        for pair in extra_pairs(ctx,b['selected_pages']):
            pair['doc_id']=d
            repairs.append(pair)
    need(repairs,'未找到 Top-20 可修复的漏检')
    s=CFG['selector']
    print('可构造配对的问题',len({p['qid'] for p in repairs}),'候选配对',len(repairs),flush=True)
    methods=('random_neg','hard_neg')
    pred={m:{} for m in methods}
    for fold,held in enumerate(protocol['folds'],1):
        trainqs=[contexts[x.qid] for x in qs if x.doc_id not in held]
        test=[x for x in qs if x.doc_id in held]
        add=[p for p in repairs if p['doc_id'] not in held]
        need(add,'训练折没有配对')
        dest=train_dir/f'fold_{fold}'
        dest.mkdir(exist_ok=True)
        lines(dest/'train_pairs.jsonl',add)
        data=build_dataset(trainqs,sizes=s['sizes'],n_s_per_size=s['n_s_per_size'],
              top_k_related=s['top_k_related'],redundant_sim=s['redundant_sim'],
              candidate_k=20,use_counterfactual=False,seed=CFG['seed'])['samples']
        print('fold',fold,'训练配对数',len(add),'留出题数',len(test),flush=True)
        for m in methods:
            aug=[]
            for j,p in enumerate(add):
                c=contexts[p['qid']]
                neg=p['hard' if m=='hard_neg' else 'random']
                for page,y in [(p['positive'],1),(neg,0)]:
                    feats=compute_features(page,c.page_scores,c.page_vectors,p['S'],c.pages,c.modalities)
                    aug.append(dict(qid=('extra',j),S=p['S'],features=feats.tolist(),y=y))
            w=train(*split_xy(data+aug),lr=s['lr'],epochs=s['epochs'],l2=s['l2'],
                    bce_weight=s['bce_weight'],pairwise_weight=s['pairwise_weight'],verbose=False)
            need(np.isfinite(w).all(),'权重异常')
            save_weights(dest/(m+'.json'),w,dict(fold=fold,test_docs=held,
                train_docs=sorted({x.doc_id for x in qs if x.doc_id not in held}),
                base_samples=len(data),added_pairs=len(add),method=m))
            selector=EvidenceSelector(weights=w,budget=5,candidate_k=20,iterative=True)
            for x in test:
                c=contexts[x.qid]
                blind=PageContext(x.qid,x.question,True,c.n_pages,[],c.page_scores,c.page_vectors,c.modalities)
                pred[m][x.qid]=dict(qid=x.qid,doc_id=x.doc_id,fold=fold,selected_pages=selector.select(blind),
                                   gold_evidence=x.evidence_pages,is_answerable=x.is_answerable)
    for m in methods:
        original[m]=[pred[m][x.qid] for x in qs]
        lines(train_dir/(m+'.jsonl'),original[m])
    summary=[]
    for m,rr in original.items():
        for group in ('all','multi'):
            valid=[r for r in rr if r['is_answerable'] and len(set(r['gold_evidence']))>=(1 if group=='all' else 2)]
            if not valid: continue
            def avg(fn):
                return round(mean(fn(r['selected_pages'],r['gold_evidence']) for r in valid),6)
            summary.append(dict(method=m,group=group,n=len(valid),recall5=avg(evidence_recall),
                                all_hit5=avg(all_evidence_hit)))
            if group=='all': print(summary[-1])
    table(train_dir/'results.csv',summary)
    comps=[]
    for other in ['random_neg','a1','bm25']:
        for fn in (evidence_recall,all_evidence_hit):
            comps.append(dict(contrast='hard_neg vs '+other,metric=fn.__name__,
                **paired(original['hard_neg'],original[other],fn)))
    table(train_dir/'contrasts.csv',comps)
    print('未调用 API。离线结果见',train_dir)

def approve(out,review):
    pool=read_json(out/'cases.json')
    review=read_json(review)
    need(review['signature']==fingerprint(pool),'核验记录与候选集不一致')
    byid={r['id']:r for r in review['rows']}
    need(len(byid)==len(review['rows']) and set(byid)=={c['id'] for c in pool},'核验编号不匹配')
    accepted=[dict(c,note=byid[c['id']]['note'].strip()) for c in pool if byid[c['id']]['decision']=='yes']
    need(accepted and len({c['qid'] for c in accepted})==len(accepted) and all(c['note'] for c in accepted),
         '请至少通过一题、写理由，同题只通过一个方案')
    return accepted,review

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

def qa(a,out,qs):
    accepted,review=approve(out,a.review)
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
    if (out/'approved.json').exists():
        need(read_json(out/'approved.json')==review,'已开始调用，不能改变核验记录。继续请用同一份文件')
    need([(r['id'],r['arm']) for r in old]==[(c['id'],arm) for c,arm in requests[:len(old)]],
         '已保存的记录不匹配')
    pending=requests[len(old):4*a.limit]
    print('通过题数',len(accepted),'累计目标题数',min(a.limit,len(accepted)),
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
    # 可以单独用作人工核验的偏好对。禁止将评估题的这些对用于同折训练。
    pairs=[]
    for c in accepted:
        for good,bad in [('E0','E1'),('E4','E2')]:
            plus,minus=c['arms'][good],c['arms'][bad]
            pairs.append(dict(qid=c['qid'],doc_id=c['doc_id'],S=[p for p in plus if p in minus],
                positive=c['key_page'],negative=c['ordinary'][0],positive_pages=plus,
                negative_pages=minus,condition=good+' vs '+bad,note=c['note']))
    lines(out/'reviewed_pairs.jsonl',pairs)
    if not a.paid or not pending:
        print('未调用 API。加 --paid 将发送问题和图片，产生费用。')
        return
    cfg=CFG['qa']
    need(cfg['base_url']=='https://token.matpool.com/v1' and cfg['model']=='Qwen3-VL-Plus'
         and cfg['api_key_env']=='MATPOOL_API_KEY','请核对接口及配置')
    client=QAClient(base_url=cfg['base_url'],model=cfg['model'],api_key=resolve_api_key(CFG),
                    max_tokens=cfg['max_tokens'],temperature=cfg['temperature'],
                    timeout_s=cfg['timeout_s'],max_retries=0)
    freeze(out/'approved.json',review)
    marker=out/'pending.json'
    if marker.exists():
        m=read_json(marker)
        if old and (old[-1]['id'],old[-1]['arm'])==(m['id'],m['arm']):
            marker.unlink()
        else:
            need(a.retry_after_check,'上次请求未确定是否计费。查账后如接受可能重复收费，显式加 --retry-after-check')
    if old and not old[-1]['valid']:
        need(a.continue_invalid,'上次格式异常，已记录。核对后可加 --continue-invalid 跳过该条并继续，整题不纳入配对')
    for c,arm in pending:
        x=lookup[c['qid']]
        ps=c['arms'][arm]
        save(marker,dict(id=c['id'],arm=arm))
        # 问答端只接收原问题、图片和原页码。标注、条件、审核理由一律不入提示。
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
            print('格式异常，暂停。请查看 responses.jsonl。')
            break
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
    table(out/'audit.csv',[{k:r[k] for k in ('id','qid','doc_id','arm','visual_miss','selected_pages',
           'gold_answer','answer','abstain','evidence_pages','score','valid','citations_in_input')} for r in rr])
    print('主比较',diffs[0],'见',out/'paired.csv')
    print('缺页时答对仍需核验依据。score 是原项目评分，不能替代证据充分性判断。')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cmd',choices=['build','fit','qa','report'])
    p.add_argument('--name',default='main300')
    p.add_argument('--tag',default='v1',help='原选页实验')
    p.add_argument('--run',default='cf1',help='新增输出目录名')
    p.add_argument('--vectors',type=Path,help='fit 默认使用下载目录下的 main300_vectors.zip')
    p.add_argument('--review',type=Path,default=Path.home()/'Downloads/cf_review.json')
    p.add_argument('--limit',type=int,default=1,help='qa 累计题数，每题 4 次请求')
    p.add_argument('--paid',action='store_true',help='仅 qa 可用，发送图片到矩池云并计费')
    p.add_argument('--retry-after-check',action='store_true',help='查账后允许重试未落盘请求')
    p.add_argument('--continue-invalid',action='store_true',help='保留格式异常记录并继续后续请求')
    a=p.parse_args()
    need(not a.paid or a.cmd=='qa','只有 qa 可付费')
    base=Path('runs/ldu_lab')/key(a.name)/key(a.tag)
    out=Path('runs/cf_pages')/key(a.name)/key(a.run)
    out.mkdir(parents=True,exist_ok=True)
    with (out/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.cmd=='report':
            report(out)
            return
        root,qs,h=ready(a.name)
        protocol=get_protocol(base,h)
        s=CFG['selector']
        need(CFG['retrieval']['candidate_k']==20 and CFG['retrieval']['top_k']==s['budget']==5
             and s['iterative'],'仅支持 v1 的 20 选 5 配置')
        sources=[Path(__file__),*sorted(Path('src').rglob('*.py')),*sorted(Path('ldu_lab').glob('*.py'))]
        freeze(out/'protocol.json',dict(tag=a.tag,protocol=fingerprint(protocol),code=[sha(f) for f in sources],
               ranks={m:sha(base/'train'/(m+'.jsonl')) for m in ('visual','bm25','a0','a1')}))
        if a.cmd=='build': build(out,base,qs)
        if a.cmd=='fit': fit(a,out,base,root,qs,protocol)
        if a.cmd=='qa': qa(a,out,qs)
if __name__=='__main__':
    main()
