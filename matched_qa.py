"""LongDocURL main300 v1 · 固定阈值结果与原基线的同题问答（Mac，放项目根目录）。
python matched_qa.py plan                            # 免费，冻结选页并预览32题
python matched_qa.py run full --limit 1             # 免费预览一题全文
python matched_qa.py run full --limit 1 --paid      # 真实发送一题，收费
python matched_qa.py run all --limit 1 --paid       # 补齐相同第一题，收费
python matched_qa.py report                         # 免费，汇总配对结果
python matched_qa.py run all --limit 32             # 免费预览剩余量
python matched_qa.py run pair --scope all --limit 300  # 免费预览全题单 Visual/Adaptive
--limit 是每方法累计目标题数。只有 run 加 --paid 才发请求。不要同时运行旧问答脚本。
读入 v1 合法的同题结果，写到独立目录。相同问题、模态、页码及次序共享一次调用。
主表只计各方法均解析成功的题。原项目答案得分非二值。延迟与 Token 沿用首次调用，
不代表新账单，也不含离线检索。单个题目即使多个方法选中也仅按独立请求计费一次。
"""
import argparse
from collections import Counter
import fcntl
import os
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path.cwd()))
from ldu_lab.common import (CFG, PAGES, need, read_json, read_jsonl, get_doc, save,
                            sha, fingerprint, freeze, git_commit)
from ldu_lab.data import ready
from ldu_lab.eval import balanced, get_protocol, Reader, table
from src.config import resolve_api_key
from src.eval.metrics import compute_metrics, evidence_recall, all_evidence_hit
from src.qa.client import QAClient

BASE = Path('runs/ldu_lab/main300/v1')
AUTO = Path('runs/auto_pages/main300/auto1')
OUT = Path('runs/matched_qa/main300/v1_auto1')
METHODS = ('full','visual','bm25','text','adaptive')
PAIR = ('visual','adaptive')

def fmt(m):
    return 'text' if m=='text' else 'images'

def signature(x,m,ps):
    return fingerprint([x.qid,x.doc_id,x.question,fmt(m),ps])

def setup():
    _,qs,digest=ready('main300')
    protocol=get_protocol(BASE,digest)
    config=read_json(AUTO/'protocol.json')
    need(config['v1']==fingerprint(protocol),'auto1 和 v1 实验不匹配')
    need(all(sha(Path(f))==d for f,d in config['sources'].items()),'生成 auto1 后项目源码有变更')
    docs={x.doc_id for x in qs}
    sizes={d:get_doc(d)['num_pages'] for d in docs}
    order=balanced(qs)
    short=[x for x in order if sizes[x.doc_id]<=60]
    need(short,'没有不超过60页的文档')
    by_id={x.qid:x for x in qs}
    plans={}
    for m in ('visual','bm25','adaptive'):
        path=AUTO/'adaptive.jsonl' if m=='adaptive' else BASE/'train'/(m+'.jsonl')
        records=read_jsonl(path)
        need(len(records)==len(by_id) and {r['qid'] for r in records}==set(by_id),m+' 题单不全')
        plans[m]={}
        for r in records:
            q=r['qid']
            x=by_id[q]
            ps=r['selected_pages']
            need(x.doc_id==r['doc_id'] and set(x.evidence_pages)==set(r['gold_evidence']),'标注不一致')
            need(len(ps)==len(set(ps)) and all(1<=p<=sizes[x.doc_id] for p in ps),'非法页码')
            if m=='visual':need(len(ps)==5,'Visual 需固定 5 页')
            if m=='adaptive':
                n=min(5,len(ps))
                need(1<=len(ps)<=10 and ps[:n]==plans['visual'][q][:n],'自适应页码与原始视觉排名不一致')
            plans[m][q]=ps
    plans['text']=plans['bm25']
    plans['full']={x.qid:list(range(1,sizes[x.doc_id]+1)) for x in short}
    client=sha(Path('src/qa/client.py'))
    prompt=sha(Path('src/qa/prompts.py'))
    common=dict(protocol=fingerprint(protocol),client=client,prompt=prompt)
    freeze(OUT/'plan.json',dict(**common,script=sha(Path(__file__)),auto=fingerprint(config),
                order=[x.qid for x in order],short=[x.qid for x in short],plans=plans))
    cache={}
    # 保留历史来源。只接受既有项目中设置、顺序、问题、模态、页面完全一致的成功调用。
    for cap,seq in [(60,short),(0,order)]:
        for m in ('full','visual','bm25','text'):
            folder=BASE/'qa'/f'max{cap}'/m
            path=folder/'records.jsonl'
            if not path.exists() or path.stat().st_size==0:continue
            meta=read_json(folder/'settings.json')
            need(all(meta.get(k)==v for k,v in common.items()) and meta['qa']==CFG['qa']
                 and meta['method']==m and meta['order']==[x.qid for x in seq],
                 f'{path} 旧请求设置不匹配，不自动重复计费')
            prev=read_jsonl(path)
            need(len(prev)<=len(seq),'旧记录题数异常')
            for x,r in zip(seq,prev):
                ps=plans[m][x.qid]
                need(r['qid']==x.qid and r['doc_id']==x.doc_id and r['question']==x.question
                     and r['selected_pages']==ps and r['input_mode']==fmt(m) and not r['truncated']
                     and r['qa_model']==CFG['qa']['model'] and r['method']==m,'历史输入不一致')
                key=signature(x,m,ps)
                item=dict(row=r,source=str(path))
                if key not in cache or not cache[key]['row']['parsed']:cache[key]=item
    for path in sorted((OUT/'calls').glob('*.json')):
        item=read_json(path)
        r=item['row']
        x=by_id[r['qid']]
        m=r['method']
        ps=plans[m][x.qid]
        need(r['selected_pages']==ps and signature(x,m,ps)==path.stem,'本地缓存不匹配')
        cache[path.stem]=item
    return short,order,plans,cache

def methods_for(m,scope):
    if m=='all':
        return METHODS if scope=='short' else ('visual','bm25','text','adaptive')
    if m=='pair':return PAIR
    need(not (scope=='all' and m=='full'),'全文仅限不超过 60 页的同题子集')
    return (m,)

def compare(seq,plans,label):
    counts=Counter()
    for x in seq:
        v=plans['visual'][x.qid]
        a=plans['adaptive'][x.qid]
        g=set(x.evidence_pages)
        counts[('1' if g<=set(v) else '0')+('1' if g<=set(a) else '0')]+=1
    print(label,'题数',len(seq),'文档',len({x.doc_id for x in seq}),
          'Visual / Adaptive 页数',sum(len(plans['visual'][x.qid]) for x in seq),
          sum(len(plans['adaptive'][x.qid]) for x in seq))
    print('均找齐 / 仅自适应 / 仅固定5页 / 均未找齐',*[counts[s] for s in ('11','01','10','00')])

def preview(seq,methods,plans,cache):
    pending={}
    for m in methods:
        used=shared=imgs=invalid=0
        for x in seq:
            ps=plans[m][x.qid]
            k=signature(x,m,ps)
            if k in cache:
                used+=1
                invalid+=int(not cache[k]['row']['parsed'])
            elif k in pending:shared+=1
            else:
                pending[k]=(x,m,ps)
                imgs+=len(ps) if m!='text' else 0
        print(m,'目标题数',len(seq),'已有',used,'其中解析失败',invalid,
              '本批共享',shared,'新增请求',len(seq)-used-shared,'新增图片',imgs)
    print('去重后新增请求',len(pending),'，新增图片',sum(len(ps) for x,m,ps in pending.values() if m!='text'))
    return pending

def issue(todo,cache,retry):
    c=CFG['qa']
    need(c['base_url']=='https://token.matpool.com/v1' and c['model']=='Qwen3-VL-Plus'
         and c['api_key_env']=='MATPOOL_API_KEY','接口、模型或环境变量名与预期不符')
    marker=OUT/'pending.json'
    if marker.exists():
        old=read_json(marker)['key']
        if old not in cache:
            need(retry and old in todo,'上一请求未落盘。先查账，允许重发时在相同命令添加 --retry-after-check')
            todo={old:todo[old],**todo}
    client=QAClient(base_url=c['base_url'],model=c['model'],api_key=resolve_api_key(CFG),
                    max_tokens=c['max_tokens'],temperature=c['temperature'],timeout_s=c['timeout_s'],max_retries=0)
    reader=Reader(PAGES,client,config=CFG)
    checked=set()
    commit=git_commit()
    for i,(k,(x,m,ps)) in enumerate(todo.items(),1):
        pages=reader.store.get(x.doc_id)['pages']
        if m!='text':
            for n in ps:
                p=pages[n-1]
                path=Path(p['image'])
                if path not in checked:
                    need(p['page']==n and sha(path)==p['sha256'],'图片变化，请核对')
                    checked.add(path)
        reader.current=ps
        print(i,'/',len(todo),x.qid,m,len(ps),'页',flush=True)
        save(marker,dict(key=k,method=m,qid=x.qid))
        row,=reader.run([x],m)
        row.update(commit=commit,run_tag='v1_auto1')
        item=dict(source='matched_qa',row=row)
        save(OUT/'calls'/(k+'.json'),item)
        marker.unlink()
        cache[k]=item
        print('解析',row['parsed'],'答案',str(row['answer'])[:120],'引用',row['model_cited_pages'],
              '项目分数',row['official_score'],'Token',row['tokens_in'],row['tokens_out'],
              'API秒',row['latency_s'],flush=True)
        if not row['parsed']:
            print('解析失败，已记录并暂停。续跑将跳过该条，配对汇总不计该题。')
            break

def summaries(short,order,plans,cache):
    scores=[]
    details=[]
    for label,seq,methods in [('short5',short,METHODS),('short_pair',short,PAIR),('all_pair',order,PAIR)]:
        data={m:[] for m in methods}
        for x in seq:
            items={}
            for m in methods:
                k=signature(x,m,plans[m][x.qid])
                if k in cache:items[m]=cache[k]
            if len(items)!=len(methods) or any(not item['row']['parsed'] for item in items.values()):continue
            for m,item in items.items():
                r=item['row']
                data[m].append(r)
                details.append(dict(group=label,method=m,qid=x.qid,doc_id=x.doc_id,source=item['source'],
                              original_method=r['method'],pages=r['selected_pages'],answer=r['answer'],
                              score=r['official_score'],abstain=r['abstain'],cited=r['model_cited_pages'],
                              tokens_in=r['tokens_in'],tokens_out=r['tokens_out'],latency_s=r['latency_s']))
        print(label,'共同解析成功',len(data[methods[0]]),'/',len(seq))
        for m,rr in data.items():
            if not rr:continue
            metrics=compute_metrics(rr)
            def avg(fn):
                return None if m=='full' else round(mean(fn(r['selected_pages'],r['gold_evidence']) for r in rr),5)
            scores.append(dict(group=label,method=m,n=len(rr),docs=len({r['doc_id'] for r in rr}),
                avg_pages=round(mean(len(r['selected_pages']) for r in rr),3),recall=avg(evidence_recall),
                all_hit=avg(all_evidence_hit),avg_score=metrics['accuracy'],f1=metrics['answer_f1'],
                abstain_rate=metrics['false_abstention_rate'],avg_tokens=metrics['avg_tokens'],
                p50_s=metrics['p50_latency_s'],p95_s=metrics['p95_latency_s']))
    if scores:
        table(OUT/'summary.csv',scores)
        table(OUT/'matched.csv',details)
        print('结果',OUT/'summary.csv','。三组有重叠，不能相加。共享记录按原请求计量。')
    else:print('尚无完成的配对。')
    print('本脚本新保存的独立请求数',sum(z['source']=='matched_qa' for z in cache.values()))

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('action',choices=['plan','run','report'])
    p.add_argument('method',choices=METHODS+('pair','all'),nargs='?',default='all')
    p.add_argument('--limit',type=int,default=1)
    p.add_argument('--scope',choices=('short','all'),default='short')
    p.add_argument('--paid',action='store_true',help='发送问题、页面给矩池云，产生费用')
    p.add_argument('--retry-after-check',action='store_true',help='已查账并接受潜在重复收费')
    a=p.parse_args()
    need(1<=a.limit<=300 and (not a.paid or a.action=='run'),'检查 limit 或 paid 参数')
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        short,order,plans,cache=setup()
        if a.action=='plan':
            compare(order,plans,'全部')
            compare(short,plans,'短文档')
            print('短文档首题',short[0].qid,'全文 / 自适应页数',
                  len(plans['full'][short[0].qid]),len(plans['adaptive'][short[0].qid]))
            preview(short,METHODS,plans,cache)
        elif a.action=='run':
            seq=(short if a.scope=='short' else order)[:a.limit]
            todo=preview(seq,methods_for(a.method,a.scope),plans,cache)
            if todo and a.paid:issue(todo,cache,a.retry_after_check)
            else:print('本次未调用 API。')
        if a.action!='plan':summaries(short,order,plans,cache)
        if a.action!='run':print('本次未调用 API。')
if __name__=='__main__':
    main()
