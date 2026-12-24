#!/usr/bin/env python3
"""论文三组实验，配合项目根目录中的 evidence_lab 1.1。
默认离线。last 只预览以前单独留出的那一条。其余任务默认先免费预览。
使用原项目对话模板、图像处理和缓存协议，不改变 evidence_lab/qa.py。
"""
from __future__ import annotations
import argparse
import io
import math
import re
import sys
import os
import zipfile
import tempfile
import shlex
import subprocess
from datetime import datetime
from pathlib import Path
from collections import Counter, defaultdict
from contextlib import redirect_stdout, contextmanager
from types import SimpleNamespace
from unittest.mock import patch

from evidence_lab import VERSION, qa
from evidence_lab.common import (RUN, JPEG, MATCHED, MODEL, MM_RUNS, LDU_DIR, MM_DIR,
    B, V, T, H, head, raw_record, require, rows, read, index, table, lines, save,
    write, source, sha, digest, pages_ok)
from evidence_lab.archive import archives, key
from evidence_lab.ranking import ranks
from evidence_lab.analysis import avg, metric, detail, stats, paired_deltas

A = 'adaptive3_7'
JOBS = {'adaptive':A, 'head60':H, 'bm25_5':B, 'visual5':V, 'visual5_text':T}
FOCUS = [H,B,V,T,A]
HOLD = '0738c4d8a8d18d228b2479e7049d5384d166b3f6f888b0d8e41349e4c8898f2d'
LABEL = {H:'直接输入（最多60页）',B:'BM25 读图',V:'视觉 Top-5 读图',
         T:'视觉 Top-5 读文本',A:'自适应 3～7 页'}
FIELDS = ('qa_model','answer','abstain','model_cited_pages','parsed','tokens_in',
          'tokens_out','latency_s','official_score','origin')
MAX_K = (1,3,5,7,10)


def allocation(visual):
    """仅使用 (qid, visual.pages, visual.scores, visual.complete)。在分组或取批次前执行。"""
    k, fallback, pool = {}, {}, []
    for q,v in visual.items():
        p,s = v['pages'],v.get('scores')
        why=''
        if not v['complete'] or len(p)<20 or not s or len(s)!=len(p):
            why = 'short_or_incomplete'
        else:
            require(all(math.isfinite(x) for x in s[:20]) and
                    all(x>=y for x,y in zip(s[:19],s[1:20])), '视觉分数异常 '+q)
            if s[0]-s[19] <= 1e-8*max(1.,abs(s[0])):
                why='flat_scores'
        if why:
            k[q]=min(5,len(p))
            fallback[q]=why
        else:
            k[q]=3
            for j in range(4,8):
                score=(s[j-1]-s[19])/(s[0]-s[19])
                pool.append((-score,q,j))
    for _,q,j in sorted(pool)[:2*(len(k)-len(fallback))]:
        require(j==k[q]+1, '页面前缀排序异常')
        k[q]=j
    require(sum(k.values())==sum(min(5,len(v['pages'])) for v in visual.values()),
            '未保持视觉 Top-5 的总体页数。')
    return k,fallback


def pending_paths(ds):
    paths=[RUN/ds/'pending.json']
    if ds=='ldu':
        paths.extend([JPEG/'pending.json', MATCHED/'pending.json'])
        paths.extend(sorted(RUN.glob('followup_*/ldu/pending.json')))
    return [p for p in paths if p.exists() or p.is_symlink()]


def show_pending(ds):
    pp=pending_paths(ds)
    for p in pp:
        try:
            obj=read(p)
            short=str(obj.get('request_key') or obj.get('key') or '')[:12]
            if not re.fullmatch('[a-f0-9]{12}',short):
                short='未知'
            print('待核对',p,short,datetime.fromtimestamp(p.stat().st_mtime).astimezone().isoformat(timespec='seconds'))
        except Exception:
            print('待核对文件无法读取',p)
    if pp:
        print('请保留暂停记录。只读分析和免费预览仍可执行。')
    return pp


def saved_ranking(ds,qs):
    root=RUN/ds/'report'
    path=root/'rankings.jsonl'
    require(path.is_file(), '没有历史排名。请使用原向量包或先运行 python -m evidence_lab '+ds)
    if (root/'overview.json').exists():
        info=read(root/'overview.json')
        file=(LDU_DIR if ds=='ldu' else MM_DIR)/'examples.jsonl'
        require(info.get('questions_sha256')==sha(file),'历史排名的题单已变化。')
    items=index(rows(path))
    require(set(items)==set(qs),'历史排名与题单不匹配。')
    result={}
    for q,x in items.items():
        require(x['doc_id']==qs[q]['doc_id'],'历史排名文档不匹配 '+q)
        result[q]={c:x[c] for c in ('bm25','visual') if c in x}
    return result


def load(args):
    ds=args.dataset
    qs,docs=source(ds)
    notes=[]
    old,cache=archives(ds,qs,args,notes)
    qa.load_new(ds,qs,docs,cache)
    ref=RUN/ds/'report'/'rankings.jsonl'
    if (ds=='ldu' and not args.vectors and not (Path.home()/'Downloads/main300_vectors.zip').is_file()
            and ref.is_file()):
        rank=saved_ranking(ds,qs)
        notes.append('向量包未在默认位置，使用已有 report/rankings.jsonl。')
    else:
        rank=ranks(ds,qs,docs,old,args,notes)
    return qs,docs,rank,cache,notes


def make_plan(qs,docs,rank):
    require(set(rank)==set(qs),'排名与题单不一致。')
    visual={}
    for q,x in qs.items():
        n=x['doc_pages']
        require('bm25' in rank[q],'缺少 BM25 排名。')
        for mode,v in rank[q].items():
            ps=v['pages']
            require(pages_ok(ps,n),'排名含重复页或页码越界 '+q)
            if mode=='visual':
                require(len(ps)>=min(n,5) and (not v['complete'] or len(ps)==n),
                        '视觉排序长度异常 '+q)
                visual[q]=v
    k,fb=allocation(visual)
    adaptive_ready=(len(visual)==len(qs) and len(k)>len(fb))
    methods={m:{} for m in FOCUS}
    for q,x in qs.items():
        def add(m,pages,mode='images'):
            if not pages:
                return
            doc=docs[x['doc_id']]['pages']
            lengths=[len(doc[p-1].get('text') or '') for p in pages]
            r=raw_record(x,m,pages,mode)
            r.update(diagnostic=False,empty_text_pages=sum(not (doc[p-1].get('text') or '').strip() for p in pages),
                     text_cut_pages=sum(i>20000 for i in lengths) if mode=='text' else 0)
            methods[m][q]=r
        add(H,head(x['doc_pages']))
        add(B,rank[q]['bm25']['pages'][:5])
        if q in visual:
            p=visual[q]['pages']
            add(V,p[:5])
            add(T,p[:5],'text')
            if adaptive_ready:
                add(A,p[:k[q]])
    if adaptive_ready:
        require(all(methods[A][q]['selected_pages']==visual[q]['pages'][:k[q]] for q in qs),'页序错误。')
    return methods,fb


def attach(ds,plan,cache):
    result={m:{} for m in FOCUS}
    for m,group in plan.items():
        for q,row in group.items():
            x=cache.get(key(row))
            if not x:
                continue
            require(x['qa_model']==MODEL and key(x)==key(row),'请求内容或模型不一致。')
            record=dict(row,original_method=x['method'],shared_input=x['method']!=m,
                        **{k:x[k] for k in FIELDS if k in x})
            result[m][q]=detail(record,ds,True)
    return result


def basic_groups(x):
    yield 'all'
    yield 'short' if x['doc_pages']<=60 else 'long'
    yield 'answerable' if x['is_answerable'] else 'unanswerable'
    if x['is_answerable'] and x['gold_evidence']:
        yield 'single' if len(x['gold_evidence'])==1 else 'multi'
    yield 'modality:'+x['modality']


def grouped(items):
    buckets=defaultdict(list)
    for x in items:
        for g in basic_groups(x):
            buckets[g].append(x)
    return buckets


def flags(a,b):
    return 'gain' if b>a else 'loss' if b<a else ('both_hit' if a else 'both_miss')


def hitflag(x,y):
    if x['all_hit'] is None or y['all_hit'] is None:
        return 'NA'
    return flags(x['all_hit'],y['all_hit'])


def action(x,y):
    i,j=len(x['selected_pages']),len(y['selected_pages'])
    return 'expand' if j>i else 'shrink' if j<i else 'same'


def coverage(plan,rank,fb):
    retrieval=[]
    for m in FOCUS:
        if m==T:
            continue
        enriched=[dict(x,**metric(x)) for x in plan[m].values()]
        for g,items in grouped(enriched).items():
            retrieval.append(dict(method=m,group=g,**stats(items,False)))
    kcurve=[]
    for k in MAX_K:
        sub=[]
        for q,x in plan[V].items():
            v=rank[q]['visual']
            if not v['complete'] and len(v['pages'])<min(k,x['doc_pages']):
                continue
            y=dict(x,selected_pages=v['pages'][:k])
            sub.append(dict(y,**metric(y)))
        if sub:
            kcurve.append(dict(k=k,**stats(sub,False)))
    gaps=[]
    for q,x in plan[V].items():
        g=set(x['gold_evidence'])
        v=rank[q]['visual']
        s=v.get('scores')
        if not (x['is_answerable'] and g and v['complete'] and s and len(s)>=6):
            continue
        p=v['pages']
        gaps.append((s[4]-s[5],q,*[int(g<=set(p[:i])) for i in (3,5,10)]))
    quartiles=[]
    gaps.sort(key=lambda z:(z[0],z[1]))
    for i in range(4):
        subset=gaps[i*len(gaps)//4:(i+1)*len(gaps)//4]
        if subset:
            quartiles.append(dict(quartile=i+1,n=len(subset),hit5=sum(t[3] for t in subset),
                        gained10=sum(t[4]-t[3] for t in subset),lost3=sum(t[3]-t[2] for t in subset)))
    budget=defaultdict(list)
    for q,y in plan[A].items():
        x=plan[V][q]
        for tag in ['all',action(x,y)]:
            budget[tag].append((dict(x,**metric(x)),dict(y,**metric(y))))
    allocation_rows=[]
    for tag,pairs in budget.items():
        count=Counter(hitflag(x,y) for x,y in pairs)
        diff=paired_deltas([(y,x) for x,y in pairs],'all_hit') or {}
        allocation_rows.append(dict(group=tag,n=len(pairs),n_evidence=diff.get('n',0),
                   old_pages=sum(x['pages'] for x,y in pairs),new_pages=sum(y['pages'] for x,y in pairs),
                   hit_before=sum(x['all_hit'] or 0 for x,y in pairs),hit_after=sum(y['all_hit'] or 0 for x,y in pairs),
                   gained=count['gain'],lost=count['loss'],net=count['gain']-count['loss'],
                   fallback=sum(x['qid'] in fb for x,y in pairs),
                   delta_rate=diff.get('difference'),lo95=diff.get('low95'),hi95=diff.get('high95')))
    return retrieval,kcurve,quartiles,allocation_rows


def qa_tables(allrows):
    summary,ct,pair_summary,transitions=[],[],[],[]
    for m,group in allrows.items():
        for tag,sub in grouped(group.values()).items():
            summary.append(dict(method=m,group=tag,**stats(sub,True)))
            if tag!='all':
                continue
            by=defaultdict(list)
            for x in sub:
                name=('all_hit' if x['all_hit'] else 'incomplete') if x['all_hit'] is not None else x['coverage']
                by[name].append(x)
            for label,items in by.items():
                full=[x for x in items if x['is_answerable'] and x['outcome']=='full']
                ct.append(dict(method=m,coverage=label,**stats(items,True),
                         full_cited_all=avg(x.get('cited_hit') for x in full),
                         full_cited_outside=sum(bool(x.get('cited_outside')) for x in full)))
    for m0,m1 in ((H,V),(B,V),(V,T),(V,A)):
        pairs=defaultdict(list)
        for q,x in allrows[m0].items():
            y=allrows[m1].get(q)
            if not (y and x['valid'] and y['valid']):
                continue
            if m1==T:
                require(x['selected_pages']==y['selected_pages'],'图文输入的页序不同。')
            tags=list(basic_groups(x))
            tags.append('hit:'+hitflag(x,y))
            if m1==A:
                tags.append('k:'+action(x,y))
            for tag in tags:
                pairs[tag].append((x,y))
        for tag,sub in pairs.items():
            ans=[(x,y) for x,y in sub if x['is_answerable']]
            un=[(x,y) for x,y in sub if not x['is_answerable']]
            tok=[(x,y) for x,y in sub if x['tokens'] is not None and y['tokens'] is not None]
            delta=paired_deltas([(y,x) for x,y in ans],'common_strict') or {}
            rec=dict(before=m0,after=m1,group=tag,n=len(sub),n_answerable=len(ans),n_unanswerable=len(un),
                n_token_pairs=len(tok),score_delta=delta.get('difference'),score_lo95=delta.get('low95'),
                score_hi95=delta.get('high95'),
                gained=sum(hitflag(x,y)=='gain' for x,y in sub),lost=sum(hitflag(x,y)=='loss' for x,y in sub),
                nonfull_to_full=sum(x['outcome']!='full' and y['outcome']=='full' for x,y in ans),
                full_to_nonfull=sum(x['outcome']=='full' and y['outcome']!='full' for x,y in ans),
                zero_to_full=sum(x['outcome']=='zero' and y['outcome']=='full' for x,y in ans),
                full_to_zero=sum(x['outcome']=='full' and y['outcome']=='zero' for x,y in ans),
                text_empty_questions=sum(y.get('empty_text_pages',0)>0 for x,y in sub) if m1==T else None,
                text_truncated_questions=sum(y.get('text_cut_pages',0)>0 for x,y in sub) if m1==T else None)
            for i,side in enumerate(('before','after')):
                rec['score_'+side]=avg(z[i]['common_strict'] for z in ans)
                rec['full_rate_'+side]=avg(int(z[i]['outcome']=='full') for z in ans)
                rec['false_refusal_'+side]=avg(z[i]['refused'] for z in ans)
                rec['unsupported_rate_'+side]=avg(1-z[i]['refused'] for z in un)
                rec['tokens_'+side]=avg(z[i]['tokens'] for z in tok)
            pair_summary.append(rec)
            if tag=='all':
                cells=Counter((hitflag(x,y),x['outcome'],y['outcome']) for x,y in sub)
                for (hf,ox,oy),n in cells.items():
                    transitions.append(dict(before=m0,after=m1,coverage_change=hf,
                                     outcome_before=ox,outcome_after=oy,n=n))
    return summary,ct,pair_summary,transitions


def records(qs,rank,plan,got,fb,cases):
    for q,x in qs.items():
        v=rank[q].get('visual',{})
        p=v.get('pages',[])
        g=set(x['evidence_pages'])
        pos={page:i for i,page in enumerate(p,1)}
        s=v.get('scores')
        gap=s[4]-s[5] if s and len(s)>=6 else None
        strength=None
        if s and len(s)>=20 and s[0]-s[19]>1e-8*max(1.,abs(s[0])):
            strength=avg((si-s[19])/(s[0]-s[19]) for si in s[:5])
        for m in FOCUS:
            r=plan[m].get(q)
            if not r:
                continue
            z=got[m].get(q)
            row=dict(qid=q,doc_id=x['doc_id'],doc_pages=x['doc_pages'],method=m,answerable=x['is_answerable'],
                category=x.get('doc_type'),modality=r['modality'],format=x.get('answer_format'),
                gold_pages=sorted(g),selected=r['selected_pages'],input_mode=r['input_mode'],
                recall=metric(r)['recall'],all_hit=metric(r)['all_hit'],visual_gap5_6=gap,visual_top5_relative=strength,
                final_gold_rank=max(pos[i] for i in g) if g and g<=set(p) and x['is_answerable'] else None,
                fallback=fb.get(q) if m==A else None,
                action=action(plan[V][q],r) if m==A else None,
                status='missing' if z is None else ('valid' if z['valid'] else 'parse_failed'),
                empty_text_pages=r['empty_text_pages'],text_cut_pages=r['text_cut_pages'])
            if z:
                for name in ('original_method','origin','qa_model','common_strict','outcome','refused',
                             'tokens_in','tokens_out','tokens','model_cited_pages','cited_hit',
                             'cited_outside','flags'):
                    row[name]=z.get(name)
            if cases:
                row.update(question=x['question'],reference=x['answer'],answer=z.get('answer') if z else None)
            yield row


HELP="""论文结果包，按 RQ1～RQ3 排列。分数和比例均为 0～1，小数乘 100 得到百分数，NA 表示缺失或不适用。
00_status.csv 对每个方法核对计划、缓存、有效问答、缺失和解析失败。复用同一份输入的结果可计入多个方法。
01_retrieval.csv 按全体、篇幅、单页/跨页与模态汇总选页。visual5_text 复用 visual5 的页面。
01_k.csv 为同一视觉排名的 K 曲线。01_gap.csv 按第 5、6 名分数差升序分组，第 1 组差最小。
02_qa.csv 按方法与组别报告问答。common_strict_answerable 为 1.1 可答题均分。full_rate 为满分率，
false_refusal 为可答题拒答率，answer_on_unanswerable 为不可答题错误作答率。mean_tokens 为平均总 Token。
02_coverage.csv 区分找齐、未找齐、原生不可答和标注缺失，full/partial/zero/refuse 分别为满分、部分分、零分作答和拒答。
full_cited_all 为满分回答中引用覆盖标注页的比例。不能仅凭引用判断证据是否起作用。
03_budget.csv 在全题单上计算页面预算和找齐变化。shrink/same/expand 为减页、不变、增页。
paired.csv 在两边回答均有效的同题上比较，差值为 after 减 before。只比较可答题均分，拒答和 Token 有独立分母。
查看 visual5 → adaptive3_7 的 all、multi、k:shrink 和 k:expand，或 visual5 → visual5_text 的各 modality 组。
hit:gain 表示从未找齐变成找齐，hit:loss 相反。transitions.csv 逐组记录各类回答变化。
区间按当前配对样本以 PDF 为单位重复抽样 2,000 次，固定已算出的 K，种子 42，探索性分析。
per_question.jsonl 为逐题选页、评分、引用与实际用量。默认不含题干、参考答案与模型原答，若需要可加 --cases。
visual_top5_relative 是视觉前五页相对得分的均值，只适合描述相关性。
01_retrieval 中的选页数按实际入选页计算。相同页数未必意味着相同 Token 或费用，不据此估算实际扣费。
若直接输入尚未跑全，主表请用 paired.csv 的 short 组完整输入子集，或注明长文档仍待补齐。
"""


def export(args,qs,rank,plan,got,fb,notes):
    ds=args.dataset
    retrieval,curve,gaps,budget=coverage(plan,rank,fb)
    summary,ct,paired,trans=qa_tables(got)
    inventory=[]
    for m in FOCUS:
        missing=[r for q,r in plan[m].items() if q not in got[m]]
        ok=[x for x in got[m].values() if x['valid']]
        inventory.append(dict(method=m,questions=len(qs),planned=len(plan[m]),cached=len(got[m]),valid=len(ok),
            not_planned=len(qs)-len(plan[m]),missing=len(missing),parse_failed=len(got[m])-len(ok),
            tokens_known=sum(x['tokens'] is not None for x in ok),
            missing_images=sum(len(x['selected_pages']) for x in missing if x['input_mode']=='images')))
    print('\n方法                 有效/计划   已有缓存    缺失   解析失败   待发图片')
    for row in inventory:
        print(f"{row['method']:<19} {row['valid']:>3}/{row['planned']:<4} {row['cached']:>7} {row['missing']:>7} {row['parse_failed']:>8} {row['missing_images']:>10}")
    if budget:
        z=next(x for x in budget if x['group']=='all')
        print('全题单视觉 Top-5 → 自适应 3～7 的标注找齐数',z['hit_before'],'→',z['hit_after'],
              '总页数',z['old_pages'],'→',z['new_pages'],'回退题数',z['fallback'])
    else:
        print('缺少可用的视觉分数，未把固定选页记作自适应。')
    for m0,m1 in [(B,V),(V,T),(V,A),(H,V)]:
        n=next((r['n'] for r in paired if r['before']==m0 and r['after']==m1 and r['group']=='all'),0)
        print('共同有效问答',m0,'→',m1,n,'题')
    if len(got[A])<len(plan[A]):
        print('自适应问答尚未齐全，已有记录可能来自相同输入的历史缓存。不要使用子集均分代替整体结果。')
    meta=dict(dataset=ds,score=VERSION,n=len(qs),documents=len({x['doc_id'] for x in qs.values()}),
              model=MODEL,contains_answer_text=args.cases,adapter='3..7 full-batch; reference rank 20',
              visual_ranking_sha=digest({q:r.get('visual') for q,r in rank.items()}),
              ordered_plan_sha=digest({m:[key(r) for _,r in sorted(g.items())] for m,g in plan.items()}),
              original_protocol=qa.protocol(ds), active_pending_count=len(pending_paths(ds)),
              visual_score_rank20_available=sum(bool(r.get('visual',{}).get('scores')) and
                  len(r['visual']['scores'])>=20 for r in rank.values()))
    dest=RUN/(ds+'_paper'+('_cases' if args.cases else '')+'.zip')
    RUN.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=RUN) as tmp:
        folder=Path(tmp)
        for name,data in [('00_status',inventory),('01_retrieval',retrieval),('01_k',curve),
                          ('01_gap',gaps),('02_qa',summary),('02_coverage',ct),('03_budget',budget),
                          ('paired',paired),('transitions',trans)]:
            if data:
                table(folder/(name+'.csv'),data)
        save(folder/'meta.json',meta)
        lines(folder/'per_question.jsonl',records(qs,rank,plan,got,fb,args.cases))
        write(folder/'README.txt',HELP)
        file=io.BytesIO()
        with zipfile.ZipFile(file,'w',zipfile.ZIP_DEFLATED) as archive:
            for p in sorted(folder.iterdir()):
                archive.write(p,p.name)
        write(dest,file.getvalue())
    print('已生成',dest,'（含题干与答案）' if args.cases else '（不含题干与答案原文）')
    if all(x['valid']==len(qs) for x in inventory):
        print('五种输入条件均有全量有效问答。再核对 00_status.csv 的 tokens_known 后填入 Token 指标。')
    if any(x['parse_failed'] for x in inventory):
        print('部分缓存无法计分，请用逐题表的 parse_failed 检查，不会自动重发。')
    if not plan[A]:
        print('需要完整视觉排名。LDU 请检查 main300_vectors.zip，MM 请检查本地视觉分数。')


def extract_code(log):
    found=re.findall(r'确认码\s+([0-9a-f]{12})\b',log)
    require(len(found)==1,'未能识别唯一确认码，不生成付费命令。')
    return found[0]


def preview_last():
    """Only preview the prior helper; the user must launch its paid path separately."""
    pp=pending_paths('ldu')
    require(pp==[RUN/'ldu'/'pending.json'] and read(pp[0]).get('request_key')==HOLD,
            '没有这条单独待核对的请求，或有其他待核对记录。先运行 python paper_qa.py 查看状态。')
    require(Path('qa_after.py').is_file() and Path('qa_resume.py').is_file(),
            '请保留原来的 qa_after.py 和 qa_resume.py。')
    command=[sys.executable,'qa_after.py','--retry-one']
    run=subprocess.run(command,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    print('\n'.join(t for t in run.stdout.splitlines() if not t.endswith('--confirm CODE') and '下方 CODE' not in t))
    require(run.returncode==0,'单条预览未通过，没有调用 API。')
    require(re.search(r'新增请求\s+1\s+次，图像\s+5\s+张',run.stdout),'没有得到单次、5 张图的预览。')
    print('只有你接受这条可能重复扣费、且需要补齐时，才执行下行。')
    print('caffeinate -i python -u qa_after.py --retry-one --paid --confirm '+extract_code(run.stdout))


def print_preview(args, plan,docs,cache):
    ds=args.dataset
    m=JOBS[args.job]
    require(plan[m], '此方法无选页计划，请检查视觉分数或题单。')
    if m==A and ds=='ldu' and len(plan[V])==300:
        require(sum(len(x['selected_pages']) for x in plan[A].values())==1500, '全量页面预算异常。')
    missing=[r for r in qa.batch(plan,[m],'all',len(plan[m])) if key(r) not in cache]
    if not missing:
        print('此方法已有全部可用输入的缓存，不重复发送。请看报告中是否存在解析失败。')
        return
    if args.batch:
        # Choose only after the global allocation is frozen. Never recalibrate on the remaining questions.
        chosen={m:{r['qid']:r for r in missing[:args.batch]}}
    else:
        chosen={m:plan[m]}
    request=SimpleNamespace(qa=[m],scope='all',limit=len(chosen[m]),paid=args.paid,confirm=args.confirm)
    print('当前方法为'+LABEL[m]+'。预算已按完整题单确定。',flush=True)
    if args.paid:
        require(not show_pending(ds),'存在待核对记录，本次没有发出新请求。')
        class CheckedClient(qa.QAClient):
            def ask(self,*a,**kw):
                try:
                    return super().ask(*a,**kw)
                except Exception as exc:
                    # Never print raw response or credentials.
                    msg=str(exc).split(' | ',1)[0]
                    status=re.search(r'\b([45]\d\d) (?:Client|Server) Error',msg)
                    category=('HTTP '+status.group(1) if status else '超时' if 'timed out' in msg.lower() else '网络或响应异常')
                    print('请求阶段',category,'。未自动重试，保留标记核对。',flush=True)
                    raise
        with patch.object(qa,'QAClient',CheckedClient):
            qa.run(ds,chosen,docs,cache,request)
    else:
        buf=io.StringIO()
        with redirect_stdout(buf):
            qa.run(ds,chosen,docs,cache,request)
        print(buf.getvalue(),end='')
        if pending_paths(ds):
            print('仍有待核对请求，处理后再预览，不使用本次确认码。')
            return
        cmd=['python','-u','paper_qa.py',args.job]
        if sys.platform=='darwin':
            cmd=['caffeinate','-i',*cmd]
        if ds!='ldu':
            cmd+=['--dataset',ds]
        if args.batch:
            cmd+=['--batch',str(args.batch)]
        if args.vectors:
            cmd+=['--vectors',args.vectors]
        if args.mm_runs!=str(MM_RUNS):
            cmd+=['--mm-runs',args.mm_runs]
        if args.cases:
            cmd+=['--cases']
        cmd+=['--paid','--confirm',extract_code(buf.getvalue())]
        print('核对数量并接受本轮费用后，复制下一整行执行。')
        print(shlex.join(cmd))


@contextmanager
def local_lock(ds):
    # Lock this launcher only. The original exclusive pending marker still guards every live call.
    root=RUN/ds
    root.mkdir(parents=True,exist_ok=True)
    with (root/'.paper_qa.lock').open('a+b') as f:
        if os.name=='nt':
            import msvcrt
            if f.tell()==0:
                f.write(b'x')
                f.flush()
            f.seek(0)
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('job',nargs='?',default='report',choices=['report','last',*JOBS])
    p.add_argument('--dataset',choices=['ldu','mm'],default='ldu')
    p.add_argument('--vectors',help='可选，LongDocURL 的 main300_vectors.zip 位置')
    p.add_argument('--mm-runs',default=str(MM_RUNS))
    p.add_argument('--cases',action='store_true',help='另存含问题、标准答案和模型回答的结果包。')
    p.add_argument('--batch',type=int,help='本轮最多预览或补多少条未缓存请求。不限则预览全部剩余项。')
    p.add_argument('--paid',action='store_true')
    p.add_argument('--confirm')
    args=p.parse_args(argv)
    args.encode_mm=False
    require(VERSION=='1.1','请使用现有 evidence_lab 1.1，不要覆盖 qa.py。')
    require(Path('evidence_lab/qa.py').is_file(),'请从 Deep_Learning 根目录运行。')
    require(args.paid==(args.confirm is not None) and
            (not args.paid or re.fullmatch('[0-9a-f]{12}',args.confirm)),
            '付费必须提供本轮预览的 12 位确认码。')
    require(args.batch is None or args.batch>0,'--batch 需要正数。')
    if args.job in ('report','last'):
        require(not args.paid and not args.batch,'report 和 last 只在本地执行，不接受付费参数。')
    if args.job=='last':
        require(args.dataset=='ldu','last 只用于此次 LongDocURL 暂停。')
        return preview_last()
    ds=args.dataset
    with local_lock(ds):
        qs,docs,rank,cache,notes=load(args)
        plan,fb=make_plan(qs,docs,rank)
        if args.job=='report':
            print('项目评分 1.1。仅做本地统计，不调用 API。')
            for s in notes:
                print(s)
            pp=show_pending(ds)
            export(args,qs,rank,plan,attach(ds,plan,cache),fb,notes)
            if ds=='ldu' and pp==[RUN/ds/'pending.json'] and read(pp[0]).get('request_key')==HOLD:
                print('若其余请求已完成，可用 python paper_qa.py last 免费预览这 1 条。')
        else:
            print_preview(args,plan,docs,cache)
            if args.paid:
                export(args,qs,rank,plan,attach(ds,plan,cache),fb,notes)

if __name__=='__main__':
    try:
        main()
    except (OSError,ValueError,RuntimeError,KeyError,ImportError,zipfile.BadZipFile) as exc:
        sys.exit('停止。'+str(exc))
