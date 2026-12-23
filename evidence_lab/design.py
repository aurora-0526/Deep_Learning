"""Identical question sets and page interventions for both datasets."""
import random
from collections import defaultdict, Counter
from statistics import mean
from .common import (V,B,H,T,BT,KS,head,raw_record,digest,table,lines,save,require,modality)

REM, CTRL, FIX = 'remove_gold','remove_other','repair_gold'
TOP, RANDOM = 'unanswerable_top','unanswerable_random'


def plan(qs,docs,ranks,out):
    retrieval,qa = defaultdict(list),defaultdict(dict)
    omitted = Counter()
    for q,x in qs.items():
        n=x['doc_pages']
        g=set(x['evidence_pages'])
        doc=docs[x['doc_id']]['pages']
        def add(method,ps,mode='images',retrieve=False,diagnostic=False):
            r=raw_record(x,method,ps,mode)
            if retrieve:
                retrieval[method].append(r)
            if not ps:
                omitted[method+':no_pages']+=1
                return
            qa[method][q]=dict(r,diagnostic=diagnostic,
                empty_text_pages=sum(not (doc[p-1].get('text') or '').strip() for p in ps),
                text_cut_pages=sum(len(doc[p-1].get('text') or '')>20000 for p in ps) if mode=='text' else 0)
        add(H,head(n),retrieve=True)
        for name,prefix in [('bm25','bm25_'),('visual','visual')]:
            rank=ranks[q].get(name)
            for k in KS:
                m=prefix+str(k)
                if rank is None or (not rank['complete'] and len(rank['pages'])<min(k,n)):
                    omitted[m+':rank_unavailable']+=1
                    continue
                ps=rank['pages'][:k]
                add(m,ps,retrieve=True)
                if k==5:
                    if name=='visual':
                        add(T,ps,'text')
                    else:
                        add(BT,sorted(ps),'text')
        if 'visual' not in ranks[q]:
            continue
        ps=ranks[q]['visual']['pages'][:5]
        pool=sorted(set(range(1,n+1))-set(ps))
        rng=random.Random(int(digest([42,x['doc_id'],q]),16))
        if not x['is_answerable']:
            if n<10:
                omitted['unanswerable:under10']+=1
                continue
            add(TOP,sorted(ps),diagnostic=True)
            add(RANDOM,sorted(rng.sample(pool,5)),diagnostic=True)
            continue
        if not g:
            omitted['intervention:missing_gold']+=1
            continue
        # Analyze equal-sized swaps only. No reference pages enter a deployable method.
        other=[i for i in reversed(range(len(ps))) if ps[i] not in g]
        if g.issubset(ps):
            if not other or not pool:
                omitted['remove:no_matched_control']+=1
                continue
            replacement=rng.choice(pool)
            hit=max(i for i,p in enumerate(ps) if p in g)
            for method,pos in ((REM,hit),(CTRL,other[0])):
                changed=ps.copy()
                changed[pos]=replacement
                add(method,changed,diagnostic=True)
        elif len(g)<=len(ps):
            changed=ps.copy()
            for i,p in zip(other,sorted(g-set(ps))):
                changed[i]=p
            require(g.issubset(changed),'补页检查失败')
            add(FIX,changed,diagnostic=True)
        else:
            omitted['repair:budget_too_small']+=1
    save(out/'exclusions.json',dict(omitted))
    lines(out/'qa_plan.jsonl',(r for group in qa.values() for r in group.values()))
    lines(out/'rankings.jsonl',(dict(qid=q,doc_id=qs[q]['doc_id'],**v) for q,v in ranks.items()))
    return retrieval,qa


def summarize_rank(qs,ranks,out):
    rows=[]
    for q,x in qs.items():
        g=set(x['evidence_pages'])
        a=x['is_answerable'] and bool(g)
        n=x['doc_pages']
        item=dict(qid=q,doc_id=x['doc_id'],doc_pages=n,answerable=x['is_answerable'],
                  modality=modality(x['evidence_sources']),gold_n=len(g),gold_pages=sorted(g),
                  source=x['evidence_sources'],task=x['doc_type'],answer_format=x['answer_format'],
                  head_lost=int(max(g)>60) if a else None)
        for key,r in ranks[q].items():
            ps=r['pages']
            s=r['scores']
            pos={p:i for i,p in enumerate(ps,1)}
            gs=[pos.get(p) for p in sorted(g)]
            last=max(gs) if a and all(gs) else None
            reason=('hit' if g.issubset(ps[:5]) else 'gold_over_5' if len(g)>5 else
                    'insufficient_candidates' if len(ps)<len(g) else 'rank_miss') if a else None
            item.update({key+'_pages5':ps[:5],key+'_gold_ranks':gs if a else None,
                         key+'_last_rank':last,key+'_status5':reason,
                         key+'_complete':int(r['complete']),
                         key+'_score1':s[0] if s else None,
                         key+'_gap1_2':s[0]-s[1] if s and len(s)>1 else None,
                         key+'_gap5_6':s[4]-s[5] if s and len(s)>5 else None,
                         key+'_extra_at_10':len((set(ps[5:10]) & g)) if a and r['complete'] else None})
        if 'visual' in ranks[q]:
            b,v=set(item['bm25_pages5']),set(item['visual_pages5'])
            item['overlap']=len(b&v)
            if a:
                item['joint_group']=('both' if g<=b and g<=v else 'bm25_only' if g<=b else
                                     'visual_only' if g<=v else 'neither')
                item['missing_found_by_bm25']=len((g-v)&b)
                item['union_hit']=int(g<=b|v)
                item['can_repair_one']=int(len(g)<=len(v) and len(g-v)==1 and g<=b|v)
        rows.append(item)
    table(out/'rank_cases.csv',rows)
    groups=defaultdict(list)
    for r in rows:
        if r['head_lost'] is None:
            continue
        for group in ('all','single' if r['gold_n']==1 else 'multi',
                      'length:<=60' if r['doc_pages']<=60 else 'length:>60',
                      'modality:'+r['modality']):
            groups[group].append(r)
    parts,paired=[],[]
    for group,rr in groups.items():
        for key in ('bm25','visual'):
            sub=[r for r in rr if r.get(key+'_status5')]
            if not sub:
                continue
            full=[r for r in sub if r[key+'_complete']]
            counts=Counter(r[key+'_status5'] for r in sub)
            parts.append(dict(group=group,retriever=key,n=len(sub),hit5=counts['hit'],
                gold_over_5=counts['gold_over_5'],too_few_candidates=counts['insufficient_candidates'],
                rank_miss=counts['rank_miss'],n_complete=len(full),
                n_incomplete=len(sub)-len(full),
                hit_within3=sum((r[key+'_last_rank'] or 999999)<=3 for r in sub),
                recovered_6_to_10=sum(6<=(r[key+'_last_rank'] or 0)<=10 for r in full) if full else None,
                miss_at10=sum((r[key+'_last_rank'] or 999999)>10 for r in full) if full else None))
        sub=[r for r in rr if 'joint_group' in r]
        c=Counter(r['joint_group'] for r in sub)
        paired.append(dict(group=group,n_eligible=len(rr),head_lost=sum(r['head_lost'] for r in rr),
            n_paired=len(sub),both=c['both'],bm25_only=c['bm25_only'],visual_only=c['visual_only'],
            neither=c['neither'],union_hit=sum(r['union_hit'] for r in sub),
            visual_miss_bm25_adds=sum(r['missing_found_by_bm25']>0 for r in sub),
            one_swap_upper_bound=sum(r['can_repair_one'] for r in sub)))
    table(out/'budget.csv',parts)
    table(out/'complementarity.csv',paired)
    return rows


def signals(cases,got,out):
    # Descriptive groups. No threshold here is applied to retrieval.
    results=[]
    for col in ['visual_gap1_2','visual_gap5_6','bm25_gap5_6','overlap']:
        usable=[r for r in cases if r.get(col) is not None and r.get('joint_group')]
        if not usable:
            continue
        values=sorted(r[col] for r in usable)
        cuts=[values[(len(values)-1)*i//4] for i in (1,2,3)]
        buckets=defaultdict(list)
        for r in usable:
            buckets[sum(r[col]>t for t in cuts)+1].append(r)
        for i,rr in sorted(buckets.items()):
            full=[r for r in rr if r['visual_complete']]
            qa=[got[V][r['qid']] for r in rr if r['qid'] in got.get(V,{}) and got[V][r['qid']]['valid']]
            results.append(dict(signal=col,quartile=i,n=len(rr),minimum=min(r[col] for r in rr),
              maximum=max(r[col] for r in rr),visual5_all_hit=mean(r['visual_status5']=='hit' for r in rr),
              bm25_only=sum(r['joint_group']=='bm25_only' for r in rr),
              n_complete=len(full),recovered_6_to_10=sum(6<=(r['visual_last_rank'] or 0)<=10 for r in full) if full else None,
              valid_qa=len(qa),visual5_score=mean(r['common_strict'] for r in qa) if qa else None,
              visual5_refusal=mean(r['refused'] for r in qa) if qa else None))
    table(out/'signals.csv',results)
