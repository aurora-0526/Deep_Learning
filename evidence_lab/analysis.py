"""Evidence diagnostics, rescore, and paired question-level comparisons."""
from collections import defaultdict,Counter
from itertools import combinations
from statistics import mean,median
import numpy as np
from .common import V,B,H,T,require,table,lines,pages_ok,index,KS
from .design import REM,CTRL,FIX,TOP,RANDOM
from .score import rescore


def avg(seq):
    v = [x for x in seq if x is not None]
    return mean(v) if v else None


def metric(r):
    s,g = set(r['selected_pages']),set(r['gold_evidence'])
    require(pages_ok(r['selected_pages'],r['doc_pages']) and pages_ok(sorted(g),r['doc_pages']),
            f"页码错误 {r['qid']}")
    ok = r['is_answerable'] and bool(g)
    c = ('unanswerable' if not r['is_answerable'] else 'missing_gold' if not g else
         'all_hit' if g<=s else 'partial_hit' if g&s else 'no_hit')
    return dict(coverage=c, pages=len(s), gold_n=len(g), hits=len(s&g) if ok else None,
                recall=len(s&g)/len(g) if ok else None, all_hit=int(g<=s) if ok else None,
                budget_short=int(len(s)<len(g)) if ok else None,
                evidence_precision=len(s&g)/len(s) if ok and s else None,
                missed=sorted(g-s) if ok else None)


def detail(r,ds,qa):
    d = dict(r,**metric(r))
    if qa:
        d.update(rescore(r,ds))
        cites = r.get('model_cited_pages') or []
        if isinstance(cites,list) and all(str(x).strip().isdigit() for x in cites):
            cs = {int(p) for p in cites}
            d['cited_outside'] = sorted(cs-set(r['selected_pages']))
            if d['recall'] is not None and d['valid'] and not d['refused']:
                d['cited_hit'] = int(set(r['gold_evidence'])<=cs & set(r['selected_pages']))
        else:
            d['flags'] += '|bad_citations'
        ti,to = r.get('tokens_in'),r.get('tokens_out')
        d['tokens'] = ti+to if ti is not None and to is not None and ti+to>0 else None
    return d


def strata(r):
    yield 'all'
    yield 'length:<=60' if r['doc_pages']<=60 else 'length:>60'
    yield 'answerable' if r['is_answerable'] else 'unanswerable'
    if r['recall'] is not None:
        yield 'single' if r['gold_n']==1 else 'multi'
        yield 'budget_short' if r['budget_short'] else 'budget_possible'
        yield 'coverage:'+r['coverage']
        if not r['all_hit']:
            yield 'miss_any'
    yield 'modality:'+r['modality']
    yield 'type:'+str(r.get('doc_type',''))
    yield 'format:'+str(r['answer_format'])
    for v in set(r.get('evidence_sources') or []):
        yield 'source:'+str(v)


def stats(rs,qa):
    elig = [r for r in rs if r['all_hit'] is not None]
    d = dict(n=len(rs), docs=len({r['doc_id'] for r in rs}), n_truncated=sum(bool(r.get('truncated')) for r in rs),
             pages=sum(r['pages'] for r in rs), mean_pages=avg(r['pages'] for r in rs),
             n_evidence=len(elig), all_hit_n=sum(r['all_hit'] for r in elig),
             all_hit=avg(r['all_hit'] for r in elig), recall=avg(r['recall'] for r in elig),
             evidence_precision=avg(r['evidence_precision'] for r in elig),
             too_few_pages=sum(r['budget_short'] for r in elig),
             missed_despite_budget=sum(not r['budget_short'] and not r['all_hit'] for r in elig))
    if not qa:
        return d
    good = [r for r in rs if r['valid']]
    ans = [r for r in good if r['is_answerable']]
    un = [r for r in good if not r['is_answerable']]
    joint = [r for r in ans if r['all_hit'] is not None]
    hit = [r for r in joint if r['all_hit']]
    times = [r['latency_s'] for r in good if r.get('latency_s') is not None]
    c = Counter(r['outcome'] for r in rs)
    d.update(valid=len(good),reused_from_other_method=sum(r.get('shared_input',False) for r in good),
             parse_failed=c['parse_failed'],n_answerable=len(ans),n_unanswerable=len(un),
             common_strict_answerable=avg(r['common_strict'] for r in ans),
             strict_v1_answerable=avg(r['strict_v1'] for r in ans),
             numeric_changed_n=sum(r['strict_v1']!=r['common_strict'] for r in ans),
             list_soft_answerable=avg(r['list_soft'] for r in ans),
             full_rate=avg(r['outcome']=='full' for r in ans),n_joint=len(joint),
             joint_n=sum(r['all_hit'] and r['outcome']=='full' for r in joint),
             joint_rate=avg(int(r['all_hit'] and r['outcome']=='full') for r in joint),
             n_hit_valid=len(hit),full_given_hit=avg(r['outcome']=='full' for r in hit),
             refusal_given_hit=avg(r['refused'] for r in hit),
             empty_text_inputs=sum(r.get('empty_text_pages',0)>0 for r in good if r['input_mode']=='text'),
             cut_text_inputs=sum(r.get('text_cut_pages',0)>0 for r in good if r['input_mode']=='text'),
             mean_tokens_in=avg(r.get('tokens_in') for r in good if r['tokens'] is not None),
             mean_tokens_out=avg(r.get('tokens_out') for r in good if r['tokens'] is not None),
             legacy_answerable=avg(r['legacy_score'] for r in ans),
             full=c['full'],partial=c['partial'],zero=c['zero'],refuse=c['refuse'],
             unanswerable_answered=c['unsupported_answer'],
             correct_refusal=avg(r['refused'] for r in un),
             answer_on_unanswerable=avg(1-r['refused'] for r in un),
             false_refusal=avg(r['refused'] for r in ans),
             n_scoring_flags=sum(bool(r['flags']) for r in good),
             list_protocol_change_n=sum(abs(r["list_soft"]-r["common_strict"])>1e-9 for r in good),
             n_score_changed=sum(abs(r['score_delta'] or 0)>1e-9 for r in good),
             n_tokens=sum(r['tokens'] is not None for r in good),mean_tokens=avg(r['tokens'] for r in good),
             median_api_s=median(times) if times else None,
             cited_all_among_answered=avg(r.get('cited_hit') for r in good),
             n_cites_outside=sum(bool(r.get('cited_outside')) for r in good))
    return d


def paired_deltas(pairs, name):
    docs = defaultdict(list)
    for a,b in pairs:
        if a.get(name) is not None and b.get(name) is not None:
            docs[a['doc_id']].append(a[name]-b[name])
    if not docs:
        return None
    sums = np.array([sum(s) for s in docs.values()],dtype=float)
    ns = np.array([len(s) for s in docs.values()])
    lo=hi=None
    if len(docs)>=2:
        draws = np.random.default_rng(42).integers(0,len(ns),size=(2000,len(ns)))
        lo,hi = np.percentile(sums[draws].sum(axis=1)/ns[draws].sum(axis=1),[2.5,97.5])
    return dict(metric=name,n=int(ns.sum()),docs=len(ns),difference=float(sums.sum()/ns.sum()),
                low95=lo,high95=hi)


def comparisons(by):
    wanted=[(V,B),(V,H),(B,H),(V,T),(REM,V),(CTRL,V),(REM,CTRL),(FIX,V),(TOP,RANDOM)]
    for k in KS:
        if k!=5:
            wanted.extend([(f'visual{k}',V),(f'bm25_{k}',B),(f'visual{k}',f'bm25_{k}')])
    for l,r in wanted:
        if l in by and r in by:
            yield l,r


def pair_tables(out,by,qa):
    delta,changes,paired,cases=[],[],[],[]
    for l,r in comparisons(by):
        a,b=by[l],by[r]
        buckets=defaultdict(list)
        for q,x in a.items():
            if q not in b:
                continue
            y=b[q]
            require(all(x[k]==y[k] for k in ['doc_id','question','gold_evidence','gold_answer',
                    'is_answerable','answer_format','doc_pages']),f'同题标注不一致 {q}')
            if qa:
                require(x['qa_model']==y['qa_model'],'问答模型不一致')
                if l==V and r==T:
                    require(x['selected_pages']==y['selected_pages'],'图文页序不一致')
                if not x['valid'] or not y['valid']:
                    continue
                cases.append(dict(left=l,right=r,qid=q,doc_id=x['doc_id'],question=x['question'],
                    gold=x['gold_answer'],gold_pages=x['gold_evidence'],left_pages=x['selected_pages'],
                    right_pages=y['selected_pages'],left_answer=x.get('answer'),right_answer=y.get('answer'),
                    left_score=x['common_strict'],right_score=y['common_strict'],left_outcome=x['outcome'],
                    right_outcome=y['outcome'],left_coverage=x['coverage'],right_coverage=y['coverage']))
            names=['all','answerable' if x['is_answerable'] else 'unanswerable',
                   'length:<=60' if x['doc_pages']<=60 else 'length:>60','modality:'+x['modality']]
            if x['recall'] is not None:
                names+=['single' if x['gold_n']==1 else 'multi']
            for name in names:
                buckets[name].append((x,y))
        for name,sub in buckets.items():
            tag=dict(left=l,right=r,group=name)
            for i,m in enumerate((l,r)):
                paired.append(dict(**tag,method=m,**stats([pair[i] for pair in sub],qa)))
            e=[(x,y) for x,y in sub if x['all_hit'] is not None]
            obs=dict(**tag,n=len(sub),n_evidence=len(e),
                gained=sum(x['all_hit']>y['all_hit'] for x,y in e),
                lost=sum(x['all_hit']<y['all_hit'] for x,y in e))
            if qa:
                ans=[(x,y) for x,y in sub if x['is_answerable']]
                obs.update(n_answerable=len(ans),
                    right_full=sum(y['outcome']=='full' for x,y in ans),
                    full_to_nonfull=sum(y['outcome']=='full' and x['outcome']!='full' for x,y in ans),
                    nonfull_to_full=sum(y['outcome']!='full' and x['outcome']=='full' for x,y in ans),
                    answer_to_refuse=sum(x['refused']>y['refused'] for x,y in sub),
                    refuse_to_answer=sum(x['refused']<y['refused'] for x,y in sub))
            changes.append(obs)
            for key in ['recall','all_hit','pages']+(['common_strict','list_soft','tokens','refused'] if qa else []):
                if key in ('common_strict','list_soft'):
                    selected=ans
                elif key=='refused' and name not in ('answerable','unanswerable'):
                    continue
                else:
                    selected=sub
                stat=paired_deltas(selected,key)
                if stat:
                    delta.append(dict(**tag,**stat))
    table(out/'paired_summary.csv',paired)
    table(out/'paired_deltas.csv',delta)
    table(out/'transitions.csv',changes)
    if qa:
        table(out/'paired_cases.csv',cases)


def report(out,groups,ds,qa):
    out.mkdir(exist_ok=True,parents=True)
    details,summary,ct,by=[],[],[],{}
    for m,rs in groups.items():
        if not rs:
            continue
        subset=[detail(r,ds,qa) for r in rs]
        by[m]=index(subset)
        details+=subset
        bucket=defaultdict(list)
        for x in subset:
            for g in strata(x):
                bucket[g].append(x)
        for g,items in bucket.items():
            stat=stats(items,qa)
            summary.append(dict(method=m,group=g,**stat))
            if g=='all' and m in (H,V,B,T):
                print('QA' if qa else '选页',m,'n',stat['n'],'找齐',
                      stat['all_hit_n'],'/',stat['n_evidence'],'输入页',stat['pages'],
                      ('可答题均分 '+str(stat['common_strict_answerable'])) if qa else '')
            if qa and (g in ('all','length:<=60','length:>60','single','multi') or g.startswith('modality:')):
                for cov in sorted({x['coverage'] for x in items}):
                    part=[x for x in items if x['coverage']==cov]
                    ct.append(dict(method=m,group=g,coverage=cov,**stats(part,True)))
    lines(out/'details.jsonl',details)
    table(out/'summary.csv',summary)
    if qa:
        table(out/'coverage_outcomes.csv',ct)
        table(out/'rescore_audit.csv',[r for r in details if r['flags'] or abs(r['score_delta'] or 0)>1e-9 or r['list_soft']!=r['common_strict']])
        triples=[]
        for q,x in by.get(REM,{}).items():
            y=by.get(CTRL,{}).get(q)
            z=by.get(V,{}).get(q)
            if y and z and all(t['valid'] for t in (x,y,z)) and z['outcome']=='full':
                triples.append((x,y))
        table(out/'removal_control.csv',[dict(n_original_full=len(triples),
            original_score=1.0 if triples else None,
            remove_gold_score=avg(x['common_strict'] for x,y in triples),
            remove_other_score=avg(y['common_strict'] for x,y in triples),
            drop_gold=sum(x['outcome']!='full' for x,y in triples),
            drop_other=sum(y['outcome']!='full' for x,y in triples),
            delta_score=avg(x['common_strict']-y['common_strict'] for x,y in triples))])
    pair_tables(out,by,qa)
    return by
