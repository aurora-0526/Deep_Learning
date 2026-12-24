#!/usr/bin/env python3
"""LongDocURL main300 | fixed-K QA and the Adaptive-k page baseline.

Add this file next to paper_qa.py (evidence_lab 1.1). Run without flags for
an offline report. Only --paid together with a matching preview can send.
No edits to the project's QA client, ranking, scoring, cache or pending files.

Gap rule independently expressed from Taguchi et al., EMNLP 2025, §3.3.
Reference: megagonlabs/adaptive-k-retrieval @ fc86f12, run_qa.sh.

在 Deep_Learning 根目录运行。下列命令只在本地分析或预览。

    python ldu_k_qa.py report
    python ldu_k_qa.py fixed --k 3 7 --batch 5
    python ldu_k_qa.py fixed --k 3 7 --all
    python ldu_k_qa.py fixed --all
    python ldu_k_qa.py gap60 --batch 5
    python ldu_k_qa.py report --cases

fixed 默认只跑 K=1,3,5,7,9。可选 fixed --k 6 直接比较 5→6。
gap60 独立运行。论文未限页的选页结果只写入 gap_raw.csv。
核对预览数量和费用之后，按需运行终端打印的付费命令。
502 或中断后用相同的免费命令重新预览，已保存和待核对输入都会跳过。
查账且愿意承担再次计费后，可用原任务加 --retry 请求键前12位 单独预览。
例：python ldu_k_qa.py fixed --retry <请求键前12位>
--retry 只处理本脚本留下的请求。如之前用 --k 6 等可选值，补跑也带该值。
价格估计可选，LDU_PRICE_IN 和 LDU_PRICE_OUT 分别为每百万输入和输出 Token 单价。
请勿将 runs/ 目录加入 Git。旧项目不会读取此脚本的新缓存。
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import math
import os
from pathlib import Path
import re
import shlex
import statistics
import sys
import tempfile
import uuid
import zipfile

DS = 'ldu'
OUT = Path('runs/ldu_k_qa')
FIXED = (1, 3, 5, 7, 9)
GAP = 'gap60'
OURS = 'adaptive3_7'
VERSION = '1.0'
EXPECTED_RANK = 'da0db2e5cd283213cc01a71b793320c09133333e0fa9a49fb4901613e168f47c'
EXPECTED_PROTOCOL = 'b6ba2f5cb4f5e8f716d94d9bc450cae12bed274a2590c11687cb780d7211efd3'


def ensure(ok, message):
    if not ok:
        raise ValueError(message)


def gap_k(scores):
    """QA setting. Remove floor(.10*(n-1)) TAIL GAPS, choose first max, add 5."""
    n = len(scores)
    ensure(n > 0 and all(math.isfinite(s) for s in scores), '无有效视觉分数。')
    ensure(all(a >= b for a,b in zip(scores,scores[1:])), '视觉分数没有按降序排列。')
    if n == 1:
        return 1
    end = n-1-int(.1*(n-1))
    pos = max(range(end), key=lambda i: scores[i]-scores[i+1])
    return min(n, pos+1+5)


def mean(seq):
    vals = [x for x in seq if x is not None]
    return statistics.mean(vals) if vals else None


def now():
    return dt.datetime.now().astimezone().isoformat(timespec='seconds')


def imports():
    global paper, qa, cm, ar, analysis
    ensure(Path('paper_qa.py').is_file() and Path('evidence_lab/qa.py').is_file(),
           '请把脚本放在 Deep_Learning 根目录，与 paper_qa.py 并排，从根目录执行。')
    import paper_qa as paper
    from evidence_lab import qa, common as cm, archive as ar, analysis
    ensure(paper.VERSION == '1.1' and paper.A == OURS and paper.V == 'visual5',
           '需要 feat/evidence-baselines 分支的 evidence_lab 1.1 和 paper_qa.py。')
    ensure(cm.MODEL == 'Qwen3-VL-Plus' and cm.BASE == 'https://token.matpool.com/v1',
           '模型或接口已变化，请检查原始实验配置。')


def load_project(args):
    qs, docs = cm.source(DS)
    ensure(len(qs) == 300 and all(x['is_answerable'] and x['evidence_pages'] for x in qs.values()),
           '此脚本针对 LongDocURL main300 的 300 道有证据可答题，请核对题单。')
    rank = paper.saved_ranking(DS, qs)
    for q,x in qs.items():
        v = rank[q].get('visual', {})
        ensure(v.get('complete') and len(v['pages']) == len(v['scores']) == x['doc_pages']
               and cm.pages_ok(v['pages'], x['doc_pages']), '缺少完整视觉页序或分数 '+q)
    rank_id = cm.digest({q:r['visual'] for q,r in rank.items()})
    proto = qa.protocol(DS)
    print('题数', len(qs), '文档', len(docs), '视觉排名', rank_id[:12], '协议', proto[:12],
          '模型', cm.MODEL)
    ensure(rank_id == EXPECTED_RANK, '视觉排名与已验证的 main300 不同，请核对 report/rankings.jsonl。')
    ensure(proto == EXPECTED_PROTOCOL, '原 QA 协议已改变。请核对 evidence_lab/qa.py 与 src/qa/prompts.py 的版本。')
    notes = []
    _, cache = ar.archives(DS, qs, args, notes)
    qa.load_new(DS, qs, docs, cache)
    for s in notes:
        print(s)
    base, _ = paper.make_plan(qs, docs, rank)
    plans = {}
    raw = {}
    # Every action reads the same full ranking. No redistribution within a batch.
    for k in range(1,10):
        name = 'visual'+str(k)
        plans[name] = {} if k != 5 else base[paper.V]
    plans[OURS] = base[OURS]
    plans[GAP] = {}
    for q, x in qs.items():
        v = rank[q]['visual']
        raw[q] = gap_k(v['scores'])
        for name, rows in plans.items():
            if name in (OURS, paper.V):
                continue
            k = min(60,raw[q]) if name == GAP else int(name[6:])
            pages = v['pages'][:k]
            row = cm.raw_record(x, name, pages, 'images')
            pp = docs[x['doc_id']]['pages']
            row.update(diagnostic=False, text_cut_pages=0,
                       empty_text_pages=sum(not (pp[p-1].get('text') or '').strip() for p in pages))
            if name == GAP:
                row.update(gap_uncapped=raw[q], gap_capped=raw[q]>60)
            rows[q] = row
    needed = {ar.key(r) for group in plans.values() for r in group.values()}
    # Read matching recovery calls only, without changing the project's files.
    files = sorted(cm.RUN.glob('followup_*/ldu/calls/*.json')) + sorted((OUT/'calls').glob('*.json'))
    for p in files:
        if p.stem not in needed:
            continue
        r = cm.read(p)
        ensure(ar.key(r) == p.stem and r.get('qa_model') == cm.MODEL and r.get('protocol') == proto,
               '恢复缓存协议或键不一致 '+str(p))
        ar.checked(qs[r['qid']],r)
        ensure(r.get('metadata_sha') == qa.meta_id(r,docs), '恢复缓存页面元数据不同 '+str(p))
        if p.stem in cache:
            prev = cache[p.stem]
            ensure(all(prev.get(f)==r.get(f) for f in ('answer','parsed','abstain')),
                   '同一输入对应不同回答，请先核对 '+str(p))
        else:
            cache[p.stem] = r
    # Freeze the original inputs. Old JPEG imports use the project's archive checks.
    for name, rows in plans.items():
        for q, row in rows.items():
            k = ar.key(row)
            if k in cache:
                old = cache[k]
                ensure(old.get('qa_model')==cm.MODEL and ar.key(old)==k,
                       '已存输入不同 '+q)
                if old.get('protocol'):
                    ensure(old['protocol'] == proto and old['metadata_sha'] == qa.meta_id(row,docs),
                           '缓存协议或页元数据不同 '+q)
    return qs, docs, rank, plans, raw, cache


def check_holds(cache):
    # An unresolved request is never automatically retried, even in another job.
    external, local = set(), {}
    for p in paper.pending_paths(DS):
        data = cm.read(p)
        k = data.get('request_key') or data.get('key') or ''
        ensure(isinstance(k,str) and re.fullmatch('[a-f0-9]{64}',k),
               '旧暂停标记格式未知，先核对 '+str(p))
        external.add(k)
        print('保留原实验暂停记录',p,k[:12],'，不会重发对应输入。')
    for p in sorted((OUT/'attempts').glob('*/*.json')):
        k = p.parent.name
        if k not in cache:
            record = cm.read(p)
            ensure(record['request_key']==k, '异常的本地请求记录 '+str(p))
            local.setdefault(k,[]).append(record)
    return external, local


def score(row, old):
    merged = dict(row, original_method=old['method'],shared_input=row['method']!=old['method'],
                  **{f:old[f] for f in paper.FIELDS if f in old})
    return analysis.detail(merged,DS,True)


def retrieve(x,pages):
    gold = set(x['evidence_pages'])
    return int(gold.issubset(pages)), len(gold.intersection(pages))/len(gold)


def write_report(qs,rank,plans,raw,cache,external,local,cases=False):
    summaries, items, pairs, holds, methods = [], [], [], {}, {}
    diag = []
    for q, n in raw.items():
        pages = rank[q]['visual']['pages'][:n]
        complete, recall = retrieve(qs[q],pages)
        diag.append(dict(qid=q,doc_id=qs[q]['doc_id'],raw_k=n,gap60_k=min(n,60),
                         ours_k=len(plans[OURS][q]['selected_pages']),raw_all_hit=complete,
                         raw_recall=recall,raw_selected=pages))
    print('论文规则（仅检索）总页',sum(raw.values()),'找齐',sum(x['raw_all_hit'] for x in diag),
          '超过60页',sum(n>60 for n in raw.values()),'与原方案同页序',
          sum(x['ours_k']==x['raw_k'] for x in diag))
    print('方法             有效/计划   待核对   未请求   待发图    找齐    QA均分(全量)')
    for name, group in plans.items():
        valid = {}
        methods[name] = valid
        held = missing = images = 0
        per = []
        for q, row in group.items():
            k = ar.key(row)
            old = cache.get(k)
            rec = score(row,old) if old else None
            pages = row['selected_pages']
            hit, recall = retrieve(qs[q],pages)
            if rec and rec['valid']:
                status='valid'
                valid[q]=rec
            elif old or k in local or k in external:
                status = 'old_invalid' if old else 'external' if k in external else 'review'
                held += 1
                hist = local.get(k,[])
                recent = max(hist,key=lambda x:x['started'],default={})
                holds.setdefault(k,dict(qid=q,request_key=k,pages=pages,status=status,
                                      started=recent.get('started'),info=recent.get('state'),
                                      attempts=len(hist),can_retry=status=='review'))
            else:
                missing += 1
                images += len(pages)
                status='missing'
            v = valid.get(q,{})
            item = dict(method=name,qid=q,doc_id=row['doc_id'],gold_n=len(row['gold_evidence']),
                        selected=pages,k=len(pages),gold_pages=row['gold_evidence'],
                        recall=recall,all_hit=hit,status=status,source=old.get('method') if old else None,
                        qa=v.get('common_strict'),outcome=v.get('outcome'),refused=v.get('refused'),
                        tokens_in=v.get('tokens_in'),tokens_out=v.get('tokens_out'),tokens=v.get('tokens'),
                        flags=v.get('flags'),request_key=k)
            if cases:
                item.update(question=row['question'],reference=row['gold_answer'],answer=v.get('answer'))
            per.append(item)
        items.extend(per)
        for label, sub in [('all',per),('single',[x for x in per if x['gold_n']==1]),
                           ('multi',[x for x in per if x['gold_n']>1])]:
            if not sub:
                continue
            good = [x for x in sub if x['status']=='valid']
            done = len(good)==len(sub)
            metrics = dict(method=name,group=label,n=len(sub),valid=len(good),complete=done,
                mean_pages=mean(x['k'] for x in sub),all_hit_n=sum(x['all_hit'] for x in sub),
                all_hit=mean(x['all_hit'] for x in sub),recall=mean(x['recall'] for x in sub),
                qa_score=mean(x['qa'] for x in good) if done else None,
                full_rate=mean(x['outcome']=='full' for x in good) if done else None,
                false_refusal=mean(x['refused'] for x in good) if done else None,
                n_tokens=sum(x['tokens'] is not None for x in good),
                mean_tokens_in=mean(x['tokens_in'] for x in good) if done else None,
                mean_tokens=mean(x['tokens'] for x in good) if done else None,
                missing=sum(x['status']=='missing' for x in sub),
                images_missing=sum(x['k'] for x in sub if x['status']=='missing'),
                held=sum(x['status'] not in ('valid','missing') for x in sub))
            summaries.append(metrics)
            if label=='all':
                text = f"{metrics['qa_score']:.4f}" if done else "—"
                print(f"{name:15} {len(good):3}/{len(sub):3} {held:7} {missing:7} {images:8} {metrics['all_hit_n']:6}    {text}")
    # Differences are paired within qid. Original scorer bootstraps by document.
    main = ['visual'+str(k) for k in FIXED]
    links = list(zip(main,main[1:])) + [('visual'+str(k),'visual'+str(k+1)) for k in range(1,9)]
    links += [('visual5',m) for m in [*main,OURS,GAP] if m!='visual5']+[(OURS,GAP)]
    for a,b in dict.fromkeys(links):
        for label, eligible in [('all',list(qs)),('single',[q for q,x in qs.items() if len(x['evidence_pages'])==1]),
                               ('multi',[q for q,x in qs.items() if len(x['evidence_pages'])>1])]:
            if not eligible:
                continue
            xy = [(methods[a][q],methods[b][q]) for q in eligible if q in methods[a] and q in methods[b]]
            complete = len(xy)==len(eligible)
            # A cache-only subset is selected by the previous method. Suppress its means.
            if not complete:
                pairs.append(dict(before=a,after=b,group=label,target=len(eligible),n_pairs=len(xy),complete=False))
                continue
            delta = analysis.paired_deltas([(y,x) for x,y in xy],'common_strict')
            tok = [y['tokens']-x['tokens'] for x,y in xy if y['tokens'] is not None and x['tokens'] is not None]
            diff = [y['common_strict']-x['common_strict'] for x,y in xy]
            step = int(b[6:])-int(a[6:]) if a.startswith('visual') and b.startswith('visual') else None
            pairs.append(dict(before=a,after=b,group=label,target=len(eligible),n_pairs=len(xy),complete=True,
                delta_score=delta['difference'],lo95=delta['low95'],hi95=delta['high95'],
                win=sum(t>0 for t in diff),tie=sum(t==0 for t in diff),loss=sum(t<0 for t in diff),
                gained_all=sum(not x['all_hit'] and y['all_hit'] for x,y in xy),
                lost_all=sum(x['all_hit'] and not y['all_hit'] for x,y in xy),
                gained_and_improved=sum(not x['all_hit'] and y['all_hit'] and d>0 for (x,y),d in zip(xy,diff)),
                n_tokens=len(tok),delta_tokens=mean(tok),added_fixed_pages=step,
                mean_delta_per_extra_page=delta['difference']/step if step and step>0 else None))
    out = OUT/('cases' if cases else 'report')
    files = {'summary.csv':summaries,'paired.csv':pairs,'items.csv':items,
             'gap_raw.csv':diag,'held.csv':list(holds.values())}
    for f, data in files.items():
        cm.table(out/f,data)
    cm.save(out/'meta.json',dict(version=VERSION,created=now(),dataset='LongDocURL main300',
        ranking=EXPECTED_RANK,protocol=qa.protocol(DS),model=cm.MODEL,score='common_strict 1.1',
        raw_rule='argmax adjacent drop, omit floor(.1*(n-1)) tail gaps, first tie, add 5',
        gap60='same rule with K capped at 60 for QA',fixed=FIXED,include_text=cases,
        raw_pairs_identical_to_ours=sum(x['raw_k']==x['ours_k'] for x in diag)))
    archive=OUT/('ldu_k_cases.zip' if cases else 'ldu_k_results.zip')
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        tmpfile=Path(tmp)/'report.zip'
        with zipfile.ZipFile(tmpfile,'w',zipfile.ZIP_DEFLATED) as z:
            for f in [*files,'meta.json']:
                z.write(out/f,f)
        os.replace(tmpfile,archive)
    print('本地结果',archive,'（含题文与答案）' if cases else '（不含题文和答案）')
    return holds


def plan_request(args,plans,cache,external,local):
    names = [GAP] if args.job=='gap60' else ['visual'+str(k) for k in (args.k or FIXED)]
    rows = qa.batch(plans,names,'all',len(plans[names[0]]))
    if args.retry:
        keys = [k for k in local if k.startswith(args.retry)]
        ensure(len(keys)==1 and keys[0] not in external,'找不到唯一可重试的本脚本请求，先运行 report。')
        items = [r for r in rows if ar.key(r)==keys[0] and keys[0] not in cache]
        ensure(len(items)==1,'该输入不属于所选方法，或已有缓存。请按原方法预览。')
        return names, items
    todo = [r for r in rows if ar.key(r) not in cache and ar.key(r) not in external and ar.key(r) not in local]
    print('所选方法合计可新发',len(todo),'次，共',sum(len(r['selected_pages']) for r in todo),'张图。')
    if args.all:
        return names,todo
    return names,todo[:args.batch or 5]


def estimate(items, plans, cache):
    # The API may bill image tokens nonlinearly. Only a rough order of magnitude.
    inputs, outputs, npx = [],[],0
    for row in items:
        old = cache.get(ar.key(plans[paper.V][row['qid']]),{})
        if old.get('parsed') and old.get('tokens_in') and old.get('tokens_out') is not None:
            inputs.append(old['tokens_in']*len(row['selected_pages'])/5)
            outputs.append(old['tokens_out'])
        npx += len(row['selected_pages'])
    if len(inputs)==len(items):
        ti,to=round(sum(inputs)),sum(outputs)
        print(f'按同题 Top-5 粗估，本批约 {ti:,} 输入、{to:,} 输出 Token。实际按平台记账。')
        if all(os.getenv('LDU_PRICE_'+side) for side in ['IN','OUT']):
            prices=[float(os.environ['LDU_PRICE_'+side]) for side in ['IN','OUT']]
            ensure(all(math.isfinite(x) and x>=0 for x in prices),'单价应为非负数。')
            print(f'按自填的每百万 Token 单价估算，约 {(ti*prices[0]+to*prices[1])/1e6:.3f} 个计费单位，不是上限。')
    return npx


def launch_command(args,code):
    cmd = ['python','-u',Path(__file__).name,args.job]
    if sys.platform=='darwin':
        cmd=['caffeinate','-i',*cmd]
    if args.k:
        cmd+=['--k',*map(str,args.k)]
    if args.retry:
        cmd+=['--retry',args.retry]
    elif args.all:
        cmd+=['--all']
    else:
        cmd+=['--batch',str(args.batch or 5)]
    cmd+=['--paid','--confirm',code]
    return shlex.join(cmd)


def quote(args,names,items,docs,plans,cache,local):
    print('正在本地校验所选页面及 JPEG，尚未发送。', flush=True)
    images, prepared, manifest = {}, [], []
    for i,row in enumerate(items,1):
        k=ar.key(row)
        kw,sizes,h=qa.prepare(DS,docs,row,OUT,images)
        ensure(len(sizes)==len(row['selected_pages']) and list(kw['page_numbers'])==row['selected_pages'],
               '图片数或顺序与计划不同。')
        payload=dict(method=row['method'],qid=row['qid'],key=k,selected=row['selected_pages'],
                     payload_sha=h,meta=qa.meta_id(row,docs),attempts=sorted(x['id'] for x in local.get(k,[])))
        manifest.append(payload)
        prepared.append((row,kw,sizes,payload))
        if i%50==0:
            print('已核验',i,'/',len(items),flush=True)
    ensure(len({x['key'] for x in manifest})==len(items),'本批有重复输入。')
    proposal = dict(version=VERSION,script=cm.sha(Path(__file__)),model=cm.MODEL,protocol=qa.protocol(DS),
                    job=args.job,methods=names,retry=args.retry,requests=manifest)
    code=cm.digest(proposal)[:12]
    file=OUT/'quotes'/(code+'.json')
    total_images=estimate(items,plans,cache)
    print('本批预览', len(items),'次，',total_images,'张图。分布',
          dict(collections.Counter(r['method'] for r in items)),flush=True)
    if args.retry:
        print('此请求之前可能已计费。确认账单且接受可能的重复费用后才能补跑。')
    if args.paid:
        ensure(args.confirm==code and file.is_file() and cm.read(file)==proposal,
               '确认码过期、本批不一致或没有预览。未发送，请重新免费预览。')
    else:
        cm.save(file,proposal)
        cm.table(OUT/'preview.csv',manifest)
        print('免费预览结束。未发送请求。核对后如接受该批费用，复制下面整行。')
        print(launch_command(args,code))
    return code,prepared


def safe_error(exc):
    num = getattr(getattr(exc,'response',None),'status_code',None)
    m=re.search(r'\b([45]\d\d)\b',str(num or '')+' '+str(exc))
    if m:
        return 'HTTP '+m.group(1)
    return type(exc).__name__


def send_batch(code,prepared,docs,cache):
    token=os.getenv('MATPOOL_API_KEY')
    ensure(token and token.strip(),'未设置 MATPOOL_API_KEY，没有发送请求。')
    client=qa.QAClient(base_url=cm.BASE,model=cm.MODEL,api_key=token,max_tokens=512,
                       temperature=0.,timeout_s=180,max_retries=0)
    for i,(row,kw,sizes,data) in enumerate(prepared,1):
        k=data['key']
        dest=OUT/'calls'/(k+'.json')
        ensure(not dest.exists() and k not in cache and not (cm.RUN/DS/'calls'/dest.name).exists(),
               '出现新缓存，已停止。请重新预览。')
        # Check the actual bytes just before handing local image files to the existing client.
        ensure(cm.digest([qa.protocol(DS),k,[cm.sha(p) for p in kw['page_images']]])==data['payload_sha'],
               '待发 JPEG 已发生变化，请重新预览。')
        ext, pending=check_just_this_key(k)
        ensure(not ext and pending==data['attempts'],'出现新的待核对请求，已停止。')
        aid=uuid.uuid4().hex
        marker=OUT/'attempts'/k/(aid+'.json')
        state=dict(id=aid,started=now(),request_key=k,method=row['method'],qid=row['qid'],
                   selected_pages=row['selected_pages'],preview=code,state='pending')
        # Persist *before* sending. A marker without a valid saved call holds this key.
        cm.save(marker,state)
        try:
            response=client.ask(**kw)
            saved=dict(row,qa_model=cm.MODEL,origin='ldu_k_qa',answer=response.get('answer',''),
                abstain=response.get('abstain',False),model_cited_pages=response.get('evidence_pages',[]),
                parsed=response.get('parsed',False),tokens_in=response.get('tokens_in'),
                tokens_out=response.get('tokens_out'),latency_s=response.get('latency_s'),
                protocol=qa.protocol(DS),metadata_sha=data['meta'],image_sizes=sizes,
                payload_sha=data['payload_sha'],used_for=[row['method']])
            if not saved['parsed'] or not score(row,saved)['valid']:
                cm.save(OUT/'invalid'/k/(aid+'.json'),saved)
                state.update(state='invalid',ended=now())
                cm.save(marker,state)
                raise RuntimeError('无法解析或评分')
            cm.save(dest,saved)
            cache[k]=saved
            state.update(state='saved',ended=now())
            cm.save(marker,state)
        except (Exception,KeyboardInterrupt) as exc:
            err='解析失败' if state['state']=='invalid' else safe_error(exc)
            if state['state']=='pending':
                state.update(state=err,ended=now())
                try:
                    cm.save(marker,state)
                except OSError:
                    pass
            raise RuntimeError(f'{err}，已暂停。请求 {k[:12]}，未自动重发。先运行 python ldu_k_qa.py report 查看。') from None
        print(f'[{i}/{len(prepared)}] 已保存',row['method'],row['qid'],len(row['selected_pages']),'页',flush=True)


def check_just_this_key(k):
    # Other experiments' unrelated pending markers remain untouched.
    external=False
    for p in paper.pending_paths(DS):
        obj=cm.read(p)
        key=obj.get('request_key') or obj.get('key')
        ensure(isinstance(key,str) and len(key)==64,'旧暂停记录无法确认。')
        external |= key==k
    attempts=sorted(p.stem for p in (OUT/'attempts'/k).glob('*.json'))
    return external,attempts


def run(args):
    qs,docs,rank,plans,raw,cache=load_project(args)
    external,local=check_holds(cache)
    holds=write_report(qs,rank,plans,raw,cache,external,local,args.cases)
    print('默认 fixed 仅含 1、3、5、7、9。其余偶数 K 和 gap60 只在单独指定时才会请求。')
    for anchor in (paper.V, OURS):
        n=sum(bool(cache.get(ar.key(r),{}).get('parsed')) for r in plans[anchor].values())
        if n < len(qs):
            print(f'注意：原 {anchor} 只识别到 {n}/{len(qs)} 条可解析缓存。若以前已跑完，先检查项目目录及历史结果，避免重复付费。')
    for k,v in list(holds.items())[:12]:
        print('待核对', k[:12], v['qid'],v['info'] or v['status'])
    if args.job=='report':
        print('仅本地统计，未发请求。')
        return
    names,items=plan_request(args,plans,cache,external,local)
    if not items:
        print('本次无可自动发送的请求。若有待核对项请查看 report/held.csv。')
        return
    if args.job=='gap60':
        print('独立附加实验。按最大分差加 5 页，再将每题上限设为 60 页。')
    if args.paid:
        ensure(os.environ.get('MATPOOL_API_KEY','').strip(),'未设置 MATPOOL_API_KEY，没有发送请求。')
    code,prepared=quote(args,names,items,docs,plans,cache,local)
    if args.paid:
        try:
            send_batch(code,prepared,docs,cache)
        finally:
            ext,local=check_holds(cache)
            write_report(qs,rank,plans,raw,cache,ext,local)


def cli(argv=None):
    ap=argparse.ArgumentParser(description='LongDocURL main300，默认免费。report 汇总，fixed 固定 K，gap60 单独运行论文变体。')
    ap.add_argument('job',nargs='?',choices=['report','fixed','gap60'],default='report')
    ap.add_argument('--k',nargs='+',type=int,choices=range(1,10),help='限定 fixed 的 K，默认 1 3 5 7 9')
    mode=ap.add_mutually_exclusive_group()
    mode.add_argument('--batch',type=int,help='最多新增请求数，默认 5')
    mode.add_argument('--all',action='store_true',help='本轮选取全部剩余可发请求')
    mode.add_argument('--retry',metavar='PREFIX',help='已查账后，单独预览或确认一个本脚本暂停的请求')
    ap.add_argument('--cases',action='store_true',help='report 额外输出含题文、参考答案和回答的明细包')
    ap.add_argument('--paid',action='store_true')
    ap.add_argument('--confirm',help='仅在本批确认付费时使用')
    args=ap.parse_args(argv)
    ensure(args.job=='fixed' or not args.k,'--k 只用于 fixed。')
    ensure(not args.k or len(set(args.k))==len(args.k),'--k 有重复值。')
    ensure(args.job=='report' or not args.cases,'--cases 只用于 report。')
    ensure(args.job!='report' or not (args.paid or args.confirm or args.all or args.batch is not None or args.retry),
           'report 仅做本地分析。')
    ensure(args.batch is None or args.batch>0,'--batch 需要正数。')
    ensure(args.retry is None or re.fullmatch('[0-9a-f]{12,64}',args.retry),'请用请求键前 12 位或完整键。')
    ensure(args.paid==(args.confirm is not None) and (not args.paid or re.fullmatch('[0-9a-f]{12}',args.confirm)),
           '必须同时使用 --paid 和本批 12 位 --confirm。')
    args.dataset=DS
    args.mm_runs='runs/mmlongbench'
    imports()
    with paper.local_lock(DS):
        run(args)


if __name__=='__main__':
    try:
        cli()
    except BlockingIOError:
        sys.exit('项目正在运行其他问答任务，请在其停止后预览。')
    except KeyboardInterrupt:
        sys.exit('已中断。重新运行 report 核查进度。')
    except (ValueError,RuntimeError,KeyError,OSError,ImportError,AttributeError,TypeError) as e:
        sys.exit('停止。'+str(e))
