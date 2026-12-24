"""Run from the repository root. Default runs are local and read-only on project inputs."""
import argparse
import csv
import io
import json
import sys
import zipfile
from pathlib import Path
from . import VERSION
from .dashboard import render
from .common import (RUN,LDU_DIR,MM_DIR,LDU_PAGES,MM_PAGES,MM_RUNS,JPEG,ENCODER,
                     PROTOCOL,require,source,save,write,read,table,sha,V,B,T,H,KS)
from .ranking import ranks
from .design import plan,summarize_rank,signals,REM,CTRL
from .archive import archives,collect,key
from .score import rescore
from .analysis import report
from .qa import load_new,run

FILES=['inventory.csv','budget.csv','complementarity.csv','signals.csv',
       'qa/coverage_outcomes.csv','qa/removal_control.csv']+[
       f'{group}/{name}.csv' for group in ('retrieval','qa')
       for name in ('summary','paired_deltas','paired_summary','transitions')]


def csv_rows(text):
    return list(csv.DictReader(io.StringIO(text.lstrip('\ufeff'))))


def summarize(out,info):
    n=info['questions']
    ss=[f"数据集 {info['dataset']}    {n} 题    {info['documents']} 篇    {info['pages']} 页",
        f"原生不可答 {info['unanswerable']} 题    可答但无标注页 {info['missing_gold']} 题",
        f"直接输入超 60 页 {info['long']} 题    有完整视觉排名 {info['full_visual']} 题",
        '', '选页    找齐题数 / 有标注可答题数    实际输入总页数']
    for r in csv_rows((out/'retrieval/summary.csv').read_text('utf-8')):
        if r['group']=='all':
            ss.append(f"{r['method']}    {r['all_hit_n']} / {r['n_evidence']}    {r['pages']}")
    ss+=['','固定 Top-5 的漏页原因。只有完整排名能判断扩大到 10 页的效果。']
    for r in csv_rows((out/'budget.csv').read_text('utf-8')):
        if r['group']=='all':
            ss.append(f"{r['retriever']}    标注超过五页 {r['gold_over_5']}    正匹配不足 {r['too_few_candidates']}    排名漏页 {r['rank_miss']}    有完整排名 {r['n_complete']}    第 6～10 名补齐 {r['recovered_6_to_10']}")
    for r in csv_rows((out/'complementarity.csv').read_text('utf-8')):
        if r['group']=='all':
            ss+=['',f"共同可评 {r['n_paired']} 题    都找齐 {r['both']}    仅 BM25 找齐 {r['bm25_only']}    仅视觉找齐 {r['visual_only']}    都漏页 {r['neither']}"]
    ss+=['','问答    已有记录 / 计划题数    缺少请求    缺少图像张数']
    for r in csv_rows((out/'inventory.csv').read_text('utf-8')):
        if r['method'] in (H,V,B,T):
            ss.append(f"{r['method']}    {r['reported']} / {r['eligible']}    {r['missing_requests']}    {r['pending_images']}")
    ss+=['','每组已回答题目可能不同。比较问答得分请看 qa/paired_deltas.csv。',
         '缺少排名不计为漏页。未标注页可能有替代证据，找齐也不代表模型用到了证据。',
         '本轮只做固定预算和诊断，未确定任何自适应策略。']
    write(out/'start_here.txt','\n'.join(ss)+'\n')


def export(out,info):
    save(out/'overview.json',info)
    summarize(out,info)
    data={name:csv_rows((out/name).read_text('utf-8-sig')) for name in FILES}
    render(out/'index.html',{info['dataset']:data})
    dest=RUN/(info['dataset']+'_summary.zip')
    temp=io.BytesIO()
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
        for name in FILES+['overview.json','exclusions.json','start_here.txt','index.html']:
            z.write(out/name,name)
    write(dest,temp.getvalue())
    print('先看',out/'index.html','\n汇总包',dest)


def combine(files):
    require(len(files)==2,'需要两份汇总 ZIP')
    sets={}
    for file in files:
        with zipfile.ZipFile(Path(file).expanduser()) as z:
            require(sum(x.file_size for x in z.infolist())<64*1024*1024,'汇总包过大')
            info=json.loads(z.read('overview.json'))
            require(info['version']==VERSION,'两边请用同一版本程序')
            ds=info['dataset']
            sets[ds]={name:csv_rows(z.read(name).decode('utf-8-sig')) for name in FILES}
    require(set(sets)=={'ldu','mm'},'需要 LDU 和 MM 各一份')
    out=RUN/'comparison'
    for name in FILES:
        table(out/name,[dict(row,dataset=ds) for ds,records in sets.items() for row in records[name]])
    render(out/'index.html',sets)
    print('两个数据集分列汇总，未混算平均值',out)


def doctor(args):
    ld=args.dataset=='ldu'
    folder,pages=(LDU_DIR,LDU_PAGES) if ld else (MM_DIR,MM_PAGES)
    paths=[folder/'examples.jsonl',pages/'docs',pages/'images',
           LDU_DIR/'bm25.json' if ld else Path('data/index/bm25.json')]
    if ld:
        paths += [Path(args.vectors).expanduser() if args.vectors else Path.home()/'Downloads/main300_vectors.zip',
                  PROTOCOL.parent/'train/visual.jsonl',JPEG/'calls']
    else:
        from .archive import RUN_NAMES
        paths += [Path(args.mm_runs)/d/'records.jsonl' for d in RUN_NAMES.values()]
    for p in paths:
        print('存在' if p.exists() else '未找到',p)
    qs,docs=source(args.dataset)
    print('通过题单与页码检查',len(qs),'题',len(docs),'篇。排名、问答文件可以稍后补齐。')


def full_removals(ds,qa,cache):
    """Use only already observed, fully covered, full-score visual baselines."""
    filtered={m:{} for m in (V,REM,CTRL)}
    for q,r in qa.get(V,{}).items():
        if q not in qa.get(REM,{}) or q not in qa.get(CTRL,{}):
            continue
        old=cache.get(key(r))
        if not old or not r['is_answerable'] or not r['gold_evidence']:
            continue
        if not set(r['gold_evidence']).issubset(r['selected_pages']):
            continue
        if rescore(old,ds)['outcome']!='full':
            continue
        for m in filtered:
            filtered[m][q]=qa[m][q]
    require(filtered[V], '没有已缓存且找齐、满分、可做两种移页对照的 visual5 题目。')
    return filtered


def main(argv=None):
    p=argparse.ArgumentParser(description='固定页面预算实验。默认本地分析，不调用 API。')
    sp=p.add_subparsers(dest='dataset',required=True)
    for d in ['ldu','mm']:
        s=sp.add_parser(d)
        s.add_argument('--doctor',action='store_true',help='只检查数据位置与标注页码')
        if d=='ldu':
            s.add_argument('--vectors',help='本机 main300_vectors.zip')
        else:
            s.add_argument('--mm-runs',default=str(MM_RUNS),help='三个历史运行目录的父目录')
            s.add_argument('--encode-mm',action='store_true',help='仅在有本地编码器和页向量的环境中使用')
            s.add_argument('--model',default=ENCODER)
            s.add_argument('--device',default=None)
        s.add_argument('--qa',nargs='+',metavar='METHOD',help='指定共同题目的方法，默认只预览')
        s.add_argument('--only-full',action='store_true',
                       help='仅对已有 visual5 找齐且满分的题做成对移页实验，先筛选再应用 --limit')
        s.add_argument('--limit',type=int,default=0,help='所选方法共享的前 N 道题，含缓存题')
        s.add_argument('--scope',choices=['all','short','long','answerable','unanswerable'],default='all')
        s.add_argument('--paid',action='store_true',help='实际发送缺少的请求，还需确认码')
        s.add_argument('--confirm',help='本次免费预览显示的确认码')
    sp.add_parser('combine').add_argument('files',nargs=2)
    a=p.parse_args(argv)
    ds=a.dataset
    if ds=='combine':
        return combine(a.files)
    require(bool(a.confirm)==a.paid and (not a.paid or a.qa),'付费参数必须与 --qa 和同一次预览的确认码同时提供')
    require(a.qa or (not a.limit and a.scope=='all'),'--scope 或 --limit 仅适用于 --qa')
    require(not a.only_full or (len(a.qa or [])==3 and set(a.qa)=={V,REM,CTRL}),
            '--only-full 只能与 --qa visual5 remove_gold remove_other 一起使用')
    if a.doctor:
        return doctor(a)
    qs,docs=source(ds)
    base=RUN/ds
    out=base/'report'
    notes=['项目评分 1.1。整数和浮点题统一处理合法千分位。原项目评分见 strict_v1。']
    old,cache=archives(ds,qs,a,notes)
    load_new(ds,qs,docs,cache)
    rg=ranks(ds,qs,docs,old,a,notes)
    ret,qa=plan(qs,docs,rg,out)
    cases=summarize_rank(qs,rg,out)
    n=len(qs)
    n_v=sum('visual' in r for r in rg.values())
    n_full=sum(r.get('visual',{}).get('complete',False) for r in rg.values())
    if n_v==0:
        notes.append('未获得视觉排名，只能分析 BM25 和直接输入。请看操作指南中的数据路径。')
    if n_full<n:
        notes.append(f'视觉前五页可用 {n_v}/{n}，完整排名 {n_full}/{n}。缺排名的 K 值不进入分母。')
    if len(qs)!=(300 if ds=='ldu' else 414):
        notes.append(f'当前为 {n} 题，和此前项目子集大小不同。')
    write(out/'notes.txt','\n'.join(notes)+'\n')
    for note in notes:
        print(note)
    report(out/'retrieval',ret,ds,False)
    if a.qa:
        selected=full_removals(ds,qa,cache) if a.only_full else qa
        run(ds,selected,docs,cache,a)
    got=collect(out,qa,cache)
    by=report(out/'qa',got,ds,True)
    signals(cases,by,out)
    info=dict(version=VERSION,dataset=ds,questions=n,documents=len(docs),
              pages=sum(x['num_pages'] for x in docs.values()),
              unanswerable=sum(not x['is_answerable'] for x in qs.values()),
              missing_gold=sum(x['is_answerable'] and not x['evidence_pages'] for x in qs.values()),
              long=sum(x['doc_pages']>60 for x in qs.values()),visual5=n_v,full_visual=n_full,
              image_format='JPEG 1600 q85' if ds=='ldu' else 'PNG',k=list(KS),
              questions_sha256=sha((LDU_DIR if ds=='ldu' else MM_DIR)/'examples.jsonl'))
    export(out,info)


if __name__=='__main__':
    try:
        main()
    except (OSError,ValueError,RuntimeError,KeyError,ImportError,zipfile.BadZipFile) as e:
        sys.exit(f'停止。{e}')
