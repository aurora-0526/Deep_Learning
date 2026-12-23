"""Read-only import of the two known project layouts. Keep archive lineage."""
from pathlib import Path
from .common import (read,rows,digest,sha,require,index,head,BASE,MODEL,MM_RUNS,JPEG,
                     MATCHED,PROTOCOL,V,B,H,T,BT,table)
from .ranking import validate

RUN_NAMES={'visual_rag':'20261218_143147_visual_rag',
           'text_rag':'20261218_185406_text_rag_main',
           'full_context':'20261219_233807_full_context_main'}
CONFIG=dict(base_url=BASE,model=MODEL,max_tokens=512,temperature=0.0)
PROMPT = Path('src/qa/prompts.py')


def key(r):
    return digest([r[k] for k in ('qid','doc_id','question','input_mode','selected_pages')])


def compatible(cfg):
    return all(cfg.get(k)==v for k,v in CONFIG.items())


def checked(x,r):
    validate(r,x)
    require(all(r.get(k)==x[k] for k in ['question','is_answerable','answer_format','doc_pages'])
            and str(x['answer'])==str(r['gold_answer']), f"历史题目或标注不一致 {x['qid']}")


def archives(ds,qs,args,notes):
    ranks,cache={},{}
    def accept(r,origin,ok):
        if r['qid'] not in qs:
            return
        q=r['qid']
        checked(qs[q],r)
        m=r['method']
        ps=r['selected_pages']
        if m in ('visual_rag','visual') and r['input_mode']=='images':
            ranks['visual',q]=r
        if m in ('text_rag','bm25','text'):
            ranks['bm25',q]=r
        if not ok or r.get('qa_model')!=MODEL or not r.get('parsed') in (True,False):
            return
        if m in ('full_context','full') and ps!=head(r['doc_pages']):
            return
        if r['input_mode']=='text':
            # Historical build_user_content sorted texts before the model saw them.
            r=dict(r,selected_pages=sorted(ps))
        k=key(r)
        if k not in cache:
            cache[k]=dict(r,origin=origin)
    if ds=='mm':
        for m,folder in RUN_NAMES.items():
            root=Path(args.mm_runs)
            base=root/folder
            path=base/'records.jsonl'
            if not path.is_file():
                notes.append('未找到历史记录 '+str(path))
                continue
            cfg=read(base/'config.json') if (base/'config.json').exists() else {}
            ok=compatible(cfg.get('qa',{})) and '--dummy' not in cfg.get('run',{}).get('argv',[])
            if not ok:
                notes.append(folder+' 缺少匹配的 config.json 或是模拟运行，仅保留可用排名。')
            if m!='full_context':
                require(cfg.get('retrieval',{}).get('top_k',5)==5,'历史实验并非 Top-5')
            all_rows=index(rows(path))
            for r in all_rows.values():
                require(r['method']==m and r['input_mode']==('text' if m=='text_rag' else 'images'),
                        '旧方法与输入模式不一致 '+folder)
                accept(r,folder,ok)
            notes.append(f'{m} 读取 {len(all_rows)} 条。历史日志无法单独验证当时的提示词和图像字节。')
    else:
        settings=JPEG/'settings.json'
        if not settings.is_file():
            notes.append('未找到旧 JPEG 设置 '+str(settings))
            return ranks,cache
        meta=read(settings)
        orig=MATCHED/'plan.json'
        protocol=read(PROTOCOL) if PROTOCOL.exists() else {}
        ok=(meta.get('edge')==1600 and meta.get('quality')==85 and meta.get('subsampling')==2 and
            orig.exists() and meta.get('plan')==sha(orig) and
            read(orig).get('prompt')==sha(PROMPT) and read(orig).get('protocol')==digest(protocol)
            and compatible(protocol.get('config',{}).get('qa',{})))
        if not ok:
            notes.append('JPEG 历史配置、提示词或题单无法验证。保留可用排名，未导入这些答案。')
        for p in sorted((JPEG/'calls').glob('*.json')):
            item=read(p)
            r=item['row']
            require(item['condition']==JPEG.name and p.stem==key(r),'旧 JPEG 缓存键异常 '+str(p))
            accept(r,'jpeg_qa/'+JPEG.name,ok)
    notes.append(f'配置匹配的历史请求 {len(cache)} 条，仍需匹配实际输入。')
    return ranks,cache


def collect(out,plan,cache):
    got,missing,inventory={},[],[]
    core={H,V,B,T,BT}
    equivalent={H:{'full','full_context'},B:{'bm25'},V:{'visual','visual_rag'},T:set(),BT:{'text','text_rag'}}
    for m,group in plan.items():
        valid_rows=[]
        for q,r in group.items():
            k=key(r)
            old=cache.get(k)
            if old is None:
                missing.append(dict(method=m,qid=q,n_pages=len(r['selected_pages']),mode=r['input_mode']))
                continue
            # Do not show cherry-picked incidental input overlap as a completed diagnostic.
            if m not in core and m not in old.get('used_for',[]):
                continue
            fields=('qa_model','answer','model_cited_pages','abstain','parsed','tokens_in','tokens_out',
                    'latency_s','official_score','origin','image_sizes','payload_sha')
            other=old['method']!=m and old['method'] not in equivalent.get(m,set())
            valid_rows.append(dict(r,original_method=old['method'],shared_input=other,
                                   **{f:old[f] for f in fields if f in old}))
        if valid_rows:
            got[m]=valid_rows
        misses=[r for r in missing if r['method']==m]
        inventory.append(dict(method=m,eligible=len(group),reported=len(valid_rows),
          archived=sum(r['origin']!='new' for r in valid_rows),
          reused_from_other_method=sum(r['shared_input'] for r in valid_rows),missing_requests=len(misses),
          pending_images=sum(r['n_pages'] for r in misses if r['mode']=='images'),
          pending_text_calls=sum(r['mode']=='text' for r in misses)))
    table(out/'missing.csv',missing)
    table(out/'inventory.csv',inventory)
    return got
