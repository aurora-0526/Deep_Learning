"""Opt-in QA. New requests always require a matching content preview. No retries."""
from collections import defaultdict
from pathlib import Path
from io import BytesIO
import os

from src.qa.client import QAClient
from src.qa.prompts import build_user_content
from .common import (RUN,LDU_PAGES,MM_PAGES,BASE,MODEL,MATCHED,JPEG,sha,save,read,require,
                     digest,write,table)
from .archive import key,checked,CONFIG,PROMPT


def ordered_text(r,doc):
    # QAClient.ask applies build_user_content once more. Append each individual
    # section verbatim to avoid its default multi-page numeric sort.
    stem=build_user_content('')
    def section(i):
        s=build_user_content('',{i:doc['pages'][i-1].get('text','')})
        require(s.startswith(stem),'文本模板已变更')
        return s[len(stem):]
    return r['question']+''.join(section(i) for i in r['selected_pages'])


def protocol(ds):
    return digest([ds,CONFIG,sha(PROMPT),sha(Path(__file__)), 'edge1600_q85' if ds=='ldu' else 'png'])


def meta_id(r,docs):
    doc=docs[r['doc_id']]
    return digest([doc['pages'][p-1] for p in r['selected_pages']])


def load_new(ds,qs,docs,cache):
    base=RUN/ds
    proto=protocol(ds)
    for p in sorted((base/'calls').glob('*.json')):
        row=read(p)
        require(row['protocol']==proto and key(row)==p.stem and row['qa_model']==MODEL,
                '新问答配置或缓存键已变更 '+str(p))
        checked(qs[row['qid']],row)
        require(row['metadata_sha']==meta_id(row,docs),'问答输入的元数据已变更')
        cache[p.stem]=row
    if (base/'assigned.json').exists():
        for k,methods in read(base/'assigned.json').items():
            if k in cache:
                cache[k]['used_for']=methods


def image(ds,page,base):
    from PIL import Image
    src=Path(page['image'])
    root=(LDU_PAGES if ds=='ldu' else MM_PAGES)/'images'
    require(src.is_file() and src.resolve().is_relative_to(root.resolve())
            and src.suffix.lower()=='.png',f'未找到原始 PNG 或图片不在预期目录 {src}')
    raw_sha=sha(src)
    if page.get('sha256'):
        require(page['sha256']==raw_sha,'原图哈希已变更 '+str(src))
    path=src
    with Image.open(src) as im:
        require(im.format=='PNG','输入格式应为 PNG')
        if ds=='ldu':
            rgb=im.convert('RGB')
            rgb.thumbnail((1600,1600),Image.Resampling.LANCZOS)
            b=BytesIO()
            rgb.save(b,format='JPEG',quality=85,subsampling=2,optimize=True)
            path=base/'jpeg'/(raw_sha+'.jpg')
            if not path.exists() or path.read_bytes()!=b.getvalue():
                write(path,b.getvalue())
            size=list(rgb.size)
        else:
            size=list(im.size)
    return path,size,sha(path)


def prepare(ds,docs,row,base,images):
    doc=docs[row['doc_id']]
    if row['input_mode']=='text':
        text=ordered_text(row,doc)
        return dict(question=text),[],digest([protocol(ds),build_user_content(text)])
    media=[]
    for p in row['selected_pages']:
        k=(row['doc_id'],p)
        if k not in images:
            images[k]=image(ds,doc['pages'][p-1],base)
        media.append(images[k])
    kwargs=dict(question=row['question'],page_numbers=row['selected_pages'],page_images=[t[0] for t in media])
    return kwargs,[t[1] for t in media],digest([protocol(ds),key(row),[t[2] for t in media]])


def batch(plan,methods,scope,limit):
    require(methods and limit>0,'请给出方法和正数 --limit（共同题目数上限）')
    require(all(m in plan for m in methods),'方法不存在或没有合格样本。可选 '+', '.join(plan))
    common=set.intersection(*(set(plan[m]) for m in methods))
    by_doc=defaultdict(list)
    for q in sorted(common,key=lambda q:digest([42,q])):
        r=plan[methods[0]][q]
        if scope=='short' and r['doc_pages']>60 or scope=='long' and r['doc_pages']<=60:
            continue
        if scope=='answerable' and not r['is_answerable'] or scope=='unanswerable' and r['is_answerable']:
            continue
        by_doc[r['doc_id']].append(q)
    require(by_doc,'当前范围没有可配对问题')
    order=[v[i] for i in range(max(map(len,by_doc.values()))) for v in by_doc.values() if i<len(v)]
    return [plan[m][q] for q in order[:limit] for m in methods]


def run(ds,plan,docs,cache,args):
    base=RUN/ds
    requests=batch(plan,args.qa,args.scope,args.limit)
    todo,used,images={},defaultdict(set),{}
    for r in requests:
        k=key(r)
        used[k].add(r['method'])
        if k not in cache and k not in todo:
            todo[k]=(r,*prepare(ds,docs,r,base,images))
    code=digest([ds,args.qa,args.scope,args.limit,sorted(used),[(k,v[-1]) for k,v in todo.items()]])[:12]
    preview=[dict(qid=r['qid'],methods=sorted(used[k]),mode=r['input_mode'],pages=r['selected_pages'],
              image_sizes=sizes,sha=h) for k,(r,kw,sizes,h) in todo.items()]
    table(base/'preview.csv',preview)
    print('预览',len({r['qid'] for r in requests}),'题，新增请求',len(todo),'次，图像',
          sum(len(x['image_sizes']) for x in preview),'张。确认码',code,flush=True)
    # A free preview may register a diagnostic based entirely on archived inputs.
    if args.paid:
        require(args.confirm==code,'预览与本次待发内容不一致，请重新免费预览')
    if not args.paid and todo:
        print('只做预览。未发送请求。')
        return
    pending=base/'pending.json'
    if todo:
        require(not pending.exists() and (ds!='ldu' or
                not any((p/'pending.json').exists() for p in (JPEG,MATCHED))),
                '有未确认请求，请先核对账单和缓存，不会重发。')
        secret=os.environ.get('MATPOOL_API_KEY')
        require(secret,'当前终端未设置 MATPOOL_API_KEY')
        client=QAClient(base_url=BASE,model=MODEL,api_key=secret,max_tokens=512,temperature=0.,
                        timeout_s=180,max_retries=0)
    registry=base/'assigned.json'
    assigned=read(registry) if registry.exists() else {}
    for k,methods in used.items():
        assigned[k]=sorted(methods|set(assigned.get(k,[])))
        if k in cache:
            cache[k]['used_for']=assigned[k]
    save(registry,assigned)
    for k,(r,kwargs,sizes,h) in todo.items():
        dst=base/'calls'/(k+'.json')
        require(not dst.exists(),'已存在缓存，停止重复请求')
        # Exclusive creation protects against concurrent billing and interrupted calls.
        with pending.open('x',encoding='utf-8') as file:
            file.write('{"request_key":"'+k+'","preview":"'+code+'"}')
        if dst.exists():
            pending.unlink()
            raise ValueError('已有其他进程保存此请求，停止重复发送')
        try:
            response=client.ask(**kwargs)
            row=dict(r,qa_model=MODEL,origin='new',answer=response.get('answer',''),
                abstain=response.get('abstain',False),model_cited_pages=response.get('evidence_pages',[]),
                parsed=response.get('parsed',False),tokens_in=response.get('tokens_in'),
                tokens_out=response.get('tokens_out'),latency_s=response.get('latency_s'),
                protocol=protocol(ds),metadata_sha=meta_id(r,docs),image_sizes=sizes,
                payload_sha=h,used_for=assigned[k])
            save(dst,row)
            cache[k]=row
        except Exception as exc:
            raise RuntimeError(f'请求或保存失败 {type(exc).__name__}，已暂停。保留 {pending}，请先查账。') from None
        pending.unlink()
        print('已保存',r['method'],r['qid'],'解析',row['parsed'],flush=True)
        if not row['parsed']:
            print('输出无法解析，已暂停，不会自动重发。')
            break
