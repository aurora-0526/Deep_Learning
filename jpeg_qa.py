"""LongDocURL v1 / auto1，统一的 JPEG 问答条件。与 matched_qa.py、qa_check.py 同目录。
python jpeg_qa.py plan                          # 免费，七篇短文档所有页面本地转码、校验、测量
python jpeg_qa.py run full --limit 1            # 免费，预览首题
python jpeg_qa.py run full --limit 1 --bill-checked --paid  # 查账后另付费，最多 1 次
python jpeg_qa.py run all --limit 1 --bill-checked --paid   # 补齐首题
python jpeg_qa.py report
缺省保留所有已选页，每页不放大，最长边 1600，JPEG 质量 85。--edge 0 保留原尺寸。
不同 --edge 的数据和计费独立，同一输出目录的 --limit 是每方法累计题数。
默认仅处理原短文档题单。使用 --scope all 可做全体检索问答，不会对长文档截断做全文。
本脚本不提交原来的未决请求，不引入旧 PNG 回答。首次提交前请查账，勿并行运行旧脚本。
"""
import argparse
import fcntl
import io
from pathlib import Path
import time
from PIL import Image, __version__ as PIL_VERSION, features
import matched_qa as mq
from qa_check import encoded_size, MIB
from ldu_lab.common import CFG, PAGES, need, read_json, save, sha, freeze, atomic, git_commit
from src.eval.runner import DocStore
from src.qa.client import QAClient
from src.config import resolve_api_key

ORIG=mq.OUT

class JpegPages(DocStore):
    def __init__(self, root, edge):
        super().__init__(PAGES)
        self.root=root
        self.edge=edge
        self.built={}

    def image(self,d,n):
        if (d,n) in self.built:
            return self.built[d,n]
        page=self.get(d)['pages'][n-1]
        original=Path(page['image'])
        need(n==page['page'] and sha(original)==page['sha256'],'原图或页序发生变化')
        dest=self.root/'jpeg'/d/f'p{n:04d}.jpg'
        info=dest.with_suffix('.json')
        if info.exists():
            meta=read_json(info)
            need(meta['original']==page['sha256'] and dest.is_file() and sha(dest)==meta['jpeg'],
                 f'缓存校验失败 {dest}')
        else:
            with Image.open(original) as im:
                rgb=im.convert('RGB')
                if self.edge:
                    rgb.thumbnail((self.edge,self.edge),Image.Resampling.LANCZOS)
                b=io.BytesIO()
                rgb.save(b,format='JPEG',quality=85,subsampling=2,optimize=True)
                atomic(dest,b.getvalue())
                meta=dict(original=page['sha256'],jpeg=sha(dest),source_size=list(im.size),
                          size=list(rgb.size),nbytes=dest.stat().st_size)
            save(info,meta)
        self.built[d,n]=(dest,meta)
        return dest,meta

    def page_images(self,doc_id,pages):
        return [str(self.image(doc_id,n)[0]) for n in pages]

    def measure(self,x,ps):
        metas=[self.image(x.doc_id,n)[1] for n in ps]
        files={n:('image/jpeg',r['nbytes']) for n,r in zip(ps,metas)}
        return encoded_size(x.question,ps,files)/MIB

def preview(store,seq,plans,out):
    rows=[]
    for x in seq:
        ps=plans['full'][x.qid]
        need(ps==list(range(1,store.get(x.doc_id)['num_pages']+1)) and len(ps)<=60,'全文必须无截断')
        rows.append(dict(qid=x.qid,doc=x.doc_id,pages=len(ps),
            **{m+'_MiB':round(store.measure(x,plans[m][x.qid]),3)
               for m in ['full','visual','adaptive','bm25']}))
    mq.table(out/'sizes.csv',rows)
    print('首题',rows[0])
    shown=set()
    for r in rows:
        d=r['doc']
        if d in shown:continue
        shown.add(d)
        print('文档',d,'全文',r['pages'],'页，首个问题',r['full_MiB'],'MiB')
    print('全文最大请求约',max(r['full_MiB'] for r in rows),'MiB。见',out/'sizes.csv')
    print('仅为 JSON 体积，未测 Token、扣费和服务端限制。')

def issue(a,out,store,todo,cache):
    c=CFG['qa']
    need(c['base_url']=='https://token.matpool.com/v1' and c['model']=='Qwen3-VL-Plus'
         and c['api_key_env']=='MATPOOL_API_KEY','模型和接口不匹配')
    old_marker=ORIG/'pending.json'
    if old_marker.exists():
        need(a.bill_checked,'原 PNG 请求状态不明。请查账后再决定是否添加 --bill-checked 接受新费用')
    pending=out/'pending.json'
    if pending.exists():
        old=read_json(pending)['key']
        if old not in cache:
            need(a.retry_after_check and old in todo,
                 'JPEG 请求未确认，先查账，确认可接受重发费用后才可使用 --retry-after-check')
            todo={old:todo[old],**todo}
    client=QAClient(base_url=c['base_url'],model=c['model'],api_key=resolve_api_key(CFG),
                    max_tokens=c['max_tokens'],temperature=c['temperature'],
                    timeout_s=c['timeout_s'],max_retries=0)
    reader=mq.Reader(PAGES,client,config=CFG)
    reader.store=store
    commit=git_commit()
    for i,(k,(x,m,ps)) in enumerate(todo.items(),1):
        if m=='full':
            need(ps==list(range(1,store.get(x.doc_id)['num_pages']+1)) and len(ps)<=60,'不截断全文')
        mib=None if m=='text' else store.measure(x,ps)
        print(i,'/',len(todo),x.qid,m,len(ps),'页',('纯文本' if mib is None else f'{mib:.2f} MiB'),flush=True)
        reader.current=ps
        marker=dict(key=k,method=m,qid=x.qid,body_MiB=mib)
        save(pending,marker)
        t=time.monotonic()
        try:
            row,=reader.run([x],m)
        except Exception as exc:
            cause=exc.__cause__ or exc.__context__ or exc
            response=getattr(cause,'response',None)
            status=getattr(response,'status_code',None)
            # 原 QAClient 把 Requests 异常包装为 RuntimeError。仅记录类型和状态，避免打印密钥或正文。
            detail=str(exc)
            reason=next((s for s in ('SSLError','ReadTimeout','ConnectTimeout',
                                     'ConnectionError','HTTPError','Timeout') if s in detail),type(cause).__name__)
            if status is None:
                import re
                found=re.search(r'\b([45][0-9]{2}) (?:Client|Server) Error',detail)
                status=int(found[1]) if found else None
            save(pending,dict(**marker,reason=reason,status=status,seconds=round(time.monotonic()-t,2)))
            raise SystemExit(f'未取得可保存的响应，类型 {reason}，HTTP {status}。已暂停，请查账。未自动重试。') from None
        row.update(commit=commit,run_tag=out.name,request_MiB=mib)
        item=dict(source='matched_qa',condition=out.name,row=row)
        save(out/'calls'/(k+'.json'),item)
        pending.unlink()
        cache[k]=item
        print('parsed',row['parsed'],'答案',str(row['answer'])[:160],'引用',row['model_cited_pages'],
              '分数',row['official_score'],'输入/输出 Token',row['tokens_in'],row['tokens_out'],
              'API 秒',row['latency_s'],flush=True)
        if not row['parsed']:
            print('解析失败，保留记录并暂停。该题不计入配对汇总。')
            break

def run(a):
    need((ORIG/'plan.json').is_file(),'缺少原始冻结题单')
    short,order,plans,_=mq.setup()
    out=Path('runs/jpeg_qa/main300')/f'v1_auto1_edge{a.edge}_q85'
    out.mkdir(exist_ok=True,parents=True)
    freeze(out/'settings.json',dict(plan=sha(ORIG/'plan.json'),script=sha(Path(__file__)),
           edge=a.edge,quality=85,subsampling=2,pillow=PIL_VERSION,jpeg=features.version('jpg')))
    store=JpegPages(out,a.edge)
    cache={}
    byid={x.qid:x for x in order}
    for file in (out/'calls').glob('*.json'):
        item=read_json(file)
        r=item['row']
        x=byid[r['qid']]
        m=r['method']
        ps=plans[m][x.qid]
        need(r['selected_pages']==ps and mq.signature(x,m,ps)==file.stem and item['condition']==out.name,
             'JPEG 结果与计划不一致')
        cache[file.stem]=item
    print('独立实验',out,'。不混用原 PNG 记录。')
    if a.action=='plan':
        preview(store,short,plans,out)
        mq.preview(short,mq.METHODS,plans,cache)
    elif a.action=='run':
        seq=(short if a.scope=='short' else order)[:a.limit]
        todo=mq.preview(seq,mq.methods_for(a.method,a.scope),plans,cache)
        if a.paid and todo:
            issue(a,out,store,todo,cache)
        else:
            for _,(x,m,ps) in list(todo.items())[:5]:
                print('预览',m,x.qid,len(ps),'页',
                      '纯文本' if m=='text' else f'{store.measure(x,ps):.2f} MiB')
            print('本次没有发出请求。')
    if a.action!='plan':
        # 仅把汇总表输出到新目录。原脚本、旧调用和未决标记均不变。
        try:
            mq.OUT=out
            mq.summaries(short,order,plans,cache)
        finally:
            mq.OUT=ORIG
    if a.action!='run':print('未调用 API。')

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('action',choices=['plan','run','report'])
    p.add_argument('method',nargs='?',choices=mq.METHODS+('pair','all'),default='full')
    p.add_argument('--scope',choices=['short','all'],default='short')
    p.add_argument('--edge',type=int,choices=[0,1280,1600,2048],default=1600)
    p.add_argument('--limit',type=int,default=1)
    p.add_argument('--paid',action='store_true',help='向矩池云发送问题及材料并计费')
    p.add_argument('--bill-checked',action='store_true',help='已核对原 PNG 请求记录并接受独立实验费用')
    p.add_argument('--retry-after-check',action='store_true',help='确认 JPEG 未决请求状态，允许可能的重复费用')
    a=p.parse_args()
    need(1<=a.limit<=300 and (not a.paid or a.action=='run'),'检查 limit 或 paid 参数')
    with (ORIG/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(a)

if __name__=='__main__':
    main()
