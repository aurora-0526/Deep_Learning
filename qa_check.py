"""在 Deep_Learning 根目录运行 python qa_check.py [--connect]。
只读诊断。默认离线。可选的 --connect 只做一次不带模型密钥、问题、图片或请求体的 HTTPS HEAD。
不会调用模型、修改原图、重试旧请求或删除 pending.json。
"""
import argparse
import io
import json
import mimetypes
import ssl
import sys
from pathlib import Path
from collections import Counter

from PIL import Image
from ldu_lab.common import CFG, get_doc, read_json, read_jsonl, sha, need
from src.qa.prompts import SYSTEM_PROMPT, build_user_content

ROOT = Path('runs/matched_qa/main300/v1_auto1')
URL = 'https://token.matpool.com/v1/chat/completions'
MIB = 1024**2

def encoded_size(question, pages, files):
    # 复现 src/qa/client.py 的 JSON 格式。Base64 全为 ASCII，忽略图片正文后单独加上编码长度。
    content=[dict(type='text',text=build_user_content(question))]
    body_size=0
    for p in pages:
        mime,n=files[p]
        content.append(dict(type='image_url',image_url={'url':f'data:{mime};base64,'}))
        body_size+=4*((n+2)//3)
    if pages:
        content.append(dict(type='text',text=f'上图为第 {pages} 页，请据此作答。'))
    qa=CFG['qa']
    body=dict(model=qa['model'],messages=[dict(role='system',content=SYSTEM_PROMPT),
              dict(role='user',content=content)],max_tokens=qa['max_tokens'],temperature=qa['temperature'])
    return len(json.dumps(body,ensure_ascii=True,allow_nan=False).encode('utf-8'))+body_size

def measure():
    plan=read_json(ROOT/'plan.json')
    pending=ROOT/'pending.json'
    event=read_json(pending) if pending.exists() else {}
    qid=event.get('qid',plan['short'][0])
    print('未决标记',event.get('method','无'),'题号',qid)
    if event:
        print('该请求是否已保存结果', (ROOT/'calls'/(event['key']+'.json')).is_file())
    examples=read_jsonl(Path('data/ldu_lab/sets/main300/examples.jsonl'))
    x=next(r for r in examples if r['qid']==qid)
    doc=get_doc(x['doc_id'])
    plans=plan['plans']
    full=plans['full'].get(qid)
    need(full==list(range(1,doc['num_pages']+1)),'非完整页题目或题单不一致')
    print('文档',x['doc_id'],'页数',len(full),'正在本地测量')
    raw,compact={},{}
    shapes=Counter()
    for n in full:
        pg=doc['pages'][n-1]
        file=Path(pg['image'])
        need(pg['page']==n and sha(file)==pg['sha256'],f'第 {n} 页图片与准备阶段不符')
        mime=mimetypes.guess_type(str(file))[0] or 'image/png'
        raw[n]=(mime,file.stat().st_size)
        with Image.open(file) as im:
            shapes[im.size]+=1
            # 仅在内存估算 JPEG 大小，不写盘、不改变现有输入。
            buf=io.BytesIO()
            im.convert('RGB').save(buf,'JPEG',quality=85,subsampling=0)
            compact[n]=('image/jpeg',buf.tell())
    print('最常见尺寸及页数',shapes.most_common(3))
    print('原图合计 %.2f MiB，最大单图 %.2f MiB' % (sum(v[1] for v in raw.values())/MIB,
          max(v[1] for v in raw.values())/MIB))
    for method in ('adaptive','visual','bm25','full'):
        ps=plans[method][qid]
        size=encoded_size(x['question'],ps,raw)
        jpeg=encoded_size(x['question'],ps,compact)
        print('%-9s %2d 页  原始请求约 %7.2f MiB  同尺寸 JPEG 85 估算 %7.2f MiB' %
              (method,len(ps),size/MIB,jpeg/MIB))
    print('体积不代表 Token 数。仅在内存中比较，图片校验完成，未发送模型请求。')

def check_endpoint():
    import requests
    # 手工 prepare 不加载用户 .netrc、Cookie 或客户端密钥。与项目一致使用 Requests 的网络设置。
    with requests.Session() as session:
        req=requests.Request('HEAD',URL).prepare()
        opts=session.merge_environment_settings(URL,{},False,True,None)
        need(req.body is None and 'Authorization' not in req.headers and 'Cookie' not in req.headers,
             '请求含意外信息，已停止')
        print('Requests',requests.__version__,'目标 HTTPS 是否配置代理',
              bool(requests.utils.select_proxy(URL,opts['proxies'])))
        try:
            with session.send(req,timeout=(8,12),allow_redirects=False,**opts) as resp:
                print('无密钥 HEAD 收到 HTTP',resp.status_code,'。这仅证明小请求收到响应。')
        except requests.exceptions.RequestException as e:
            print('无密钥 HEAD 失败',type(e).__name__)
            print('证书验证失败特征', 'CERTIFICATE_VERIFY_FAILED' in str(e))
            print('同类 SYS 错误特征', '[SYS]' in str(e))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--connect',action='store_true',help='额外发一次不带模型密钥的 HEAD，不推理')
    a=p.parse_args()
    print('Python',sys.version.split()[0], 'SSL',ssl.OPENSSL_VERSION)
    measure()
    if a.connect:check_endpoint()
