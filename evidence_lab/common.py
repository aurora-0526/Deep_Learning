"""Small file utilities. No project, ML or network dependency."""
from pathlib import Path
import csv
import hashlib
import json
import os
import tempfile

RUN = Path('runs/evidence_lab')
LDU_DIR = Path('data/ldu_lab/sets/main300')
LDU_PAGES = Path('data/ldu_lab/pages')
MM_DIR = Path('data/raw/mmlongbench-doc/subset')
MM_PAGES = Path('data/pages')
PROTOCOL = Path('runs/ldu_lab/main300/v1/protocol.json')
JPEG = Path('runs/jpeg_qa/main300/v1_auto1_edge1600_q85')
V, B, H, T = 'visual5', 'bm25_5', 'head60', 'visual5_text'
BT = 'bm25_5_text_sorted'
KS = (1,3,5,8,10)
MODEL = 'Qwen3-VL-Plus'
BASE = 'https://token.matpool.com/v1'
ENCODER = 'vidore/colqwen2.5-v0.2'
MM_RUNS = Path('runs/mmlongbench')
MATCHED = Path('runs/matched_qa/main300/v1_auto1')
MM_INDEX = Path('data/index/bm25.json')


def require(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def rows(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        return [json.loads(s) for s in f if s.strip()]


def dump(x):
    return json.dumps(x, ensure_ascii=False, allow_nan=False)


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data if isinstance(data, bytes) else data.encode('utf-8'))
    os.replace(f.name, path)


def save(path, obj):
    write(path, json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def lines(path, seq):
    write(path, ''.join(dump(v)+'\n' for v in seq))


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def table(p, seq):
    import io
    seq = list(seq)
    def field(v):
        if v is None:
            return 'NA'
        if isinstance(v, float):
            return round(v, 7)
        if isinstance(v, (dict, list, tuple)):
            return dump(v)
        if isinstance(v, str) and v.lstrip().startswith(('=', '+', '-', '@')):
            return "'"+v
        return v
    buf = io.StringIO(newline='')
    if seq:
        w = csv.DictWriter(buf, list(dict.fromkeys(k for v in seq for k in v)))
        w.writeheader()
        for row in seq:
            w.writerow({k:field(v) for k,v in row.items()})
    write(p, '\ufeff'+buf.getvalue())


def index(seq):
    d = {}
    for x in seq:
        q = x['qid']
        require(q and q not in d, f'qid 缺失或重复 {q}')
        d[q] = x
    return d


def pages_ok(pages, n):
    return (isinstance(pages, list) and len(set(pages)) == len(pages)
            and all(type(p) is int and 1 <= p <= n for p in pages))


def source(ds):
    folder, root = (LDU_DIR,LDU_PAGES) if ds=='ldu' else (MM_DIR,MM_PAGES)
    file = folder/'examples.jsonl'
    require(file.is_file(), f'缺少题单 {file}。请从有原始 data 与 runs 的项目根目录运行。')
    status = {}
    if ds=='ldu':
        qs = rows(file)
        if (folder/'report.json').exists():
            require(read(folder/'report.json')['sha256']==sha(file),'LDU 题单校验失败')
        if (folder/'ready.json').exists():
            status=read(folder/'ready.json')
            require(status['subset']==sha(file),'LDU 预处理题单校验失败')
            if PROTOCOL.exists():
                require(read(PROTOCOL)['data']==digest(status),'原实验使用的页面与当前页面不一致')
    else:
        from src.data.dataset import load_examples
        qs = [x.to_dict() for x in load_examples(file)]
    require(qs, '题单为空')
    ids = list(dict.fromkeys(x['doc_id'] for x in qs))
    docs = {}
    for d in ids:
        require(Path(d).name==d and d not in ('.','..'), '无效文档名')
        p = root/'docs'/(d+'.json')
        if status:
            require(sha(p)==status['doc_hashes'][d], f'文档元数据变化 {d}')
        doc = read(p)
        n = doc['num_pages']
        require(n>0 and doc['doc_id']==d and [v['page'] for v in doc['pages']]==list(range(1,n+1)),
                f'PDF 页码或顺序有误 {d}')
        docs[d] = doc
    for x in qs:
        n = docs[x['doc_id']]['num_pages']
        x['evidence_pages'] = sorted(set(x['evidence_pages']))
        require(pages_ok(x['evidence_pages'],n), f"标注页越界 {x['qid']}")
        require(type(x['is_answerable']) is bool,'is_answerable 必须为布尔值')
        x['doc_pages'] = n
    return index(qs), docs


def raw_record(x, method, selected, mode='images'):
    n = x['doc_pages']
    require(pages_ok(selected,n) and len(selected)<=60, f"非法输入页 {x['qid']}")
    if method==H:
        require(selected==head(n), '全文只允许顺序取前 60 页')
    return dict(qid=x['qid'], doc_id=x['doc_id'], doc_pages=n, doc_type=x.get('doc_type',''),
                modality=modality(x.get('evidence_sources',[])), question=x['question'], gold_answer=x['answer'], answer_format=x['answer_format'],
                is_answerable=x['is_answerable'], gold_evidence=x['evidence_pages'],
                evidence_sources=x.get('evidence_sources',[]), method=method, selected_pages=selected,
                input_mode=mode, truncated=method==H and n>60)


def head(n):
    return list(range(1,min(60,n)+1))



def modality(tags):
    import re
    names = {'text':'Text','paragraph':'Text','table':'Table','chart':'Chart',
             'graph':'Chart','image':'Image','picture':'Image','figure':'Image',
             'layout':'Layout','structure':'Layout','mixed':'Mixed'}
    if isinstance(tags,str):
        tags=[tags]
    labels={s.strip().lower() for t in tags for s in re.split('[,;/|+&]',str(t)) if s.strip()}
    mapped={names.get(s, 'Other') for s in labels}
    if not mapped or 'Other' in mapped:
        return 'Other'
    return 'Mixed' if len(mapped)>1 else next(iter(mapped))
