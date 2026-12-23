"""Generate an offline, self-contained Chinese report from summary CSVs only."""
from html import escape
from .common import V,B,H,T,BT,KS,write

LABELS={H:'直接输入（最多 60 页）',B:'BM25 选页，读图',V:'视觉选页，读图',T:'视觉同页，读文本',
        BT:'BM25 选页，按页码读文本'}
NA='—'


def num(x):
    return NA if x in (None,'','NA') else f'{float(x):,.0f}'


def pct(x):
    return NA if x in (None,'','NA') else f'{100*float(x):.1f}%'


def text(v):
    return escape(str(v))


def grid(headers,body):
    return ('<div class="scroll"><table><thead><tr>'+''.join('<th>'+text(x)+'</th>' for x in headers)
            +'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+text(x)+'</td>' for x in row)
            +'</tr>' for row in body)+'</tbody></table></div>')


def curves(rows):
    lookup={x['method']:x for x in rows if x['group']=='all'}
    out=['<div class="twocol">']
    for title,prefix in [('BM25','bm25_'),('视觉检索','visual')]:
        out.append('<section><h3>'+title+'</h3>')
        for k in KS:
            r=lookup.get(prefix+str(k),{})
            value=r.get('all_hit','NA')
            length=0 if value=='NA' else max(0,min(100,float(value)*100))
            label=pct(value)+' · '+r.get('all_hit_n',NA)+' / '+r.get('n_evidence',NA)
            out.append(f'<div class="bar"><span>K={k}</span><div><i style="width:{length:.2f}%"></i></div>'
                       f'<b>{text(label)}</b></div>')
        out.append('</section>')
    return ''.join(out)+'</div>'


def section(ds,data):
    bits=['<article><h2>'+('LongDocURL' if ds=='ldu' else 'MMLongBench-Doc')+'</h2>']
    def allrows(k):
        return [r for r in data[k+'.csv'] if r.get('group')=='all']
    bits.append('<h3>01　固定页数能找齐多少题的标注页？</h3>')
    bits.append(curves(allrows('retrieval/summary')))
    bits.append('<p>条形长度代表找齐率。右侧为找齐题数 / 有标注的可答题数。缺少完整排名时，请先核对分母。</p>')
    bits.append(grid(['检索器','标注超过 5 页','正匹配不足','排名漏页','完整排名题数','扩大到 10 页能补齐'],
        [[r['retriever'],r['gold_over_5'],r['too_few_candidates'],r['rank_miss'],
          r['n_complete'],num(r['recovered_6_to_10'])] for r in allrows('budget')]))
    bits.append('<h3>02　两种检索器能否相互补充？</h3>')
    body=[]
    for r in data['complementarity.csv']:
        g=r['group']
        if g=='all' or g.startswith('modality:') or g in ('single','multi'):
            label={'all':'总体','single':'单页','multi':'多页'}.get(g,g.split(':')[-1])
            body.append([label,r['n_paired']]+([r[k] for k in ('both','visual_only','bm25_only','neither',
                         'one_swap_upper_bound')] if int(r['n_paired']) else [NA]*5))
    bits.append(grid(['题型','同题数','都找齐','仅视觉','仅 BM25','都漏页','换一页补齐的上限'],body))
    bits.append('<p>上限使用了已知标注，仅用于估计改进空间。各分组有重叠。</p>')
    bits.append('<h3>03　已有哪些问答记录？</h3>')
    qs={r['method']:r for r in allrows('qa/summary')}
    inv={r['method']:r for r in data['inventory.csv']}
    body=[]
    for m,label in LABELS.items():
        q=qs.get(m,{})
        iv=inv.get(m,{})
        body.append([label,iv.get('reported','0')+' / '+iv.get('eligible',NA),num(q.get('n_answerable')),
            pct(q.get('common_strict_answerable')),pct(q.get('false_refusal')),num(q.get('n_unanswerable')),
            pct(q.get('answer_on_unanswerable')),num(q.get('mean_tokens'))])
    bits.append(grid(['实验','已记录 / 可运行','可答有效题','平均得分','可答拒答率','不可答有效题','不可答作答率','平均总 Token'],body))
    bits.append('<p>各方法已有的题目可能不同。得分与拒答率只统计可解析结果，缺失记录不计零分。部分历史请求可能被完全相同的输入复用。</p>')
    bits.append('<h3>04　同一批可答题上，答案得分变化了多少？</h3>')
    dsrows=[r for r in allrows('qa/paired_deltas') if r['metric']=='common_strict']
    body=[]
    def points(x):
        return NA if x in (None,'NA') else f'{float(x)*100:+.2f}'
    for r in dsrows:
        a,b=r['left'],r['right']
        body.append([LABELS.get(a,a),LABELS.get(b,b),r['n'],r['docs'],points(r['difference']),
                     points(r['low95']),points(r['high95'])])
    if body:
        bits.append(grid(['左组','右组','题数','文档数','左减右（百分点）','95% 下界','95% 上界'],body))
        bits.append('<p>按 PDF 重采样 2,000 次。单篇文档不算区间。只有相同选页才复用历史答案时，样本有选择偏差。</p>')
    else:
        bits.append('<p>还没有两种方法在相同可答题上的有效配对。</p>')
    bits.append('<h3>05　找齐证据后，模型怎样作答？</h3>')
    labels={'all_hit':'找齐','partial_hit':'部分命中','no_hit':'完全未命中','missing_gold':'无页码标注'}
    body=[[LABELS[r['method']],labels[r['coverage']],r['valid'],r['full'],r['partial'],r['zero'],
           r['refuse'],r['parse_failed']] for r in allrows('qa/coverage_outcomes')
          if r['method'] in (V,B,T,H) and r['coverage'] in labels]
    if body:
        bits.append(grid(['实验','标注页覆盖','有效题','满分','部分得分','零分作答','拒答','解析失败'],body))
    else:
        bits.append('<p>暂无可答题问答记录。</p>')
    bits.append('</article>')
    return ''.join(bits)


def render(path,sets):
    front='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>长文档问答 · 证据选页</title>
<style>
*{box-sizing:border-box}body{background:#f3f5f5;color:#193747;font:15px/1.55 system-ui,sans-serif;margin:0}
main{width:min(1140px,96%);margin:2em auto}h1{font-size:clamp(24px,4vw,38px);line-height:1.2}
article{padding:clamp(12px,3%,36px);background:white;margin:2em 0;border-radius:14px}
h2{margin:0;color:#086555}h3{font-size:17px;margin:1.7em 0 .65em}p{color:#486170;font-size:14px}
.scroll{overflow:auto}table{font-size:14px;width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{padding:9px 10px;border-bottom:1px solid #e4eded;text-align:right;white-space:nowrap}
th{background:#edf4f4}td:first-child,th:first-child{text-align:left}tr:hover{background:#f5f8f8}
.twocol{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,320px),1fr));gap:25px}
section h3{margin:.5em 0}.bar{display:grid;grid-template-columns:45px 1fr 160px;align-items:center;gap:10px;margin:7px 0;font-variant-numeric:tabular-nums;font-size:14px}
.bar div{background:#eef3f5}.bar i{background:#3777a4;display:block;height:14px}section+section i{background:#138575}
@media print{body{background:white}article{break-before:page}article:first-of-type{break-before:auto}.scroll{overflow:visible}th,td{padding:4px;font-size:10px}table,.twocol{break-inside:avoid}}
</style><main><h1>长文档问答中的证据选页</h1><p>固定 Top-K 与直接输入基线　·　按数据集分别统计　·　横线表示暂时无法计算</p>'''
    write(path,front+''.join(section(ds,data) for ds,data in sets.items())+'</main></html>')
