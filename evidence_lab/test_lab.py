"""Offline regression tests, using temporary data and a mocked QA endpoint."""
import io
import os
import shutil
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from PIL import Image

from src.retrieval.bm25 import build_from_pages
from src.retrieval.visual import VisualRetriever,save_embeddings
from src.qa.prompts import build_user_content
from .__main__ import main,csv_rows,full_removals
from .analysis import metric,detail,stats,paired_deltas
from .archive import RUN_NAMES,CONFIG,key,PROMPT
from .common import (LDU_DIR,LDU_PAGES,MM_DIR,MM_PAGES,MM_RUNS,MM_INDEX,JPEG,PROTOCOL,
    MATCHED,RUN,MODEL,ENCODER,V,B,H,T,BT,sha,save,read,dump,digest,lines,rows,head,raw_record)
from .design import plan,REM,CTRL,FIX,TOP,RANDOM
from .qa import run,ordered_text
from .score import rescore


def read_csv(p):
    return csv_rows(Path(p).read_text(encoding='utf-8-sig'))


def example(i,n,doc='d1'):
    g=[[1,3],[7],[],[],[1,2,3,4,5,6]][i%5]
    ok=i%5!=2
    return dict(qid=f'item{i}',doc_id=doc,question=f'product number {i}',doc_type='Table',
                answer='7' if ok else 'Not answerable',answer_format='Int' if ok else 'None',
                doc_pages=n,evidence_pages=g,is_answerable=ok,evidence_sources=['Table','Text'])


def response(r):
    return dict(r,answer=r['gold_answer'],parsed=True,abstain=not r['is_answerable'],
                qa_model=MODEL,tokens_in=20,tokens_out=4,latency_s=.15,model_cited_pages=[])


def fixture(ds,counts=(5,5),sizes=(12,61)):
    ld=ds=='ldu'
    folder,pages=(LDU_DIR,LDU_PAGES) if ld else (MM_DIR,MM_PAGES)
    xs,hashes=[],{}
    for i,(count,n) in enumerate(zip(counts,sizes)):
        d=str(i+100)
        ps=[]
        for j in range(1,n+1):
            image=pages/'images'/f'{d}_p{j:04d}.png'
            image.parent.mkdir(parents=True,exist_ok=True)
            Image.new('RGB',(8,10),(i,j,100)).save(image)
            ps.append(dict(page=j,image=image.as_posix(),text=f'product number page {j}',sha256=sha(image)))
        path=pages/'docs'/(d+'.json')
        save(path,dict(doc_id=d,num_pages=n,pages=ps))
        hashes[d]=sha(path)
        for j in range(count):
            x=example(len(xs),n,d)
            if ld and not x['is_answerable']:
                x.update(is_answerable=True,evidence_pages=[5],answer='7',answer_format='Int')
            xs.append(x)
    f=folder/'examples.jsonl'
    lines(f,xs)
    idx=folder/'bm25.json' if ld else MM_INDEX
    bm=build_from_pages(pages,idx)
    if ld:
        status=dict(subset=sha(f),doc_hashes=hashes,index=sha(idx))
        save(folder/'ready.json',status)
        save(folder/'report.json',dict(sha256=sha(f)))
        settings=dict(model=ENCODER)
        with zipfile.ZipFile('vectors.zip','w') as z:
            z.writestr('settings.json',dump(settings))
            for d in hashes:
                doc=read(pages/'docs'/(d+'.json'))
                n=doc['num_pages']
                questions=[[x['qid'],x['question']] for x in xs if x['doc_id']==d]
                spec=dict(id=d,questions=questions,images=[p['sha256'] for p in doc['pages']],model=ENCODER)
                data=io.BytesIO()
                scores=np.arange(n,0,-1)
                scores[0],scores[2]=scores[2],scores[0]
                np.savez_compressed(data,scores=np.tile(scores,(len(questions),1)),
                         settings=digest(settings),spec=digest(spec))
                z.writestr(d+'.npz',data.getvalue())
        proto=dict(config=dict(qa=CONFIG),source=dict(sha256=sha('vectors.zip')),data=digest(status))
        save(PROTOCOL,proto)
        save(MATCHED/'plan.json',dict(protocol=digest(proto),prompt=sha(PROMPT)))
        save(JPEG/'settings.json',dict(plan=sha(MATCHED/'plan.json'),edge=1600,quality=85,subsampling=2))
        lines(PROTOCOL.parent/'train/visual.jsonl',[raw_record(x,'visual',[3,2,1,4,5]) for x in xs])
        for x in xs:
            rec=response(raw_record(x,'visual',[3,2,1,4,5]))
            save(JPEG/'calls'/(key(rec)+'.json'),dict(row=rec,condition=JPEG.name))
    else:
        for m,name in RUN_NAMES.items():
            group=[]
            for x in xs:
                if m=='text_rag':
                    raw=bm.scores(x['question'])
                    d=x['doc_id']
                    ps=sorted(range(1,x['doc_pages']+1),key=lambda p:-raw[f'{d}::p{p}'])[:5]
                else:
                    ps=head(x['doc_pages']) if m=='full_context' else [3,2,1,4,5]
                group.append(response(raw_record(x,m,ps,'text' if m=='text_rag' else 'images')))
            save(MM_RUNS/name/'config.json',dict(qa=CONFIG))
            lines(MM_RUNS/name/'records.jsonl',group)
    return xs


class Lab(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path.cwd()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(os.chdir,self.root)
        os.chdir(self.tmp.name)
        PROMPT.parent.mkdir(parents=True)
        shutil.copy2(self.root/PROMPT,PROMPT)
        self.stdout=io.StringIO()
        ctx=redirect_stdout(self.stdout)
        ctx.__enter__()
        self.addCleanup(ctx.__exit__,None,None,None)

    def test_head_budget(self):
        self.assertEqual(head(61),list(range(1,61)))
        self.assertEqual(len(head(12)),12)
        x=example(1,70)
        x['evidence_pages']=[64]
        self.assertEqual(metric(raw_record(x,H,head(70)))['all_hit'],0)

    def test_missing_gold_unanswerable_and_parse(self):
        rr=[response(raw_record(example(i,12),V,[1,3,4])) for i in range(5)]
        rr[4]['parsed']=False
        ds=[detail(r,'mm',True) for r in rr]
        self.assertEqual([r['coverage'] for r in ds],['all_hit','no_hit','unanswerable','missing_gold','partial_hit'])
        st=stats(ds,True)
        self.assertEqual((st['n_evidence'],st['n_joint'],st['n_answerable'],st['correct_refusal'],st['parse_failed']),(3,2,3,1,1))
        self.assertEqual(st['joint_rate'],.5)

    def test_scoring(self):
        r=dict(gold_answer="['A', 'B']",answer="['B']",answer_format='List',is_answerable=True,parsed=True)
        for ds in ('ldu','mm'):
            v=rescore(r,ds)
            self.assertEqual((v['common_strict'],v['list_soft'],v['outcome']),(0,.5,'zero'))
            self.assertEqual(rescore(dict(r,answer="['B','A']"),ds)['common_strict'],1)
            self.assertEqual(rescore(dict(r,answer='Not answerable',parsed=False),ds)['outcome'],'parse_failed')
            self.assertEqual(rescore(dict(r,answer='100.9',answer_format='Float',gold_answer='100'),ds)['common_strict'],1)

    def test_grouped_numbers(self):
        r=dict(gold_answer='1886',answer='1,886',answer_format='Int',is_answerable=True,parsed=True)
        for ds in ('ldu','mm'):
            v=rescore(r,ds)
            self.assertEqual((v['strict_v1'],v['common_strict'],v['outcome']),(0,1,'full'))
            self.assertEqual(rescore(dict(r,answer='18,86'),ds)['common_strict'],0)
            self.assertEqual(rescore(dict(r,answer='1,887'),ds)['common_strict'],0)
            self.assertEqual(rescore(dict(r,answer='1,886',answer_format='Str'),ds)['strict_v1'],
                             rescore(dict(r,answer='1,886',answer_format='Str'),ds)['common_strict'])
            self.assertEqual(rescore(dict(r,gold_answer='-2,000',answer='-2000'),ds)['common_strict'],1)
            self.assertEqual(rescore(dict(r,answer='$1,886.00',answer_format='Float'),ds)['common_strict'],1)
            self.assertEqual(rescore(dict(r,answer='1,999',answer_format='Float'),ds)['common_strict'],0)
            self.assertIsNone(rescore(dict(r,parsed=False),ds)['strict_v1'])
            self.assertEqual(rescore(dict(r,abstain=True),ds)['outcome'],'refuse')

    def test_only_full_filter(self):
        qa={m:{} for m in (V,REM,CTRL)}
        cache={}
        for i in range(7):
            x=dict(example(0,12),qid=str(i),answer='1886')
            for m in qa:
                qa[m][str(i)]=raw_record(x,m,[1,2,3,4,5] if i!=2 else [2,3,4,5,6])
            r=qa[V][str(i)]
            if i!=3:
                cache[key(r)]=dict(response(r),answer='1,886' if i!=1 else '42',
                                   parsed=i!=4,abstain=i==5)
        del qa[CTRL]['6']
        selected=full_removals('ldu',qa,cache)
        for m in selected:
            self.assertEqual(list(selected[m]),['0'])
        self.assertEqual(len(qa[V]),7)
        with self.assertRaises(ValueError):
            full_removals('ldu',qa,{})
        with self.assertRaises(ValueError):
            main(['ldu','--only-full','--qa',V,T,'--limit','1'])

    @patch('evidence_lab.qa.QAClient.ask',return_value=dict(parsed=True,answer='7'))
    def test_only_full_calls_and_reuse(self,mock):
        fixture('ldu')
        cmd=['ldu','--vectors','vectors.zip','--qa',V,REM,CTRL,'--only-full','--scope','short','--limit','26']
        main(cmd)
        mock.assert_not_called()
        pending=read_csv(RUN/'ldu/preview.csv')
        self.assertEqual(len(pending),4)
        code=self.stdout.getvalue().split('确认码 ')[1].split()[0]
        with self.assertRaises(ValueError):
            main(cmd+['--paid','--confirm','stale'])
        mock.assert_not_called()
        with patch.dict(os.environ,MATPOOL_API_KEY='fake'):
            main(cmd+['--paid','--confirm',code])
            main(cmd)
        self.assertEqual(mock.call_count,4)
        self.assertEqual(read_csv(RUN/'ldu/preview.csv'),[])
        rows=read_csv(RUN/'ldu/report/qa/removal_control.csv')
        self.assertEqual(rows[0]['n_original_full'],'2')
        self.assertEqual([float(rows[0][k]) for k in
            ('original_score','remove_gold_score','remove_other_score')],[1.,1.,1.])
        allrows=read_csv(RUN/'ldu/report/qa/summary.csv')
        self.assertEqual(next(r['n'] for r in allrows if r['method']==V and r['group']=='all'),'10')

    def test_zero_bm25_is_not_padded(self):
        xs=fixture('mm',(5,),(12,))
        for name in RUN_NAMES.values():
            f=MM_RUNS/name/'records.jsonl'
            lines(f,[dict(r,question='zzzzzzzzz') for r in rows(f)])
        lines(MM_DIR/'examples.jsonl',[dict(x,question='zzzzzzzzz') for x in xs])
        main(['mm'])
        rows_b=[r for r in rows(RUN/'mm/report/retrieval/details.jsonl') if r['method']==B]
        self.assertEqual(len(rows_b),5)
        self.assertTrue(all(not r['selected_pages'] for r in rows_b))
        self.assertNotIn(B,{r['method'] for r in rows(RUN/'mm/report/qa_plan.jsonl')})

    def test_text_history_uses_actual_order(self):
        fixture('mm',(5,),(12,))
        f=MM_RUNS/RUN_NAMES['text_rag']/'records.jsonl'
        lines(f,[dict(r,selected_pages=[3,2,1,4,5]) for r in rows(f)])
        main(['mm'])
        got={r['method']:r for r in read_csv(RUN/'mm/report/inventory.csv')}
        self.assertEqual(got[T]['reported'],'0')
        self.assertTrue((RUN/'mm/report/index.html').is_file())

    def test_clusters(self):
        pairs=[(dict(doc_id=d,s=a),dict(s=0)) for d,a in [('d',1),('d',1),('b',0)]]
        p=paired_deltas(pairs,'s')
        self.assertEqual((p['docs'],p['n'],p['difference']),(2,3,2/3))
        self.assertIsNone(paired_deltas(pairs[:2],'s')['low95'])

    def test_swaps_and_order(self):
        xs={str(i):dict(example(i,12),qid=str(i)) for i in range(5)}
        doc=dict(pages=[dict(text=str(i)) for i in range(12)])
        order=[3,2,1,4,5]
        rank=dict(pages=order,complete=False)
        ret,qa=plan(xs,{'d1':doc},{q:dict(visual=rank,bm25=rank) for q in xs},Path('out'))
        self.assertNotIn('visual8',ret)
        self.assertEqual(qa[T]['0']['selected_pages'],order)
        s=ordered_text(qa[T]['0'],doc)
        self.assertLess(s.index('第 3 页'),s.index('第 1 页'))
        self.assertEqual(build_user_content(ordered_text(qa[BT]['0'],doc)),
            build_user_content(xs['0']['question'],{p:str(p-1) for p in order}))
        self.assertEqual(qa[REM]['0']['selected_pages'][2],qa[CTRL]['0']['selected_pages'][4])
        self.assertIn(7,qa[FIX]['1']['selected_pages'])
        self.assertNotIn('4',qa[FIX])
        self.assertTrue(set(qa[TOP]['2']['selected_pages']).isdisjoint(qa[RANDOM]['2']['selected_pages']))

    @patch('evidence_lab.qa.QAClient.ask',side_effect=AssertionError('offline'))
    def test_both_and_exports(self,mock):
        fixture('mm')
        fixture('ldu')
        main(['ldu','--vectors','vectors.zip'])
        main(['mm'])
        main(['combine',str(RUN/'ldu_summary.zip'),str(RUN/'mm_summary.zip')])
        self.assertIn('visual10',[r['method'] for r in read_csv(RUN/'ldu/report/retrieval/summary.csv')])
        self.assertNotIn('visual10',[r['method'] for r in read_csv(RUN/'mm/report/retrieval/summary.csv')])
        self.assertEqual({r['dataset'] for r in read_csv(RUN/'comparison/qa/summary.csv')},{'ldu','mm'})
        for ds in ['ldu','mm']:
            with zipfile.ZipFile(RUN/(ds+'_summary.zip')) as z:
                self.assertNotIn('rank_cases.csv',z.namelist())
                self.assertFalse(any(b'product number' in z.read(name) for name in z.namelist()))
            got={r['method']:r for r in read_csv(RUN/ds/'report/inventory.csv')}
            self.assertEqual(got[V]['reported'],'10')
        self.assertEqual(got[H]['reported'],'10')
        self.assertEqual(got[BT]['reported'],'10')
        self.assertEqual(got[B]['reported'],'0')
        mock.assert_not_called()

    def test_bad_archive(self):
        fixture('mm')
        base=MM_RUNS/RUN_NAMES['visual_rag']
        save(base/'config.json',dict(qa=dict(CONFIG,temperature=1)))
        main(['mm'])
        got={r['method']:r for r in read_csv(RUN/'mm/report/inventory.csv')}
        self.assertEqual(got[V]['reported'],'0')
        self.assertEqual(got[V]['eligible'],'10')

    def test_ldu_vector_guard(self):
        fixture('ldu')
        with self.assertRaises(ValueError):
            main(['ldu','--vectors',str(PROTOCOL)])

    @patch.object(VisualRetriever,'encode_query',return_value=np.ones((2,3)))
    def test_encode_mm(self,mock):
        fixture('mm',(5,),(12,))
        save_embeddings(Path('data/index/colqwen/100.npz'),'100',{i:np.ones((2,3))*i for i in range(1,13)})
        with patch.dict(os.environ,{}):
            main(['mm','--encode-mm'])
            main(['mm'])
        self.assertEqual(mock.call_count,5)
        self.assertEqual(read(RUN/'mm/report/overview.json')['full_visual'],5)

    @patch('evidence_lab.qa.QAClient.ask',return_value=dict(parsed=True,answer='7'))
    def test_preview_and_dedup(self,mock):
        fixture('ldu')
        cmd=['ldu','--vectors','vectors.zip','--qa',V,T,'--limit','1']
        main(cmd)
        mock.assert_not_called()
        code=self.stdout.getvalue().split('确认码 ')[1].split()[0]
        with self.assertRaises(ValueError):
            main(cmd+['--paid','--confirm','incorrect'])
        with patch.dict(os.environ,MATPOOL_API_KEY='invalid-test-value'):
            main(cmd+['--paid','--confirm',code])
            main(cmd)
        self.assertEqual(mock.call_count,1)
        self.assertNotIn('page_images',mock.call_args.kwargs)
        self.assertLess(mock.call_args.kwargs['question'].index('第 3 页'),mock.call_args.kwargs['question'].index('第 1 页'))

    @patch('evidence_lab.qa.QAClient.ask',side_effect=RuntimeError('simulated timeout'))
    def test_pending_guard(self,mock):
        fixture('mm')
        cmd=['mm','--qa',B,'--limit','1']
        main(cmd)
        code=self.stdout.getvalue().split('确认码 ')[1].split()[0]
        with patch.dict(os.environ,MATPOOL_API_KEY='invalid-test-value'):
            with self.assertRaises(RuntimeError):
                main(cmd+['--paid','--confirm',code])
            with self.assertRaises(ValueError):
                main(cmd+['--paid','--confirm',code])
        self.assertEqual(mock.call_count,1)
        self.assertTrue((RUN/'mm/pending.json').exists())


if __name__=='__main__':
    unittest.main()
