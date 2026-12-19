"""Offline tests of manifests, fold isolation, portable encoding, migration and QA resume."""
import contextlib
import io
import json
import os
import shutil
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import fitz
import numpy as np
from src.qa.client import DummyQAClient
from src.retrieval.visual import late_interaction
from src.eval.runner import _mean_pool
from . import ascend, data, eval
from .__main__ import main
from .common import HOME, RAW, PDF, CACHE, LABEL, RUNS, lines, read_json, read_jsonl, sha


class Encoder:
    def __init__(self,*args,**kw):
        pass

    def encode_query(self,q):
        return np.array([[0,1],[1,1]],dtype=np.float16)

    def encode_images(self,paths,batch_size):
        return [np.array([[int(p.stem.split("_")[-1]),0],[0,1]],dtype=np.float16) for p in paths]


class Lab(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(os.chdir,Path.cwd())
        os.chdir(temp.name)
        for file in ("src/retrieval/visual.py","requirements-ascend.txt","src/qa/client.py","src/qa/prompts.py"):
            Path(file).parent.mkdir(parents=True,exist_ok=True)
            shutil.copy(HOME.parent/file,file)
        RAW.mkdir(parents=True)
        rows = []
        for i in range(100):
            for j in range(6):
                rows.append(dict(question_id=f"qid_{i}_{j}",doc_no=str(4000000+i),
                                 task_tag=("Reasoning","Understanding","Locating")[j%3],
                                 answer="42",question="sales",answer_format="Integer",
                                 total_pages=7,evidence_sources=["Text"],evidence_pages=[2,4] if j%2 else [2]))
        lines(RAW/LABEL,rows)
        self.base = RUNS/"small"/"v1"

    def call(self,*args):
        with patch.object(sys,"argv",["lab",*args]),contextlib.redirect_stdout(io.StringIO()):
            main()

    def test_exact_budget(self):
        for n in (125,300,500):
            for label in ("first","again"):
                self.call("plan",label+str(n),"--questions",str(n))
            one,two = [CACHE/"sets"/(label+str(n))/"examples.jsonl" for label in ("first","again")]
            self.assertEqual(len(read_jsonl(one)),n)
            self.assertEqual(sha(one),sha(two))
        with self.assertRaises(ValueError):
            self.call("plan","large","--questions","501")
        with self.assertRaises(ValueError):
            self.call("plan","too_many","--docs","90")

    def test_reuse(self):
        self.call("plan","old","--docs","20")
        src = CACHE/"sets"/"old"
        shutil.copytree(src, RAW/"subset")
        rep = read_json(src/"report.json")
        rep.update(selected_questions=120,selected_docs=20)
        (RAW/"subset"/"report.json").write_text(json.dumps(rep))
        self.call("plan","copy","--reuse")
        self.assertEqual(sha(src/"examples.jsonl"),sha(CACHE/"sets/copy/examples.jsonl"))
        with self.assertRaises(ValueError):
            self.call("plan","copy","--questions","200")

    def test_bad_pdf(self):
        (RAW/PDF).write_bytes(b"bad")
        with self.assertRaises(ValueError):
            data.download(RAW,PDF,data.PDF_SHA)

    def prepare(self):
        self.call("plan","small","--questions","32")
        with tarfile.open(RAW/PDF,"w:gz") as tar:
            for doc in read_json(CACHE/"sets/small/report.json")["doc_ids"]:
                with fitz.open() as f:
                    for i in range(1,8):
                        page = f.new_page(width=125,height=150)
                        page.insert_text((10,50),"sales" if i in [2,4] else "notes")
                    content = f.tobytes()
                entry = tarfile.TarInfo(f"folder/{doc}.pdf")
                entry.size = len(content)
                tar.addfile(entry,io.BytesIO(content))
        with patch.object(data,"PDF_SHA",sha(RAW/PDF)):
            self.call("prepare","small")
            self.call("prepare","small")
        self.call("pack","small")
        with zipfile.ZipFile(CACHE/"small_npu.zip") as z:
            self.assertNotIn("gold_evidence",z.read("ldu_small/job.json").decode())
            z.extractall()
        cwd = Path.cwd()
        try:
            os.chdir("ldu_small")
            fake = SimpleNamespace(__version__="test",npu=SimpleNamespace(is_available=lambda:True))
            visual = SimpleNamespace(VisualRetriever=Encoder,late_interaction=late_interaction)
            with patch.dict(sys.modules,torch=fake,torch_npu=fake,visual=visual),contextlib.redirect_stdout(io.StringIO()):
                with patch.object(sys,"argv",["ascend.py","--limit-docs","1"]):
                    ascend.main()
                    self.assertEqual(len(list(Path("encoded").glob("*.npz"))),1)
                with patch.object(sys,"argv",["ascend.py"]):
                    ascend.main()
            with np.load(next(Path("encoded").glob("*.npz")), allow_pickle=False) as z:
                expected = Encoder().encode_images([Path("p_2.png")],1)[0]
                np.testing.assert_allclose(z["means"][1],_mean_pool(expected))
                self.assertAlmostEqual(z["scores"][0,1],late_interaction(Encoder().encode_query("sales"),expected))
        finally:
            os.chdir(cwd)

    def test_flow(self):
        self.prepare()
        self.call("pilot","small")
        vec = ["--vectors","ldu_small/small_vectors.zip"]
        self.call("train","small",*vec)
        all_docs = []
        for i in range(1,6):
            w = read_json(self.base/f"train/fold_{i}/a0/weights.json")["meta"]
            self.assertFalse(set(w["train_docs"]) & set(w["test_docs"]))
            all_docs.extend(w["test_docs"])
        self.assertEqual(len(set(all_docs)),len(all_docs))
        # Stand-in weight files exercise import mechanics, never used as real transfer results.
        self.call("transfer","small",*vec,"--a0",str(self.base/"train/fold_1/a0/weights.json"),
                  "--a1",str(self.base/"train/fold_1/a1/weights.json"))
        for m in ("train/a0","train/a1","transfer/x0","transfer/x1"):
            self.assertEqual(len({r["qid"] for r in read_jsonl(self.base/(m+".jsonl"))}),32)
        with patch.object(eval,"QAClient",return_value=DummyQAClient()) as mock,patch.object(eval,"resolve_api_key",return_value="fake"):
            self.call("qa","small","a0")
            mock.assert_not_called()
            for method in eval.METHODS:
                extra = ["--max-pages","7"] if method=="full" else []
                self.call("qa","small",method,"--limit","1","--paid",*extra)
                self.call("qa","small",method,"--limit","4","--paid",*extra)
            self.call("qa","small","a0","--limit","4","--paid")
        self.assertEqual(len(read_jsonl(self.base/"qa/max0/a0/records.jsonl")),4)
        self.assertIsNone(read_json(self.base/"qa/max0/a0/metrics.json")["correct_abstention_rate"])
        self.call("report","small")
        for t in ("weights","paired","qa","review","retrieval"):
            self.assertTrue((self.base/f"tables/{t}.csv").exists())
        with self.assertRaises(ValueError):
            self.call("qa","small","full")
        with self.assertRaises(ValueError):
            self.call("qa","small","visual","--limit","501")


if __name__=="__main__":
    unittest.main()
