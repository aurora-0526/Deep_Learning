import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import Example  # noqa: E402
from src.eval.runner import ExperimentRunner, bm25_page_scores  # noqa: E402
from src.qa.client import DummyQAClient  # noqa: E402
from src.retrieval.bm25 import BM25Index  # noqa: E402
from src.selector.counterfactual import PageContext, build_dataset  # noqa: E402
from src.selector.infer import EvidenceSelector  # noqa: E402
from src.selector.train import split_xy, train  # noqa: E402
from src.utils import resolve_page_image  # noqa: E402


def make_pages_dir(tmp: Path):
    pages = [
        {"page": 1, "image": str(tmp / "doc1_p1.png"), "text": "evidence one about cats",
         "modality": "Text"},
        {"page": 2, "image": str(tmp / "doc1_p2.png"), "text": "evidence two about dogs",
         "modality": "Chart"},
        {"page": 3, "image": str(tmp / "doc1_p3.png"), "text": "unrelated text about weather",
         "modality": "Text"},
        {"page": 4, "image": str(tmp / "doc1_p4.png"), "text": "evidence one about cats again",
         "modality": "Image"},
    ]
    meta = {"doc_id": "doc1", "num_pages": 4, "dpi": 144, "pages": pages}
    docs = tmp / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "doc1.json").write_text(json.dumps(meta), encoding="utf-8")
    return pages


class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        make_pages_dir(self.tmp)
        self.docs = [p["text"] for p in make_pages_dir(self.tmp)]
        self.ids = [f"doc1::p{i}" for i in range(1, 5)]
        self.idx = BM25Index(self.docs, self.ids)
        self.examples = [
            Example(qid="q1", doc_id="doc1", doc_type="Report", question="cats",
                    answer="cats", answer_format="Str", evidence_pages=[1, 2]),
            Example(qid="q2", doc_id="doc1", doc_type="Report", question="dogs",
                    answer="Not answerable", answer_format="None", evidence_pages=[]),
        ]

    def test_runner_text_rag(self):
        runner = ExperimentRunner(
            pages_dir=self.tmp,
            qa_client=DummyQAClient(),
            bm25_index=self.idx,
            config={"retrieval": {"top_k": 2}, "selector": {"budget": 2, "candidate_k": 4}},
        )
        recs = runner.run(self.examples, "text_rag")
        self.assertEqual(len(recs), 2)
        self.assertEqual(len(recs[0]["selected_pages"]), 2)
        self.assertIn("correct", recs[0])
        self.assertTrue(recs[1]["abstain"])

    def test_page_images_order(self):
        runner = ExperimentRunner(
            pages_dir=self.tmp, qa_client=DummyQAClient(), bm25_index=self.idx,
            config={"retrieval": {"top_k": 2}},
        )
        imgs = runner.store.page_images("doc1", [3, 1])
        self.assertEqual([Path(x).name for x in imgs], ["doc1_p3.png", "doc1_p1.png"])

    def test_runner_selector_bm25(self):
        runner = ExperimentRunner(
            pages_dir=self.tmp,
            qa_client=DummyQAClient(),
            bm25_index=self.idx,
            config={"retrieval": {"top_k": 2}, "selector": {"budget": 2, "candidate_k": 4}},
        )
        recs = runner.run(self.examples, "selector_bm25")
        self.assertEqual(len(recs), 2)
        self.assertEqual(len(recs[0]["selected_pages"]), 2)

    def test_selector_inference_gets_vectors_and_modalities(self):
        """07 的 selector/mmr 推理必须带着页面向量和模态，否则特征与训练不一致。"""
        captured = {}

        class CaptureSelector:
            def select(self, ctx):
                captured["ctx"] = ctx
                return [1, 2]

        runner = ExperimentRunner(
            pages_dir=self.tmp,
            qa_client=DummyQAClient(),
            bm25_index=self.idx,
            config={"retrieval": {"top_k": 2}, "selector": {"budget": 2, "candidate_k": 4}},
            selector=CaptureSelector(),
        )
        runner.select("selector_bm25", self.examples[0])
        ctx = captured["ctx"]
        self.assertIsNotNone(ctx.page_vectors)
        self.assertIn(1, ctx.page_vectors)
        self.assertIsNotNone(ctx.modalities)
        self.assertEqual(len(ctx.modalities), 4)

    def test_resolve_page_image_windows_path(self):
        img_dir = self.tmp / "images"
        img_dir.mkdir()
        target = img_dir / "doc1_p1.png"
        target.write_bytes(b"fake")
        # 模拟 Windows 渲染时写进 docs JSON 的反斜杠路径
        got = resolve_page_image(self.tmp, r"data\pages\images\doc1_p1.png")
        self.assertEqual(Path(got).name, "doc1_p1.png")
        self.assertTrue(Path(got).exists())

    def test_page_vectors_from_npz(self):
        emb = self.tmp / "emb"
        emb.mkdir()
        np.savez_compressed(
            emb / "doc1.npz",
            pages=np.array([1, 2]),
            p1=np.ones((2, 3), dtype=np.float16),
            p2=np.ones((2, 3), dtype=np.float16) * 2,
        )
        runner = ExperimentRunner(
            pages_dir=self.tmp,
            qa_client=DummyQAClient(),
            bm25_index=self.idx,
            embeddings_dir=emb,
            config={"retrieval": {"top_k": 2}, "selector": {"budget": 2, "candidate_k": 4}},
        )
        vecs = runner._page_vectors("doc1")
        self.assertEqual(set(vecs), {1, 2})
        self.assertEqual(vecs[1].shape, (3,))
        self.assertAlmostEqual(float(np.linalg.norm(vecs[1])), 1.0, places=5)

    def test_counterfactual_from_bm25(self):
        sc = bm25_page_scores(self.idx, "doc1", "cats")
        ctx = PageContext(qid="q1", question="cats", is_answerable=True, n_pages=4,
                          gold=[1, 2], page_scores=sc)
        out = build_dataset([ctx], sizes=(0, 1), n_s_per_size=5, seed=0)
        self.assertGreater(len(out["samples"]), 0)
        X, y, groups = split_xy(out["samples"])
        self.assertEqual(X.shape[1], 5)
        # 不要求收敛，只要训练不报错且能产出权重
        w = train(X, y, groups, epochs=5, verbose=False)
        self.assertEqual(w.shape[0], 5)
        sel = EvidenceSelector(weights=w, budget=2, candidate_k=4)
        pages = sel.select(ctx)
        self.assertEqual(len(pages), 2)

    def test_run_resumes_after_qa_failure(self):
        """07 在 QA 报错后应保留已完成记录，并支持续跑不重问。"""
        class FlakyQA:
            def __init__(self):
                self.fail = True
                self.questions = []

            def ask(self, question, page_texts=None, page_images=None,
                    page_numbers=None, max_images=60):
                self.questions.append(question)
                if self.fail and question == "dogs":
                    raise RuntimeError("simulated 403")
                return {
                    "answer": "Not answerable", "evidence_pages": [],
                    "abstain": True, "raw": "", "parsed": True,
                    "tokens_in": 0, "tokens_out": 0, "latency_s": 0.0,
                    "model": "fake",
                }

        out = self.tmp / "run_resume"
        qa = FlakyQA()
        cfg = {"retrieval": {"top_k": 2}}
        runner = ExperimentRunner(
            pages_dir=self.tmp, qa_client=qa, bm25_index=self.idx, config=cfg
        )
        with self.assertRaises(RuntimeError):
            runner.run_and_save(self.examples, "text_rag", out)
        partial = out / "records.partial.jsonl"
        self.assertTrue(partial.exists())
        self.assertEqual(len(partial.read_text(encoding="utf-8").strip().splitlines()), 1)

        qa.fail = False
        runner2 = ExperimentRunner(
            pages_dir=self.tmp, qa_client=qa, bm25_index=self.idx, config=cfg
        )
        metrics = runner2.run_and_save(self.examples, "text_rag", out, resume=True)
        rows = [
            json.loads(line)
            for line in (out / "records.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual([r["qid"] for r in rows], ["q1", "q2"])
        self.assertEqual(metrics["n_total"], 2)
        self.assertEqual(qa.questions.count("cats"), 1)


if __name__ == "__main__":
    unittest.main()
