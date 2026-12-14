import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import Example  # noqa: E402
from src.eval.runner import ExperimentRunner, bm25_page_scores  # noqa: E402
from src.qa.client import DummyQAClient  # noqa: E402
from src.retrieval.bm25 import BM25Index  # noqa: E402
from src.selector.counterfactual import PageContext, build_dataset  # noqa: E402
from src.selector.infer import EvidenceSelector  # noqa: E402
from src.selector.train import split_xy, train  # noqa: E402


def make_pages_dir(tmp: Path):
    pages = [
        {"page": 1, "image": str(tmp / "doc1_p1.png"), "text": "evidence one about cats"},
        {"page": 2, "image": str(tmp / "doc1_p2.png"), "text": "evidence two about dogs"},
        {"page": 3, "image": str(tmp / "doc1_p3.png"), "text": "unrelated text about weather"},
        {"page": 4, "image": str(tmp / "doc1_p4.png"), "text": "evidence one about cats again"},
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

    def test_counterfactual_from_bm25(self):
        sc = bm25_page_scores(self.idx, "doc1", "cats")
        ctx = PageContext(qid="q1", question="cats", is_answerable=True, n_pages=4,
                          gold=[1, 2], page_scores=sc)
        out = build_dataset([ctx], sizes=(0, 1), n_s_per_size=5, seed=0)
        self.assertGreater(len(out["samples"]), 0)
        X, y, groups = split_xy(out["samples"])
        self.assertEqual(X.shape[1], 6)
        # 不要求收敛，只要训练不报错且能产出权重
        w = train(X, y, groups, epochs=5, verbose=False)
        self.assertEqual(w.shape[0], 6)
        sel = EvidenceSelector(weights=w, budget=2, candidate_k=4)
        pages = sel.select(ctx)
        self.assertEqual(len(pages), 2)


if __name__ == "__main__":
    unittest.main()
