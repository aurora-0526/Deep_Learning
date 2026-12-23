"""Synthetic end-to-end checks. No real data, GPU or network needed."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run
import ask
from src.retrieval.bm25 import build_from_pages
from src.retrieval.visual import save_embeddings
from src.qa.client import DummyQAClient


class TestCV(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(tmp.name)
        docs = [str(3000000 + i) for i in range(10)]
        questions = []
        rng = np.random.default_rng(42)
        for doc in docs:
            pages = []
            vectors = {}
            for page in range(1, 8):
                img = run.PAGES / "images" / f"{doc}_{page}.png"
                img.parent.mkdir(exist_ok=True, parents=True)
                img.touch()
                pages.append(dict(page=page, image=str(img), text="sales" if page in (3, 6)
                                  else "annual report", modality="Text"))
                vectors[page] = rng.normal(size=(4, 8))
            run.write_json(run.PAGES / "docs" / (doc + ".json"), dict(
                doc_id=doc, num_pages=7, dpi=144, pages=pages))
            save_embeddings(run.VECTORS / (doc + ".npz"), doc, vectors)
            for j, gold in enumerate(([3, 6], [3], [])):
                questions.append(dict(doc_id=doc, qid=f"{doc}_{j}", question="sales", evidence_pages=gold,
                                      answer="42" if gold else "Not answerable", answer_format="Str"))
        run.write_jsonl(run.SUBSET, questions)
        run.write_json(run.SUBSET.with_name("report.json"), dict(
            doc_ids=docs, selected_docs=len(docs), selected_questions=len(questions)))
        build_from_pages(run.PAGES, run.INDEX)
        self.root = Path("runs/ldu_selection/v1")

    def execute(self, *args):
        subprocess.run([sys.executable, str(HERE / "run.py"), *args], check=True,
                       stdout=subprocess.DEVNULL)

    def test_split_and_transfer(self):
        self.execute("check")
        self.execute("pilot")
        self.execute("train")
        folder = self.root / "train"
        test_docs = []
        for i in range(1, 6):
            split = run.read_json(folder / f"fold_{i}" / "split.json")
            self.assertFalse(set(split["train_docs"]) & set(split["test_docs"]))
            self.assertEqual(len(split["train_docs"]), 8)
            test_docs.extend(split["test_docs"])
        self.assertEqual(len(test_docs), len(set(test_docs)))
        self.assertEqual(len(test_docs), 10)
        # Synthetic weight files exercise the loading path only.
        self.execute("transfer", "--a0", str(folder / "fold_1/a0/weights.json"),
                     "--a1", str(folder / "fold_1/a1/weights.json"))
        for mode in ["train", "transfer"]:
            report = run.read_json(self.root / mode / "retrieval.json")
            for v in ["a0", "a1"]:
                self.assertEqual(report[v]["n_scored"], 20)
                self.assertEqual(report[v]["n_total"], 30)
        with patch.object(ask, "QAClient", return_value=DummyQAClient()) as mock, \
             patch.object(ask, "resolve_api_key", return_value="mock"):
            for args in [[], ["--paid"], ["--paid", "--limit", "0"]]:
                with patch.object(sys, "argv", ["ask.py", "train", "a0"] + args):
                    ask.main()
                if not args:
                    mock.assert_not_called()
        recs = run.read_jsonl(Path("runs/ldu_qa/v1/train_a0/records.jsonl"))
        self.assertEqual(len(recs), 30)
        self.assertEqual(len({r["qid"] for r in recs}), 30)

    def test_missing_vector(self):
        next(run.VECTORS.glob("*.npz")).unlink()
        with self.assertRaisesRegex(ValueError, "缺少"):
            run.check(True, run.read_json(run.CONFIG))

    def test_determinism(self):
        self.assertEqual(run.split_docs("abcdefghijk", 42), run.split_docs("kjihgfedcba", 42))


if __name__ == "__main__":
    unittest.main()
