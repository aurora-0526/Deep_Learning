import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import (  # noqa: E402
    load_examples,
    normalize_doc_id,
    parse_list_field,
    row_to_example,
    stats,
)
from src.data.subset import stratified_subset  # noqa: E402


class TestParse(unittest.TestCase):
    def test_list_field(self):
        self.assertEqual(parse_list_field("[5]"), [5])
        self.assertEqual(parse_list_field("[5, 7]"), [5, 7])
        self.assertEqual(parse_list_field("['Chart']"), ["Chart"])
        self.assertEqual(parse_list_field("[]"), [])
        self.assertEqual(parse_list_field("None"), [])
        self.assertEqual(parse_list_field([1, 2]), [1, 2])

    def test_answerable_rule(self):
        # 不可回答题：answer == Not answerable 且 answer_format == None
        ex = row_to_example(
            {"question": "q", "answer": "Not answerable", "answer_format": "None",
             "evidence_pages": "[]", "evidence_sources": "[]", "doc_id": "d"}
        )
        self.assertFalse(ex.is_answerable)
        self.assertFalse(ex.has_evidence_pages)

        # 可回答但 evidence_pages 为空（数值题）——不能被判为不可回答
        ex2 = row_to_example(
            {"question": "q", "answer": "9259", "answer_format": "Int",
             "evidence_pages": "[]", "evidence_sources": "['Table']", "doc_id": "d"}
        )
        self.assertTrue(ex2.is_answerable)
        self.assertFalse(ex2.has_evidence_pages)

    def test_doc_id_normalization(self):
        self.assertEqual(normalize_doc_id("PH_2016.pdf"), "PH_2016")
        self.assertEqual(normalize_doc_id("PH_2016.PDF"), "PH_2016")
        self.assertEqual(normalize_doc_id("4026369"), "4026369")
        self.assertEqual(normalize_doc_id(None), "")
        ex = row_to_example(
            {"question": "q", "answer": "a", "answer_format": "Str",
             "evidence_pages": "[1]", "evidence_sources": "['Text']",
             "doc_id": "x.pdf"}
        )
        self.assertEqual(ex.doc_id, "x")

    def test_load_examples(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "ex.jsonl"
            rows = [
                {"qid": "a", "doc_id": "doc1", "doc_type": "Report", "question": "q1",
                 "answer": "42", "answer_format": "Int", "evidence_pages": "[3]",
                 "evidence_sources": "['Table']"},
                {"qid": "b", "doc_id": "doc1", "doc_type": "Report", "question": "q2",
                 "answer": "Not answerable", "answer_format": "None",
                 "evidence_pages": "[]", "evidence_sources": "[]"},
            ]
            p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            exs = load_examples(p)
            self.assertEqual(len(exs), 2)
            self.assertEqual(exs[0].evidence_pages, [3])
            self.assertEqual(exs[0].evidence_sources, ["Table"])
            st = stats(exs)
            self.assertEqual(st["total"], 2)
            self.assertEqual(st["unanswerable"], 1)
            self.assertEqual(st["answerable_with_evidence_pages"], 1)
            self.assertEqual(st["documents"], 1)


class _Ex:
    def __init__(self, qid, doc_id, doc_type, answerable):
        self.qid = qid
        self.doc_id = doc_id
        self.doc_type = doc_type
        self.is_answerable = answerable
        self.evidence_pages = []
        self.evidence_sources = []
        self.answer = "x"
        self.answer_format = "Str"
        self.question = "q"


class TestSubset(unittest.TestCase):
    def test_size_and_determinism(self):
        exs = [_Ex(f"q{i}", f"d{i // 5}", "Report", i % 2 == 0) for i in range(60)]
        a = stratified_subset(exs, 20, seed=7)
        b = stratified_subset(exs, 20, seed=7)
        self.assertEqual(len(a["examples"]), 20)
        self.assertEqual([e.qid for e in a["examples"]], [e.qid for e in b["examples"]])
        self.assertLessEqual(a["report"]["documents"], len(exs))

    def test_doc_cap_preferred(self):
        exs = [_Ex(f"q{i}", "d0", "Report", True) for i in range(30)] + [
            _Ex(f"r{i}", f"d{i + 1}", "Report", True) for i in range(30)
        ]
        out = stratified_subset(exs, 10, seed=1, doc_cap=2)
        self.assertEqual(len(out["examples"]), 10)
        # 有足够多的其他文档时，任何文档都不应超过 cap
        from collections import Counter

        c = Counter(e.doc_id for e in out["examples"])
        self.assertLessEqual(max(c.values()), 2)

    def test_full_when_large(self):
        exs = [_Ex(f"q{i}", "d0", "Report", True) for i in range(5)]
        out = stratified_subset(exs, 0)
        self.assertTrue(out["report"]["full"])
        self.assertEqual(len(out["examples"]), 5)


from src.data.subset import document_subset  # noqa: E402


class TestDocumentSubset(unittest.TestCase):
    def _exs(self):
        exs = []
        for d in range(6):
            for q in range(3):
                exs.append(_Ex(f"q{d}_{q}", f"doc{d}", "Report" if d % 2 == 0 else "Tutorial",
                               q != 2))
        return exs

    def test_keeps_all_questions_of_selected_docs(self):
        exs = self._exs()
        out = document_subset(exs, 2, seed=42)
        self.assertEqual(out["report"]["selected_docs"], 2)
        selected_docs = set(out["report"]["doc_ids"])
        self.assertEqual(len(selected_docs), 2)
        # 抽中文档的每一道题都在，且没有其他文档的题
        for e in out["examples"]:
            self.assertIn(e.doc_id, selected_docs)
        for d in selected_docs:
            got = [e for e in out["examples"] if e.doc_id == d]
            self.assertEqual(len(got), 3)
        self.assertEqual(len(out["examples"]), 6)

    def test_deterministic(self):
        exs = self._exs()
        a = document_subset(exs, 3, seed=7)
        b = document_subset(exs, 3, seed=7)
        self.assertEqual(a["report"]["doc_ids"], b["report"]["doc_ids"])

    def test_stratified_coverage(self):
        exs = self._exs()
        out = document_subset(exs, 2, seed=1)
        genres = out["report"]["doc_genres"]
        # 两类文档各 3 篇，抽 2 篇应各覆盖一类
        self.assertEqual(set(genres), {"Report", "Tutorial"})

    def test_full_when_ndocs_zero(self):
        exs = self._exs()
        out = document_subset(exs, 0)
        self.assertTrue(out["report"]["full"])
        self.assertEqual(len(out["examples"]), len(exs))


if __name__ == "__main__":
    unittest.main()
