import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.error_analysis import (  # noqa: E402
    classify_error,
    sample_for_labeling,
    summarize,
)


def rec(**kw):
    base = {
        "qid": "q",
        "is_answerable": True,
        "abstain": False,
        "correct": False,
        "gold_evidence": [],
        "selected_pages": [],
    }
    base.update(kw)
    return base


class TestClassify(unittest.TestCase):
    def test_correct_cases(self):
        self.assertEqual(
            classify_error(rec(is_answerable=False, abstain=True)), "correct"
        )
        self.assertEqual(classify_error(rec(correct=True, gold_evidence=[1])), "correct")

    def test_unanswerable_answered(self):
        self.assertEqual(
            classify_error(rec(is_answerable=False, abstain=False)), "unanswerable_answered"
        )

    def test_over_abstain(self):
        self.assertEqual(
            classify_error(rec(abstain=True, gold_evidence=[1], selected_pages=[1])),
            "over_abstain_with_full_evidence",
        )
        self.assertEqual(
            classify_error(rec(abstain=True, gold_evidence=[1], selected_pages=[])),
            "over_abstain_missing_evidence",
        )

    def test_answer_wrong_buckets(self):
        self.assertEqual(
            classify_error(rec(gold_evidence=[1, 2], selected_pages=[1, 2])),
            "evidence_complete_answer_wrong",
        )
        self.assertEqual(
            classify_error(rec(gold_evidence=[1, 2], selected_pages=[1])),
            "evidence_partial_answer_wrong",
        )
        self.assertEqual(
            classify_error(rec(gold_evidence=[1, 2], selected_pages=[3])),
            "answer_wrong_no_evidence_selected",
        )
        self.assertEqual(
            classify_error(rec(gold_evidence=[], selected_pages=[3])),
            "answer_wrong_no_evidence_annotation",
        )


class TestSampling(unittest.TestCase):
    def _records(self):
        out = []
        for i in range(10):
            out.append(rec(qid=f"u{i}", is_answerable=False, abstain=(i % 2 == 0)))
        for i in range(10):
            out.append(
                rec(qid=f"a{i}", gold_evidence=[1], selected_pages=[1], correct=(i % 2 == 0))
            )
        return out

    def test_only_errors_and_deterministic(self):
        rs = self._records()
        a = sample_for_labeling(rs, n=5, seed=1)
        b = sample_for_labeling(rs, n=5, seed=1)
        self.assertEqual([r["qid"] for r in a], [r["qid"] for r in b])
        for r in a:
            self.assertNotEqual(r["auto_type"], "correct")
            self.assertIn("auto_type", r)

    def test_include_correct(self):
        rs = self._records()
        a = sample_for_labeling(rs, n=100, seed=1, include_correct=True)
        self.assertEqual(len(a), 20)
        types = {r["auto_type"] for r in a}
        self.assertIn("correct", types)

    def test_summarize_prefers_manual(self):
        rows = [
            {"auto_type": "unanswerable_answered", "manual_type": "hallucination"},
            {"auto_type": "unanswerable_answered", "manual_type": ""},
        ]
        s = summarize(rows)
        self.assertEqual(s["total"], 2)
        self.assertEqual(s["counts"]["hallucination"], 1)
        self.assertEqual(s["counts"]["unanswerable_answered"], 1)


if __name__ == "__main__":
    unittest.main()
