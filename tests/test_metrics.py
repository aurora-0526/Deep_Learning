import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.answer_match import is_abstention, is_correct, match_answer  # noqa: E402
from src.eval.metrics import (  # noqa: E402
    all_evidence_hit,
    compute_metrics,
    evidence_recall,
    macro_f1,
)


class TestAnswerMatch(unittest.TestCase):
    def test_int(self):
        self.assertTrue(match_answer("1,259", "1259", "Int"))
        self.assertTrue(match_answer("The answer is 8", "8", "Int"))
        self.assertFalse(match_answer("9", "8", "Int"))

    def test_float(self):
        self.assertTrue(match_answer("33.3%", "33.3", "Float"))
        self.assertTrue(match_answer("0.333", "33.3", "Float", tol=0.01) is False)
        self.assertTrue(match_answer("33.4", "33.3", "Float", tol=0.01))

    def test_list(self):
        self.assertTrue(match_answer("A, B", "['B', 'A']", "List"))
        self.assertFalse(match_answer("A", "['A', 'B']", "List"))

    def test_str(self):
        self.assertTrue(match_answer("The Answer.", "answer", "Str"))
        self.assertFalse(match_answer("answers", "answer", "Str"))

    def test_abstention(self):
        self.assertTrue(is_abstention("Not answerable"))
        self.assertTrue(is_abstention("根据材料无法回答"))
        self.assertFalse(is_abstention("42"))

    def test_is_correct(self):
        rec = {"is_answerable": True, "answer": "x", "gold_answer": "x",
               "answer_format": "Str", "abstain": False}
        self.assertTrue(is_correct(rec))
        rec2 = {"is_answerable": False, "answer": "Not answerable", "abstain": True}
        self.assertTrue(is_correct(rec2))
        rec3 = {"is_answerable": True, "answer": "Not answerable", "abstain": True,
                "gold_answer": "x", "answer_format": "Str"}
        self.assertFalse(is_correct(rec3))


class TestMetricsDenominators(unittest.TestCase):
    def _recs(self):
        return [
            {"is_answerable": True, "answer": "x", "gold_answer": "x", "answer_format": "Str",
             "abstain": False, "correct": True, "gold_evidence": [1], "selected_pages": [1],
             "tokens_in": 10, "tokens_out": 0, "latency_s": 1.0},
            {"is_answerable": True, "answer": "y", "gold_answer": "z", "answer_format": "Str",
             "abstain": False, "correct": False, "gold_evidence": [], "selected_pages": [2],
             "tokens_in": 5, "tokens_out": 5, "latency_s": 2.0},
            {"is_answerable": False, "answer": "Not answerable", "gold_answer": "Not answerable",
             "answer_format": "None", "abstain": True, "correct": True,
             "gold_evidence": [], "selected_pages": [1],
             "tokens_in": 4, "tokens_out": 1, "latency_s": 3.0},
        ]

    def test_compute(self):
        m = compute_metrics(self._recs(), k=5)
        self.assertEqual(m["n_answerable"], 2)
        self.assertEqual(m["n_unanswerable"], 1)
        self.assertEqual(m["n_with_evidence_pages"], 1)
        self.assertAlmostEqual(m["accuracy"], 0.5)
        self.assertAlmostEqual(m["recall@5"], 1.0)
        self.assertAlmostEqual(m["all_evidence_hit@5"], 1.0)
        self.assertAlmostEqual(m["correct_abstention_rate"], 1.0)
        self.assertAlmostEqual(m["false_abstention_rate"], 0.0)
        # 官方口径：answerable 的 score 均值 = (1+0)/2
        self.assertAlmostEqual(m["accuracy"], 0.5)
        # overall：含不可回答题，答 "Not answerable" 的 score = 1
        self.assertAlmostEqual(m["overall_accuracy"], 2 / 3, places=3)
        # 官方 F1：recall=1/2, precision=1/2 → F1=0.5
        self.assertAlmostEqual(m["answer_f1"], 0.5)

    def test_evidence_helpers(self):
        self.assertAlmostEqual(evidence_recall([1, 3], [1, 2]), 0.5)
        self.assertAlmostEqual(all_evidence_hit([1, 2], [1, 2]), 1.0)
        self.assertAlmostEqual(all_evidence_hit([1], [1, 2]), 0.0)
        self.assertAlmostEqual(evidence_recall([], []), 0.0)

    def test_macro_f1(self):
        recs = [
            {"is_answerable": True, "answer": "a", "gold_answer": "a", "abstain": False},
            {"is_answerable": True, "answer": "b", "gold_answer": "b", "abstain": False},
        ]
        self.assertAlmostEqual(macro_f1(recs), 1.0)


if __name__ == "__main__":
    unittest.main()
