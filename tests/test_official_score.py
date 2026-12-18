import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.official_score import eval_score  # noqa: E402


class TestOfficialScore(unittest.TestCase):
    def test_int(self):
        self.assertEqual(eval_score("8", "8.0", "Int"), 1.0)
        self.assertEqual(eval_score("8", "9", "Int"), 0.0)
        self.assertEqual(eval_score("8", "Not answerable", "Int"), 0.0)

    def test_float(self):
        self.assertEqual(eval_score("31%", "31", "Float"), 1.0)
        self.assertEqual(eval_score("0.31", "31", "Float"), 1.0)
        self.assertEqual(eval_score("$1577.00", "1577", "Float"), 1.0)
        self.assertEqual(eval_score("466.43", "500", "Float"), 0.0)

    def test_str_anls(self):
        self.assertEqual(eval_score("Clinton", "clinton", "Str"), 1.0)
        self.assertAlmostEqual(eval_score("Clinton", "Bill Clinton", "Str"), 1 - 5 / 12, places=3)
        self.assertEqual(eval_score("https://a.com", "https://b.com", "Str"), 0.0)
        self.assertEqual(eval_score("https://a.com", "https://a.com", "Str"), 1.0)

    def test_none_abstention(self):
        self.assertEqual(eval_score("Not answerable", "Not answerable", "None"), 1.0)
        self.assertEqual(eval_score("Not answerable", "8", "None"), 0.0)

    def test_list(self):
        self.assertEqual(eval_score("['46','27','64']", "['64','46','27']", "List"), 1.0)
        self.assertEqual(eval_score("['A','B']", "['a']", "List"), 0.0)


if __name__ == "__main__":
    unittest.main()
