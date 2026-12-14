import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.selector.counterfactual import (  # noqa: E402
    PageContext,
    build_dataset,
    label_flip_report,
)
from src.selector.infer import EvidenceSelector  # noqa: E402
from src.selector.train import split_xy, train  # noqa: E402


def make_ctx():
    rng = np.random.default_rng(0)

    def u():
        v = rng.normal(size=8)
        return v / np.linalg.norm(v)

    v1, v2, v3, v5, v6 = u(), u(), u(), u(), u()
    v4 = 0.99 * v1 + 0.01 * u()      # 第 4 页是第 1 页的近似重复
    v4 = v4 / np.linalg.norm(v4)
    return PageContext(
        qid="q1",
        question="q",
        is_answerable=True,
        n_pages=6,
        gold=[1, 2],
        page_scores={1: 5.0, 2: 4.0, 4: 3.8, 3: 2.0, 5: 1.0, 6: 0.5},
        page_vectors={1: v1, 2: v2, 3: v3, 4: v4, 5: v5, 6: v6},
    )


class TestCounterfactual(unittest.TestCase):
    def setUp(self):
        self.ctx = make_ctx()
        self.out = build_dataset(
            [self.ctx],
            sizes=(0, 1),
            n_s_per_size=30,
            candidate_k=4,
            redundant_sim=0.9,
            seed=42,
        )
        self.samples = self.out["samples"]

    def test_samples_exist(self):
        self.assertGreater(len(self.samples), 0)
        types = {s["neg_type"] for s in self.samples}
        self.assertIn("Pos-New", types)
        self.assertIn("Neg-Redundant", types)

    def test_label_flip(self):
        """同一候选页在不同 S 下既出现 y=1 又出现 y=0。"""
        rep = label_flip_report(self.samples)
        self.assertGreater(rep["flipped_pairs"], 0)

    def test_features_shape(self):
        for s in self.samples:
            self.assertEqual(len(s["features"]), 6)

    def test_disabled_features_zeroed(self):
        """消融 A2：去 S 建模 → max/mean sim、novelty、modality_gap 四列置零。"""
        out = build_dataset(
            [self.ctx],
            sizes=(0, 1),
            n_s_per_size=5,
            candidate_k=4,
            disabled_features=("max_sim_cS", "mean_sim_cS", "novelty", "modality_gap"),
            seed=0,
        )
        for s in out["samples"]:
            for i in (1, 2, 3, 4):
                self.assertEqual(s["features"][i], 0.0)
            self.assertIn("disabled_features", out["stats"])

    def test_no_counterfactual_ablation(self):
        """消融 A1：不做反事实 → 无冗余类负样本、无标签翻转。"""
        out = build_dataset(
            [self.ctx],
            sizes=(0, 1),
            n_s_per_size=30,
            candidate_k=4,
            redundant_sim=0.9,
            use_counterfactual=False,
            seed=42,
        )
        types = {s["neg_type"] for s in out["samples"]}
        self.assertNotIn("Neg-Redundant", types)
        self.assertEqual(label_flip_report(out["samples"])["flipped_pairs"], 0)
        self.assertFalse(out["stats"]["use_counterfactual"])


class TestTraining(unittest.TestCase):
    def test_learns_redundancy_penalty(self):
        ctx = make_ctx()
        out = build_dataset(
            [ctx], sizes=(0, 1), n_s_per_size=30, candidate_k=4, redundant_sim=0.9, seed=0
        )
        X, y, groups = split_xy(out["samples"])
        w = train(X, y, groups, lr=5.0, epochs=600, l2=1e-3, verbose=False)
        # 第 2 个特征是 max_sim_cS：冗余度越高越不该选 → 权重应为负
        self.assertLess(w[1], 0.0)
        # 第 1 个特征是 sim_qc：相关性越高越该选 → 权重应为正
        self.assertGreater(w[0], 0.0)

    def test_selector_avoids_duplicate(self):
        ctx = make_ctx()
        out = build_dataset(
            [ctx], sizes=(0, 1), n_s_per_size=30, candidate_k=4, redundant_sim=0.9, seed=0
        )
        X, y, groups = split_xy(out["samples"])
        w = train(X, y, groups, lr=5.0, epochs=600, l2=1e-3, verbose=False)

        sel = EvidenceSelector(weights=w, budget=2, candidate_k=4, mode="learned")
        pages = sel.select(make_ctx())
        self.assertEqual(len(pages), 2)
        self.assertEqual(pages[0], 1)
        self.assertNotIn(4, pages)
        self.assertIn(2, pages)

    def test_train_bce_only(self):
        """消融 A3：去掉成对损失，只用 BCE 仍可训练。"""
        out = build_dataset(
            [make_ctx()], sizes=(0, 1), n_s_per_size=10, candidate_k=4, seed=0
        )
        X, y, groups = split_xy(out["samples"])
        w = train(X, y, groups, epochs=50, pairwise_weight=0.0, bce_weight=1.0, verbose=False)
        self.assertEqual(w.shape[0], 6)
        self.assertTrue(np.isfinite(w).all())

    def test_selector_non_iterative(self):
        """消融 A4：不迭代 → 一次性打分取 top-k。"""
        weights = np.array([1.0, 0, 0, 0, 0, 0], dtype=np.float32)
        sel = EvidenceSelector(
            weights=weights, budget=2, candidate_k=4, mode="learned", iterative=False
        )
        pages = sel.select(make_ctx())
        self.assertEqual(pages, [1, 2])


if __name__ == "__main__":
    unittest.main()
