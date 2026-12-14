"""训练证据补充价值打分器（成对排序损失 + BCE）。"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.selector.train import (  # noqa: E402
    evaluate_ranking,
    save_weights,
    split_xy,
    train,
)
from src.utils import log, read_jsonl, write_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default="data/cf/samples.jsonl")
    ap.add_argument("--out", default="runs/selector")
    ap.add_argument("--config", default=None)
    ap.add_argument("--test-ratio", type=float, default=0.2)
    ap.add_argument(
        "--no-pairwise",
        action="store_true",
        help="消融 A3：去掉成对排序损失，只用 BCE",
    )
    ap.add_argument("--bce-weight", type=float, default=None)
    ap.add_argument("--pairwise-weight", type=float, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    samples = read_jsonl(args.samples)
    log(f"样本: {len(samples)}")

    qids = sorted({s["qid"] for s in samples})
    rng = np.random.default_rng(cfg["seed"])
    rng.shuffle(qids)
    n_test = max(1, int(len(qids) * args.test_ratio))
    test_qids = set(qids[:n_test])

    train_samples = [s for s in samples if s["qid"] not in test_qids]
    test_samples = [s for s in samples if s["qid"] in test_qids]
    log(f"题目: 训练 {len(qids) - n_test}，测试 {n_test}；样本: 训练 {len(train_samples)}，测试 {len(test_samples)}")

    X, y, groups = split_xy(train_samples)
    s = cfg["selector"]
    pairwise_weight = (
        0.0
        if args.no_pairwise
        else float(args.pairwise_weight if args.pairwise_weight is not None else s.get("pairwise_weight", 1.0))
    )
    bce_weight = (
        float(args.bce_weight)
        if args.bce_weight is not None
        else (1.0 if args.no_pairwise else float(s.get("bce_weight", 0.1)))
    )
    log(f"损失权重: pairwise={pairwise_weight}, bce={bce_weight}")
    w = train(
        X,
        y,
        groups,
        lr=s["lr"],
        epochs=s["epochs"],
        l2=s["l2"],
        bce_weight=bce_weight,
        pairwise_weight=pairwise_weight,
    )

    log("特征权重:")
    from src.selector.features import FEATURE_NAMES

    for name, wi in zip(FEATURE_NAMES, w):
        log(f"  {name:<14s} {wi:+.3f}")

    budget = s["budget"]
    metrics = {
        "train": evaluate_ranking(train_samples, w, budget=budget, seed=cfg["seed"]),
        "test": evaluate_ranking(test_samples, w, budget=budget, seed=cfg["seed"]),
    }
    log(f"评测: {metrics}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_weights(out / "weights.json", w, meta={"train_metrics": metrics["train"], "test_metrics": metrics["test"]})
    write_json(out / "metrics.json", metrics)
    log(f"已保存: {out / 'weights.json'}")


if __name__ == "__main__":
    main()
