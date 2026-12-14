"""汇总 runs/ 下所有实验的 metrics.json，输出 Markdown 对比表。"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.metrics import stratified_metrics  # noqa: E402
from src.utils import log, read_json, read_jsonl  # noqa: E402

COLS = [
    "n_total",
    "accuracy",
    "answer_f1",
    "recall@5",
    "all_evidence_hit@5",
    "correct_abstention_rate",
    "false_abstention_rate",
    "avg_tokens",
    "p95_latency_s",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--stratify", default="", help="按记录字段分层，如 doc_type")
    args = ap.parse_args()

    rows = []
    for mf in sorted(Path(args.runs).rglob("metrics.json")):
        try:
            m = read_json(mf)
        except Exception as e:  # noqa: BLE001
            log(f"跳过 {mf}: {e}")
            continue
        name = mf.parent.name
        rows.append((name, m))

    if not rows:
        log("没有找到 metrics.json")
        return

    print("| run | " + " | ".join(COLS) + " |")
    print("|---|" + "|".join(["---"] * len(COLS)) + "|")
    for name, m in rows:
        print(f"| {name} | " + " | ".join(str(m.get(c, "")) for c in COLS) + " |")

    if args.stratify:
        for mf in sorted(Path(args.runs).rglob("records.jsonl")):
            recs = read_jsonl(mf)
            if not recs:
                continue
            strat = stratified_metrics(recs, args.stratify)
            print(f"\n## {mf.parent.name} by {args.stratify}")
            for g, m in sorted(strat.items()):
                print(f"- {g}: acc={m['accuracy']}, n={m['n_total']}")


if __name__ == "__main__":
    main()
