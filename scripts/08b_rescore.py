"""用 MMLongBench-Doc 官方匹配规则重新给已有 records 打分（不重跑 QA）。

用法：
    python scripts/08b_rescore.py --run-dir runs/mmlongbench/20261218_141030_visual_rag

写出：
    <run-dir>/records_official.jsonl   带 official_score 的记录
    <run-dir>/metrics_official.json    新口径指标
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.metrics import compute_metrics  # noqa: E402
from src.eval.official_score import eval_score  # noqa: E402
from src.utils import log, read_jsonl, write_json, write_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    records = read_jsonl(run_dir / "records.jsonl")
    for r in records:
        r["official_score"] = eval_score(
            r.get("gold_answer", ""), r.get("answer", ""), r.get("answer_format", "Str")
        )
    write_jsonl(run_dir / "records_official.jsonl", records)
    metrics = compute_metrics(records, k=5)
    write_json(run_dir / "metrics_official.json", metrics)
    log(f"官方口径指标: {metrics}")
    log(f"解析失败 parsed=False: {sum(1 for r in records if not r.get('parsed'))} / {len(records)}")


if __name__ == "__main__":
    main()
