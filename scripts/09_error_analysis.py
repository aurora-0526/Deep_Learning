"""误差分析：从 records.jsonl 抽取待人工打标的失败案例，并汇总标注结果。

用法：
    # 1) 抽样 100 条错误案例，生成 error_cases.csv（含 auto_type 初稿）
    python scripts/09_error_analysis.py --records runs/xxx/records.jsonl --n 100 --out error_cases.csv

    # 2) 人工填 manual_type / note 后，汇总类型分布
    python scripts/09_error_analysis.py --mode summarize --labels error_cases.csv \
        --out error_summary.json
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.error_analysis import (  # noqa: E402
    ERROR_TYPES,
    classify_error,
    sample_for_labeling,
    summarize,
)
from src.utils import log, read_jsonl, write_json  # noqa: E402

COLUMNS = [
    "qid",
    "doc_id",
    "doc_type",
    "is_answerable",
    "answer_format",
    "question",
    "gold_answer",
    "model_answer",
    "abstain",
    "gold_evidence",
    "selected_pages",
    "model_cited_pages",
    "auto_type",
    "manual_type",
    "note",
]


def _join_list(v):
    if isinstance(v, (list, tuple)):
        return ";".join(str(x) for x in v)
    return "" if v is None else str(v)


def _to_row(rec):
    return {
        "qid": rec.get("qid", ""),
        "doc_id": rec.get("doc_id", ""),
        "doc_type": rec.get("doc_type", ""),
        "is_answerable": rec.get("is_answerable", ""),
        "answer_format": rec.get("answer_format", ""),
        "question": rec.get("question", ""),
        "gold_answer": rec.get("gold_answer", ""),
        "model_answer": rec.get("answer", ""),
        "abstain": rec.get("abstain", ""),
        "gold_evidence": _join_list(rec.get("gold_evidence")),
        "selected_pages": _join_list(rec.get("selected_pages")),
        "model_cited_pages": _join_list(rec.get("model_cited_pages")),
        "auto_type": rec.get("auto_type") or classify_error(rec),
        "manual_type": rec.get("manual_type", ""),
        "note": rec.get("note", ""),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["sample", "summarize"], default="sample")
    ap.add_argument("--records", default=None)
    ap.add_argument("--labels", default=None)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--include-correct", action="store_true")
    ap.add_argument("--out", default="error_cases.csv")
    args = ap.parse_args()

    if args.mode == "sample":
        if not args.records:
            raise SystemExit("sample 模式需要 --records")
        records = read_jsonl(args.records)
        rows = sample_for_labeling(
            records, n=args.n, seed=args.seed, include_correct=args.include_correct
        )
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            for r in rows:
                w.writerow(_to_row(r))
        write_json(out.with_suffix(".auto_summary.json"), summarize(rows))
        log(f"已抽取 {len(rows)} 条到 {out}")
        log(f"自动类型分布: {summarize(rows)}")
        log("请人工填写 manual_type / note；可用类型：" + ", ".join(ERROR_TYPES + ["correct"]))
    else:
        if not args.labels:
            raise SystemExit("summarize 模式需要 --labels")
        with open(args.labels, "r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        summary = summarize(rows)
        print("| 失败类型 | 数量 | 占比 |")
        print("|---|---|---|")
        for t, c in sorted(summary["counts"].items(), key=lambda kv: -kv[1]):
            print(f"| {t} | {c} | {summary['share'][t]} |")
        if args.out:
            write_json(args.out, summary)
            log(f"已写出 {args.out}")


if __name__ == "__main__":
    main()
