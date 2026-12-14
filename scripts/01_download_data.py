"""下载数据集并抽取分层子集。

用法示例：
    # 主数据集，抽 300 题
    python scripts/01_download_data.py --kind mmlongbench --out data/raw/mmlongbench --subset 300

    # 辅助数据集，只下题目 JSONL，抽 120 题
    python scripts/01_download_data.py --kind longdocurl --out data/raw/longdocurl --subset 120
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import load_examples, stats  # noqa: E402
from src.data.download import download_dataset, download_longdocurl  # noqa: E402
from src.data.longdocurl import load_longdocurl  # noqa: E402
from src.data.subset import stratified_subset  # noqa: E402
from src.utils import log, write_json, write_jsonl  # noqa: E402


def find_data_files(raw_dir: Path):
    for pat in ("*.csv", "*.parquet", "*.jsonl", "data/*.csv", "data/*.parquet", "data/*.jsonl"):
        for p in sorted(raw_dir.glob(pat)):
            if p.is_file() and "subset" not in p.name:
                yield p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["mmlongbench", "longdocurl"], default="mmlongbench")
    ap.add_argument("--out", required=True)
    ap.add_argument("--subset", type=int, default=0, help="抽多少题；0 表示不限")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--doc-cap", type=int, default=3)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--no-documents", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    if args.kind == "mmlongbench":
        result = download_dataset(
            out,
            repo_id=args.dataset or "yubo2333/MMLongBench-Doc",
            with_documents=not args.no_documents,
        )
        log(f"下载结果: {result}")
        files = list(find_data_files(out))
        examples = []
        for f in files:
            try:
                exs = load_examples(f)
                log(f"{f.name}: {stats(exs)}")
                if len(exs) > len(examples):
                    examples = exs
            except Exception as e:  # noqa: BLE001
                log(f"读取 {f} 失败: {e}")
    else:
        result = download_longdocurl(out)
        log(f"下载结果: {result}")
        examples = []
        for f in find_data_files(out):
            if f.suffix == ".jsonl" and "subset" not in f.name:
                exs = load_longdocurl(f)
                log(f"{f.name}: {stats(exs)}")
                if len(exs) > len(examples):
                    examples = exs

    if not examples:
        raise SystemExit("没有读到任何题目，请检查下载结果")

    sub = stratified_subset(
        examples,
        args.subset,
        seed=args.seed,
        keys=("is_answerable", "doc_type"),
        doc_cap=args.doc_cap,
    )
    log(f"子集: { {k: v for k, v in sub['report'].items() if k != 'qids'} }")
    sub_dir = out / "subset"
    sub_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(sub_dir / "examples.jsonl", [e.to_dict() for e in sub["examples"]])
    write_json(sub_dir / "report.json", sub["report"])
    log(f"子集已写出: {sub_dir / 'examples.jsonl'}")


if __name__ == "__main__":
    main()
