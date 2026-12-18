"""下载数据集并按**文档**抽取子集（抽 N 篇文档，保留其全部题目）。

这是推荐协议：PDF 体积大、渲染与视觉编码慢，所以以文档为单位抽。
题目数由抽中的文档自然决定，不再单独抽题。

用法示例：
    # MMLongBench-Doc：先只下题目，抽 30 篇文档，再只下载这 30 篇 PDF
    python scripts/01_download_data.py --kind mmlongbench-doc \
        --out data/raw/mmlongbench-doc --n-docs 30 --seed 42

    # LongDocURL：只下题目 JSONL，抽 20 篇文档
    python scripts/01_download_data.py --kind longdocurl \
        --out data/raw/longdocurl --n-docs 20 --seed 42
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import load_examples, stats  # noqa: E402
from src.data.download import download_dataset, download_documents, download_longdocurl  # noqa: E402
from src.data.longdocurl import load_longdocurl  # noqa: E402
from src.data.subset import document_subset  # noqa: E402
from src.utils import log, write_json, write_jsonl  # noqa: E402


def find_data_files(raw_dir: Path):
    for pat in ("*.csv", "*.parquet", "*.jsonl", "data/*.csv", "data/*.parquet", "data/*.jsonl"):
        for p in sorted(raw_dir.glob(pat)):
            if p.is_file() and "subset" not in p.name:
                yield p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--kind",
        choices=["mmlongbench", "mmlongbench-doc", "longdocurl"],
        default="mmlongbench-doc",
        help="mmlongbench-doc 指 MMLongBench-Doc 数据集（旧别名 mmlongbench 仍兼容；勿与 MMLongBench 混淆）",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-docs", type=int, default=0, help="抽多少篇文档；0 表示全部")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--no-pdfs", action="store_true", help="只抽题目，不下载 PDF")
    args = ap.parse_args()

    out = Path(args.out)
    is_mmlongbench = args.kind in ("mmlongbench", "mmlongbench-doc")

    if is_mmlongbench:
        # 第一段：只下题目数据，先不要 documents/（几十~上百 MB，可能很大）
        result = download_dataset(
            out,
            repo_id=args.dataset or "yubo2333/MMLongBench-Doc",
            with_documents=False,
        )
        log(f"题目下载结果: {result}")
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

    sub = document_subset(examples, args.n_docs, seed=args.seed)
    rep = sub["report"]
    log(
        "文档子集: "
        + str({k: v for k, v in rep.items() if k not in ("doc_ids", "questions_per_doc")})
    )
    log(f"每题分布: {rep.get('questions_per_doc')}")

    sub_dir = out / "subset"
    sub_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(sub_dir / "examples.jsonl", [e.to_dict() for e in sub["examples"]])
    write_json(sub_dir / "report.json", rep)
    log(f"子集已写出: {sub_dir / 'examples.jsonl'}（{len(sub['examples'])} 题 / {rep['selected_docs']} 篇文档）")

    # 第二段：只下载被抽中文档的 PDF（MMLongBench-Doc）
    if is_mmlongbench and not args.no_pdfs:
        info = download_documents(out, rep["doc_ids"])
        log(f"PDF 下载结果: {info}")
    elif args.kind == "longdocurl":
        log(
            "LongDocURL 的 PDF/PNG 在打包 tar.gz 中（pdf_files.tar.gz ≈2.6GB、"
            "png_files_p1/p2 ≈5GB）。按需运行 scripts/01b_extract_archives.py 只解出抽中的文档。"
        )


if __name__ == "__main__":
    main()
