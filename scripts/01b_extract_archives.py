"""从 LongDocURL 的 tar.gz 打包中只解出抽中子集对应的文档。

LongDocURL 的文档不是散文件，而是 3 个 tar.gz：
    pdf_files.tar.gz            约 2.6 GB
    png_files_p1.tar.gz         约 3.0 GB
    png_files_p2.tar.gz         约 2.1 GB
无法只下载单个成员，只能流式扫描并只写入选中文档。

用法：
    python scripts/01b_extract_archives.py \
        --subset data/raw/longdocurl/subset/examples.jsonl \
        --archive data/raw/longdocurl/pdf_files.tar.gz \
        --out data/raw/longdocurl/pdfs --match pdf
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import load_examples  # noqa: E402
from src.utils import log  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", required=True, help="subset/examples.jsonl")
    ap.add_argument("--archive", required=True, help="解包的 tar.gz 路径")
    ap.add_argument("--out", required=True)
    ap.add_argument("--match", choices=["pdf", "png"], default="pdf")
    args = ap.parse_args()

    import tarfile

    examples = load_examples(args.subset)
    doc_ids = {e.doc_id for e in examples}
    log(f"抽中文档 {len(doc_ids)} 篇")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    kept = 0
    scanned = 0
    with tarfile.open(args.archive, "r|gz") as tar:
        for member in tar:
            scanned += 1
            if not member.isfile():
                continue
            name = Path(member.name).name
            if args.match == "pdf":
                hit = name.lower().endswith(".pdf") and name[:-4] in doc_ids
            else:
                # PNG 命名形如 {doc_no}_{page}.png
                stem = name.rsplit(".", 1)[0]
                hit = name.lower().endswith(".png") and stem.rsplit("_", 1)[0] in doc_ids
            if not hit:
                continue
            f = tar.extractfile(member)
            if f is None:
                continue
            target = out / name
            with open(target, "wb") as w:
                while True:
                    chunk = f.read(1 << 20)
                    if not chunk:
                        break
                    w.write(chunk)
            kept += 1
            if kept % 50 == 0:
                log(f"已解出 {kept} 个，扫描成员 {scanned}")
    log(f"完成：扫描 {scanned} 个成员，解出 {kept} 个文件到 {out}")


if __name__ == "__main__":
    main()
