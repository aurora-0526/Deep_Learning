"""PDF → 页面 PNG（144 DPI）+ 页面文本。"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.render import render_all  # noqa: E402
from src.utils import log  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dpi", type=int, default=144)
    ap.add_argument("--format", default="png")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    result = render_all(
        args.pdf_dir,
        args.out,
        dpi=args.dpi,
        image_format=args.format,
        overwrite=args.overwrite,
        limit=args.limit or None,
    )
    log(f"渲染完成: {result}")


if __name__ == "__main__":
    main()
