#!/bin/zsh
# Run from the repository root. Keeps existing raw data and never installs packages.
set -eu
[[ -f scripts/01_download_data.py ]] || { print -u2 "请切换到 Deep_Learning 根目录"; exit 1; }
D=data/raw/longdocurl
P=data/pages_ldu
S=$D/subset/examples.jsonl
B=data/index_ldu/bm25.json
export HF_HUB_DOWNLOAD_TIMEOUT=300
export HF_HUB_ETAG_TIMEOUT=60

if [[ ! -s $S || ! -s $D/subset/report.json ]]; then
  python scripts/01_download_data.py --kind longdocurl --out "$D" --n-docs 20 --seed 42
fi
cat "$D/subset/report.json"
print
python -c '
from src.utils import read_json, read_jsonl
from pathlib import Path
base = Path("data/raw/longdocurl/subset")
r = read_json(base/"report.json")
q = read_jsonl(base/"examples.jsonl")
if r["selected_docs"] != 20 or r["seed"] != 42 or len(q) != r["selected_questions"] or set(r["doc_ids"]) != {x["doc_id"] for x in q}:
    raise SystemExit("已有子集不是预期的 20 篇 / seed 42，或文件不完整。请先确认数据目录。")
'
if [[ "${1:-}" == "subset" ]]; then
  print "抽样通过。先核对题量，继续时运行 zsh longdocurl_cv/prepare.zsh all"
  exit 0
fi
[[ "${1:-}" == "all" ]] || { print -u2 "请选择 subset 或 all"; exit 1; }
if [[ ! -s $D/pdf_files.tar.gz ]]; then
  python -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('dengchao/LongDocURL', 'pdf_files.tar.gz', repo_type='dataset', local_dir='data/raw/longdocurl'))"
fi
check_pdfs() {
  python -c '
from pathlib import Path
from src.utils import read_json
d = Path("data/raw/longdocurl")
ids = set(read_json(d/"subset/report.json")["doc_ids"])
pdf = {p.stem for p in (d/"pdfs").glob("*.pdf") if p.stat().st_size}
if pdf - ids:
    print("PDF 目录存在额外文档，请检查", sorted(pdf - ids))
    raise SystemExit(2)
raise SystemExit(0 if ids == pdf else 1)
'
}
if check_pdfs; then
  print "20 篇 PDF 已就绪"
else
  code=$?
  if [[ $code -eq 2 ]]; then exit 2; fi
  python scripts/01b_extract_archives.py --subset "$S" --archive "$D/pdf_files.tar.gz" --out "$D/pdfs" --match pdf
  check_pdfs || { print -u2 "文档清单不一致，请检查解包日志"; exit 1; }
fi
python scripts/02_render_docs.py --pdf-dir "$D/pdfs" --out "$P" --dpi 144
python scripts/03_build_bm25.py --pages "$P" --out "$B" --config longdocurl_cv/matpool.json
python longdocurl_cv/run.py check
