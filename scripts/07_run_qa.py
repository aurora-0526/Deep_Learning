"""运行问答实验。

示例：
    python scripts/07_run_qa.py --subset-file data/raw/mmlongbench-doc/subset/examples.jsonl \
        --pages data/pages --bm25 data/index/bm25.json --method text_rag --limit 20
"""
import argparse
import hashlib
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config, resolve_api_key  # noqa: E402
from src.data.dataset import load_examples  # noqa: E402
from src.eval.runner import ExperimentRunner  # noqa: E402
from src.qa.client import DummyQAClient, QAClient  # noqa: E402
from src.retrieval.bm25 import BM25Index  # noqa: E402
from src.selector.infer import EvidenceSelector  # noqa: E402
from src.selector.train import load_weights  # noqa: E402
from src.utils import git_commit, log, make_run_dir, write_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="题目文件")
    ap.add_argument("--subset-file", default=None)
    ap.add_argument("--pages", default="data/pages")
    ap.add_argument("--bm25", default="data/index/bm25.json")
    ap.add_argument("--embeddings", default="data/index/colqwen")
    ap.add_argument("--method", default="text_rag")
    ap.add_argument("--weights", default=None, help="selector 方法需要")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="runs")
    ap.add_argument(
        "--tag",
        default="",
        help="运行标签：写入目录名和 run_meta，用于区分同一方法的消融/权重，如 a1、a2、a3、a4",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="续跑：在 --out 下找同名（method+tag）最新未完成 run，跳过 records.partial.jsonl 中已完成的 qid",
    )
    ap.add_argument(
        "--resume-dir",
        default=None,
        help="显式指定要续跑的 run 目录（等价于 --resume 但不用自动查找）",
    )
    ap.add_argument("--dummy", action="store_true", help="用假 QA 冒烟测试，不调 API")
    ap.add_argument(
        "--no-iterate",
        action="store_true",
        help="消融 A4：证据选取不做迭代，一次性打分取 Top-k",
    )
    ap.add_argument("--max-images", type=int, default=None, help="Full Context 的页面数上限")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.no_iterate:
        cfg.setdefault("selector", {})["iterative"] = False
    if args.max_images is not None:
        cfg.setdefault("eval", {})["max_images"] = int(args.max_images)

    # 记录这次 run 的完整上下文（不含 API key），便于区分同一 method 下的不同权重/消融。
    run_meta = {
        "method": args.method,
        "tag": args.tag,
        "weights": args.weights,
        "weights_sha256": None,
        "config_path": args.config,
        "git_commit": git_commit(),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "argv": sys.argv[1:],
        "limit": args.limit,
        "no_iterate": args.no_iterate,
        "max_images": args.max_images,
    }
    if args.weights:
        wp = Path(args.weights)
        if wp.exists():
            run_meta["weights_sha256"] = hashlib.sha256(wp.read_bytes()).hexdigest()
    cfg["run"] = run_meta

    data_path = args.subset_file or args.data
    if not data_path:
        raise SystemExit("需要 --data 或 --subset-file")
    examples = load_examples(data_path)
    log(f"题目数: {len(examples)}")

    bm25 = None
    if Path(args.bm25).exists():
        bm25 = BM25Index.load(args.bm25)
    else:
        log(f"警告: 未找到 BM25 索引 {args.bm25}")

    visual = None
    # 向量目录对所有方法可用：selector/mmr 用它计算冗余特征，visual 方法用它检索
    emb_dir = args.embeddings
    if "visual" in args.method:
        from src.retrieval.visual import VisualRetriever

        visual = VisualRetriever(cfg["retrieval"]["visual_model"])

    selector = None
    if "selector" in args.method:
        if not args.weights:
            raise SystemExit(
                "selector_* 方法必须显式传 --weights runs/selector/weights.json；"
                "不传会静默使用占位权重，实验结果无效。"
            )
        selector = EvidenceSelector(
            weights=load_weights(args.weights),
            budget=cfg["selector"]["budget"],
            candidate_k=cfg["retrieval"]["candidate_k"],
            iterative=bool(cfg["selector"].get("iterative", True)),
        )

    qa = DummyQAClient() if args.dummy else QAClient(
        base_url=cfg["qa"]["base_url"],
        model=cfg["qa"]["model"],
        api_key=resolve_api_key(cfg),
        max_tokens=cfg["qa"]["max_tokens"],
        temperature=cfg["qa"]["temperature"],
        timeout_s=cfg["qa"]["timeout_s"],
    )

    runner = ExperimentRunner(
        pages_dir=args.pages,
        qa_client=qa,
        bm25_index=bm25,
        visual_retriever=visual,
        embeddings_dir=emb_dir,
        config=cfg,
        selector=selector,
    )

    run_name = args.method + (f"_{args.tag}" if args.tag else "")
    resume_dir = Path(args.resume_dir) if args.resume_dir else None
    resume = bool(args.resume or resume_dir)
    if resume_dir is not None:
        if not resume_dir.exists():
            raise SystemExit(f"续跑目录不存在: {resume_dir}")
        run_dir = resume_dir
    elif args.resume:
        out_root = Path(args.out)
        candidates = (
            [
                p
                for p in out_root.glob(f"*_{run_name}")
                if p.is_dir() and not (p / "metrics.json").exists()
            ]
            if out_root.exists()
            else []
        )
        if candidates:
            run_dir = sorted(candidates, key=lambda p: p.name)[-1]
            log(f"续跑目录: {run_dir}")
        else:
            log(f"未找到可续跑的 {run_name} 目录，将新建")
            run_dir = make_run_dir(args.out, run_name)
            resume = False
    else:
        run_dir = make_run_dir(args.out, run_name)

    if not (resume and (run_dir / "config.json").exists()):
        write_json(run_dir / "config.json", cfg)
        write_json(run_dir / "run_meta.json", run_meta)
        if args.weights and Path(args.weights).exists():
            # 复制一份权重快照，避免以后重训覆盖后无法追溯
            (run_dir / "weights_used.json").write_bytes(Path(args.weights).read_bytes())
    else:
        log(f"使用已有 run 目录: {run_dir}")

    try:
        metrics = runner.run_and_save(
            examples, args.method, run_dir, limit=args.limit, resume=resume
        )
    except Exception:  # noqa: BLE001
        partial = run_dir / "records.partial.jsonl"
        saved = 0
        if partial.exists():
            saved = sum(1 for line in partial.read_text(encoding="utf-8").splitlines() if line.strip())
        log(f"运行中断：已落盘 {saved} 条到 {partial}；修复问题后加 --resume 可续跑")
        raise
    log(f"结果目录: {run_dir}")
    log(f"指标: {metrics}")


if __name__ == "__main__":
    main()
