"""Optional QA on previously selected pages. No paid traffic without --paid."""
import argparse
import json
from pathlib import Path

from run import (CONFIG, INDEX, PAGES, SUBSET, ExperimentRunner, digest, load_examples,
                 read_json, read_jsonl, require, resolve_page_image, write_json)
from src.config import resolve_api_key
from src.eval.metrics import compute_metrics
from src.qa.client import QAClient
from src.utils import git_commit


class SavedPages(ExperimentRunner):
    def select(self, method, example):
        return {"input": "images", "pages": self.pages, "truncated": False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["train", "transfer"])
    p.add_argument("variant", choices=["a0", "a1", "bm25"])
    p.add_argument("--tag", default="v1")
    p.add_argument("--limit", type=int, default=1, help="总题数上限，0 表示全部。相同设置自动续跑")
    p.add_argument("--paid", action="store_true")
    args = p.parse_args()
    require(args.limit >= 0 and Path(args.tag).name == args.tag and args.tag not in ("", ".", ".."),
            "请检查 limit 和 tag")
    source = Path("runs/ldu_selection") / args.tag / args.mode
    plan = source / (args.variant + ".jsonl")
    cfg = read_json(CONFIG)
    meta = read_json(source / "manifest.json")
    require(meta["mode"] == args.mode and meta["config"] == cfg
            and meta["subset_sha256"] == digest(SUBSET) and meta["bm25_sha256"] == digest(INDEX),
            "配置、题单或索引已变化，请先核对版本")
    questions = load_examples(SUBSET)
    rows = read_jsonl(plan)
    require([x.qid for x in questions] == [r["qid"] for r in rows], "题单不匹配")
    dest = Path("runs/ldu_qa") / args.tag / (args.mode + "_" + args.variant)
    recfile = dest / "records.jsonl"
    old = read_jsonl(recfile) if recfile.exists() else []
    ids = [r["qid"] for r in old]
    require(ids == [r["qid"] for r in rows[:len(ids)]], "断点文件的题目顺序不符")
    n = min(args.limit or len(rows), len(rows))
    pending = list(zip(questions[len(old):n], rows[len(old):n]))
    exp = {"plan_sha256": digest(plan), "config": cfg, "git": git_commit(),
           "method": args.mode + "_" + args.variant, "input": "images"}
    runfile = dest / "run_meta.json"
    if runfile.exists():
        require(read_json(runfile) == exp, "选页、配置或代码提交已发生变化，请另用 tag")
    else:
        require(not old, "旧结果缺少元数据，请检查目录")
    for x, row in pending:
        doc = read_json(PAGES / "docs" / (x.doc_id + ".json"))
        page_map = {a["page"]: a["image"] for a in doc["pages"]}
        require(row["doc_id"] == x.doc_id and all(
            i in page_map and resolve_page_image(PAGES, page_map[i]).is_file()
            for i in row["selected_pages"]), f"图片或文档 ID 错误 {x.qid}")
        if not row["selected_pages"]:
            print("警告：本题 BM25 未返回页面，模型将只收到问题", x.qid)
    qa = cfg["qa"]
    print(qa["model"], "已完成", len(old), "本次计划新增", len(pending), "题")
    if not args.paid:
        print("仅检查，未调用 API。确认费用后再加 --paid。")
        return
    require(qa["base_url"] == "https://token.matpool.com/v1" and qa["model"] == "Qwen3-VL-Plus",
            "请核对矩池云地址及模型")
    dest.mkdir(parents=True, exist_ok=True)
    if pending:
        client = QAClient(base_url=qa["base_url"], model=qa["model"], api_key=resolve_api_key(cfg),
                          max_tokens=qa["max_tokens"], temperature=qa["temperature"],
                          timeout_s=qa["timeout_s"])
        runner = SavedPages(PAGES, client, config=cfg)
        write_json(runfile, exp)
        write_json(dest / "config.json", cfg)
        with recfile.open("a", encoding="utf-8") as f:
            for x, row in pending:
                runner.pages = row["selected_pages"]
                result, = runner.run([x], exp["method"])
                result.update(fold=row["fold"], weights_sha256=row["weights_sha256"], run_tag=args.tag)
                f.write(json.dumps(result, ensure_ascii=False) + "\n")
                f.flush()
                old.append(result)
                print(len(old), x.qid, "parsed", result["parsed"], flush=True)
    metrics = compute_metrics(old, k=cfg["retrieval"]["top_k"])
    metrics["complete"] = len(old) == len(rows)
    write_json(dest / ("metrics.json" if metrics["complete"] else "partial.json"), metrics)
    print(dest, metrics)


if __name__ == "__main__":
    main()
