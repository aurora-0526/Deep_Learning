"""统一实验执行器：把检索 / 选取 / 问答 / 评测串起来。

方法定义（与提案的基线一一对应）：
  full_context     全部页面图像直接进入 LVLM                      （基线 M1）
  text_rag         BM25 选 top-k，页面文本进入 LLM                 （基线 M2）
  visual_rag       ColQwen 选 top-k，页面图像进入 LVLM             （基线 M3）
  mmr              相关性 + 冗余惩罚的无学习贪心选取（消融 A2 的近亲）
  selector_bm25    以 BM25 分数为相关性特征的训练选取器
  selector_visual  以 ColQwen 分数为相关性特征的训练选取器
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ..data.dataset import Example
from ..data.modality import modality_id
from ..selector.counterfactual import PageContext
from ..selector.infer import EvidenceSelector
from ..utils import Timer, log, resolve_page_image, write_json, write_jsonl
from .answer_match import is_correct, is_abstention
from .metrics import compute_metrics
from .official_score import eval_score


def _mean_pool(emb: np.ndarray) -> np.ndarray:
    v = np.asarray(emb, dtype=np.float32).mean(axis=0)
    n = float(np.linalg.norm(v))
    return v / n if n else v


class DocStore:
    """读取 02_render_docs.py 产出的页面元信息。"""

    def __init__(self, pages_dir: str | Path):
        self.pages_dir = Path(pages_dir)
        self._cache: Dict[str, Dict[str, Any]] = {}

    def get(self, doc_id: str) -> Dict[str, Any]:
        if doc_id not in self._cache:
            p = self.pages_dir / "docs" / f"{doc_id}.json"
            if not p.exists():
                raise FileNotFoundError(f"找不到已渲染文档: {p}")
            self._cache[doc_id] = json.loads(p.read_text(encoding="utf-8"))
        return self._cache[doc_id]

    def page_texts(self, doc_id: str, pages: List[int]) -> Dict[int, str]:
        meta = self.get(doc_id)
        want = set(pages)
        return {p["page"]: p.get("text", "") for p in meta["pages"] if p["page"] in want}

    def page_images(self, doc_id: str, pages: List[int]) -> List[str]:
        """按传入的 pages 顺序返回图片，保证与 page_numbers 一一对应。"""
        meta = self.get(doc_id)
        by_page = {p["page"]: p["image"] for p in meta["pages"]}
        return [
            str(resolve_page_image(self.pages_dir, by_page[pg]))
            for pg in pages
            if pg in by_page
        ]


def bm25_page_scores(bm25_index, doc_id: str, question: str) -> Dict[int, float]:
    prefix = f"{doc_id}::p"
    raw = bm25_index.scores(question)
    out: Dict[int, float] = {}
    for pid, s in raw.items():
        if pid.startswith(prefix):
            try:
                out[int(pid[len(prefix):])] = float(s)
            except ValueError:
                continue
    return out


def visual_page_scores(retriever, embeddings: Dict[int, Any], question: str) -> Dict[int, float]:
    from ..retrieval.visual import late_interaction

    q = retriever.encode_query(question)
    return {page: late_interaction(q, emb) for page, emb in embeddings.items()}


class ExperimentRunner:
    def __init__(
        self,
        pages_dir: str | Path,
        qa_client,
        bm25_index=None,
        visual_retriever=None,
        embeddings_dir: str | Path | None = None,
        config: Optional[Dict[str, Any]] = None,
        selector: Optional[EvidenceSelector] = None,
    ):
        self.store = DocStore(pages_dir)
        self.qa = qa_client
        self.bm25 = bm25_index
        self.visual = visual_retriever
        self.embeddings_dir = Path(embeddings_dir) if embeddings_dir else None
        self.cfg = config or {}
        self.selector = selector
        self._emb_cache: Dict[str, Dict[int, Any]] = {}
        self._vec_cache: Dict[str, Dict[int, np.ndarray]] = {}
        self._mod_cache: Dict[str, Optional[Dict[int, int]]] = {}

    # ---------------- 检索 ----------------
    def _visual_scores(self, doc_id: str, question: str) -> Dict[int, float]:
        if self.visual is None or self.embeddings_dir is None:
            raise RuntimeError("visual RAG 需要 visual_retriever 与 embeddings_dir")
        if doc_id not in self._emb_cache:
            from ..retrieval.visual import load_embeddings

            path = self.embeddings_dir / f"{doc_id}.npz"
            if not path.exists():
                raise FileNotFoundError(f"缺少视觉索引: {path}")
            self._emb_cache[doc_id] = load_embeddings(path)
        return visual_page_scores(self.visual, self._emb_cache[doc_id], question)

    def _page_scores(self, method: str, example: Example) -> Dict[int, float]:
        if "visual" in method:
            return self._visual_scores(example.doc_id, example.question)
        if self.bm25 is None:
            raise RuntimeError("text 相关方法需要 bm25_index")
        return bm25_page_scores(self.bm25, example.doc_id, example.question)

    # ---------------- 选择器特征所需的页面向量 / 模态 ----------------
    def _page_vectors(self, doc_id: str) -> Dict[int, np.ndarray]:
        """选取器的 S-相关特征（Novelty/Modality）需要页面向量。

        与 05_build_counterfactual.py 保持一致：
          - 有 embeddings_dir 且存在该文档的 npz → 用 ColQwen 向量的 mean-pool
          - 否则 → 用页面文本的哈希 TF-IDF 向量（textvec）
        训练（05）和推理（07）必须使用同一种来源。
        """
        if doc_id in self._vec_cache:
            return self._vec_cache[doc_id]

        vecs = None
        if self.embeddings_dir is not None:
            path = self.embeddings_dir / f"{doc_id}.npz"
            if path.exists():
                from ..retrieval.visual import load_embeddings

                embs = load_embeddings(path)
                vecs = {page: _mean_pool(emb) for page, emb in embs.items()}

        if vecs is None:
            from ..retrieval.textvec import build_text_vectors

            meta = self.store.get(doc_id)
            vecs = build_text_vectors(
                {p["page"]: p.get("text", "") for p in meta["pages"]}
            )

        self._vec_cache[doc_id] = vecs
        return vecs

    def _page_modalities(self, doc_id: str) -> Optional[Dict[int, int]]:
        if doc_id in self._mod_cache:
            return self._mod_cache[doc_id]
        meta = self.store.get(doc_id)
        mods = {
            p["page"]: modality_id(p.get("modality"))
            for p in meta["pages"]
            if p.get("modality")
        }
        self._mod_cache[doc_id] = mods or None
        return self._mod_cache[doc_id]

    # ---------------- 选取 ----------------
    def select(self, method: str, example: Example) -> Dict[str, Any]:
        meta = self.store.get(example.doc_id)
        n_pages = meta["num_pages"]
        top_k = int(self.cfg.get("retrieval", {}).get("top_k", 5))
        max_images = int(self.cfg.get("eval", {}).get("max_images", 60))

        if method == "full_context":
            pages = list(range(1, n_pages + 1))
            truncated = len(pages) > max_images
            pages = pages[:max_images]
            return {"pages": pages, "input": "images", "truncated": truncated}

        if method in ("text_rag",):
            sc = self._page_scores(method, example)
            pages = sorted(sc, key=lambda p: -sc[p])[:top_k]
            return {"pages": pages, "input": "text", "truncated": False}

        if method in ("visual_rag",):
            sc = self._page_scores(method, example)
            pages = sorted(sc, key=lambda p: -sc[p])[:top_k]
            return {"pages": pages, "input": "images", "truncated": False}

        if method in ("mmr", "selector", "selector_bm25", "selector_visual"):
            use_visual = method in ("selector_visual",)
            sc = self._page_scores("visual" if use_visual else "bm25", example)
            ctx = PageContext(
                qid=example.qid,
                question=example.question,
                is_answerable=example.is_answerable,
                n_pages=n_pages,
                gold=example.evidence_pages,
                page_scores=sc,
                page_vectors=self._page_vectors(example.doc_id),
                modalities=self._page_modalities(example.doc_id),
            )
            if method == "mmr":
                sel = EvidenceSelector(mode="mmr", **self._selector_kwargs())
                pages = sel.select(ctx)
            else:
                sel = self.selector or EvidenceSelector(**self._selector_kwargs())
                pages = sel.select(ctx)
            return {"pages": pages, "input": "images", "truncated": False}

        raise ValueError(f"未知方法: {method}")

    def _selector_kwargs(self) -> Dict[str, Any]:
        s = self.cfg.get("selector", {})
        return {
            "budget": int(s.get("budget", 5)),
            "candidate_k": int(self.cfg.get("retrieval", {}).get("candidate_k", 20)),
            "iterative": bool(s.get("iterative", True)),
        }

    # ---------------- 执行 ----------------
    def _build_record(
        self, ex: Example, method: str, sel: Dict[str, Any]
    ) -> Dict[str, Any]:
        pages = sel["pages"]
        with Timer() as t:
            if sel["input"] == "text":
                texts = self.store.page_texts(ex.doc_id, pages)
                resp = self.qa.ask(ex.question, page_texts=texts)
            else:
                images = self.store.page_images(ex.doc_id, pages)
                resp = self.qa.ask(
                    ex.question, page_images=images, page_numbers=pages
                )
        rec = {
            "qid": ex.qid,
            "doc_id": ex.doc_id,
            "doc_type": ex.doc_type,
            "doc_pages": self.store.get(ex.doc_id).get("num_pages", 0),
            "method": method,
            "run_tag": self.cfg.get("run", {}).get("tag", ""),
            "qa_model": self.cfg.get("qa", {}).get("model", ""),
            "selector_weights": self.cfg.get("run", {}).get("weights"),
            "weights_sha256": self.cfg.get("run", {}).get("weights_sha256"),
            "question": ex.question,
            "is_answerable": ex.is_answerable,
            "answer_format": ex.answer_format,
            "gold_answer": ex.answer,
            "gold_evidence": ex.evidence_pages,
            "evidence_sources": list(ex.evidence_sources),
            "n_gold_pages": len(ex.evidence_pages),
            "selected_pages": pages,
            "input_mode": sel["input"],
            "truncated": sel.get("truncated", False),
            "answer": resp.get("answer", ""),
            "abstain": bool(resp.get("abstain", False)),
            "model_cited_pages": resp.get("evidence_pages", []),
            "parsed": resp.get("parsed", False),
            "tokens_in": resp.get("tokens_in", 0),
            "tokens_out": resp.get("tokens_out", 0),
            "latency_s": resp.get("latency_s", round(t.elapsed, 3)),
            "wall_s": round(t.elapsed, 3),
        }
        rec["correct"] = is_correct(rec)
        rec["official_score"] = eval_score(
            ex.answer, resp.get("answer", ""), ex.answer_format
        )
        return rec

    def run(self, examples: List[Example], method: str, limit: int = 0) -> List[Dict[str, Any]]:
        if limit:
            examples = examples[:limit]
        records: List[Dict[str, Any]] = []
        for i, ex in enumerate(examples, 1):
            try:
                sel = self.select(method, ex)
            except Exception as e:  # noqa: BLE001
                log(f"[{i}/{len(examples)}] 选取失败 {ex.qid}: {e}")
                continue
            records.append(self._build_record(ex, method, sel))
            if i % 10 == 0:
                log(f"[{method}] {i}/{len(examples)} 完成")
        return records

    def run_and_save(
        self,
        examples: List[Example],
        method: str,
        output_dir: str | Path,
        limit: int = 0,
        resume: bool = False,
    ) -> Dict[str, Any]:
        """逐题落盘到 records.partial.jsonl；resume=True 时跳过已完成的 qid。"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        if resume and (output_dir / "metrics.json").exists():
            metrics = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
            log(f"[{method}] 检测到已完成结果，跳过: {output_dir}")
            return metrics
        if limit:
            examples = examples[:limit]

        partial = output_dir / "records.partial.jsonl"
        records: List[Dict[str, Any]] = []
        done: set[str] = set()
        if resume and partial.exists():
            for line in partial.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    log(f"[{method}] 忽略损坏的 partial 行")
                    continue
                qid = row.get("qid")
                if not qid or qid in done:
                    continue
                if row.get("method") not in (None, method):
                    raise RuntimeError(
                        f"续跑目录 {output_dir} 的方法不一致: {row.get('method')} != {method}"
                    )
                if row.get("run_tag") and row["run_tag"] != self.cfg.get("run", {}).get("tag", ""):
                    raise RuntimeError(f"续跑目录 {output_dir} 的 tag 不一致")
                expected_model = self.cfg.get("qa", {}).get("model")
                if row.get("qa_model") and expected_model and row["qa_model"] != expected_model:
                    raise RuntimeError(
                        f"续跑目录 {output_dir} 的 QA 模型不一致: "
                        f"{row['qa_model']} != {expected_model}"
                    )
                expected_sha = self.cfg.get("run", {}).get("weights_sha256")
                if (
                    row.get("weights_sha256")
                    and expected_sha
                    and row["weights_sha256"] != expected_sha
                ):
                    raise RuntimeError(f"续跑目录 {output_dir} 的权重哈希不一致")
                records.append(row)
                done.add(qid)
            log(f"[{method}] 续跑：已有 {len(records)} 题，继续剩余 {len(examples) - len(records)} 题")

        with open(partial, "a", encoding="utf-8") as f:
            for ex in examples:
                if ex.qid in done:
                    continue
                try:
                    sel = self.select(method, ex)
                except Exception as e:  # noqa: BLE001
                    log(f"[{method}] 选取失败 {ex.qid}: {e}")
                    continue
                rec = self._build_record(ex, method, sel)
                records.append(rec)
                done.add(ex.qid)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                if len(records) % 10 == 0:
                    log(f"[{method}] {len(records)}/{len(examples)} 完成")

        write_jsonl(output_dir / "records.jsonl", records)
        metrics = compute_metrics(records, k=int(self.cfg.get("retrieval", {}).get("top_k", 5)))
        write_json(output_dir / "metrics.json", metrics)
        log(f"[{method}] 指标: {metrics}")
        return metrics
