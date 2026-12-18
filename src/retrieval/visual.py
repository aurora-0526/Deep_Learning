"""ColQwen2.5 / ColPali 视觉检索包装。

只在需要视觉检索时导入 torch / colpali_engine；纯 CPU 环境不 import 本模块也能跑其余流程。

用法：
    r = VisualRetriever("vidore/colqwen2.5-v0.2", device=None)  # 自动选 npu / cuda / cpu
    page_embs = r.encode_images([...png paths...])   # list[np.ndarray (patches, dim)]
    q_emb = r.encode_query("问题文本")                # np.ndarray (tokens, dim)
    score = late_interaction(q_emb, page_embs[i])

昇腾服务器：装好 torch_npu 后自动使用 NPU；也可用 04 脚本的 --device npu 显式指定。
注意 ColQwen2.5 需要 transformers>=4.49。
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Sequence

import numpy as np


def detect_device(device: str | None = None) -> str:
    """选择计算设备：优先昇腾 NPU，其次 CUDA，最后 CPU。"""
    if device:
        return device
    import torch

    try:
        import torch_npu  # noqa: F401

        if hasattr(torch, "npu") and torch.npu.is_available():
            return "npu"
    except Exception:  # noqa: BLE001
        pass
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def late_interaction(query_emb: np.ndarray, page_emb: np.ndarray) -> float:
    """ColBERT 式 late interaction：对每个 query token 取 patch 最大相似度，再平均。"""
    q = np.asarray(query_emb, dtype=np.float32)
    p = np.asarray(page_emb, dtype=np.float32)
    if q.ndim != 2 or p.ndim != 2:
        raise ValueError("期望 (tokens, dim) 的二维嵌入")
    sims = q @ p.T
    return float(sims.max(axis=1).mean())


class VisualRetriever:
    def __init__(self, model_name: str = "vidore/colqwen2.5-v0.2", device: str | None = None):
        self.model_name = model_name
        self.device = device
        self.model = None
        self.processor = None
        self._backend = None

    def _load(self) -> None:
        if self.model is not None:
            return
        import torch

        if self.device is None:
            self.device = detect_device()

        name = self.model_name.lower()
        if "colqwen" in name:
            from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor
            # 先加载到 CPU 再 .to(device)：比 device_map 更兼容昇腾 NPU
            self.model = ColQwen2_5.from_pretrained(
                self.model_name, torch_dtype=torch.bfloat16
            ).to(self.device).eval()
            self.processor = ColQwen2_5_Processor.from_pretrained(self.model_name)
        elif "colpali" in name:
            from colpali_engine.models import ColPali, ColPaliProcessor
            self.model = ColPali.from_pretrained(
                self.model_name, torch_dtype=torch.bfloat16
            ).to(self.device).eval()
            self.processor = ColPaliProcessor.from_pretrained(self.model_name)
        else:
            raise ValueError(f"不支持的视觉模型: {self.model_name}")
        self._backend = "colpali_engine"

    def encode_images(self, image_paths: Sequence[str | Path], batch_size: int = 4) -> List[np.ndarray]:
        """返回每页的 (patches, dim) fp16 嵌入。"""
        self._load()
        import torch
        from PIL import Image

        out: List[np.ndarray] = []
        for i in range(0, len(image_paths), batch_size):
            batch = [Image.open(p).convert("RGB") for p in image_paths[i : i + batch_size]]
            with torch.no_grad():
                inputs = self.processor.process_images(batch).to(self.model.device)
                embs = self.model(**inputs)
            embs = embs.to(torch.float16).cpu().numpy()
            out.extend([embs[j] for j in range(embs.shape[0])])
        return out

    def encode_query(self, query: str) -> np.ndarray:
        self._load()
        import torch

        with torch.no_grad():
            inputs = self.processor.process_queries([query]).to(self.model.device)
            embs = self.model(**inputs)
        return embs[0].to(torch.float16).cpu().numpy()

    def score(self, query: str, image_paths: Sequence[str | Path]) -> List[float]:
        q = self.encode_query(query)
        embs = self.encode_images(image_paths)
        return [late_interaction(q, e) for e in embs]


def save_embeddings(path: str | Path, doc_id: str, page_to_emb: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted(page_to_emb)
    arrays = {f"p{page}": np.asarray(page_to_emb[page], dtype=np.float16) for page in keys}
    np.savez_compressed(path, doc_id=doc_id, pages=np.array(keys), **arrays)


def load_embeddings(path: str | Path) -> dict:
    data = np.load(path, allow_pickle=False)
    pages = data["pages"].tolist()
    return {int(p): data[f"p{p}"] for p in pages}
