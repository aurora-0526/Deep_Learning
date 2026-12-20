"""OpenAI 兼容的多模态问答客户端。

支持文本 + 图像（base64 data URI）输入，返回严格 JSON 解析后的答案。
不绑定具体厂商：只要接口兼容 /chat/completions 即可（OpenAI、Qwen-VL、vLLM 等）。
"""
from __future__ import annotations

import base64
import json
import mimetypes
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .prompts import SYSTEM_PROMPT, build_user_content, parse_response


def image_to_data_uri(path: str | Path) -> str:
    path = Path(path)
    mime = mimetypes.guess_type(str(path))[0] or "image/png"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


class QAClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str,
        max_tokens: int = 512,
        temperature: float = 0.0,
        timeout_s: int = 180,
        max_retries: int = 2,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout_s = timeout_s
        self.max_retries = max_retries

    def ask(
        self,
        question: str,
        page_texts: Optional[Dict[int, str]] = None,
        page_images: Optional[List[str | Path]] = None,
        page_numbers: Optional[List[int]] = None,
        max_images: int = 60,
    ) -> Dict[str, Any]:
        """返回 {answer, evidence_pages, abstain, raw, tokens, latency_s}。"""
        import requests  # 延迟导入：纯离线场景（DummyQAClient）不依赖 requests

        content: List[Dict[str, Any]] = [
            {"type": "text", "text": build_user_content(question, page_texts)}
        ]
        images = list(page_images or [])[:max_images]
        actual_pages = list(page_numbers or range(1, len(images) + 1))[: len(images)]
        for img in images:
            content.append({"type": "image_url", "image_url": {"url": image_to_data_uri(img)}})
        if images:
            content.append(
                {
                    "type": "text",
                    "text": f"上图为第 {actual_pages} 页，请据此作答。",
                }
            )

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        last_err = None
        for attempt in range(self.max_retries + 1):
            t0 = time.time()
            try:
                resp = requests.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=self.timeout_s,
                )
                resp.raise_for_status()
                data = resp.json()
                text = data["choices"][0]["message"]["content"]
                usage = data.get("usage", {}) or {}
                parsed = parse_response(text)
                parsed["tokens_in"] = usage.get("prompt_tokens", 0)
                parsed["tokens_out"] = usage.get("completion_tokens", 0)
                parsed["latency_s"] = round(time.time() - t0, 3)
                parsed["model"] = self.model
                return parsed
            except Exception as e:  # noqa: BLE001
                detail = ""
                response = getattr(e, "response", None)
                if response is not None:
                    try:
                        detail = (response.text or "").strip()
                    except Exception:  # noqa: BLE001
                        detail = ""
                last_err = f"{e} | {detail[:800]}" if detail else e
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"QA 请求失败（重试 {self.max_retries} 次）: {last_err}")


class DummyQAClient:
    """冒烟测试用：永远拒答，不消耗任何 API。"""

    def __init__(self, model: str = "dummy"):
        self.model = model

    def ask(self, question, page_texts=None, page_images=None, page_numbers=None, max_images=60):
        return {
            "answer": "Not answerable",
            "evidence_pages": [],
            "abstain": True,
            "raw": "",
            "parsed": True,
            "tokens_in": 0,
            "tokens_out": 0,
            "latency_s": 0.0,
            "model": self.model,
        }
