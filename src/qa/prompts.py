"""问答与拒答提示词。

约定输出为严格 JSON：
    {"answer": "<最终答案，若无法回答则写 Not answerable>",
     "evidence_pages": [<依据页码>...],
     "abstain": true/false}
"""
from __future__ import annotations

import json

SYSTEM_PROMPT = """你是一个严谨的长文档问答助手。请仅依据给定的页面图像/文本回答问题。

规则：
1. 如果给定材料足以回答问题，给出简洁、准确的最终答案（不要解释推理过程）。
2. 如果给定材料不足以回答问题，必须把 answer 写为 "Not answerable" 且 abstain 为 true。
3. 不要使用材料之外的知识补全答案。
4. evidence_pages 只填你真正依据的页码。

只输出一个 JSON 对象，格式：
{"answer": "...", "evidence_pages": [1, 2], "abstain": false}
"""


def build_user_content(
    question: str,
    page_texts: dict[int, str] | None = None,
    page_images: list[str] | None = None,
    max_chars_per_page: int = 20000,
) -> str:
    """组装文本部分（图像在 client 里以 image_url 追加）。"""
    parts = [f"问题：{question}"]
    if page_texts:
        for page, text in sorted(page_texts.items()):
            t = (text or "")[:max_chars_per_page]
            parts.append(f"\n[第 {page} 页文本]\n{t}")
    return "\n".join(parts)


def parse_response(text: str) -> dict:
    """从模型输出中稳健提取 JSON；失败时退化为纯文本答案。"""
    text = (text or "").strip()
    # 去掉代码块围栏
    if "```" in text:
        chunks = text.split("```")
        for c in chunks:
            c = c.strip()
            if c.startswith("json"):
                c = c[4:].strip()
            if c.startswith("{") and c.endswith("}"):
                text = c
                break
    # 找第一个平衡的 JSON 对象
    start = text.find("{")
    if start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start : i + 1]
                    try:
                        obj = json.loads(candidate)
                        return {
                            "answer": str(obj.get("answer", "")),
                            "evidence_pages": obj.get("evidence_pages", []) or [],
                            "abstain": bool(obj.get("abstain", False)),
                            "raw": text,
                            "parsed": True,
                        }
                    except json.JSONDecodeError:
                        break
    # 退化：整个文本当答案
    lower = text.lower()
    abstain = "not answerable" in lower or "无法回答" in text or "无法从" in text
    return {
        "answer": text,
        "evidence_pages": [],
        "abstain": abstain,
        "raw": text,
        "parsed": False,
    }
