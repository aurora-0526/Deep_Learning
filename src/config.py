"""配置加载：JSON 文件 + 环境变量覆盖。"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict

_DEFAULT_PATH = Path(__file__).resolve().parent.parent / "configs" / "default.json"


def load_config(path: str | Path | None = None) -> Dict[str, Any]:
    """读取配置 JSON；path 为空时用仓库默认配置。"""
    p = Path(path) if path else _DEFAULT_PATH
    with open(p, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    return cfg


def get(cfg: Dict[str, Any], dotted: str, default: Any = None) -> Any:
    """按 'a.b.c' 取嵌套配置。"""
    cur: Any = cfg
    for key in dotted.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def resolve_api_key(cfg: Dict[str, Any]) -> str:
    """从环境变量取 API key（不写进代码/配置）。"""
    env = get(cfg, "qa.api_key_env", "OPENAI_API_KEY")
    key = os.environ.get(env, "")
    if not key:
        raise RuntimeError(
            f"环境变量 {env} 为空。请先 export {env}=...；不要把密钥写进代码或提交到仓库。"
        )
    return key
