"""通用工具：随机种子、jsonl 读写、日志、运行目录。"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List


def set_seed(seed: int = 42) -> None:
    """固定 Python / numpy 随机性（torch 若已安装也一并固定）。"""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover
        pass


def now_str() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def make_run_dir(root: str | Path, name: str) -> Path:
    d = Path(root) / f"{now_str()}_{name}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_jsonl(path: str | Path, rows: Iterable[Dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def read_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        )
        return out.decode().strip()
    except Exception:
        return "unknown"


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


class Timer:
    """with Timer() as t: ...;  t.elapsed 秒。"""

    def __enter__(self):
        self._t0 = time.time()
        return self

    def __exit__(self, *exc):
        self.elapsed = time.time() - self._t0
        return False


def resolve_page_image(pages_dir: str | Path, image: str | Path) -> Path:
    """解析页面图片路径，兼容在 Windows 渲染、在 Linux 训练的环境。

    优先：把反斜杠替换为 '/' 后按原路径找；
    兜底：按文件名到 {pages_dir}/images 下找（处理绝对 Windows 路径）。
    返回原始路径（已转换为 '/'）如果都不存在，便于报错时看到原值。
    """
    p = Path(str(image).replace("\\", "/"))
    if p.exists():
        return p
    cand = Path(pages_dir) / "images" / p.name
    if cand.exists():
        return cand
    return p
