"""环境自检：打印可用能力，避免在缺依赖的镜像里跑到一半才失败。"""
import importlib
import os
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REQUIRED = ["numpy", "pandas", "fitz", "PIL"]
OPTIONAL = ["torch", "transformers", "colpali_engine", "lightgbm", "sklearn", "huggingface_hub", "requests"]


def check(name):
    try:
        m = importlib.import_module(name)
        return "OK", getattr(m, "__version__", "?")
    except Exception as e:  # noqa: BLE001
        return "MISSING", str(e)


def main():
    print("python :", sys.version.split()[0], platform.platform())
    print("root   :", ROOT)
    for group, names in (("required", REQUIRED), ("optional", OPTIONAL)):
        print(f"\n[{group}]")
        for n in names:
            status, extra = check(n)
            print(f"  {n:<18s} {status:<8s} {extra if status == 'OK' else ''}")

    print("\n[accelerator]")
    for key in ("CUDA_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES"):
        print(f"  {key}={os.environ.get(key, '')}")
    try:
        import torch

        print("  cuda:", torch.cuda.is_available())
    except Exception:
        pass
    try:
        import torch_npu  # noqa: F401

        print("  npu :", torch.npu.is_available())
    except Exception as e:  # noqa: BLE001
        print("  npu : not available", e)

    print("\n[proxy]")
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        print(f"  {key}={os.environ.get(key, '')}")


if __name__ == "__main__":
    main()
