"""页面元素类型判定（启发式）。

类型集合：Text / Image / Table / Chart / Layout —— 用于证据选取器里的
`modality_gap`（候选页模态是否已被已选集合覆盖），对应提案中的"跨模态互补性"。

判定优先级（从强到弱）：
  1. 有表格对象                      → Table
  2. 图像面积占比 >= 0.5             → Image
  3. 图像面积占比 >= 0.15 或矢量绘图多 → Chart
  4. 文本块呈多栏分布                → Layout
  5. 其余                            → Text

这是启发式，不是真实版面分析：
  - PyMuPDF 的表格检测对无框线表格会漏；
  - 纯矢量图表（无位图）靠绘图元素计数识别，阈值 80 是经验值；
  - 建议在 20-30 页上人工抽查一次，把准确率写进报告的局限性。
"""
from __future__ import annotations

from typing import Any

MODALITY_NAMES = ["Text", "Image", "Table", "Chart", "Layout"]
MODALITY_IDS = {name: i for i, name in enumerate(MODALITY_NAMES)}


def detect_page_modality(page: Any) -> str:
    """输入 PyMuPDF 的 page 对象，返回元素类型名。"""

    def _tables() -> int:
        try:
            found = page.find_tables()
            return len(getattr(found, "tables", []) or [])
        except Exception:  # noqa: BLE001
            return 0

    if _tables() > 0:
        return "Table"

    rect = page.rect
    page_area = float(rect.width * rect.height) or 1.0

    image_area = 0.0
    try:
        for img in page.get_images(full=True):
            try:
                for r in page.get_image_rects(img[0]):
                    image_area += float(r.get_area())
            except Exception:  # noqa: BLE001
                continue
    except Exception:  # noqa: BLE001
        pass
    image_ratio = image_area / page_area

    try:
        n_drawings = len(page.get_drawings())
    except Exception:  # noqa: BLE001
        n_drawings = 0

    if image_ratio >= 0.5:
        return "Image"
    if image_ratio >= 0.15 or n_drawings >= 80:
        return "Chart"

    try:
        blocks = [b for b in page.get_text("blocks") if str(b[4]).strip()]
    except Exception:  # noqa: BLE001
        blocks = []
    left = sum(1 for b in blocks if b[0] < rect.width * 0.5)
    right = sum(1 for b in blocks if b[0] >= rect.width * 0.5)
    if len(blocks) >= 6 and left >= 3 and right >= 3:
        return "Layout"

    return "Text"


def modality_id(name: str | None) -> int:
    """把类型名映射为特征用的整数；未知/缺省视为 Text(0)。"""
    if not name:
        return 0
    return MODALITY_IDS.get(name, 0)
