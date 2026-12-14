import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.modality import detect_page_modality, modality_id  # noqa: E402


class _Rect:
    def __init__(self, w=100.0, h=100.0):
        self.width = w
        self.height = h


class _Area:
    def __init__(self, a):
        self._a = a

    def get_area(self):
        return self._a


class _Tables:
    def __init__(self, n):
        self.tables = [object() for _ in range(n)]


class _FakePage:
    def __init__(self, tables=0, images=(), image_areas=None, text="", blocks=None, drawings=0,
                 w=100.0, h=100.0):
        self.rect = _Rect(w, h)
        self._tables = tables
        self._images = images
        self._image_areas = image_areas or {}
        self._text = text
        self._blocks = blocks or []
        self._drawings = drawings

    def find_tables(self):
        return _Tables(self._tables)

    def get_images(self, full=True):
        return [(x,) for x in self._images]

    def get_image_rects(self, xref):
        return [_Area(a) for a in self._image_areas.get(xref, [])]

    def get_text(self, mode="text"):
        if mode == "blocks":
            return self._blocks
        return self._text

    def get_drawings(self):
        return [None] * self._drawings


def _blocks(n_left, n_right, width=100.0):
    out = []
    for _ in range(n_left):
        out.append((5.0, 0, 40.0, 0, "left text"))
    for _ in range(n_right):
        out.append((60.0, 0, 95.0, 0, "right text"))
    return out


class TestModality(unittest.TestCase):
    def test_table_wins(self):
        p = _FakePage(tables=1, text="hello")
        self.assertEqual(detect_page_modality(p), "Table")

    def test_large_image(self):
        p = _FakePage(images=[1], image_areas={1: [6000.0]})  # 60% of 100x100
        self.assertEqual(detect_page_modality(p), "Image")

    def test_small_image_is_chart(self):
        p = _FakePage(images=[1], image_areas={1: [2000.0]})  # 20%
        self.assertEqual(detect_page_modality(p), "Chart")

    def test_vector_chart_by_drawings(self):
        p = _FakePage(drawings=100, text="a chart")
        self.assertEqual(detect_page_modality(p), "Chart")

    def test_multicolumn_layout(self):
        p = _FakePage(blocks=_blocks(3, 3, width=100.0), text="text")
        self.assertEqual(detect_page_modality(p), "Layout")

    def test_plain_text(self):
        p = _FakePage(blocks=_blocks(5, 0), text="plain paragraph")
        self.assertEqual(detect_page_modality(p), "Text")

    def test_modality_id(self):
        self.assertEqual(modality_id("Text"), 0)
        self.assertEqual(modality_id("Table"), 2)
        self.assertEqual(modality_id(None), 0)
        self.assertEqual(modality_id("unknown"), 0)


if __name__ == "__main__":
    unittest.main()
