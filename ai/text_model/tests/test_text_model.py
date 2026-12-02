import cv2
import numpy as np

from text_model import Line, TextBlock, read_text
from text_model.code import restore_indent
from text_model.label import label_block

W, H = 800, 700
FONT = cv2.FONT_HERSHEY_SIMPLEX


class Page:
    """cv2.putText で描いたページと、OCR が返したような行の箱（0〜1）"""

    def __init__(self):
        self.img = np.full((H, W), 255, np.uint8)
        self.blocks: list[TextBlock] = []

    def block(self, rows: list[tuple[int, str]], scale=0.7, thickness=1, x=20, code=False, font=FONT) -> TextBlock:
        lines = []
        for y, text in rows:
            indent = len(text) - len(text.lstrip())
            body = text.strip()
            (tw, _), _ = cv2.getTextSize(body, font, scale, thickness)
            x0 = x + round(indent * tw / len(body))  # 等幅の書体のつもりで、1 文字の幅 ＝ 行の幅 ÷ 文字の数
            cv2.putText(self.img, body, (x0, y), font, scale, 0, thickness, cv2.LINE_AA)
            (w, h), base = cv2.getTextSize(body, font, scale, thickness)
            lines.append(Line(body, (x0 / W, (y - h - 2) / H, (x0 + w) / W, (y + base) / H)))
        box = (min(l.bbox[0] for l in lines), lines[0].bbox[1], max(l.bbox[2] for l in lines), lines[-1].bbox[3])
        block = TextBlock(box, lines, code)
        self.blocks.append(block)
        return block


def sample_page() -> Page:
    p = Page()
    p.block([(40, "Overview")], thickness=3)  # 太字の見出し（番号なし）
    p.block([(80, "Body text with some words here,"), (105, "and another line of the body.")])
    p.block([(150, "3.2 Results")])  # 番号付きの見出し（太字でない）
    p.block([(190, "More body text in this paragraph"), (215, "which continues on a second line"), (240, "and ends.")])
    p.block([(300, "Large title")], scale=1.4)  # 大きいだけの見出し
    p.block([(350, "Figure 1 A sample figure")])  # キャプション
    p.block([(400, "def main():"), (425, "    return 1")], scale=0.6, code=True, font=cv2.FONT_HERSHEY_PLAIN)
    p.block([(470, "Final body paragraph has words"), (495, "on two lines of text.")])
    return p


def test_read_text_labels_each_block():
    p = sample_page()
    results = read_text(p.img, p.blocks)
    assert len(results) == len(p.blocks)
    assert [r.label for r in results] == [
        "heading", "paragraph", "heading", "paragraph", "heading", "caption", "code", "paragraph"
    ]
    assert results[2].level == 2  # 「3.2」→ 2
    assert results[0].level is None  # 番号が無い見出しはレベルを決めない


def test_read_text_returns_bold_from_bold_detector():
    p = sample_page()
    results = read_text(p.img, p.blocks)
    assert results[0].bold.bold is True  # 太く描いた見出し
    assert results[1].bold.bold is False
    assert results[6].bold is None  # コードのブロックには太字を返さない


def test_lines_keep_their_number_and_order():
    p = sample_page()
    for block, result in zip(p.blocks, read_text(p.img, p.blocks)):
        assert len(result.lines) == len(block.lines)


def test_code_indent_is_restored():
    p = sample_page()
    code = read_text(p.img, p.blocks)[6]
    assert code.lines == ["def main():", "    return 1"]


def test_without_enough_body_bold_is_none():
    p = Page()
    p.block([(40, "Overview")], thickness=3)
    p.block([(80, "Only one body line")])
    results = read_text(p.img, p.blocks)
    assert all(r.bold is None for r in results)
    assert [r.label for r in results] == ["paragraph", "paragraph"]  # 太字が分からなければ大きさと番号だけで決める


def test_label_block_rules():
    box = [(0.0, 0.0, 0.5, 0.02)]
    assert label_block(["Table 2 Scores"], box, 0.02) == ("caption", None)
    assert label_block(["1 はじめに"], box, 0.02) == ("heading", 1)
    assert label_block(["1. これは番号付きの文です。"], box, 0.02) == ("paragraph", None)  # 文の終わり方
    assert label_block(["   "], box, 0.02) == (None, None)


def test_restore_indent_from_box_positions():
    lines = ["if x:", "y = 1", "z = 2"]
    boxes = [(0.10, 0, 0.15, 1), (0.14, 0, 0.19, 1), (0.10, 0, 0.15, 1)]  # 1 文字 0.01、2 行目は 4 文字ぶん右
    assert restore_indent(lines, boxes) == ["if x:", "    y = 1", "z = 2"]
    assert restore_indent(["", "a"], [(0, 0, 0, 1), (0.1, 0, 0.11, 1)]) == ["", "a"]


def test_bold_alone_makes_a_heading_only_when_it_looks_like_one():
    from text_model.label import looks_like_bold_heading

    assert looks_like_bold_heading("Overview") and looks_like_bold_heading("目次")
    for text in ("JSONとして述べる。", "y = np.zeros(10)", "2", "3今後の課題\nその結果、", "、本研究では、"):
        assert not looks_like_bold_heading(text), text
