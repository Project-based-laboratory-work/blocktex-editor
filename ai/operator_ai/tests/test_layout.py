import numpy as np

from common.ir import Element, Page
from operator_ai import layout
from operator_ai.pipeline import Block, Line

W, H = 800, 1000


def blank() -> np.ndarray:
    return np.full((H, W, 3), 255, np.uint8)


def rect(image, x0, y0, x1, y1, fill=False):
    """1px の枠（fill なら塗りつぶし）を描く"""
    if fill:
        image[y0:y1, x0:x1] = 0
        return
    image[y0, x0:x1] = 0
    image[y1 - 1, x0:x1] = 0
    image[y0:y1, x0] = 0
    image[y0:y1, x1 - 1] = 0


def text(image, x0, y0, x1, y1):
    """文字のかわりに、短い点々を並べる（罫線にはならない長さ）"""
    for x in range(x0, x1, 12):
        image[y0:y1, x:x + 6] = 0


def norm(x0, y0, x1, y1):
    return (x0 / W, y0 / H, x1 / W, y1 / H)


def regions(image, line_boxes=()):
    ink = layout.ink_mask(image)
    return layout.find_regions(layout.find_segments(ink, 20.0), list(line_boxes), ink)


def test_empty_frame_is_figure():
    image = blank()
    rect(image, 100, 100, 500, 400)
    found = regions(image)
    assert [r.kind for r in found] == ["figure"]
    assert np.allclose(found[0].bbox, (100, 100, 500, 400), atol=2)


def test_frame_with_inner_lines_and_text_is_table():
    image = blank()
    rect(image, 100, 100, 500, 300)
    image[200, 100:500] = 0  # 行の境目
    image[100:300, 300] = 0  # 列の境目
    text(image, 120, 140, 280, 160)
    assert [r.kind for r in regions(image)] == ["table"]


def test_grid_table_is_table_even_if_ocr_read_nothing():
    image = blank()
    rect(image, 100, 100, 500, 300)
    image[200, 100:500] = 0
    text(image, 120, 140, 280, 160)  # 墨はあるが、OCR の行は渡さない
    assert [r.kind for r in regions(image, line_boxes=[])] == ["table"]


def test_frame_with_text_and_no_inner_lines_is_code():
    image = blank()
    rect(image, 100, 100, 500, 300)
    text(image, 120, 140, 400, 160)
    assert [r.kind for r in regions(image, [(120, 140, 400, 160)])] == ["code"]


def test_aligned_horizontal_rules_with_text_between_are_table():
    image = blank()
    for y in (100, 140, 300):  # booktabs：上・見出しの下・下
        image[y:y + 2, 100:600] = 0
    text(image, 120, 110, 580, 130)
    text(image, 120, 200, 580, 220)
    found = regions(image)
    assert [r.kind for r in found] == ["table"]
    assert found[0].bbox[1] == 100 and found[0].bbox[3] == 302


def test_single_rule_or_rules_without_text_between_are_not_table():
    image = blank()
    image[100:102, 100:600] = 0  # 区切り線1本
    image[500:502, 100:600] = 0
    image[540:542, 100:600] = 0  # 間に何も無い2本
    assert regions(image) == []


def test_thick_filled_area_is_not_a_rule():
    image = blank()
    rect(image, 0, 0, W, 60, fill=True)  # ビューアの暗い帯など
    assert layout.find_segments(layout.ink_mask(image), 20.0) == []


def test_short_strokes_of_letters_are_not_rules():
    image = blank()
    image[100:130, 200] = 0  # 文字の高さ（20px）くらいの縦の画
    assert layout.find_segments(layout.ink_mask(image), 20.0) == []


def lines_page(*boxes_texts):
    return Page(1, W, H, "px", [Element(kind="text", bbox=norm(*b), text=t) for b, t in boxes_texts])


def test_analyze_absorbs_lines_into_table_and_keeps_paragraphs():
    image = blank()
    for y in (300, 340, 420):
        image[y:y + 2, 100:600] = 0
    text(image, 120, 310, 580, 330)
    text(image, 120, 370, 580, 390)
    lines = lines_page(((100, 100, 600, 120), "一行目"), ((100, 125, 600, 145), "二行目"),
                       ((120, 310, 580, 330), "見出し"), ((120, 370, 580, 390), "1 2"),
                       ((100, 500, 600, 520), "後ろの段落"))
    paragraphs = Page(1, W, H, "px", [
        Element(kind="text", bbox=norm(100, 100, 600, 145), text="一行目\n二行目"),
        Element(kind="text", bbox=norm(100, 300, 600, 400), text="見出し\n1 2"),  # up2 が表を段落にしたもの
        Element(kind="text", bbox=norm(100, 500, 600, 520), text="後ろの段落"),
    ])
    blocks = layout.analyze(image, paragraphs, lines)
    assert [b.route for b in blocks] == ["text", "table", "text"]
    assert blocks[0].text == "一行目\n二行目"
    assert [ln.text for ln in blocks[1].lines] == ["見出し", "1 2"]
    assert blocks[2].text == "後ろの段落"


def test_reading_order_puts_region_after_block_above_it():
    caption = Block(bbox=(0.3, 0.10, 0.5, 0.12), kind="text", route="text")
    right = Block(bbox=(0.6, 0.50, 0.9, 0.52), kind="text", route="text")
    below = Block(bbox=(0.1, 0.60, 0.5, 0.62), kind="text", route="text")
    table = Block(bbox=(0.2, 0.15, 0.5, 0.55), kind="table", route="table")
    figure = Block(bbox=(0.55, 0.30, 0.95, 0.45), kind="figure", route="figure")
    order = layout.reading_order([caption, right, below], [table, figure])
    assert order == [caption, table, figure, right, below]


def test_attach_lines_moves_other_ocr_lines_into_blocks():
    para = Block(bbox=(0.1, 0.1, 0.9, 0.2), kind="text", route="text", lines=[Line("up2", (0.1, 0.1, 0.9, 0.15))])
    figure = Block(bbox=(0.1, 0.3, 0.9, 0.5), kind="figure", route="figure")
    lines = [Line("b", (0.1, 0.16, 0.9, 0.2)), Line("a", (0.1, 0.1, 0.9, 0.15)), Line("外", (0.1, 0.8, 0.3, 0.82))]
    out = layout.attach_lines([para, figure], lines)
    assert [ln.text for ln in out[0].lines] == ["a", "b"]
    assert out[1] is figure
    assert out[2].lines[0].text == "外"


def test_attach_lines_keeps_math_found_from_ink_without_lines():
    para = Block(bbox=(0.1, 0.1, 0.9, 0.2), kind="text", route="text", lines=[Line("up2", (0.1, 0.1, 0.9, 0.15))])
    math = Block(bbox=(0.3, 0.3, 0.7, 0.35), kind="text", route="math", lines=[])
    out = layout.attach_lines([para, math], [])
    assert [(b.route, b.lines) for b in out] == [("math", [])]


def test_dark_page_is_inverted_before_finding_rules():
    image = np.full((H, W, 3), 30, np.uint8)
    image[100, 100:500] = 230
    image[399, 100:500] = 230
    image[100:400, 100] = 230
    image[100:400, 499] = 230
    assert [r.kind for r in regions(image)] == ["figure"]


def test_fraction_bar_with_terms_beside_is_not_a_rule_but_table_rule_is():
    image = np.full((H, W, 3), 255, np.uint8)
    image[300:302, 300:420] = 0  # 分数の線
    image[293:297, 280:292] = 0  # 左の「=」（上の線）
    image[305:309, 280:292] = 0  # 「=」（下の線）
    image[296:306, 432:436] = 0  # 右の「+」の縦棒（線と同じ高さ）
    image[500:502, 100:700] = 0  # 表の罫線（端の先は空白）
    ink = layout.ink_mask(image)
    bars = [s for s in layout.find_segments(ink, 20.0) if s.horizontal]
    inline = {s.y0 // 100: layout.is_inline_bar(s, ink, 20.0) for s in bars}
    assert inline == {3: True, 5: False}


def test_grid_rule_ending_at_vertical_rule_is_not_a_fraction_bar():
    image = np.full((H, W, 3), 255, np.uint8)
    image[200:202, 100:700] = 0
    image[100:400, 700:702] = 0  # 右端の縦の罫線にくっついている
    ink = layout.ink_mask(image)
    top = [s for s in layout.find_segments(ink, 20.0) if s.horizontal][0]
    assert not layout.is_inline_bar(top, ink, 20.0)


def test_axes_of_plot_without_frame_are_figure():
    image = np.full((H, W, 3), 255, np.uint8)
    image[200:500, 200:202] = 0  # 縦軸
    image[498:500, 200:600] = 0  # 横軸（左下でつながる）
    for k in range(20):  # グラフの点
        x, y = 230 + k * 18, 470 - k * 12
        image[y:y + 5, x:x + 5] = 0
    body = [(100, 100, 700, 120)]  # ページの本文の1行（行の高さ 20px を測るため）
    assert [r.kind for r in regions(image, body)] == ["figure"]


def test_two_stacked_fraction_bars_are_not_a_table():
    image = np.full((H, W, 3), 255, np.uint8)
    image[300:302, 380:450] = 0  # 上の分数の線（行の高さの3.5倍）
    image[340:342, 380:450] = 0  # 下の分数の線（同じ長さ・同じ位置）
    image[315:327, 400:430] = 0  # 間の墨
    assert regions(image, [(380, 310, 450, 330)]) == []


def test_framed_plot_with_few_text_lines_is_figure_but_framed_code_is_code():
    image = np.full((H, W, 3), 255, np.uint8)
    image[200:202, 200:600] = 0
    image[498:500, 200:600] = 0
    image[200:500, 200:202] = 0
    image[200:500, 598:600] = 0
    for k in range(20):
        x, y = 230 + k * 18, 470 - k * 12
        image[y:y + 5, x:x + 5] = 0
    body = [(100, 100, 700, 120)]
    assert [r.kind for r in regions(image, body)] == ["figure"]
    code_lines = [(210, 210 + 22 * k, 590, 230 + 22 * k) for k in range(12)]
    assert [r.kind for r in regions(image, body + code_lines)] == ["code"]
