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


def test_fraction_bars_with_body_text_between_are_not_table():
    # 左右の端がそろった分数の線が2本あり、間の本文の行が線からはみ出す → 表にしない
    image = blank()
    image[100:102, 100:220] = 0
    image[400:402, 100:220] = 0
    text(image, 80, 240, 700, 260)
    assert regions(image, [(80, 240, 700, 260)]) == []


def test_two_rules_around_code_are_code():
    # 上下の2本の罫線で挟んだコード（行番号付きの lstlisting）→ コード
    image = blank()
    image[100:102, 100:600] = 0
    image[300:302, 100:600] = 0
    boxes = [(110, 120 + 40 * k, 500, 140 + 40 * k) for k in range(4)]
    for b in boxes:
        text(image, *b)
    texts = ["1 int x = 0;", "2 for (int i = 0; i < n; i++) {", "3     x += i;", "4 }"]
    ink = layout.ink_mask(image)
    found = layout.find_regions(layout.find_segments(ink, 20.0), boxes, ink, texts)
    assert [r.kind for r in found] == ["code"]
    # 文字が表らしければ、今までどおり表
    found = layout.find_regions(layout.find_segments(ink, 20.0), boxes, ink, ["名前 値", "幅 12", "高さ 34", "計 46"])
    assert [r.kind for r in found] == ["table"]


def test_several_ruled_code_blocks_are_separate_code():
    # 上下の罫線で挟んだコードが見出しをはさんで2つ並ぶ → 表1つではなく、コード2つ（見出しはどちらにも入れない）
    image = blank()
    for y in (100, 220, 300, 420):
        image[y:y + 2, 100:600] = 0
    boxes = [(110, 130, 500, 150), (110, 170, 500, 190), (110, 250, 300, 270), (110, 330, 500, 350), (110, 370, 500, 390)]
    for b in boxes:
        text(image, *b)
    texts = ["int x = 0;", "return x;", "3.2 変更点", "for (i = 0; i < n; i++) {", "}"]
    ink = layout.ink_mask(image)
    found = layout.find_regions(layout.find_segments(ink, 20.0), boxes, ink, texts)
    assert [r.kind for r in found] == ["code", "code"]
    assert [(r.bbox[1], r.bbox[3]) for r in found] == [(100, 222), (300, 422)]


def test_fraction_bar_with_one_body_line_passing_is_not_table():
    # 線の間は空白が多いが、本文の行が1つ線の端をまたいで続く → 表にしない
    image = blank()
    image[100:102, 100:220] = 0
    image[700:702, 100:220] = 0
    text(image, 110, 380, 700, 400)
    assert regions(image, [(110, 380, 700, 400)]) == []


def test_gray_filled_chart_is_figure():
    # 目盛りの横線が入った、灰色の地のグラフ → 図
    image = blank()
    image[300:600, 150:550] = 210
    rect(image, 150, 300, 550, 600)
    for y in (375, 450, 525):
        image[y, 150:550] = 0
    page = Page(page=1, width=W, height=H, unit="px", elements=[])
    assert [b.route for b in layout.analyze(image, page, page)] == ["figure"]


def test_refine_table_with_ocaml_code_is_code():
    # 罫線で囲んだ範囲の中身が OCaml のコード → コード（route.py の CODE_PATTERN には無い書き方）
    image = blank()
    box = (100.0, 100.0, 600.0, 300.0)
    lines = [(110, 120, 500, 140), (110, 160, 500, 180), (110, 200, 500, 220)]
    texts = ["let rec power n =", "match k with", "| k -> m * power m (k-1)"]
    assert layout.refine(layout.Region(box, "table"), image, lines, texts, 20.0).kind == "code"
    # 日本語の入った表はコードにしない
    texts = ["int canvas_width キャンバスの横幅", "double radius 半径", "int levels 目盛段数"]
    assert layout.refine(layout.Region(box, "table"), image, lines, texts, 20.0).kind == "table"


def test_refine_colorful_chart_is_figure():
    image = blank()
    image[150:350, 200:400] = (120, 40, 90)  # 円グラフの色の付いたところ
    assert layout.refine(layout.Region((100.0, 100.0, 600.0, 400.0), "table"), image, [], [], 20.0).kind == "figure"


def test_refine_small_math_grid_is_dropped():
    # 1〜2行ぶんの高さで中身が数式らしい格子（行列のかっこ・「[ ]」の縦線）→ 表にしない
    image = blank()
    small = (100.0, 100.0, 600.0, 140.0)
    line = [(110, 105, 590, 135)]
    assert layout.refine(layout.Region(small, "table"), image, line, ["∫ 1/(x^2+4) dx = [ 1/2 Tan^-1 x/2 ]"], 20.0) is None
    # 数字だけなら表のまま。背の高い表も表のまま
    assert layout.refine(layout.Region(small, "table"), image, line, ["12.5 34.0 56.1"], 20.0).kind == "table"
    tall = (100.0, 100.0, 600.0, 300.0)
    assert layout.refine(layout.Region(tall, "table"), image, line, ["∫ 1/(x^2+4) dx = [ x ]"], 20.0).kind == "table"


def test_dark_filled_box_on_white_page_is_figure():
    # 白い地に貼ったターミナルの画像（黒い四角に白い文字）→ 図。中の線は表にしない
    image = blank()
    rect(image, 100, 300, 500, 420, fill=True)
    for y in (320, 350, 380):
        image[y:y + 12, 120:200] = 255
        image[y:y + 12, 260:400] = 255
    assert layout.find_dark_regions(image, 20.0) == [(100.0, 300.0, 500.0, 420.0)]
    page = Page(page=1, width=W, height=H, unit="px", elements=[])
    assert [b.route for b in layout.analyze(image, page, page)] == ["figure"]


def test_dark_band_at_edge_or_dark_page_is_not_figure():
    image = blank()
    rect(image, 0, 0, 150, H, fill=True)  # ビューアの暗い背景（端に触れる）
    assert layout.find_dark_regions(image, 20.0) == []
    assert layout.find_dark_regions(np.zeros((H, W, 3), np.uint8), 20.0) == []  # ダークモード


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


def test_ruled_code_with_line_numbers_outside_the_rules_is_code():
    # 行番号が罫線の左端より外に出ている、上下の罫線で挟んだコード → 切らずにコード（行番号の列も入れる）
    image = blank()
    image[100:102, 100:600] = 0
    image[300:302, 100:600] = 0
    boxes = [(110, 120 + 40 * k, 500, 140 + 40 * k) for k in range(4)]
    for b in boxes:
        text(image, *b)
    for k in range(4):
        text(image, 88, 122 + 40 * k, 96, 138 + 40 * k)  # 行番号
    texts = ["int x = 0;", "for (int i = 0; i < n; i++) {", "    x += i;", "}"]
    ink = layout.ink_mask(image)
    found = layout.find_regions(layout.find_segments(ink, 20.0), boxes, ink, texts)
    assert [r.kind for r in found] == ["code"]
    assert found[0].bbox[0] < 88
    # 左の外の墨が広く続く（本文）なら、今までどおり切る
    text(image, 20, 202, 94, 218)
    ink = layout.ink_mask(image)
    assert layout.find_regions(layout.find_segments(ink, 20.0), boxes, ink, texts) == []
