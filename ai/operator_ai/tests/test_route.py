import numpy as np

from operator_ai import route
from operator_ai.pipeline import Block, Line

H = 0.02  # 1行の高さ（ページの高さに対する割合）


def block(x0, y0, x1, texts, conf=0.95, route_="text"):
    lines = [Line(t, (x0, y0 + i * H * 1.2, x1, y0 + i * H * 1.2 + H), conf) for i, t in enumerate(texts)]
    return Block(bbox=(x0, y0, x1, lines[-1].bbox[3]), kind="text", route=route_, lines=lines)


def page_with(target):
    """段（0.1〜0.9）の段落を上下に置き、その間に target を入れたページ"""
    above = block(0.1, 0.10, 0.9, ["本研究では、画像の文書をレイアウトとして確認した。", "その結果、精度を改善した。"])
    below = block(0.1, 0.60, 0.9, ["次に、認識とモデルの画像の文書をレイアウトとして示す。"])
    return [above, target, below]


def test_centered_symbolic_block_is_math():
    math = block(0.4, 0.3, 0.6, ["f(x)= x^2 + 1"], conf=0.6)
    assert route.route_of(math, page_with(math)) == "math"


def test_centered_block_misread_as_kana_with_low_confidence_is_math():
    math = block(0.42, 0.3, 0.58, ["27ニツuーe十9"], conf=0.4)  # 半分くらい仮名に読み違えた数式
    assert route.route_of(math, page_with(math)) == "math"


def test_left_code_lines_are_code_even_with_low_confidence():
    code = block(0.1, 0.3, 0.4, ['printf("%d\\n", x);', "return x * 2"], conf=0.3)
    assert route.route_of(code, page_with(code)) == "code"


def test_japanese_paragraph_caption_and_page_number_stay_text():
    para = block(0.1, 0.3, 0.9, ["また、記号について入力の特徴の座標を文書として提案する。"])
    caption = block(0.4, 0.3, 0.6, ["表1 実験の結果"], conf=0.5)
    number = block(0.48, 0.3, 0.52, ["12"], conf=0.5)
    for b in (para, caption, number):
        assert route.route_of(b, page_with(b)) == "text"


def test_rows_of_numbers_are_table():
    table = block(0.3, 0.3, 0.7, ["データ PDF 記号", "82.3 21.9 19.4", "56.1 77.8 13.0"])
    assert route.route_of(table, page_with(table)) == "table"
    routed = route.assign_routes(page_with(table))
    assert routed[1].route == "table" and routed[1].kind == "table"


def test_block_beside_other_text_is_not_display():
    left = block(0.1, 0.3, 0.45, ["f(x)= x + 1"], conf=0.5)
    right = block(0.55, 0.3, 0.9, ["その結果、精度を改善した。"])
    assert not route.is_display(left, [left, right])


def test_code_fragments_merge_and_absorb_misread_line_between():
    a = block(0.1, 0.30, 0.4, ["for line in f:"], route_="code")
    misread = block(0.1, 0.33, 0.3, ["メニメオ1:"])
    b = block(0.1, 0.36, 0.4, ["return x * 2"], route_="code")
    merged = route.merge_fragments([a, misread, b])
    assert len(merged) == 1
    assert [ln.text for ln in merged[0].lines] == ["for line in f:", "メニメオ1:", "return x * 2"]


def test_math_pieces_side_by_side_merge_but_far_ones_do_not():
    left = block(0.40, 0.30, 0.45, ["(7.32)"], route_="math")
    right = block(0.47, 0.30, 0.55, ["x+A"], route_="math")
    far = block(0.40, 0.50, 0.55, ["y=1"], route_="math")
    merged = route.merge_fragments([left, right, far])
    assert len(merged) == 2
    assert merged[0].bbox == (0.40, 0.30, 0.55, 0.30 + H)


def blank_page(w=800, h=1000):
    return np.full((h, w, 3), 255, np.uint8)


def test_unread_display_ink_becomes_math_but_small_mark_does_not():
    image = blank_page()
    image[400:420, 340:460] = 0  # 段の真ん中の、OCR が読まなかった数式（幅は行の高さの6倍）
    image[900:915, 395:405] = 0  # ページ番号くらいの小さなかたまり
    blocks = [block(0.1, 0.10, 0.9, ["本研究では、画像の文書をレイアウトとして確認した。"]),
              block(0.1, 0.60, 0.9, ["次に、認識とモデルの画像の文書をレイアウトとして示す。"])]
    out = route.find_unread_math(blocks, image)
    maths = [b for b in out if b.route == "math"]
    assert len(maths) == 1
    assert out.index(maths[0]) == 1  # 読み順は2つの段落の間
    assert maths[0].lines == []
    x0, y0, x1, y1 = maths[0].bbox
    assert 0.39 <= y0 < 0.42 and 0.40 < y1 <= 0.43


def test_math_box_grows_to_unread_second_line():
    image = blank_page()
    image[300:318, 350:450] = 0  # OCR が読んだ1行目
    image[326:344, 360:440] = 0  # 読めなかった2行目
    math = Block(bbox=(350 / 800, 300 / 1000, 450 / 800, 318 / 1000), kind="text", route="math",
                 lines=[Line("f(x)", (350 / 800, 300 / 1000, 450 / 800, 318 / 1000))])
    para = block(0.1, 0.10, 0.9, ["本研究では、画像の文書をレイアウトとして確認した。"])
    grown = route.expand_math([para, math], image)[1]
    assert grown.bbox[3] >= 344 / 1000
    assert grown.bbox[1] <= 300 / 1000


def test_garbled_symbolic_line_beside_text_is_math_but_code_is_not():
    garbled = block(0.55, 0.3, 0.8, ["u(d')= oe (p,4)/+"], conf=0.42)  # 横に段落があり、別行立てに見えない
    beside = block(0.1, 0.3, 0.5, ["本研究では、画像の文書をレイアウトとして確認した。"])
    assert route.route_of(garbled, [beside, garbled]) == "math"
    code = block(0.55, 0.3, 0.8, ["return (x+1);"], conf=0.3)
    assert route.route_of(code, [beside, code]) == "code"


def test_math_line_inside_paragraph_is_split_out():
    lines = [Line("本研究では、画像の文書をレイアウトとして確認した。", (0.1, 0.30, 0.9, 0.32), 0.95),
             Line("f(x)= x^2 + 1", (0.4, 0.34, 0.6, 0.36), 0.6),
             Line("その結果、精度を改善した。", (0.1, 0.38, 0.6, 0.40), 0.95)]
    para = Block(bbox=(0.1, 0.30, 0.9, 0.40), kind="text", route="text", lines=lines)
    out = route.split_math_lines([para])
    assert [(b.route, b.text) for b in out] == [("text", lines[0].text), ("math", lines[1].text), ("text", lines[2].text)]
    assert out[1].bbox == (0.4, 0.34, 0.6, 0.36)
    assert out[0].bbox[0] == 0.1 and out[0].bbox[2] == 0.9


def test_page_border_does_not_swallow_unread_math():
    image = np.full((1000, 800, 3), 60, np.uint8)  # ビューアの暗い背景
    image[50:950, 100:700] = 255  # ページ（縁が墨になる）
    image[400:420, 115:235] = 0  # ページの縁の近くの、OCR が読まなかった墨（太らせると縁に届く）
    blobs = route._free_ink([], image, (30, 6))
    hit = [b for b in blobs if b[0] <= 175 / 800 <= b[2] and b[1] <= 410 / 1000 <= b[3]]
    assert len(hit) == 1
    x0, y0, x1, y1 = hit[0]
    assert y1 - y0 < 0.05  # ページの縁とつながって、ページの高さほどのかたまりにならない
