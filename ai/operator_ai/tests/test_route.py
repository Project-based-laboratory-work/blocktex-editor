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


def test_numbers_inside_formula_are_not_table_cells():
    formula = block(0.4, 0.3, 0.6, ["X={72,0}", "_!ー", "51+e+8"])
    assert not route.is_number_table(formula)
    table = block(0.3, 0.3, 0.7, ["精度 35.3 40.0", "再現率 22.9 94.4"])
    assert route.is_number_table(table)


def strokes(image, y0, y1, x0, x1):
    """文字らしい墨（細い縦線の並び）を描く。塗りつぶすと ink_mask（まわりの明るさとの差）で縁しか墨にならないため"""
    for x in range(x0, x1, 6):
        image[y0:y1, x:x + 2] = 0


def text_cells_table_page():
    """「表1」のキャプションの下に、罫線の無い表（2列、2列目は文章が折り返す）がある白いページ"""
    image = blank_page()
    cap = Line("表1 実験の例", (0.4, 0.20, 0.6, 0.22), 0.9)
    strokes(image, 200, 220, 320, 480)  # キャプションの墨
    cells = []
    for k, y in enumerate((250, 280, 310, 340)):
        if k != 2:
            strokes(image, y, y + 18, 240, 300)  # 1列目（数字）
        strokes(image, y, y + 18, 360, 560)  # 2列目（文章）
        cells.append(Line("x", (0.3, y / 1000, 0.7, (y + 18) / 1000), 0.9))
    strokes(image, 420, 438, 80, 720)  # 表の下の段落（表より広い）
    para = Line("その結果、精度を改善した。本研究では、画像の文書をレイアウトとして確認した。", (0.1, 0.42, 0.9, 0.438), 0.95)
    blocks = [Block(bbox=(0.1, 0.2, 0.9, 0.22), kind="text", route="text", lines=[cap]),
              Block(bbox=(0.3, 0.25, 0.7, 0.358), kind="text", route="text", lines=cells),
              Block(bbox=(0.1, 0.42, 0.9, 0.438), kind="text", route="text", lines=[para])]
    return image, blocks


def test_borderless_table_under_caption_is_found_from_ink():
    image, blocks = text_cells_table_page()
    out = route.find_captioned_tables(blocks, image)
    assert [b.route for b in out] == ["text", "table", "text"]
    x0, y0, x1, y1 = out[1].bbox
    assert abs(y0 - 0.25) < 0.005 and abs(y1 - 0.358) < 0.005  # 下の段落は入れない
    assert abs(x0 - 0.3) < 0.005 and abs(x1 - 0.7) < 0.005
    assert len(out[1].lines) == 4


def test_no_table_without_caption_or_columns():
    image, blocks = text_cells_table_page()
    blocks[0].lines[0].text = "1 はじめに"
    assert [b.route for b in route.find_captioned_tables(blocks, image)] == ["text", "text", "text"]
    image, blocks = text_cells_table_page()
    image[240:360, 240:300] = 255  # 1列目を消すと1列だけになる
    assert [b.route for b in route.find_captioned_tables(blocks, image)] == ["text", "text", "text"]


def test_rows_of_single_digits_inside_formula_are_not_table():
    # 分数の分子・分母や積分の上下の端（1桁の数字）を OCR が1行に読んだもの
    formula = block(0.15, 0.3, 0.6, ["1 1", "1 1", "0 Vz2十3| g(|上evs 2", "dr=| log(x+ Vx?+3|三log3"])
    assert not route.is_number_table(formula)
    assert not route.is_number_table(block(0.15, 0.3, 0.5, [") a?士4 0 2", "2 2 2"]))
    # 2桁以上の数字や小数がある行は、これまでどおり表の行
    assert route.is_number_table(block(0.3, 0.3, 0.7, ["29 MS 19", "54.1 44"]))


def test_line_starting_with_problem_number_is_not_code():
    # OCR が「=」を「==」「!=」と読み違えた数式の行
    formula = block(0.1, 0.3, 0.6, ["(6)—1_a=[sin|= Sin~!=ーSin~+0=="], conf=0.5)
    assert route.route_of(formula, page_with(formula)) != "code"
    code = block(0.1, 0.3, 0.6, ["if (a == b) {", "return x;"])
    assert route.route_of(code, page_with(code)) == "code"


def test_unread_ink_beside_figure_is_not_math():
    image = blank_page()
    image[400:420, 340:460] = 0  # 段の真ん中の、OCR が読まなかった墨（グラフの目盛りの数字）
    figure = Block(bbox=(0.58, 0.3, 0.8, 0.5), kind="figure", route="figure", lines=[])
    blocks = [block(0.1, 0.10, 0.9, ["本研究では、画像の文書をレイアウトとして確認した。"]), figure,
              block(0.1, 0.60, 0.9, ["次に、認識とモデルの画像の文書をレイアウトとして示す。"])]
    assert not any(b.route == "math" for b in route.find_unread_math(blocks, image))
    far = Block(bbox=(0.85, 0.3, 0.95, 0.5), kind="figure", route="figure", lines=[])  # 図が離れていれば数式のまま
    assert any(b.route == "math" for b in route.find_unread_math([blocks[0], far, blocks[2]], image))


def test_matrix_and_fraction_rows_are_math_not_table():
    # 行列の 0・1 を OCR がつなげて読んだ「01」「0001」は2桁と数えない
    matrix = block(0.25, 0.3, 0.85, ["0 0 0 1 0 0 01 0001", "10 0 0 1 0 0 0 0 0 1 0", "0 1 0 0 0 1 0 0 0 1 0 0"])
    fractions = block(0.16, 0.3, 0.8, ["ec. y 2 1 12 12 12 2 2d", "{bn}: 1 Adi 2 12 12 12 1 1 1"])
    for b in (matrix, fractions):
        assert not route.is_number_table(b)
        assert route.route_of(b, page_with(b)) == "math"
    # 2桁以上の数字・小数が半分以上の行は、これまでどおり表
    table = block(0.3, 0.3, 0.7, ["精度 35.3 40.0", "再現率 22.9 94.4"])
    assert route.route_of(table, page_with(table)) == "table"


def test_set_braces_do_not_make_code():
    formula = block(0.1, 0.3, 0.8, ["S SOME)(ee—te-1)= S(\\f|s A,{Ex})"], conf=0.5)
    assert route.route_of(formula, page_with(formula)) != "code"
    for line in ["int a[] = {1, 2};", "while (x) {", 'print(f"{x}")']:
        assert route.is_code_line(line)


def table_block(x0, y0, x1, y1, texts=()):
    lines = [Line(t, (x0, y0 + i * H * 1.2, x1, y0 + i * H * 1.2 + H), 0.9) for i, t in enumerate(texts)]
    return Block(bbox=(x0, y0, x1, y1), kind="table", route="table", lines=lines)


def test_thin_table_inside_table_is_merged():
    body = table_block(0.1, 0.2, 0.9, 0.8, ["期首残高 204, 447 213, 825", "配当金 A342, 247 A406, 332"])
    thin = table_block(0.7, 0.4, 0.91, 0.8)  # 数字の列の下の短い横線だけの、中身の無い表
    out = route.join_tables([body, thin])
    assert [b.route for b in out] == ["table"]
    assert out[0].bbox == (0.1, 0.2, 0.91, 0.8) and len(out[0].lines) == 2


def test_header_band_joins_body_with_rows_between():
    band = table_block(0.1, 0.10, 0.9, 0.15, ["前期 当期"])
    between = block(0.1, 0.16, 0.9, ["営業活動によるキャッシュ・フロー", "四半期純利益 929, 619 701, 188"])
    body = table_block(0.1, 0.22, 0.9, 0.6, ["減価償却費等 383, 593 280, 040"])
    out = route.join_tables([band, between, body])
    assert [b.route for b in out] == ["table"]
    assert out[0].bbox == (0.1, 0.1, 0.9, 0.6) and len(out[0].lines) == 4
    # 上の表が高い（見出しの帯でない）ときや、間に「表2」があるときはつながない
    tall = table_block(0.1, 0.02, 0.9, 0.15, ["売上 1, 000 2, 000"])
    assert len([b for b in route.join_tables([tall, between, body]) if b.route == "table"]) == 2
    caption = block(0.1, 0.16, 0.9, ["表2 キャッシュ・フロー"])
    assert len([b for b in route.join_tables([band, caption, body]) if b.route == "table"]) == 2


def test_total_row_just_below_table_is_taken_in():
    body = table_block(0.1, 0.2, 0.9, 0.6, ["期末残高 763, 321 755, 831"])
    tail = block(0.12, 0.605, 0.9, ["四半期包括利益合計1, 053, 806 1, 081, 420", "となり、前期より増えた。"])
    out = route.join_tables([body, tail])
    # 最後の行の下に半行分の余白を足す（次の行「となり、…」にはかからない）
    assert out[0].route == "table" and out[0].bbox[3] == round(min(0.605 + H + 0.5 * H, 0.605 + 1.2 * H), 5)
    assert out[1].route == "text" and out[1].lines[0].text.startswith("となり")


def test_page_number_at_bottom_is_not_math():
    image = blank_page()
    image[960:975, 360:440] = 0  # 「— 12 —」のような、OCR が読まなかったページ番号
    blocks = [block(0.1, 0.10, 0.9, ["本研究では、画像の文書をレイアウトとして確認した。"])]
    assert not any(b.route == "math" for b in route.find_unread_math(blocks, image))


def _line_block(x0, y0, x1, y1, text, route_="text"):
    box = (x0 / 800, y0 / 1000, x1 / 800, y1 / 1000)
    return Block(bbox=box, kind="text", route=route_, lines=[Line(text, box)])


def _glyphs(image, y0, y1, x0, x1):
    """文の行の代わりに、字ぐらいの四角（16px、すき間 4px）を並べる（塗りつぶした棒だと罫線として消される）"""
    for x in range(x0, x1, 20):
        image[y0:y1, x:min(x + 16, x1)] = 0


def _paragraph(image):
    """ページの下のほうの、ふつうの高さ（20px）の3行の段落（行の高さの中央値を本物のページと同じにする）"""
    for y in (700, 730, 760):
        _glyphs(image, y, y + 20, 100, 700)
    return Block(bbox=(0.125, 0.7, 0.875, 0.78), kind="text", route="text",
                 lines=[Line("本研究では画像の文書を確認した。", (0.125, y, 0.875, y + 0.02)) for y in (0.7, 0.73, 0.76)])


def test_math_box_fits_sum_limits_and_leaves_previous_line_limits():
    # OCR の行が Σ の途中で切れ、数式の箱が上の文の行の Σ の添字を含み、自分の Σ の下の添字を落としている
    image = np.full((1000, 800, 3), 255, np.uint8)
    _glyphs(image, 200, 220, 100, 700)  # 上の文の行
    image[224:230, 300:320] = 0  # 文の行の中の Σ の下の添字
    image[240:280, 350:370] = 0  # 数式の Σ
    image[250:268, 372:500] = 0  # 数式の続き
    image[284:292, 350:370] = 0  # Σ の下の添字
    text = _line_block(100, 200, 700, 220, "級数の和を考える。部分和が収束する場合")
    math = _line_block(350, 226, 500, 262, "n=1 (aan+ Bbn)", "math")
    out = route.fit_math_to_ink([text, math, _paragraph(image)], image)
    fitted = [b for b in out if b.route == "math"]
    assert len(fitted) == 1
    x0, y0, x1, y1 = fitted[0].bbox
    assert y0 == 240 / 1000 and y1 == 292 / 1000 and x0 == 350 / 800 and x1 == 500 / 800


def test_sum_limits_fragment_inside_text_line_is_dropped():
    image = np.full((1000, 800, 3), 255, np.uint8)
    _glyphs(image, 200, 220, 100, 700)  # 文の行
    image[224:230, 300:320] = 0  # 文の行の中の Σ の下の添字（OCR がこれだけを数式にした）
    text = _line_block(100, 200, 700, 220, "級数の和を考える。部分和が収束する場合")
    piece = _line_block(300, 224, 320, 230, "n=1", "math")
    assert [b.route for b in route.fit_math_to_ink([text, piece, _paragraph(image)], image)] == ["text", "text"]


def test_system_with_brace_is_taken_whole_with_conclusion():
    # 連立の1行目だけが数式で、2・3行目と右の「∴ …」は文のブロックに入っている
    image = np.full((1000, 800, 3), 255, np.uint8)
    image[298:366, 368:374] = 0  # {
    for y in (300, 324, 348):
        image[y:y + 16, 380:480] = 0  # 3つの行
    image[324:340, 560:620] = 0  # ∴ a=-2
    first = _line_block(380, 300, 480, 316, "a+b+c=2", "math")
    rest = Block(bbox=(380 / 800, 324 / 1000, 620 / 800, 364 / 1000), kind="text", route="text",
                 lines=[Line("3a+2b+c=1 .@=-2", (380 / 800, 324 / 1000, 620 / 800, 340 / 1000)),
                        Line("2aニー4", (380 / 800, 348 / 1000, 480 / 800, 364 / 1000))])  # OCR が =- をカタカナに読んだ
    out = route.fit_math_to_ink([first, rest, _paragraph(image)], image)
    assert [b.route for b in out] == ["math", "text"]  # 文のブロックは行を全部取られて消え、下の段落だけ残る
    x0, y0, x1, y1 = out[0].bbox
    assert y0 == 298 / 1000 and y1 == 366 / 1000 and x0 == 368 / 800 and x1 == 620 / 800
    assert len(out[0].lines) == 3
