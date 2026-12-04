"""PaddleOCR を動かさずに試せる部分（HTML → マス目、セルの箱 → 範囲、折り返しのつなぎ直し）"""

import numpy as np

from paddle_table.predict import (detect_rules, reading_order, shrink, drop_empty, html_to_grid, join_wrapped, match_boxes, merge_wrapped_rows,
                                  spans_from_boxes, spans_from_lines, text_ink)


def test_html_to_grid_plain():
    cells, placed = html_to_grid("<table><tr><td>a</td><td>b</td></tr><tr><td>1</td><td>2</td></tr></table>")
    assert cells == [["a", "b"], ["1", "2"]]
    assert placed == [(0, 0, 1, 1), (0, 1, 1, 1), (1, 0, 1, 1), (1, 1, 1, 1)]


def test_html_to_grid_spans_put_text_in_top_left():
    html = '<table><tr><td colspan="2">見出し</td><td rowspan="2">x</td></tr><tr><td>1</td><td>2</td></tr></table>'
    cells, placed = html_to_grid(html)
    assert cells == [["見出し", "", "x"], ["1", "2", ""]]
    assert placed == [(0, 0, 1, 2), (0, 2, 2, 1), (1, 0, 1, 1), (1, 1, 1, 1)]


def test_html_to_grid_empty():
    assert html_to_grid("") == ([], [])


def test_spans_from_boxes_without_ink_uses_boxes():
    placed = [(0, 0, 1, 1), (0, 1, 1, 1), (1, 0, 1, 1), (1, 1, 1, 1)]
    boxes = [[0, 0, 10, 5], [10, 0, 30, 5], [0, 5, 10, 12], [10, 5, 30, 12]]
    assert spans_from_boxes(placed, boxes, 2, 2) == ([(0, 5), (5, 12)], [(0, 10), (10, 30)])


def test_spans_from_boxes_mismatch_is_none():
    assert spans_from_boxes([(0, 0, 1, 1)], [], 1, 1) is None


def test_spans_shrink_to_text_and_ignore_rules():
    ink = np.zeros((40, 100), dtype=bool)
    ink[0, :] = ink[39, :] = True  # 上と下の罫線
    ink[10:20, 5:15] = True  # 左のセルの文字
    ink[10:20, 70:90] = True  # 右のセルの文字
    rows, cols = spans_from_boxes([(0, 0, 1, 1), (0, 1, 1, 1)], [[0, 0, 50, 40], [50, 0, 100, 40]], 1, 2, text_ink(ink))
    assert rows == [(10, 20)]
    assert cols == [(5, 15), (70, 90)]


def test_merge_wrapped_rows():
    cells = [["平均", "説明"], ["55.1", "モデルを検討する見出"], ["", "し。"], ["97.6", "手法"]]
    rows = [(0, 10), (20, 30), (31, 40), (50, 60)]
    merged, merged_rows = merge_wrapped_rows(cells, rows, [True, True, False, False, False])
    assert merged == [["平均", "説明"], ["55.1", "モデルを検討する見出し。"], ["97.6", "手法"]]
    assert merged_rows == [(0, 10), (20, 40), (50, 60)]


def test_merge_wrapped_rows_keeps_row_below_a_rule():
    cells = [["a", "b"], ["", "c"]]
    merged, _ = merge_wrapped_rows(cells, [(0, 1), (2, 3)], [True, True, True])
    assert merged == cells


def test_join_wrapped():
    assert join_wrapped("見出", "し。") == "見出し。"
    assert join_wrapped("table", "cell") == "table cell"
    assert join_wrapped("", "x") == "x"


def test_drop_empty():
    assert drop_empty([["a", ""], ["", ""], ["b", ""]]) == [["a"], ["b"]]


def test_spans_from_boxes_missing_row_is_none():
    rows, cols = spans_from_boxes([(0, 0, 1, 1)], [[0, 0, 10, 5]], 2, 1)
    assert rows == [(0, 5), None] and cols == [(0, 10)]


def test_match_boxes_uses_filled_cells_when_counts_differ():
    cells = [["a", ""], ["", "b"]]
    placed = [(0, 0, 1, 1), (0, 1, 1, 1), (1, 0, 1, 1), (1, 1, 1, 1)]
    assert match_boxes(cells, placed, 4) == placed
    assert match_boxes(cells, placed, 2) == [(0, 0, 1, 1), (1, 1, 1, 1)]
    assert match_boxes(cells, placed, 3) is None


def test_spans_from_lines_merges_overlaps():
    lines = [("a", [0, 0, 10, 10]), ("b", [5, 12, 20, 20]), ("1", [40, 0, 50, 10]), (" ", [100, 100, 120, 120])]
    assert spans_from_lines(lines) == ([(0, 10), (12, 20)], [(0, 20), (40, 50)])
    assert spans_from_lines([]) is None


def test_reading_order_top_to_bottom_then_left_to_right():
    items = [(40, 50, 0, "model."), (0, 10, 0, "Each"), (20, 30, 1, "block describes the"), (1, 11, 30, "右")]
    assert reading_order(items) == ["Each", "右", "block describes the", "model."]


def test_shrink_and_widen():
    assert shrink([(10, 20), (30, 31)], 3) == [(13, 17), (30.5, 30.5)]
    assert shrink([(10, 20)], -3) == [(7, 23)]


def test_detect_rules_finds_line_touching_text_span():
    ink = np.zeros((60, 100), dtype=bool)
    ink[5:20, 10:90:3] = True   # 1行目の文字（範囲は 5〜20）
    ink[30, :] = True           # 横線
    ink[31:50, 10:90:3] = True  # 2行目の文字。範囲が横線の行（30）から始まってしまったとき
    row_rules, _ = detect_rules(ink, [(5, 20), (30, 50)], [(10, 90)])
    assert row_rules[1] is True


def test_detect_rules_ignores_dense_text_bottom():
    ink = np.zeros((60, 100), dtype=bool)
    ink[5:22, 10:90:3] = True  # 文字（縦の線が並ぶ）
    ink[21, 10:90] = True
    ink[21, 10:90:7] = False  # 文字の一番下の行：墨は多いが途切れている
    ink[35:50, 10:90:3] = True
    assert detect_rules(ink, [(5, 22), (35, 50)], [(10, 90)])[0][1] is False


# ここから：本物の表（決算短信）で崩れたところ。文字の行（文字, 箱）とセルの箱を手で作って試す
from paddle_table.predict import clean_cells, grid_from_boxes, rows_from_lines  # noqa: E402

COLS = [(0, 300), (400, 500), (600, 700)]
BLANK = np.zeros((400, 720), dtype=bool)  # 罫線の無い表


def line(text, x0, y0, x1, h=20):
    return (text, [x0, y0, x1, y0 + h])


def test_rows_from_lines_splits_dense_rows_in_one_box():
    # 行の間が狭く、セルの検出が2行を1つの箱にした。下の行は字下げが同じでも値があるので別の行
    lines = [line("期首残高", 20, 0, 100), line("204,447", 420, 0, 500), line("204,447", 620, 0, 700),
             line("株式報酬に伴う新株発行", 20, 24, 240), line("9,378", 640, 24, 700)]  # fmt: skip
    cells, rows = rows_from_lines(lines, COLS, BLANK, box_rows=[(0, 44)])
    assert cells == [["期首残高", "204,447", "204,447"], ["株式報酬に伴う新株発行", "", "9,378"]]
    assert len(rows) == 2


def test_rows_from_lines_does_not_join_heading_after_value_row():
    # 「期末残高」（字下げ）の下の「資本剰余金」：右端がたまたまそろうが、上に値があるので続きではない
    lines = [line("期末残高", 24, 0, 104), line("204,447", 420, 0, 500), line("資本剰余金", 8, 26, 104)]
    cells, _ = rows_from_lines(lines, COLS, BLANK, box_rows=[(0, 50)])
    assert [row[0] for row in cells] == ["期末残高", "資本剰余金"]


def test_rows_from_lines_joins_wrap_with_value_in_the_middle():
    # 2行の項目名の横に、値が2行の真ん中の高さで1つ
    lines = [line("事業の取得による支出", 28, 0, 217), line("(取得時の純額)", 39, 20, 340),
             line("△12,113", 420, 10, 500)]  # fmt: skip
    cells, _ = rows_from_lines(lines, COLS, BLANK)
    assert cells == [["事業の取得による支出(取得時の純額)", "△12,113", ""]]


def test_rows_from_lines_joins_natural_wrap_in_separate_boxes():
    # 幅が足りずに折り返した文字（上の行が列の右端まで届く）。別の行は空のセルがある
    lines = [line("long text that wraps", 0, 0, 300), line("12", 420, 0, 440), line("rest", 0, 24, 60),
             line("next", 0, 60, 60), line("3", 420, 60, 430)]  # fmt: skip
    cells, _ = rows_from_lines(lines, COLS, BLANK, box_rows=[(0, 22), (22, 46), (58, 82)])
    assert cells == [["long text that wraps rest", "12", ""], ["next", "3", ""]]


def test_rows_from_lines_keeps_rows_below_a_rule():
    ink = BLANK.copy()
    ink[22, :] = True  # 横線
    lines = [line("long text that wraps", 0, 0, 300), line("12", 420, 0, 440), line("rest", 0, 24, 60)]
    cells, _ = rows_from_lines(lines, COLS, ink, box_rows=[(0, 22), (22, 46)])
    assert len(cells) == 2


def test_grid_from_boxes_finds_columns_from_box_left_edges():
    boxes = [[0, y, 380, y + 30] for y in range(0, 300, 30)] + [[390, y, 590, y + 30] for y in range(0, 300, 30)] \
        + [[590, y, 710, y + 30] for y in range(0, 300, 30)] + [[200, 0, 710, 30]]  # 見出しの結合セル
    lines = [line("a", 10, 5, 100), line("1", 450, 5, 500), line("2", 650, 5, 700)]
    rows, cols = grid_from_boxes(boxes, lines)
    assert cols == [(10, 100), (450, 500), (650, 700)]
    assert len(rows) == 10


def test_clean_cells_fixes_glyphs_and_dashes():
    cells = [["現金の增減", "1,000", "一"], ["資產", "一", "2,000"]]
    assert clean_cells(cells) == [["現金の増減", "1,000", "—"], ["資産", "—", "2,000"]]


from paddle_table.predict import tighten_rows, value_aligns  # noqa: E402


def test_rows_from_lines_english_wrap_in_narrow_column():
    # 狭い列で英語が単語ごとに折り返す（右端は大きく空く）。下の行の最初の語が上の行に入りきらない
    cols = [(20, 300), (340, 420)]
    lines = [line("Each block", 24, 72, 193, 38), line("41.0", 346, 72, 420, 38),
             line("evaluates each", 26, 130, 238, 33), line("block. The model", 27, 184, 288, 31)]  # fmt: skip
    cells, _ = rows_from_lines(lines, cols, np.zeros((300, 440), dtype=bool), box_rows=[(17, 118), (118, 171), (171, 225)])
    assert cells == [["Each block evaluates each block. The model", "41.0"]]


def test_rows_from_lines_short_label_after_value_row_is_new_row():
    # 「その他の収益・費用計」（値あり）の下の「金融収益・費用：」：上の行は列の右端まで届いていない
    lines = [line("持分法による投資損益の長い項目名", 0, 0, 300), line("1", 420, 0, 430),
             line("その他の収益・費用計", 0, 30, 200), line("2", 420, 30, 430), line("金融収益・費用：", 0, 56, 160)]  # fmt: skip
    cells, _ = rows_from_lines(lines, COLS, BLANK, box_rows=[(0, 25), (25, 52), (52, 80)])
    assert [row[0] for row in cells] == ["持分法による投資損益の長い項目名", "その他の収益・費用計", "金融収益・費用："]


def test_tighten_rows_to_ink():
    ink = np.zeros((40, 50), dtype=bool)
    ink[12:18, 5:20] = True
    assert tighten_rows(ink, [(5, 30), (30, 40)], [(0, 50)]) == [(12, 18), (30, 40)]


def test_value_aligns_ignores_wide_centered_header():
    ink = np.zeros((60, 100), dtype=bool)
    ink[2:8, 5:95] = True  # 見出し（列の幅いっぱい）
    ink[20:26, 60:90] = True  # 値（右揃え、幅がちがう）
    ink[40:46, 75:90] = True
    rows, cols = [(2, 8), (20, 26), (40, 46)], [(0, 100)]
    cells = [["見出し"], ["1,234,567"], ["12"]]
    assert value_aligns(ink, rows, cols, cells, ["c"]) == ["r"]
