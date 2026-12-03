"""PaddleOCR を動かさずに試せる部分（HTML → マス目、セルの箱 → 範囲、折り返しのつなぎ直し）"""

import numpy as np

from paddle_table.predict import (assign_lines, detect_rules, reading_order, shrink, drop_empty, html_to_grid, join_wrapped, match_boxes, merge_wrapped_rows,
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


def test_assign_lines_puts_unplaced_wrap_into_row_above():
    rows, cols = [(0, 10), (20, 30), (60, 70)], [(0, 50), (60, 80)]
    lines = [("見出", [0, 0, 20, 10]), ("説明の", [0, 20, 50, 30]), ("つづき", [0, 40, 30, 50]),
             ("1.0", [60, 20, 80, 30]), ("次", [0, 60, 20, 70]), ("2.0", [62, 60, 80, 70])]
    assert assign_lines(lines, rows, cols) == [["見出", ""], ["説明のつづき", "1.0"], ["次", "2.0"]]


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
