import cv2
import numpy as np
import pytest

from operator_ai.bold_detector.body import MIN_BODY_LINES, select_body
from operator_ai.bold_detector.stroke import measure


def block(n_lines: int, height: float = 10.0, top: float = 0.0) -> list[tuple]:
    return [(0, top + 15 * k, 100, top + 15 * k + height) for k in range(n_lines)]


def test_multi_line_blocks_are_body_and_headings_are_not():
    blocks = [block(1, 14), block(4), block(3), block(1, 10)]  # 大きい見出し・本文・本文・本文と同じ高さの 1 行
    assert select_body(blocks) == [1, 2]


def test_single_line_blocks_are_used_when_multi_line_ones_are_too_few():
    # 会話文のページ：1 行の段落ばかり
    blocks = [block(1) for _ in range(MIN_BODY_LINES)] + [block(1, 16)]
    assert select_body(blocks) == list(range(MIN_BODY_LINES))


def test_too_few_body_lines_give_no_body():
    assert select_body([block(2), block(1, 16)]) == []
    assert select_body([]) == [] and select_body([[]]) == []


def test_lines_of_different_height_are_not_body():
    blocks = [block(3), block(3), block(3, height=13)]  # 3 つ目は 30% 高い
    assert select_body(blocks) == [0, 1]


def line(text: str) -> np.ndarray:
    img = np.full((60, 400), 255, np.uint8)
    cv2.putText(img, text, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 2, cv2.LINE_AA)
    return img


def test_height_ignores_descenders():
    # g・p・y の下に出る部分があっても無くても、文字の大きさ（上端からベースライン）はほぼ同じ
    with_desc = measure(line("Bigger party"), (0, 0, 400, 60))
    without = measure(line("BIGGER PARTI"), (0, 0, 400, 60))
    assert with_desc.ink_height > 1.2 * without.ink_height
    assert with_desc.height == pytest.approx(without.height, rel=0.1)
