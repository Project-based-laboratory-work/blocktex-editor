import cv2
import numpy as np
import pytest

from operator_ai.bold_detector import judge
from operator_ai.bold_detector.judge import BOLD_RATIO
from operator_ai.bold_detector.lines import runs, split_lines

W, H = 600, 400
FONT = cv2.FONT_HERSHEY_SIMPLEX


def page(dark: bool = False) -> tuple[np.ndarray, dict[str, tuple]]:
    """見出し（太字）・本文・「1 行目だけ太字」の段落・本文 を描いたページと、それぞれの箱（0〜1）"""
    bg, fg = (30, 220) if dark else (255, 0)
    img = np.full((H, W), bg, np.uint8)

    def write(y: int, text: str, thickness: int):
        cv2.putText(img, text, (20, y), FONT, 0.8, fg, thickness, cv2.LINE_AA)

    write(40, "Heading of the page", 3)
    for y in (90, 120, 150):
        write(y, "Body text with dots in it, jig", 1)
    write(210, "Bold lead line", 3)
    for y in (240, 270):
        write(y, "followed by regular lines", 1)
    for y in (320, 350):
        write(y, "More body text here", 1)

    def box(y0: int, y1: int) -> tuple:
        return (10 / W, y0 / H, 590 / W, y1 / H)

    boxes = {
        "heading": box(15, 50),
        "body": box(65, 160),
        "mixed": box(185, 280),
        "body2": box(295, 360),
    }
    return img, boxes


def test_runs():
    assert runs(np.array([0, 1, 1, 0, 0, 1, 0, 1], bool)) == [(1, 3), (5, 6), (7, 8)]
    assert runs(np.zeros(4, bool)) == []


def test_split_lines_finds_each_line():
    img, boxes = page()
    for name, n in (("heading", 1), ("body", 3), ("mixed", 3), ("body2", 2)):
        x0, y0, x1, y1 = boxes[name]
        lines = split_lines(img, (x0 * W, y0 * H, x1 * W, y1 * H))
        assert len(lines) == n, name
        assert [b[1] for b in lines] == sorted(b[1] for b in lines)  # 上から順
        for lx0, ly0, lx1, ly1 in lines:  # 箱の中にある
            assert x0 * W <= lx0 < lx1 <= x1 * W and y0 * H <= ly0 < ly1 <= y1 * H


def test_split_lines_keeps_dots_with_their_line():
    # i・j の点は本体から少し離れているが、別の行にしない
    img = np.full((60, 200), 255, np.uint8)
    cv2.putText(img, "ij ij", (10, 40), FONT, 1.0, 0, 2, cv2.LINE_AA)
    assert len(split_lines(img, (0, 0, 200, 60))) == 1


def test_split_lines_dot_band_does_not_lower_the_gap():
    # issue #86 の帯：点 5px（17〜22）、すき間 3px、本体 24px（25〜49）
    # 中央値を基準にすると 2.9px で点が分かれた。一番高い帯（24px × 0.2 = 4.8px）なら点はつながる
    img = np.full((100, 100), 255, np.uint8)
    img[17:22, 10:15] = 0
    img[25:49, 10:60] = 0
    assert [(t, b) for _, t, _, b in split_lines(img, (0, 0, 100, 100))] == [(17, 49)]
    # 11px あけた次の行は分かれる
    img[60:84, 10:60] = 0
    assert [(t, b) for _, t, _, b in split_lines(img, (0, 0, 100, 100))] == [(17, 49), (60, 84)]


def test_split_lines_of_blank_box_is_empty():
    assert split_lines(np.full((50, 50), 255, np.uint8), (0, 0, 50, 50)) == []


@pytest.mark.parametrize("dark", [False, True])
@pytest.mark.parametrize("relative", [False, True])
def test_judge_heading_and_body(dark, relative):
    img, b = page(dark)
    heading, body, mixed = judge(img, [b["heading"], b["body"], b["mixed"]], [b["body"], b["body2"]], relative=relative)

    assert heading.bold is True and heading.lines[0].ratio >= BOLD_RATIO
    assert body.bold is False and all(not line.bold for line in body.lines)
    # 1 行目だけ太字：行ごとには分かるが、箱としては太字にしない
    assert [line.bold for line in mixed.lines] == [True, False, False]
    assert mixed.bold is False


def test_judge_returns_boxes_in_unit_coordinates_and_same_order():
    img, b = page()
    order = [b["body2"], b["heading"]]
    results = judge(img, order, [b["body"]])
    assert [r.bbox for r in results] == order
    for r in results:
        for line in r.lines:
            assert all(0 <= v <= 1 for v in line.bbox)
            x0, y0, x1, y1 = r.bbox
            assert x0 <= line.bbox[0] and line.bbox[2] <= x1 and y0 <= line.bbox[1] and line.bbox[3] <= y1


def test_without_measurable_body_everything_is_none():
    img, b = page()
    blank = (0.95, 0.9, 1.0, 1.0)
    for body in ([], [blank]):
        (r,) = judge(img, [b["heading"]], body)
        assert r.bold is None
        assert len(r.lines) == 1 and r.lines[0].bold is None and r.lines[0].ratio is None


def test_blank_candidate_has_no_lines():
    img, b = page()
    (r,) = judge(img, [(0.95, 0.9, 1.0, 1.0)], [b["body"]])
    assert r.lines == [] and r.bold is None


def test_judge_reads_image_path(tmp_path):
    img, b = page()
    path = tmp_path / "ページ.png"
    cv2.imencode(".png", img)[1].tofile(str(path))
    (r,) = judge(path, [b["heading"]], [b["body"]])
    assert r.bold is True
