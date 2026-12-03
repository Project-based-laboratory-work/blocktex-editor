import cv2
import numpy as np
import pytest

from operator_ai.bold_detector.stroke import load_gray, measure, stroke_width, to_ink


def bars(thickness: int, dark: bool = False) -> np.ndarray:
    """横長の線を3本描いた画像。線の太さが thickness"""
    bg, fg = (30, 220) if dark else (255, 0)
    img = np.full((60, 300), bg, np.uint8)
    for y in (10, 25, 40):
        img[y: y + thickness, 20:280] = fg
    return img


def text_line(thickness: int, dark: bool = False) -> np.ndarray:
    """英字の1行。thickness が大きいほど太い（太字の代わり）"""
    bg, fg = (30, 220) if dark else (255, 0)
    img = np.full((50, 400), bg, np.uint8)
    cv2.putText(img, "Bold text 123", (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, fg, thickness, cv2.LINE_AA)
    return img


WHOLE = (0, 0, 10_000, 10_000)  # 画像全体（はみ出した分は切り抜くときに詰める）


@pytest.mark.parametrize("t", [2, 3, 5])
def test_stroke_width_of_bars_is_their_thickness(t):
    ink = np.zeros((40, 200), bool)
    ink[10: 10 + t, 10:190] = True
    assert stroke_width(ink) == pytest.approx(t, rel=0.1)


def test_thicker_bars_measure_thicker():
    thin, thick = measure(bars(2), WHOLE), measure(bars(4), WHOLE)
    assert thick.stroke / thin.stroke == pytest.approx(2, rel=0.15)


def test_dark_mode_gives_the_same_stroke():
    for t in (1, 3):
        light, dark = measure(text_line(t), WHOLE), measure(text_line(t, dark=True), WHOLE)
        assert dark.stroke == pytest.approx(light.stroke, rel=0.1)


def test_bold_text_is_thicker_than_regular_text():
    regular, bold = measure(text_line(1), WHOLE), measure(text_line(3), WHOLE)
    assert bold.stroke > 1.25 * regular.stroke
    # 文字の高さは太さほど変わらないので、高さで割っても太字の方が大きい
    assert bold.relative > 1.25 * regular.relative


def test_blank_area_is_not_measured():
    assert to_ink(np.full((20, 50), 255, np.uint8)) is None
    assert measure(np.full((20, 50), 255, np.uint8), WHOLE) is None


def test_measure_only_looks_inside_the_box():
    img = bars(2)
    img[40:44, 20:280] = 0  # 3本目だけ太くする
    top = measure(img, (20, 10, 280, 12))
    bottom = measure(img, (20, 40, 280, 44))
    assert bottom.stroke > 1.5 * top.stroke


def test_load_gray_reads_japanese_path(tmp_path):
    path = tmp_path / "太字.png"
    cv2.imencode(".png", bars(2))[1].tofile(str(path))
    assert load_gray(str(path)).shape == (60, 300)
