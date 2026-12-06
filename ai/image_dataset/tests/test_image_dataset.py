import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from common.ir import load_ir, validate
from image_dataset.augment import STYLES, augment, bend, crop, gaps, glare, motion_blur, random_corners, scale, shadow, viewer_frame, warp
from image_dataset import build
from image_dataset.build import DEFAULT_STYLE_WEIGHTS, build_one, parse_styles, visible
from image_dataset.render import RenderedDocument, TruthBlock, TruthPage

# 縦に並んだ3つのブロック（幅200 × 高さ300 の画像）
BOXES = np.array([[20, 20, 180, 60], [20, 100, 180, 150], [20, 200, 120, 280]], dtype=float)
IMAGE = np.full((300, 200, 3), 255, dtype=np.uint8)


def test_gaps_are_between_blocks():
    assert gaps(BOXES, 300) == [0.0, 10.0, 80.0, 175.0, 300.0]


def test_crop_never_cuts_a_block():
    for seed in range(30):
        image, boxes, keep, params = crop(IMAGE, BOXES, random.Random(seed), min_share=0.3)
        height, width = image.shape[:2]
        assert len(keep) > 0
        l, t, _, _ = params["crop"]
        # 残したブロックは元の位置から切り出しの左上だけずれていて、画像の中に収まっている
        np.testing.assert_allclose(boxes, BOXES[keep] - [l, t, l, t])
        assert (boxes[:, [0, 1]] >= 0).all() and (boxes[:, 2] <= width).all() and (boxes[:, 3] <= height).all()


def test_scale_moves_boxes():
    image, boxes = scale(IMAGE, BOXES, 0.5)
    assert image.shape[:2] == (150, 100)
    np.testing.assert_allclose(boxes, BOXES * 0.5)


def test_warp_without_moving_corners_only_adds_margin():
    corners = np.array([[0, 0], [200, 0], [200, 300], [0, 300]], dtype=float)
    image, boxes = warp(IMAGE, BOXES, corners, margin=10, border=(0, 0, 0))
    assert image.shape[:2] == (320, 220)
    np.testing.assert_allclose(boxes, BOXES + 10, atol=1e-3)


def test_warp_canvas_holds_the_whole_page_and_fills_with_paper():
    for seed in range(20):
        corners, params = random_corners(200, 300, random.Random(seed), max_angle=8.0, max_skew=0.02, max_keystone=0.15)
        image, boxes = warp(IMAGE, BOXES, corners, margin=0, border=(250, 244, 230))
        height, width = image.shape[:2]
        assert (boxes[:, [0, 1]] >= 0).all() and (boxes[:, 2] <= width).all() and (boxes[:, 3] <= height).all()
        # ページの外（傾けると隅にできる）は、机ではなく紙の色で埋まる。元の画像は白なので、暗いところは出ない
        assert image.min() >= 230
        assert abs(params["angle"]) <= 8.0


def test_bend_moves_lines_and_boxes_together():
    image = IMAGE.copy()
    image[40:42, :] = 0  # 横の線を1本引く
    bent, boxes = bend(image, BOXES, amount=10, fill=(255, 255, 255))
    assert bent.shape[:2] == (320, 200)
    # 端はほとんど動かず（上下に足した 10px 分だけ下がる）、真ん中は 10px さらに下がる
    assert bent[50:52, 0].max() < 128 and bent[60:62, 100].max() < 128
    # bbox は曲がった分も囲む。上の辺は一番動かない左右の端（x = 20, 180）、下の辺は一番動く真ん中に合わせる
    assert boxes[0, 1] == pytest.approx(20 + 10 + 10 * np.sin(np.pi * 20.5 / 200), abs=0.5)
    assert boxes[0, 3] == pytest.approx(60 + 10 + 10, abs=0.5)
    np.testing.assert_allclose(boxes[:, [0, 2]], BOXES[:, [0, 2]])


def test_bend_without_amount_changes_nothing():
    bent, boxes = bend(IMAGE, BOXES, amount=0, fill=(255, 255, 255))
    np.testing.assert_array_equal(bent, IMAGE)
    np.testing.assert_allclose(boxes, BOXES)


def test_shadow_and_glare_change_brightness():
    gray = np.full((300, 200, 3), 128, dtype=np.uint8)
    darker = shadow(gray, random.Random(0), strength=0.5, share=0.3)
    assert darker.min() < 80 and darker.max() == 128  # 一部だけ暗くなる
    brighter = glare(gray, random.Random(0), strength=0.6)
    assert brighter.max() > 180 and brighter.min() == 128  # 一部だけ明るくなる
    assert darker.shape == brighter.shape == gray.shape


def test_motion_blur_keeps_brightness():
    image = IMAGE.copy()
    image[100:200, 80:120] = 0
    blurred = motion_blur(image, 7, 30.0)
    assert blurred.shape == image.shape
    assert abs(float(blurred.mean()) - float(image.mean())) < 2


def test_photo_has_no_desk():
    for seed in range(5):
        result = augment(IMAGE, [tuple(b) for b in BOXES], "photo", random.Random(seed))
        assert "desk" not in result.params
        assert 1000 <= max(result.image.shape[:2]) <= 2000  # 長い辺は 1000〜2000px


def test_viewer_frame_adds_background_and_moves_boxes():
    image, boxes = viewer_frame(IMAGE, BOXES, (82, 86, 89), (30, 5, 20, 10), border=(40, 40, 40))
    assert image.shape[:2] == (300 + 5 + 10, 200 + 30 + 20)
    np.testing.assert_allclose(boxes, BOXES + [30, 5, 30, 5])
    assert tuple(image[0, 0]) == (82, 86, 89)  # ページの外はビューアの背景
    assert tuple(image[5, 30]) == (40, 40, 40)  # ページの縁は枠の色
    assert tuple(image[50, 100]) == (255, 255, 255)  # ページの中はそのまま


def test_default_styles_are_screenshots():
    assert "photo" not in DEFAULT_STYLE_WEIGHTS


@pytest.mark.parametrize("style", STYLES)
def test_augment_keeps_boxes_inside_image(style):
    for seed in range(5):
        result = augment(IMAGE, [tuple(b) for b in BOXES], style, random.Random(seed))
        height, width = result.image.shape[:2]
        assert len(result.boxes) == len(result.keep) > 0
        for x0, y0, x1, y1 in result.boxes:
            assert 0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height
        assert result.params["style"] == style


def test_augment_is_reproducible():
    a = augment(IMAGE, [tuple(b) for b in BOXES], "photo", random.Random(3))
    b = augment(IMAGE, [tuple(b) for b in BOXES], "photo", random.Random(3))
    assert a.params == b.params and a.boxes == b.boxes
    np.testing.assert_array_equal(a.image, b.image)


def test_parse_styles():
    assert parse_styles("clean=1,photo=3") == {"clean": 1.0, "photo": 3.0}
    assert parse_styles("screenshot") == {"screenshot": 1.0}


@pytest.mark.skipif(shutil.which("uplatex") is None or shutil.which("dvipdfmx") is None, reason="uplatex と dvipdfmx が必要")
def test_build_one_writes_valid_truth(tmp_path: Path):
    for sub in ["images", "truth", "tex"]:
        (tmp_path / sub).mkdir()
    counts = build_one((0, 0, tmp_path, 1, DEFAULT_STYLE_WEIGHTS, (72, 100)))
    assert counts is not None and counts["images"] > 0

    truths = sorted((tmp_path / "truth").glob("*.ir.json"))
    assert len(truths) == counts["images"]
    labels = set()
    for truth in truths:
        doc = load_ir(str(truth))
        assert validate(doc) == []
        page = doc.pages[0]
        assert page.unit == "px"
        image = cv2.imread(str(tmp_path / "images" / doc.source))
        assert image.shape[:2] == (page.height, page.width)  # 正解の座標は保存した画像の大きさに合っている
        for el in page.elements:
            assert el.label_source == "auto"
            if el.label == "heading":
                assert el.level in (1, 2, 3)
        labels |= {el.label for el in page.elements}
    assert {"heading", "paragraph"} <= labels


def test_visible_only_rejects_boxes_entirely_outside():
    assert visible((20, 20, 180, 60), 200, 300)
    assert visible((20, 290, 180, 320), 200, 300)  # 下の端に少しでも掛かっていれば残す（今までと同じ）
    assert not visible((20, 300, 180, 320), 200, 300)  # 画像の下にだけある
    assert not visible((200, 20, 240, 60), 200, 300)  # 画像の右にだけある


def test_build_one_drops_blocks_outside_the_page(tmp_path: Path, monkeypatch):
    """issue #56：ページより長い表があると、はみ出した文字がページの下（画像の外）に置かれ、正解の検証で止まっていた"""
    width, height = 595.3, 841.9
    blocks = [
        TruthBlock("paragraph", (75.7, 80.0, 500.0, 120.0), "本文", "text"),
        TruthBlock("table", (75.7, 147.0, 369.0, 1205.6), "表", "table"),  # ページの外まで伸びる表
        TruthBlock("other", (318.6, 845.0, 328.7, 855.0), "と", "text"),  # ページの下にだけある
    ]
    page = TruthPage(0, width, height, blocks)
    monkeypatch.setattr(build, "render_document", lambda rng: RenderedDocument("", b"", [page]))
    monkeypatch.setattr(build, "render_page", lambda pdf, page_no, dpi: np.full((round(height * dpi / 72), round(width * dpi / 72), 3), 255, np.uint8))
    for sub in ["images", "truth", "tex"]:
        (tmp_path / sub).mkdir()

    counts = build_one((0, 0, tmp_path, 1, {"clean": 1}, (72, 72)))

    assert counts["images"] == 1 and counts["dropped_blocks"] == 1
    doc = load_ir(str(next((tmp_path / "truth").glob("*.ir.json"))))
    assert validate(doc) == []
    assert [el.label for el in doc.pages[0].elements] == ["paragraph", "table"]  # 画像に掛かっている表は残す
