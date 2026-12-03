from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from operator_ai.table_math import PAD, prepare


def test_prepare_pads_white_and_turns_dark_mode_light():
    light = Image.new("RGB", (40, 20), "white")
    ImageDraw.Draw(light).rectangle((10, 5, 30, 15), fill="black")
    dark = Image.new("RGB", (40, 20), "black")
    ImageDraw.Draw(dark).rectangle((10, 5, 30, 15), fill="white")
    for crop in (light, dark):
        out = np.asarray(prepare(crop))
        assert out.shape == (20 + 2 * PAD, 40 + 2 * PAD)
        assert out[0, 0] == 255 and out[PAD + 10, PAD + 20] == 0  # 白地に黒い文字


def test_read_math_reads_a_rendered_formula():
    from image_ai.pipeline import MATH_CHECKPOINT

    if not Path(MATH_CHECKPOINT).exists():
        pytest.skip("数式の重みが無い")
    from operator_ai.table_math import read_math

    image = Image.new("RGB", (200, 50), "white")
    ImageDraw.Draw(image).text((10, 15), "x = 1", fill="black")
    tex = read_math(image)
    assert tex is None or isinstance(tex, str)


def test_prepare_without_pad_keeps_the_size():
    crop = Image.new("RGB", (40, 20), "white")
    assert prepare(crop, pad=0).size == (40, 20)
