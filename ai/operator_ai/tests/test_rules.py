from operator_ai.features import measure
from operator_ai.rules import DEFAULT, FALLBACK, choose
from operator_ai.score_all import DEFAULT_SETTINGS
from operator_ai.tests.test_features_evaluate import page_image


def features(**overrides):
    f = {"band_ratio": 0.0, "page_bg": 1.0, "char_height": 11.0, "center_gap": 0.3}
    return {**f, **overrides}


def test_chooses_known_settings():
    assert DEFAULT in DEFAULT_SETTINGS and FALLBACK in DEFAULT_SETTINGS


def test_plain_white_page_uses_default():
    assert choose(features()) == DEFAULT


def test_viewer_band_with_white_page_uses_default():
    # 帯があっても、ページの地が白ければ Tesseract で読める
    assert choose(features(band_ratio=0.3, page_bg=1.0)) == DEFAULT


def test_dark_page_without_viewer_band_uses_default():
    assert choose(features(band_ratio=0.0, page_bg=0.1)) == DEFAULT


def test_viewer_band_with_grey_or_dark_page_uses_fallback():
    assert choose(features(band_ratio=0.2, page_bg=0.85)) == FALLBACK
    assert choose(features(band_ratio=0.2, page_bg=0.1)) == FALLBACK


def test_measured_images(tmp_path):
    # 実際に features.measure で測った値でも、同じように選ぶ
    assert choose(measure(page_image(tmp_path / "light.png"))) == DEFAULT
    assert choose(measure(page_image(tmp_path / "dark_viewer.png", dark=True, band=150))) == FALLBACK
