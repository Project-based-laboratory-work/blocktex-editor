"""paddle_math のうち、PaddleOCR を動かさずに試せる部分（答えの書き方を整える tidy・切り抜きの前処理）のテスト"""

import numpy as np
from PIL import Image, ImageOps

from paddle_math.predict import align_mark, brace_scripts, fix_tail, prepare, strip_groups, tidy
from math_ocr.tokenizer import tokenize


def test_operatorname_becomes_function():
    assert tidy(r"F(x)=\operatorname{l o g}n-\sqrt{y}") == r"F(x)=\log n-\sqrt{y}"
    assert tidy(r"\operatorname{r a n k}A") == r"\operatorname{rank}A"


def test_aligned_rows_get_ampersand_before_relation():
    raw = r"\begin{aligned}{z}&{{}=\sum_{i=1}^{n}x_{i}+2\pi r}\\ {S}&{{}=\alpha}\\ \end{aligned}"
    assert tidy(raw) == "z&=\\sum_{i=1}^{n}x_{i}+2\\pi r \\\\\nS&=\\alpha"


def test_ampersand_moved_from_line_start():
    raw = r"\begin{aligned}{}&{{}y=a}\\ {}&{{}z=b}\\ \end{aligned}"
    assert tidy(raw) == "y&=a \\\\\nz&=b"


def test_mathop_wrappers_removed():
    assert tidy(r"\int_{0}^{1}g(t)\mathop{}\mathopen{}d t") == r"\int_{0}^{1}g(t)dt"
    assert tidy(r"\int g(t){\mathop{}{d}}t") == r"\int g(t)dt"
    assert tidy(r"\int g(t)\mathop{}\mathopen{d}t") == r"\int g(t)dt"


def test_scripts_braced():
    assert tidy("x^2+y_i") == "x^{2}+y_{i}"


def test_argument_braces_kept():
    assert tidy(r"\frac{a+b}{c}") == r"\frac{a+b}{c}"
    assert tidy(r"\sqrt[3]{x^{ab}}") == r"\sqrt[3]{x^{ab}}"
    assert tidy(r"\left[x^{ab}\right]") == r"\left[x^{ab}\right]"


def test_text_keeps_spaces():
    assert tidy(r"f(x)=1\text{ if }x>0") == r"f(x)=1\text{ if } x>0"


def test_matrix_left_as_is():
    raw = r"A=\left(\begin{array}{cc}a&b\\c&d\end{array}\right)"
    assert tidy(raw) == raw


def test_nested_environment_inside_aligned_kept():
    # aligned の中に連立の array があるとき、外すと \begin{array}{l} のかっこが消えて壊れる
    raw = r"\begin{aligned}&\left\{\begin{array}{l}2a+b=0\\ a+b=1\end{array}\right.\quad\therefore a=-1\\ \end{aligned}"
    assert tidy(raw) == raw


def test_single_column_array_unwrapped():
    assert tidy(r"\begin{array}{r}{d s^{2}=-d t^{2}}\end{array}") == r"ds^{2}=-dt^{2}"
    assert tidy(r"\begin{array}{l l}{\hat{\nabla}_{m}\epsilon\neq0.}\\ \end{array}") == r"\hat{\nabla}_{m}\epsilon\neq0."
    assert tidy(r"\begin{array}{c}{a=b}\\ {c=d}\end{array}") == "a&=b \\\\\nc&=d"
    raw = r"\begin{array}{cc}a&b\\c&d\end{array}"  # & があれば行列なので外さない
    assert tidy(raw) == raw


def test_font_switch_kept_to_its_group():
    # {\cal L} のかっこを外すと後ろの G・R まで筆記体になるので、\mathcal{L} にする
    assert tidy(r"{\cal L}=\frac{G}{16\pi}R") == r"\mathcal{L}=\frac{G}{16\pi}R"
    assert tidy(r"\frac{d\hat{\bf P}}{d\tau}") == r"\frac{d\hat{\mathbf{P}}}{d\tau}"
    assert tidy(r"{\rm e}^{x}") == r"\mathrm{e}^{x}"


def test_double_subscript_split():
    # {}_nC_k を \sum_{k=0}^{n}_{n}C_{k} と読むと Double subscript で組めない
    assert tidy(r"\sum_{k=0}^{n}_{n}\mathrm{C}_{k}") == r"\sum_{k=0}^{n}{}_{n}\mathrm{C}_{k}"
    assert tidy("x_{i}^{2}+y^{2}_{j}") == "x_{i}^{2}+y^{2}_{j}"  # 1回ずつならそのまま
    assert tidy("a_{1}_{2}") == "a_{1}{}_{2}"


def test_mathrm_spaces_removed():
    assert tidy(r"\mathrm{I m}\Phi") == r"\mathrm{Im}\Phi"


def test_empty():
    assert tidy("") == ""
    assert tidy(r"\begin{aligned}\end{aligned}") == ""


def test_strip_groups_removes_only_non_arguments():
    assert strip_groups(tokenize(r"{{}=x}^{{2}}")) == tokenize(r"=x^{2}")
    assert brace_scripts(tokenize("e^-")) == tokenize("e^{-}")


def test_align_mark_skips_braced_relation():
    assert align_mark(tokenize(r"\frac{a=b}{c}=d")) == tokenize(r"\frac{a=b}{c}&=d")
    assert align_mark(tokenize("a+b")) == tokenize("a+b")


def _formula(dot: bool, dark: bool = False) -> Image.Image:
    """「x = y」の代わりに、ふつうの字の大きさの四角を3つ並べ、dot なら右下に小さい点を足した画像"""
    image = Image.new("L", (120, 40), 255)
    pixels = image.load()
    for left in (10, 40, 70):
        for x in range(left, left + 14):
            for y in range(10, 30):
                if x in (left, left + 13) or y in (10, 29):  # 中が空の四角（字の代わり）
                    pixels[x, y] = 0
    if dot:
        for x in range(90, 93):
            for y in range(27, 30):
                pixels[x, y] = 0
    return ImageOps.invert(image) if dark else image


def test_fix_tail_removes_period_not_in_image():
    assert fix_tail("x=y.", _formula(dot=False)) == "x=y"
    assert fix_tail(r"x=y\quad,", _formula(dot=False)) == "x=y"
    assert fix_tail("x=y.", _formula(dot=False, dark=True)) == "x=y"


def test_fix_tail_keeps_or_adds_period_in_image():
    assert fix_tail("x=y.", _formula(dot=True)) == "x=y."
    assert fix_tail("x=y", _formula(dot=True)) == "x=y."
    assert fix_tail("x=y", _formula(dot=False)) == "x=y"


def test_fix_tail_leaves_dots_alone():
    assert fix_tail(r"1,2,\ldots", _formula(dot=True)) == r"1,2,\ldots"
    assert fix_tail(r"1,2,\ldots.", _formula(dot=False)) == r"1,2,\ldots."
    assert fix_tail("", _formula(dot=True)) == ""


def test_fix_tail_keeps_invisible_delimiter():
    # \left\{ … \right. の「.」は句読点ではない。消すと \right だけ残って組めない
    assert fix_tail(r"a=\left\{\begin{array}{c}1\\2\end{array}\right.", _formula(dot=False)) == r"a=\left\{\begin{array}{c}1\\2\end{array}\right."
    assert fix_tail(r"\bigl. x \bigr.", _formula(dot=False)) == r"\bigl. x \bigr."


def test_prepare_inverts_dark_and_pads():
    dark = Image.new("L", (20, 10), 20)
    out = prepare(dark, pad=4)
    assert out.shape == (18, 28, 3)
    assert out[0, 0, 0] == 255  # 余白は白
    assert out[9, 14, 0] == 235  # 黒地は反転して白っぽく
    light = prepare(Image.new("RGB", (20, 10), (250, 250, 250)), pad=0)
    assert np.all(light == 250)
