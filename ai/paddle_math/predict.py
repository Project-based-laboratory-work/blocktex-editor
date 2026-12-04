"""
数式の画像 → LaTeX（$ なし）を、PaddleOCR の数式の認識（PP-FormulaNet）で作る。

    python -m paddle_math.predict <数式の画像...> [--model PP-FormulaNet_plus-S]

オペレータ（operator_ai/DESIGN.md「数式のモデル」）からは read_math(crop) -> str | None で呼ぶ。
PaddleOCR の答えは書き方に癖がある（\\operatorname{l o g}、\\begin{aligned}{z}&{{}=…}、\\mathop{}\\mathopen{}d t など）ので、
見た目を変えずに書き方を整えてから返す（tidy）。複数行の数式は、image_ai（ikumi）と同じく
1行ずつ「最初の関係記号の前に &」を置いて `\\\\` でつなぐ（align* の中身の書き方）。
"""

from __future__ import annotations

import argparse
import os
import re

import numpy as np
from PIL import Image, ImageOps

from math_ocr.tokenizer import detokenize, tokenize

MODEL = "PP-FormulaNet_plus-M"
PAD = 4  # 切り抜きの周りに足す白い余白（画素）。image_ai・operator_ai.table_math と同じ

# \operatorname{...} の中身がこれなら \名前 にする（amsmath の決まった関数名）
FUNCTIONS = {
    "arccos", "arcsin", "arctan", "arg", "cos", "cosh", "cot", "coth", "csc", "deg", "det", "dim", "exp", "gcd", "hom",
    "inf", "ker", "lg", "lim", "liminf", "limsup", "ln", "log", "max", "min", "Pr", "sec", "sin", "sinh", "sup", "tan", "tanh",
}  # fmt: skip
# 引数を {} で取るコマンドと、その数（それ以外の {} は見た目に関係しないので外す）
ARGS = {
    "\\frac": 2, "\\dfrac": 2, "\\tfrac": 2, "\\binom": 2, "\\stackrel": 2, "\\overset": 2, "\\underset": 2,
    "\\sqrt": 1, "\\mathbb": 1, "\\mathbf": 1, "\\mathrm": 1, "\\mathcal": 1, "\\mathit": 1, "\\mathsf": 1, "\\mathtt": 1, "\\mathfrak": 1,
    "\\boldsymbol": 1, "\\bm": 1, "\\operatorname": 1, "\\text": 1, "\\textrm": 1, "\\mbox": 1, "\\bar": 1, "\\hat": 1,
    "\\vec": 1, "\\tilde": 1, "\\dot": 1, "\\ddot": 1, "\\check": 1, "\\breve": 1, "\\overline": 1, "\\underline": 1,
    "\\widetilde": 1, "\\widehat": 1, "\\overbrace": 1, "\\underbrace": 1, "\\hspace": 1, "\\color": 1,
}  # fmt: skip
RELATIONS = {"=", "<", ">", "\\leq", "\\geq", "\\le", "\\ge", "\\neq", "\\ne", "\\approx", "\\equiv", "\\sim", "\\simeq",
             "\\cong", "\\propto", "\\in", "\\subset", "\\subseteq", "\\to", "\\rightarrow", "\\Rightarrow", "\\iff", ":="}  # fmt: skip
# 数式全体を包んで複数行にする環境（外して、行は \\ で分ける）。行列（array・matrix）は中身なので外さない
_WRAPPER = re.compile(r"^\\begin\{(aligned|align\*?|gathered|gather\*?|split|eqnarray\*?)\}(.*)\\end\{\1\}$", re.S)
# 数式全体を包む array。PaddleOCR は1行の数式も \begin{array}{r}{…}\end{array} で包む。& が無い（列が1つ）なら行列ではないので外す
_ARRAY = re.compile(r"^\\begin\{array\}\{[^{}]*\}(.*)\\end\{array\}$", re.S)
_TEXT = re.compile(r"\\(?:text|textrm|textit|textbf|mbox|mathrm)\s*\{[^{}]*\}")  # 中の空白を残す（字句に分けない）
_OPERATORNAME = re.compile(r"\\operatorname\*?\s*\{([A-Za-z ]+)\}")
# {\cal L} のような字体の切り替え（かっこの終わりまで効く）。かっこを外すと後ろの字まで変わるので、先に \mathcal{L} にする
FONT_SWITCHES = {"cal": "mathcal", "bf": "mathbf", "rm": "mathrm", "it": "mathit", "sf": "mathsf", "tt": "mathtt"}
_SWITCH_GROUP = re.compile(r"\{\s*\\(" + "|".join(FONT_SWITCHES) + r")(?![A-Za-z])\s*([^{}]*)\}")


def _operatorname(match: re.Match) -> str:
    name = match.group(1).replace(" ", "")
    return f"\\{name} " if name in FUNCTIONS else f"\\operatorname{{{name}}}"


def strip_groups(tokens: list[str]) -> list[str]:
    """引数になっていない { } を外す（中身は残す）。空の {} も消える"""
    out: list[str] = []
    stack: list[tuple[bool, int]] = []  # 開いている { を残すか、閉じたあとに残る引数の数
    pending = 0  # この先の { のうち、引数として残す数
    bracket = 0  # \sqrt[3] のような [ ] の引数の中か
    for t in tokens:
        if t == "{":
            keep = pending > 0
            stack.append((keep, pending - 1 if keep else 0))
            if keep:
                out.append(t)
            pending = 0
            continue
        if t == "}":
            if stack:
                keep, pending = stack.pop()
                if keep:
                    out.append(t)
            continue
        out.append(t)
        if bracket:
            bracket += {"[": 1, "]": -1}.get(t, 0)
        elif t == "[" and pending:
            bracket = 1
        else:
            pending = 1 if t in ("^", "_") else ARGS.get(t, 0)
    return out


def brace_scripts(tokens: list[str]) -> list[str]:
    """添字・指数の1文字の引数を {} で囲む（x^2 → x^{2}）。チームの正解の書き方に合わせる"""
    out: list[str] = []
    i = 0
    while i < len(tokens):
        out.append(tokens[i])
        if tokens[i] in ("^", "_") and i + 1 < len(tokens) and tokens[i + 1] != "{":
            out += ["{", tokens[i + 1], "}"]
            i += 2
            continue
        i += 1
    return out


def split_double_scripts(tokens: list[str]) -> list[str]:
    """同じ字に2回目の _ か ^ が付くとき（\\sum_{k=0}^{n}_{n}C_{k} のように {}_nC_k を読んだもの）、前に {} を入れる。
    そのままでは Double subscript で組めない"""
    out: list[str] = []
    seen: set[str] = set()  # 今の字にもう付いた _ ^
    depth = 0
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t in ("_", "^"):
            if t in seen:
                out += ["{", "}"]
                seen = set()
            seen.add(t)
            out.append(t)
            i += 1
            if i < len(tokens) and tokens[i] == "{":  # 添字のかっこの中身は丸ごと写す
                depth = 0
                while i < len(tokens):
                    depth += {"{": 1, "}": -1}.get(tokens[i], 0)
                    out.append(tokens[i])
                    i += 1
                    if depth == 0:
                        break
            elif i < len(tokens):
                out.append(tokens[i])
                i += 1
            continue
        if t not in ("\\limits", "\\nolimits", "'", "\\prime"):
            seen = set()
        out.append(t)
        i += 1
    return out


def align_mark(tokens: list[str]) -> list[str]:
    """最初の関係記号（{} の外）の前に & を置く。関係記号が無ければそのまま"""
    depth = 0
    for k, t in enumerate(tokens):
        depth += {"{": 1, "}": -1}.get(t, 0)
        if depth == 0 and t in RELATIONS:
            return tokens[:k] + ["&"] + tokens[k:]
    return tokens


def tidy(latex: str) -> str:
    """PaddleOCR の答え → 見た目を変えずに整えた LaTeX。複数行なら行ごとに & を置いて \\\\ でつなぐ"""
    s = _OPERATORNAME.sub(_operatorname, latex)
    s = s.replace("\\mathopen{}", "").replace("\\mathclose{}", "").replace("\\mathop{}", "")
    s = re.sub(r"\\math(?:op|open|close)\s*\{", "{", s)  # \mathop{d} → {d}（あとで {} を外す）
    s = re.sub(r"\\(?:displaystyle|textstyle|scriptstyle|nonumber|notag)\b", "", s)
    # {\cal L} → {\mathcal{L}}。外側の {} は \hat{\bf P} のように引数のこともあるので残す（引数でなければ後で外れる）
    s = _SWITCH_GROUP.sub(lambda m: f"{{\\{FONT_SWITCHES[m.group(1)]}{{{m.group(2).strip()}}}}}", s)
    s = s.strip()
    wrapper = _WRAPPER.match(s)
    array = _ARRAY.match(s)
    whole = s
    if wrapper:
        s = wrapper.group(2)
    elif array and "&" not in array.group(1) and "\\begin" not in array.group(1):
        s = array.group(1)
    if "\\begin" in s:  # 行列・連立の array などの環境が中にある：{} と \\ の意味が変わるので、上の書き換えだけにする
        return " ".join(whole.split())
    texts: list[str] = []

    def hide(match: re.Match) -> str:  # \text{...} を1つの記号に置き換えておき、最後に戻す
        text = match.group(0)
        if text.startswith("\\mathrm"):  # 数式の中の \mathrm は空白を無視する：\mathrm{I m} → \mathrm{Im}
            text = re.sub(r"\s+", "", text)
        texts.append(text)
        return f"\\paddletext{chr(ord('a') + len(texts) - 1)} "

    s = _TEXT.sub(hide, s) if len(_TEXT.findall(s)) <= 26 else s
    rows = []
    for row in re.split(r"\\\\(?:\[[^\]]*\])?", s):
        tokens = [t for t in tokenize(row) if t not in ("&", "\\hline")]
        tokens = split_double_scripts(brace_scripts(strip_groups(tokens)))
        if tokens:
            rows.append(tokens)
    if not rows:
        return ""
    out = detokenize(rows[0]) if len(rows) == 1 else " \\\\\n".join(detokenize(align_mark(r)) for r in rows)
    for k, text in enumerate(texts):
        out = re.sub(rf"\\paddletext{chr(ord('a') + k)}(?![A-Za-z])", lambda _: text, out)
    return out


def prepare(crop: Image.Image, pad: int = PAD) -> np.ndarray:
    """切り抜き → 白地に黒い文字（ダークモードは白黒を反転）、周りに白い余白を足した BGR の配列"""
    gray = crop.convert("L")
    corners = sorted(gray.getpixel((x, y)) for x in (0, gray.width - 1) for y in (0, gray.height - 1))
    if (corners[1] + corners[2]) / 2 < 128:  # 四隅が暗い → ダークモード
        gray = ImageOps.invert(gray)
    out = Image.new("L", (gray.width + 2 * pad, gray.height + 2 * pad), 255)
    out.paste(gray, (pad, pad))
    return np.ascontiguousarray(np.asarray(out.convert("RGB"))[:, :, ::-1])


# 答えの最後の句読点（前後の空白の指定ごと）
_TAIL = re.compile(r"(?:\s|\\[,;:! ]|\\q?quad|~)*([.,])(?:\s|\\[,;:! ]|\\q?quad|~)*$")
_DOTS = ("\\ldots", "\\dots", "\\cdots", ".")
# \right. の「.」は見えないかっこで、句読点ではない（消すと LaTeX として組めなくなる）
_SIZED = re.compile(r"\\(?:right|left|middle|[bB]igg?[lrm]?)\s*$")


def ink_parts(crop: Image.Image, level: int) -> list[tuple[int, int, int, int, int]]:
    """切り抜きの墨（濃さ level 未満）のつながった部品の (x, y, 幅, 高さ, 画素数)。ダークモードは白黒を反転して数える"""
    import cv2

    gray = np.asarray(crop.convert("L"))
    corners = sorted(int(gray[y, x]) for x in (0, -1) for y in (0, -1))
    if (corners[1] + corners[2]) / 2 < 128:
        gray = 255 - gray
    _, _, stats, _ = cv2.connectedComponentsWithStats((gray < level).astype(np.uint8), connectivity=8)
    return [tuple(int(v) for v in s) for s in stats[1:]]


def _unit(parts) -> float:
    """ふつうの字の高さ（部品の高さの 75% の位置。下つきの字や字のかけらより大きい字に合わせる）"""
    return float(np.percentile([p[3] for p in parts], 75))


def ends_with_glyph(crop: Image.Image) -> bool:
    """右端の部品がふつうの大きさの字＝最後に句読点は無い。
    ぼかしで点が隣の字とつながることがあるので、墨の境目 200 と 128 の両方でそうなるときだけ True"""
    unit = None
    for level in (200, 128):
        parts = ink_parts(crop, level)
        if len(parts) < 2:
            return False
        unit = unit or _unit(parts)
        _, _, w, h, _ = max(parts, key=lambda p: p[0] + p[2])
        if h < 0.8 * unit and w < 0.6 * unit:
            return False
    return True


def tail_dot(crop: Image.Image) -> str | None:
    """右端がはっきりした句点・読点なら "." "," を返す（小さく詰まった点で、真上・真下に部品が無く、
    左の 2 字ぶんの墨の上下の真ん中より下にある）。迷うときは None"""
    parts = ink_parts(crop, 200)
    if len(parts) < 2:
        return None
    unit = _unit(parts)
    last = max(parts, key=lambda p: p[0] + p[2])
    x, y, w, h, area = last
    if max(w, h) > 0.35 * unit or area < 0.6 * w * h:
        return None
    others = [p for p in parts if p is not last]
    if any(p[0] < x + w and p[0] + p[2] > x and (p[1] + p[3] <= y or p[1] >= y + h) for p in others):
        return None  # i の点など
    near = [p for p in others if x - 2 * unit <= p[0] + p[2] <= x + w]
    if not near or y + h / 2 <= (min(p[1] for p in near) + max(p[1] + p[3] for p in near)) / 2:
        return None
    return "," if h > 1.5 * w else "."


def fix_tail(latex: str, crop: Image.Image) -> str:
    """最後の句読点を画像に合わせる。PaddleOCR は切り抜きに無い「.」「,」を最後に足すことがあり、まれに落とす。
    右端がふつうの字なら消し、はっきりした点なら足す（どちらとも言えなければそのまま）"""
    if not latex:
        return latex
    tail = _TAIL.search(latex)
    if tail:
        if latex[: tail.start()].endswith(_DOTS) or _SIZED.search(latex[: tail.start()]):
            return latex
        return latex[: tail.start()] if ends_with_glyph(crop) else latex
    if latex.rstrip().endswith(_DOTS):
        return latex
    dot = tail_dot(crop)
    return latex + dot if dot else latex


def finish(raw: str, crop: Image.Image) -> str:
    """PaddleOCR の答えそのまま → 書き方を整え（tidy）、最後の句読点を画像に合わせた LaTeX"""
    return fix_tail(tidy(raw), crop)


class PaddleMath:
    """PaddleOCR の数式の認識。読み込みは重いので、最初に1回だけ作る"""

    def __init__(self, model_name: str = MODEL):
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        from paddleocr import FormulaRecognition

        self.model_name = model_name
        self.model = FormulaRecognition(model_name=model_name)

    def raw(self, crop: Image.Image) -> str:
        """PaddleOCR の答えそのまま"""
        result = next(iter(self.model.predict(prepare(crop))), None)
        return (result or {}).get("rec_formula") or ""

    def read(self, crop: Image.Image) -> str | None:
        """切り抜いた数式（ブロック1つ）→ LaTeX（$ なし）。読めなかったら None"""
        return finish(self.raw(crop), crop) or None


_model: PaddleMath | None = None


def read_math(crop: Image.Image) -> str | None:
    """オペレータから呼ぶ形（DESIGN.md「数式のモデル」）。モデルは最初に呼んだときに1回だけ読み込む"""
    global _model
    if _model is None:
        _model = PaddleMath()
    return _model.read(crop)


def main() -> None:
    parser = argparse.ArgumentParser(description="数式の画像 → LaTeX（PaddleOCR）")
    parser.add_argument("images", nargs="+")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--raw", action="store_true", help="整える前の PaddleOCR の答えも出す")
    args = parser.parse_args()
    model = PaddleMath(args.model)
    for path in args.images:
        with Image.open(path) as image:
            raw = model.raw(image)
            print(f"{path}\t{finish(raw, image)}" + (f"\t{raw}" if args.raw else ""))


if __name__ == "__main__":
    os.environ.setdefault("PYTHONWARNINGS", "ignore")
    main()
