"""
行の箱の部分の、文字の線の太さを測る。

    from operator_ai.bold_detector.stroke import load_gray, measure
    gray = load_gray("screenshot.png")
    m = measure(gray, (x0, y0, x1, y1))   # 箱は元の画像の px
    m.stroke       # 線の太さ（画素）
    m.height       # 文字の大きさ（上端からベースラインまでの画素）。大きい文字ほど線も太いので、比べるときに割る

線の太さ = 文字の面積 ÷ 縁の長さ × 2。長さ L・太さ t の線なら、面積 L×t、縁は上下で約 2L なので t になる。
image_ai（ikumi さん）の stroke_width と同じ考え方で、ここでは import せずに自分で書いている。

文字と地の向き（白地に黒字か、ダークモードか）は、箱ごとに切り抜いた部分の明るさの中央値で決める。
ページの一部だけ地の色が違う（暗いコードの枠など）場合にも合わせるため。
"""

from dataclasses import dataclass

import cv2
import numpy as np

Box = tuple[float, float, float, float]  # (x0, y0, x1, y1)、元の画像の px

PAD = 2  # 切り抜くとき、箱の外に足す余白（画素）。箱が文字にぴったりだと縁が欠けるため
MIN_CONTRAST = 40  # 切り抜いた部分の明るさの幅（0〜255）がこれ未満なら、文字が無いとみなす
MIN_INK = 20  # 文字の画素がこれ未満なら測らない（点・ごみ）
# 行の下の線（ベースライン）を探すとき、横 1 列の文字の画素の数が、一番多い列のこの割合以上なら「文字の胴」とみなす。
# g・p の下に出る部分は画素が少ないので胴に入らず、その上端がベースラインになる
CORE_FRACTION = 0.3
# 文字の大きさがこれ（画素）より小さい行は、切り抜いた部分をこの大きさまで拡大してから白黒に分ける。
# 14〜18px の字だと線が 1〜2 画素しかなく、そのまま白黒にすると太字との差がつぶれる（W3 と W6 で比 1.05 しか出なかった）。
# 拡大すると、縁のぼかし（アンチエイリアス）の濃さが太さに反映される
UPSCALE_TO = 48
MAX_UPSCALE = 6.0


@dataclass
class Stroke:
    stroke: float  # 線の太さ（画素）
    ink_height: int  # 文字のある行の上端から下端まで（画素）
    ink: int  # 文字の画素の数
    height: float = 0.0  # 文字の上端からベースラインまで（画素）。g・p の下に出る部分を含めない文字の大きさ

    @property
    def relative(self) -> float:
        """線の太さ ÷ 文字の大きさ（height）。文字の大きさが違う行どうしを比べるときに使う"""
        return self.stroke / self.height if self.height else 0.0


def load_gray(image_path: str) -> np.ndarray:
    data = np.fromfile(image_path, dtype=np.uint8)  # 日本語のパスでも読めるように
    gray = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"画像を読めません: {image_path}")
    return gray


def crop(gray: np.ndarray, box: Box, pad: int = PAD) -> np.ndarray:
    h, w = gray.shape
    x0, y0, x1, y1 = box
    return gray[max(0, int(y0) - pad): min(h, int(np.ceil(y1)) + pad),
                max(0, int(x0) - pad): min(w, int(np.ceil(x1)) + pad)]  # fmt: skip


def to_ink(part: np.ndarray) -> np.ndarray | None:
    """切り抜いた部分 → 文字の画素が True の配列。文字が無ければ None"""
    if part.size == 0 or int(part.max()) - int(part.min()) < MIN_CONTRAST:
        return None
    text_dark = part if np.median(part) >= 128 else 255 - part  # 地が暗ければ反転して、白地に黒字にそろえる
    _, binary = cv2.threshold(text_dark, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return binary > 0


def stroke_width(ink: np.ndarray) -> float:
    """文字の面積 ÷ 縁の長さ × 2。縁 = 上下左右のどれかが文字でない、文字の画素"""
    inner = ink.copy()
    inner[1:] &= ink[:-1]
    inner[:-1] &= ink[1:]
    inner[:, 1:] &= ink[:, :-1]
    inner[:, :-1] &= ink[:, 1:]
    edge = int((ink & ~inner).sum())
    return 2 * float(ink.sum()) / max(1, edge)


def core_height(ink: np.ndarray) -> int:
    """文字の上端からベースラインまで（画素）"""
    per_row = ink.sum(axis=1)
    rows = np.flatnonzero(per_row)
    core = np.flatnonzero(per_row >= CORE_FRACTION * per_row.max())
    return int(core[-1] - rows[0] + 1)


def measure(gray: np.ndarray, box: Box) -> Stroke | None:
    """箱の部分の線の太さ。文字が無い・少なすぎるときは None。小さい字は拡大してから測り、元の画素に直して返す"""
    part = crop(gray, box)
    ink = to_ink(part)
    if ink is None or int(ink.sum()) < MIN_INK:
        return None
    rows = np.flatnonzero(ink.any(axis=1))
    ink_height = int(rows[-1] - rows[0] + 1)

    scale = min(MAX_UPSCALE, UPSCALE_TO / max(1, core_height(ink)))
    if scale > 1:
        big = to_ink(cv2.resize(part, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC))
        if big is not None:
            return Stroke(stroke=stroke_width(big) / scale, ink_height=ink_height, ink=int(ink.sum()),
                          height=core_height(big) / scale)  # fmt: skip
    return Stroke(stroke=stroke_width(ink), ink_height=ink_height, ink=int(ink.sum()), height=float(core_height(ink)))
