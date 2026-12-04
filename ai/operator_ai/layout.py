"""
レイアウト解析（ルール）。tesseract:up2 の段落・行と、画像の罫線から、ブロック（pipeline.Block）を作る。

  画像 ─▶ tesseract:up2 で読む（段落・行の箱）─┐
       └▶ 罫線を見つける（横線・縦線）────────┴▶ 表・図・枠付きコードの範囲 ＋ 残りの段落 ─▶ list[Block]（読み順）

- up2 は段落と行の箱をよく当てる（val で miou 0.815）が、図（枠だけで文字が無い）は1つも見つけられず、
  表は細かい段落に割れる。そこで罫線を手がかりに、表・図・枠付きのコードの範囲を足し、その中の行を吸い込む
- 罫線の決めごと（image_dataset の LaTeX と同じ形を想定）
    枠（四辺）＋ 中に線がある            → 表（kind="table"、route="table"）
    枠だけ ＋ 中に文字がある              → コード（kind="text"、route="code"。lstlisting の frame=single）
    枠だけ ＋ 中に文字が無い              → 図（kind="figure"、route="figure"。\\fbox）
    左右の端がそろった横線が2本以上 ＋ 間に文字 → 表（\\hline・booktabs）。
        ただし線の端のすぐ外まで文字が続くなら表ではない（分数の線どうしの間を通る本文）。
        線と線の間にコードがあれば、そこだけを上下の線ごとコード（frame=lines のコードが並んだもの）。
        線の左端の外にはみ出すのが細い列（行番号）だけで、間がコードなら、外の墨があってもつなぐ
    黒く塗りつぶした四角（白い地に貼ったターミナルの画像など）→ 図。中の線は罫線とみなさない
    見つけた表の見直し（refine）：灰色の地・色の付いたところが広い → 図（グラフ）、中身がコード → コード、
        1〜2行ぶんの高さで中身が数式 → 表にしない（行列のかっこ・「[ ]」の縦線でできた格子）
- route はここでは仮。数式・枠の無いコードを見分けるのは ② オペレータ

ブロックの文字（lines）は up2 のもの。① が別の OCR を選んだときは attach_lines で入れ替える。

使い方（ai/ で）:
    python -m operator_ai.layout 画像.png                     # 1枚を解析してブロックを表示（up2 で読む。数秒）
    python -m operator_ai.layout 画像.png --draw out.png      # ブロックを画像に描く（赤：文字、青：表、緑：図、橙：コード）
    python -m operator_ai.layout --eval val                   # val を採点（up2 の結果は score_all の保存を使う）
    python -m operator_ai.layout --eval val --limit 50

コードから使うとき:
    from operator_ai.layout import analyze_image
    blocks = analyze_image("画像.png")    # -> list[Block]（読み順）
"""

import argparse
import re
import statistics
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from common.ir import Bbox, Element, IRDocument, Page
from operator_ai.pipeline import Block, Line

LAYOUT_OCR = ("tesseract", "up2")  # レイアウト解析に使う OCR（固定。DESIGN.md）

# 罫線で囲んだ範囲がコードかを見るときに、route.py の CODE_PATTERN に足す書き方（本物のレポートの OCaml・Java）
EXTRA_CODE = re.compile(
    r"(\blet\b|\bthen\b|\belse\b|\bmatch\b.*\bwith\b|\bfun\b|->|:=|\bnew\b|\bpublic\b|\bprivate\b|\bstatic\b"
    r"|\bdouble\b|\bString\b|//)"
)

# 罫線とみなす長さの最小。横線はページの幅に対する割合か、文字の行の高さの何倍か（長いほう）。縦線も同じ
MIN_HLINE = 0.04
MIN_VLINE = 0.015
MIN_HLINE_TEXT = 3.0
MIN_VLINE_TEXT = 2.5
# 罫線の太さの最大（ページの高さ・幅に対する割合）。これより太いものは塗りつぶし（ビューアの背景など）とみなす
MAX_THICKNESS = 0.006
# 枠の辺とみなす、辺からの距離（ページの短い辺に対する割合）と、辺の長さに対する線の長さの割合
EDGE_TOLERANCE = 0.008
EDGE_COVERAGE = 0.8
# 横線だけの表：左右の端のずれの最大（ページの幅に対する割合）と、線と線の間の最大（ページの高さに対する割合）
HLINE_ALIGN = 0.02
HLINE_MAX_GAP = 0.8
# 線と線の間に「文字がある」とみなす、墨の割合の最小
MIN_INK_BETWEEN = 0.01
# 二値化：まわりの明るさの平均より、これだけ暗ければ墨
INK_CONTRAST = 12
# ページ全体を囲む枠（ビューアのページの縁）は無視する。ページの面積に対する割合
MAX_REGION_AREA = 0.6
# 横線だけの表：線と線の間で、線の左右の端のすぐ外（文字の行の高さのこの倍の幅）の墨の割合がこれ以上なら表ではない。
# 本物のスクショで、左右の端がそろった分数の線どうしをつなぎ、間の本文ごと表にしていたため。
# OCR の行の箱がはみ出すかで見ると、表の行と隣の段の本文を Tesseract が1行につなげたとき、本物の表まで外してしまう
HLINE_OUTSIDE_STRIP = 0.5
HLINE_OUTSIDE_INK = 0.03
HLINE_OUTSIDE_LINE_INK = 0.05  # 線の端をまたぐ OCR の行1つについて、すぐ外の墨の割合がこれ以上なら、本文が通っている
# 罫線で挟んだコードの行番号：線の左端から行の高さのこの倍の幅に収まり、その外（さらにこの倍まで）がほぼ白なら行番号の列。
# 本物のスクショで、行番号が罫線の左端より外に出ているコードを、上の「線の端の外の墨」で切っていたため
LINE_NUMBER_WIDTH = 1.5
LINE_NUMBER_FAR_INK = 0.005
# 表のうち、中が灰色で塗られたところ（白でも墨でもない）がこの割合以上なら図（目盛りの線が入ったグラフ）
CHART_MIN_GRAY = 0.35
CHART_BELOW_PAGE = 20  # 灰色とみなすのは、ページの地よりこれだけ暗いところ（0〜255）
# 同じく、色の付いた画素（彩度がこれ以上）がこの割合以上なら図（円グラフなど）
CHART_COLOR_SATURATION = 80
CHART_MIN_COLOR = 0.15
# 表の高さがこれ（文字の行の高さの何倍か）未満で、中身が数式らしければ表にしない
SMALL_TABLE_LINES = 2.5
# 黒く塗りつぶした四角（ターミナルのスクショなど）を図にする。暗いとみなす明るさの最大（0〜255）、
# 四角の中の暗い画素の割合の最小、大きさの最小（文字の行の高さの何倍か）。
# 白い地に貼った黒い画像は、縁と白い文字の画が罫線に見え、細切れの表になっていた
DARK_MAX_GRAY = 90
DARK_MIN_FILL = 0.6
DARK_MIN_WIDTH = 4.0
DARK_MIN_HEIGHT = 2.0
DARK_FALLBACK_LINE = 0.02  # OCR の行が無いときに使う行の高さ（ページの高さに対する割合）


@dataclass
class Segment:
    """罫線1本（px）"""

    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def horizontal(self) -> bool:
        return (self.x1 - self.x0) >= (self.y1 - self.y0)


@dataclass
class Region:
    """罫線から見つけた範囲（px）"""

    bbox: tuple[float, float, float, float]
    kind: str  # "table" / "figure" / "code"


# ---------------------------------------------------------------------------
# 罫線
# ---------------------------------------------------------------------------

def ink_mask(image: np.ndarray) -> np.ndarray:
    """文字・線のところが True。暗い画面（ダークモード）なら白黒を反転してから、まわりの明るさと比べて二値化する
    （ページ全体で1つのしきい値にすると、ビューアの暗い背景に引っぱられて、薄い罫線が消える）"""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    if np.median(gray) < 128:
        gray = 255 - gray
    block = max(15, (min(gray.shape) // 40) | 1)
    return cv2.adaptiveThreshold(gray, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, block, INK_CONTRAST) > 0


def find_segments(ink: np.ndarray, line_height: float = 0.0) -> list[Segment]:
    """長くて細い横線・縦線。line_height（文字の行の高さ、px）があれば、文字の画を線と間違えないよう長さの下限に使う"""
    height, width = ink.shape
    mask = ink.astype(np.uint8)
    segments = []
    for horizontal in (True, False):
        by_page = (MIN_HLINE * width) if horizontal else (MIN_VLINE * height)
        by_text = line_height * (MIN_HLINE_TEXT if horizontal else MIN_VLINE_TEXT)
        length = max(8, int(max(by_page, by_text)))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (length, 1) if horizontal else (1, length))
        lines = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        n, _, stats, _ = cv2.connectedComponentsWithStats(lines, connectivity=8)
        max_thick = max(3, int(MAX_THICKNESS * (height if horizontal else width)))
        for x, y, w, h, _ in stats[1:n]:
            if (h if horizontal else w) <= max_thick:
                segments.append(Segment(int(x), int(y), int(x + w), int(y + h)))
    return segments


def find_dark_regions(image: np.ndarray, line_height: float) -> list[tuple[float, float, float, float]]:
    """白い地に貼った、黒く塗りつぶした四角（ターミナルのスクショなど）の範囲（px）。
    ページ全体が暗い（ダークモード）ときと、画像の端に触れるもの（ビューアの背景）は除く"""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    height, width = gray.shape
    if np.median(gray) < 128:
        return []
    if line_height <= 0:
        line_height = DARK_FALLBACK_LINE * height  # OCR が1行も読めなかったページ
    dark = (gray <= DARK_MAX_GRAY).astype(np.uint8)
    size = max(3, int(line_height / 3)) | 1  # 奇数（偶数だと閉じた後の箱が 1px ずれる）
    closed = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))  # 白い文字の穴を埋める
    n, _, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    out = []
    for x, y, w, h, _ in stats[1:n]:
        if w < DARK_MIN_WIDTH * line_height or h < DARK_MIN_HEIGHT * line_height:
            continue
        if x <= 0 or y <= 0 or x + w >= width or y + h >= height or w * h > MAX_REGION_AREA * width * height:
            continue
        if dark[y:y + h, x:x + w].mean() < DARK_MIN_FILL:
            continue  # 太い字のかたまりなど
        out.append((float(x), float(y), float(x + w), float(y + h)))
    return out


def gray_fill(image: np.ndarray, box: tuple[float, float, float, float]) -> float:
    """範囲の中で、灰色に塗られた画素（ページの地より暗く、墨ほど暗くない）の割合。グラフの描画域の地を見つける"""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    if np.median(gray) < 128:
        return 0.0  # ダークモードは見ない
    page = float(np.median(gray))  # ページの地の明るさ（地が灰色・セピアの画像では、地そのものを数えない）
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    area = gray[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
    return float(((area >= 150) & (area <= page - CHART_BELOW_PAGE)).mean()) if area.size else 0.0


def looks_like_code(texts: list[str]) -> bool:
    """罫線で囲んだ範囲の行の文字がコードらしいか。route.py と同じく日本語が少なく、コードらしい行が半分以上。
    コードらしい行は、route.py の CODE_PATTERN に、本物のレポートにあった OCaml・Java の書き方（EXTRA_CODE）を足して数える
    （罫線の中だけで使う。罫線の無い文字のブロックの判定は route.py のまま）"""
    from operator_ai.route import CODE_MIN_LINES, CODE_PATTERN, MAX_JAPANESE, features

    lines = [t.strip() for t in texts if t.strip()]
    if not lines:
        return False
    f = features(Block(bbox=(0.0, 0.0, 0.0, 0.0), kind="text", route="text",
                       lines=[Line(t, (0.0, 0.0, 0.0, 0.0)) for t in lines]))
    code = sum(bool(CODE_PATTERN.search(t) or EXTRA_CODE.search(t)) for t in lines) / len(lines)
    return f["japanese"] < MAX_JAPANESE and code >= CODE_MIN_LINES


def chart_like(image: np.ndarray, box: tuple[float, float, float, float]) -> bool:
    """罫線から見つけた範囲が、表ではなくグラフか：描画域が灰色に塗られている（目盛りの線のグラフ）か、
    色の付いたところが広い（円グラフなど）"""
    if gray_fill(image, box) >= CHART_MIN_GRAY:
        return True
    if image.ndim != 3:
        return False
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    area = image[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
    if not area.size:
        return False
    hsv = cv2.cvtColor(np.ascontiguousarray(area), cv2.COLOR_RGB2HSV)
    return float(((hsv[..., 1] >= CHART_COLOR_SATURATION) & (hsv[..., 2] >= 60)).mean()) >= CHART_MIN_COLOR


def _near(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol


def _inside(point: tuple[float, float], box: tuple[float, float, float, float]) -> bool:
    x, y = point
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def _center(box: tuple[float, float, float, float]) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def _ink_ratio(ink: np.ndarray, box: tuple[float, float, float, float]) -> float:
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    area = ink[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
    return float(area.mean()) if area.size else 0.0


def find_regions(segments: list[Segment], line_boxes: list[tuple[float, float, float, float]],
                 ink: np.ndarray, line_texts: list[str] | None = None) -> list[Region]:
    """罫線から表・図・枠付きコードの範囲を見つける。line_boxes は OCR の行の箱（px）、ink は ink_mask、
    line_texts は line_boxes と同じ順の行の文字（上下の罫線で挟んだコードを見分けるのに使う。無ければ見分けない）"""
    height, width = ink.shape
    tol = max(3.0, EDGE_TOLERANCE * min(width, height))
    used: set[int] = set()
    regions: list[Region] = []

    # 1. つながった罫線のまとまり（枠・格子）
    mask = np.zeros((height, width), np.uint8)
    for s in segments:
        cv2.rectangle(mask, (s.x0, s.y0), (s.x1 - 1, s.y1 - 1), 1, thickness=-1)
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    for k in range(1, n):
        members = [i for i, s in enumerate(segments) if labels[(s.y0 + s.y1) // 2, (s.x0 + s.x1) // 2] == k]
        hs = [segments[i] for i in members if segments[i].horizontal]
        vs = [segments[i] for i in members if not segments[i].horizontal]
        if not hs or not vs:
            continue
        x0 = min(s.x0 for s in members_of(segments, members))
        y0 = min(s.y0 for s in members_of(segments, members))
        x1 = max(s.x1 for s in members_of(segments, members))
        y1 = max(s.y1 for s in members_of(segments, members))
        if (x1 - x0) * (y1 - y0) > MAX_REGION_AREA * width * height:
            continue  # ページの縁
        w, h = x1 - x0, y1 - y0
        top = any(_near(s.y0, y0, tol) and (s.x1 - s.x0) >= EDGE_COVERAGE * w for s in hs)
        bottom = any(_near(s.y1, y1, tol) and (s.x1 - s.x0) >= EDGE_COVERAGE * w for s in hs)
        left = any(_near(s.x0, x0, tol) and (s.y1 - s.y0) >= EDGE_COVERAGE * h for s in vs)
        right = any(_near(s.x1, x1, tol) and (s.y1 - s.y0) >= EDGE_COVERAGE * h for s in vs)
        inner_h = [s for s in hs if not (_near(s.y0, y0, tol) or _near(s.y1, y1, tol))]
        inner_v = [s for s in vs if not (_near(s.x0, x0, tol) or _near(s.x1, x1, tol))]
        box = (float(x0), float(y0), float(x1), float(y1))
        # 中に文字があるか。OCR が読めなかった文字（表のセルなど）もあるので、枠の内側の墨でも見る
        inner = (x0 + tol, y0 + tol, x1 - tol, y1 - tol)
        has_text = any(_inside(_center(b), box) for b in line_boxes) or _ink_ratio(ink, inner) >= MIN_INK_BETWEEN
        if (inner_h or inner_v) and len(hs) >= 2 and has_text:
            kind = "table"
        elif not has_text and len(hs) >= 2:
            kind = "figure"  # 中に何も無い枠（ページの端で1辺が切れていても）
        elif top and bottom and left and right:
            kind = "code"
        elif len(hs) >= 2:
            kind = "table"  # 縦線が一部だけの表
        else:
            continue
        regions.append(Region(box, kind))
        used.update(members)

    # 2. 横線だけの表：左右の端がそろった横線を上から順につなぐ。線と線の間に文字が無ければ切る
    line_height = statistics.median(b[3] - b[1] for b in line_boxes) if line_boxes else DARK_FALLBACK_LINE * height
    strip = max(3, int(HLINE_OUTSIDE_STRIP * line_height))
    rest = sorted((s for i, s in enumerate(segments) if i not in used and s.horizontal), key=lambda s: s.y0)
    rest = [s for s in rest if not any(_inside(_center((s.x0, s.y0, s.x1, s.y1)), r.bbox) for r in regions)]
    taken = [False] * len(rest)
    for i, first in enumerate(rest):
        if taken[i]:
            continue
        chain = [first]
        numbered = False
        for j in range(i + 1, len(rest)):
            s, last = rest[j], chain[-1]
            if taken[j] or not (_near(s.x0, first.x0, HLINE_ALIGN * width) and _near(s.x1, first.x1, HLINE_ALIGN * width)):
                continue
            if s.y0 - last.y1 > HLINE_MAX_GAP * height:
                break
            between = (first.x0, last.y1 + 2, first.x1, s.y0 - 2)
            if not any(_inside(_center(b), between) for b in line_boxes) and _ink_ratio(ink, between) < MIN_INK_BETWEEN:
                break
            if _ink_outside(ink, line_boxes, first.x0, first.x1, last.y1, s.y0, strip):
                gap = [t for b, t in zip(line_boxes, line_texts or []) if _inside(_center(b), between)]
                if not (_line_numbers_left(ink, first.x0, first.x1, last.y1, s.y0, line_height, strip)
                        and looks_like_code(gap)):
                    break  # 線の端のすぐ外にも墨が続く（分数の線どうしの間を通る本文）
                numbered = True  # 外に出ているのは行番号だけ
            chain.append(s)
            taken[j] = True
        if len(chain) >= 2:
            taken[i] = True
            x0, x1 = float(min(s.x0 for s in chain)), float(max(s.x1 for s in chain))
            # 線と線の間ごとに中身を見る。コードの間があれば、罫線で挟んだコード（lstlisting の frame=lines。
            # 行番号付きなど）が並んだもの：コードの間だけを、その上下の線ごとコードにする（間の見出しなどは文字のまま）
            codes = [k for k in range(len(chain) - 1)
                     if looks_like_code([t for b, t in zip(line_boxes, line_texts or [])
                                         if _inside(_center(b), (x0, chain[k].y1, x1, chain[k + 1].y0))])]
            if codes:
                left = max(0.0, x0 - LINE_NUMBER_WIDTH * line_height) if numbered else x0  # 行番号の列も入れる
                regions += [Region((left, float(chain[k].y0), x1, float(chain[k + 1].y1)), "code") for k in codes]
            else:
                regions.append(Region((x0, float(chain[0].y0), x1, float(chain[-1].y1)), "table"))
    return regions


def _ink_outside(ink: np.ndarray, line_boxes: list[tuple[float, float, float, float]], x0: float, x1: float,
                 y0: float, y1: float, strip: int) -> bool:
    """y0〜y1 の間で、線の左右の端のすぐ外（幅 strip）に墨が続くか。表なら隣の文字との間にすき間があるが、
    分数の線どうしの間を通る本文は、線の端をまたいで続く。間全体の墨と、線の端をまたぐ OCR の行ごとの墨の両方で見る
    （間に空白が多いと、間全体では薄くなるため）"""
    if max(_ink_ratio(ink, (x0 - strip, y0 + 2, x0 - 2, y1 - 2)),
           _ink_ratio(ink, (x1 + 2, y0 + 2, x1 + strip, y1 - 2))) >= HLINE_OUTSIDE_INK:
        return True
    for b in line_boxes:
        if not (y0 < (b[1] + b[3]) / 2 < y1 and b[2] > x0 and b[0] < x1):
            continue
        if b[2] > x1 + 2 and _ink_ratio(ink, (x1 + 2, b[1], x1 + strip, b[3])) >= HLINE_OUTSIDE_LINE_INK:
            return True
        if b[0] < x0 - 2 and _ink_ratio(ink, (x0 - strip, b[1], x0 - 2, b[3])) >= HLINE_OUTSIDE_LINE_INK:
            return True
    return False


def _line_numbers_left(ink: np.ndarray, x0: float, x1: float, y0: float, y1: float, line_height: float,
                       strip: int) -> bool:
    """y0〜y1 の間で、線の外の墨が左端のすぐ外の細い列（行番号）だけか。右端の外は白く、
    左端から行の高さの LINE_NUMBER_WIDTH 倍の幅に墨があり、その外（さらに同じ幅）はほぼ白"""
    width = LINE_NUMBER_WIDTH * line_height
    if x0 - width < 0:
        return False
    if _ink_ratio(ink, (x1 + 2, y0 + 2, x1 + strip, y1 - 2)) >= HLINE_OUTSIDE_INK:
        return False
    near = _ink_ratio(ink, (x0 - width, y0 + 2, x0 - 2, y1 - 2))
    far = _ink_ratio(ink, (x0 - 2 * width, y0 + 2, x0 - width, y1 - 2))
    return near > 0 and far < LINE_NUMBER_FAR_INK


def members_of(segments: list[Segment], members: list[int]) -> list[Segment]:
    return [segments[i] for i in members]


# ---------------------------------------------------------------------------
# ブロックにする
# ---------------------------------------------------------------------------

def _px(bbox: Bbox, width: float, height: float) -> tuple[float, float, float, float]:
    return bbox[0] * width, bbox[1] * height, bbox[2] * width, bbox[3] * height


def _norm(box: tuple[float, float, float, float], width: float, height: float) -> Bbox:
    def clamp(v: float) -> float:
        return round(min(1.0, max(0.0, v)), 5)
    return clamp(box[0] / width), clamp(box[1] / height), clamp(box[2] / width), clamp(box[3] / height)


def _union(boxes: list[Bbox]) -> Bbox:
    return min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)


def _area(b: Bbox) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def ocr_lines(page: Page) -> list[Line]:
    """行単位の IR（score_all の .lines.ir.json）を Line の並びにする。空の行は除く"""
    return [Line(el.text or "", el.bbox, el.confidence) for el in page.elements if (el.text or "").strip()]


def paragraph_of(line: Line, paragraphs: list[Bbox]) -> int | None:
    """行の真ん中を含む段落のうち、一番小さいもの"""
    point = _center(line.bbox)
    inside = [i for i, p in enumerate(paragraphs) if _inside(point, p)]
    return min(inside, key=lambda i: _area(paragraphs[i])) if inside else None


def refine(region: Region, image: np.ndarray, line_boxes: list[tuple[float, float, float, float]], texts: list[str],
           line_height: float) -> Region | None:
    """罫線から見つけた表を見直す：グラフなら図、中身がコードならコード、
    1〜2行ぶんの高さで中身が数式らしければ表にしない（None。行列のかっこ・分数の線・「[ ]」の縦線でできた格子）"""
    if region.kind != "table":
        return region
    if chart_like(image, region.bbox):
        return Region(region.bbox, "figure")
    inside = [t for b, t in zip(line_boxes, texts) if _inside(_center(b), region.bbox)]
    if looks_like_code(inside):
        return Region(region.bbox, "code")
    if line_height > 0 and region.bbox[3] - region.bbox[1] < SMALL_TABLE_LINES * line_height and looks_like_math(inside):
        return None
    return region


def looks_like_math(texts: list[str]) -> bool:
    """行の文字が数式らしいか（日本語が少なく、記号が多いか OCR の自信度が低い文字の並び）。数字だけの行は数式にしない"""
    from operator_ai.route import MATH_MIN_SYMBOLS, MAX_JAPANESE, NUMBER, features

    lines = [t for t in texts if t.strip()]
    if not lines:
        return True  # 墨はあるが OCR が読めなかった（数式でよくある）
    f = features(Block(bbox=(0.0, 0.0, 0.0, 0.0), kind="text", route="text",
                       lines=[Line(t, (0.0, 0.0, 0.0, 0.0)) for t in lines]))
    return f["japanese"] < MAX_JAPANESE and f["symbols"] >= MATH_MIN_SYMBOLS and not NUMBER.match(f["text"])


def analyze(image: np.ndarray, paragraphs: Page, lines: Page) -> list[Block]:
    """画像と up2 の段落・行（どちらも IR の Page）からブロックを作る。返すのは読み順"""
    height, width = image.shape[:2]
    all_lines = ocr_lines(lines)
    para_boxes = [el.bbox for el in paragraphs.elements]
    line_boxes = [_px(ln.bbox, width, height) for ln in all_lines]
    line_height = statistics.median(b[3] - b[1] for b in line_boxes) if line_boxes else 0.0
    ink = ink_mask(image)
    # 黒く塗りつぶした四角は先に図にし、その中の線は罫線とみなさない
    dark = [Region(box, "figure") for box in find_dark_regions(image, line_height)]
    segments = [s for s in find_segments(ink, line_height)
                if not any(_inside(_center((s.x0, s.y0, s.x1, s.y1)), r.bbox) for r in dark)]
    regions = dark + find_regions(segments, line_boxes, ink, [ln.text for ln in all_lines])
    regions = [refine(r, image, line_boxes, [ln.text for ln in all_lines], line_height) for r in regions]
    regions = [r for r in regions if r is not None]

    # 範囲の中の行は範囲に吸い込む。残りの行は段落ごとにまとめる
    absorbed: dict[int, list[Line]] = {k: [] for k in range(len(regions))}
    by_para: dict[int, list[Line]] = {}
    orphans: list[Line] = []
    for ln in all_lines:
        point = _center(_px(ln.bbox, width, height))
        hit = next((k for k, r in enumerate(regions) if _inside(point, r.bbox)), None)
        if hit is not None:
            absorbed[hit].append(ln)
            continue
        p = paragraph_of(ln, para_boxes)
        if p is None:
            orphans.append(ln)
        else:
            by_para.setdefault(p, []).append(ln)

    text_blocks = [Block(bbox=_union([ln.bbox for ln in group]), kind="text", route="text", lines=sort_lines(group))
                   for _, group in sorted(by_para.items())]
    text_blocks += [Block(bbox=ln.bbox, kind="text", route="text", lines=[ln]) for ln in orphans]

    region_blocks = []
    for k, r in enumerate(regions):
        box = _norm(r.bbox, width, height)
        inside = sort_lines(absorbed[k])
        if r.kind == "figure":
            region_blocks.append(Block(bbox=box, kind="figure", route="figure"))
        elif r.kind == "table":
            region_blocks.append(Block(bbox=_union([box, *[ln.bbox for ln in inside]]), kind="table", route="table",
                                       lines=inside or None))
        else:
            region_blocks.append(Block(bbox=box, kind="text", route="code", lines=inside))
    return reading_order(text_blocks, region_blocks)


def sort_lines(lines: list[Line]) -> list[Line]:
    """上から順（同じ高さなら左から）"""
    if not lines:
        return []
    tol = statistics.median(ln.bbox[3] - ln.bbox[1] for ln in lines) / 2
    return sorted(lines, key=lambda ln: (round(_center(ln.bbox)[1] / max(tol, 1e-6)), ln.bbox[0]))


def _overlaps_x(a: Block, b: Block) -> bool:
    return min(a.bbox[2], b.bbox[2]) > max(a.bbox[0], b.bbox[0])


def reading_order(text_blocks: list[Block], region_blocks: list[Block]) -> list[Block]:
    """文字のブロックは up2 の順のまま。表・図・コードは、真上にある（横に重なる）ブロックのうち順番が一番後ろのものの
    すぐ後に入れる（表の上のキャプションの後など）。真上に何も無ければ、真下にある最初のブロックの前に入れる"""
    order = list(text_blocks)
    for rb in sorted(region_blocks, key=lambda b: b.bbox[1]):
        above = [i for i, b in enumerate(order) if b.bbox[3] <= rb.bbox[1] + 0.005 and _overlaps_x(b, rb)]
        if above:
            at = max(above) + 1
        else:
            at = next((i for i, b in enumerate(order) if b.bbox[1] >= rb.bbox[1] and _overlaps_x(b, rb)), len(order))
        order.insert(at, rb)
    return order


def load_rgb(image_path: str) -> np.ndarray:
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(image_path)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def analyze_image(image_path: str) -> list[Block]:
    """画像1枚を up2 で読み、ブロックにする（入口）"""
    from operator_ai.score_all import run_tesseract

    ocr = run_tesseract(LAYOUT_OCR[1], str(image_path))
    return analyze(load_rgb(image_path), ocr.paragraphs.pages[0], ocr.lines.pages[0])


ROUTE_COLORS = {"text": (220, 0, 0), "table": (0, 90, 230), "figure": (0, 170, 0), "code": (240, 140, 0), "math": (160, 0, 200)}


def draw(image: np.ndarray, blocks: list[Block]) -> np.ndarray:
    """ブロックの箱と読み順の番号を描いた画像（RGB）"""
    out = image.copy()
    height, width = out.shape[:2]
    for n, b in enumerate(blocks, 1):
        x0, y0, x1, y1 = (int(v) for v in _px(b.bbox, width, height))
        color = ROUTE_COLORS.get(b.route, (0, 0, 0))
        cv2.rectangle(out, (x0, y0), (x1, y1), color, 2)
        cv2.putText(out, f"{n} {b.route}", (x0, max(10, y0 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    return out


# ① の OCR の行を入れるブロックを決めるとき、行の真ん中が入らなくても、行の面積のこの割合以上が重なればそのブロックに入れる
ATTACH_MIN_OVERLAP = 0.5
# どのブロックにも入らない行をまとめて段落にするときの、上下の隙間の最大（行の高さに対する割合）
EXTRA_MAX_GAP = 1.0


def _overlap_area(a: Bbox, b: Bbox) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def group_lines(lines: list[Line]) -> list[Block]:
    """どのブロックにも入らなかった行を、上下に近く横に重なるものどうし段落（text のブロック）にまとめる"""
    if not lines:
        return []
    height = statistics.median(ln.bbox[3] - ln.bbox[1] for ln in lines)
    groups: list[list[Line]] = []
    for ln in sorted(lines, key=lambda l: (l.bbox[1], l.bbox[0])):
        for g in groups:
            last = g[-1]
            close = 0 <= ln.bbox[1] - last.bbox[3] <= EXTRA_MAX_GAP * height or _center(ln.bbox)[1] <= last.bbox[3]
            if close and min(ln.bbox[2], last.bbox[2]) > max(ln.bbox[0], last.bbox[0]):
                g.append(ln)
                break
        else:
            groups.append([ln])
    return [Block(bbox=_union([ln.bbox for ln in g]), kind="text", route="text", lines=sort_lines(g)) for g in groups]


def attach_lines(blocks: list[Block], lines: list[Line]) -> list[Block]:
    """① が選んだ OCR の行で、text・code・表・数式のブロックの lines を入れ替える（① が up2 なら呼ばなくてよい）。
    行の真ん中が入るブロック（無ければ、行の半分以上が重なるブロック）に入れる。
    どこにも入らない行は、近いものどうし段落にまとめ、読み順の中に入れる（真上のブロックの後）"""
    targets = [i for i, b in enumerate(blocks) if b.route != "figure"]
    new_lines: dict[int, list[Line]] = {i: [] for i in targets}
    extra = []
    for ln in lines:
        point = _center(ln.bbox)
        hit = [i for i in targets if _inside(point, blocks[i].bbox)]
        if hit:
            new_lines[min(hit, key=lambda i: _area(blocks[i].bbox))].append(ln)
            continue
        share = {i: _overlap_area(ln.bbox, blocks[i].bbox) / max(_area(ln.bbox), 1e-9) for i in targets}
        best = max(share, key=share.get, default=None)
        if best is not None and share[best] >= ATTACH_MIN_OVERLAP:
            new_lines[best].append(ln)
        else:
            extra.append(ln)
    out = []
    for i, b in enumerate(blocks):
        if i in new_lines:
            b = Block(bbox=b.bbox, kind=b.kind, route=b.route, label=b.label, lines=sort_lines(new_lines[i]))
            if b.route in ("text", "code") and not b.lines:
                continue  # ① の OCR では文字が無かった（数式は墨から見つけたものもあるので、文字が無くても残す）
        out.append(b)
    return reading_order(out, group_lines(extra))


def to_page(blocks: list[Block], width: int, height: int) -> Page:
    """採点用に IR の Page にする（label は付けない。文字は行を "\\n" でつなぐ）"""
    elements = [Element(kind=b.kind, bbox=b.bbox, text=b.text if b.kind == "text" else None) for b in blocks]
    return Page(page=1, width=width, height=height, unit="px", elements=elements)


# ---------------------------------------------------------------------------
# 採点（val など）
# ---------------------------------------------------------------------------

def evaluate(dataset: str, limit: int | None = None) -> dict:
    """image_dataset/data/<dataset> の正解と、保存した up2 の結果で、段落の切り方を up2 そのままと比べる"""
    from common.ir import load_ir
    from evaluation.metrics import Counts, count_document, match, summarize

    root = Path("image_dataset/data") / dataset
    cache = Path("operator_ai/data") / dataset / "ocr" / LAYOUT_OCR[0] / LAYOUT_OCR[1]
    truths = sorted((root / "truth").glob("*.ir.json"))[:limit]
    base, ours = Counts(), Counts()
    kinds = {"table": [0, 0, 0], "figure": [0, 0, 0], "code": [0, 0, 0]}  # [正解の数, 種類も当たった数, 予測の数]
    for path in truths:
        case = path.name.removesuffix(".ir.json")
        truth = load_ir(str(path))
        para, lines = load_ir(str(cache / f"{case}.ir.json")), load_ir(str(cache / f"{case}.lines.ir.json"))
        image_path = next(root.glob(f"images/{case}.*"))
        image = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)
        blocks = analyze(image, para.pages[0], lines.pages[0])
        gt = truth.pages[0]
        pred = IRDocument(source=case, extractor="layout", pages=[to_page(blocks, gt.width, gt.height)])
        count_document(para, truth, base)
        count_document(pred, truth, ours)
        pairs = dict((j, i) for i, j in match([b.bbox for b in blocks], [el.bbox for el in gt.elements]))
        for b in blocks:
            key = "code" if b.route == "code" else b.kind
            if key in kinds:
                kinds[key][2] += 1
        for j, el in enumerate(gt.elements):
            key = el.label if el.label in kinds else None
            if key is None:
                continue
            kinds[key][0] += 1
            i = pairs.get(j)
            if i is not None and ("code" if blocks[i].route == "code" else blocks[i].kind) == key:
                kinds[key][1] += 1
    return {"base": (summarize(base), base), "ours": (summarize(ours), ours), "kinds": kinds, "n": len(truths)}


def report(result: dict) -> str:
    rows = ["| | precision | recall | f1 | miou | order_acc |", "|---|---|---|---|---|---|"]
    for name, key in (("up2 の段落そのまま", "base"), ("レイアウト解析", "ours")):
        s = result[key][0]
        rows.append(f"| {name} | " + " | ".join(f"{s[k]:.3f}" for k in ("precision", "recall", "f1", "miou", "order_acc")) + " |")
    rows += ["", "| 正解のラベル | up2 の段落そのまま | レイアウト解析 |", "|---|---|---|"]
    base, ours = result["base"][1], result["ours"][1]
    for label, n in sorted(base.gt_labels.items(), key=lambda kv: -kv[1]):
        rows.append(f"| {label}（{n}） | {base.found_labels.get(label, 0) / n:.2f} | {ours.found_labels.get(label, 0) / n:.2f} |")
    rows += ["", "種類まで当たったか（正解の箱と対応し、種類も同じ）", "",
             "| 種類 | 正解の数 | 当たった数 | 再現率 | 予測の数 | 適合率 |", "|---|---|---|---|---|---|"]
    for key, (n_gt, ok, n_pred) in result["kinds"].items():
        rows.append(f"| {key} | {n_gt} | {ok} | {ok / max(n_gt, 1):.2f} | {n_pred} | {ok / max(n_pred, 1):.2f} |")
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="レイアウト解析（ルール）")
    parser.add_argument("image", nargs="?", help="解析する画像")
    parser.add_argument("--draw", help="ブロックを描いた画像の保存先")
    parser.add_argument("--eval", help="採点するデータセット（例: val）")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if args.eval:
        result = evaluate(args.eval, args.limit)
        print(f"{args.eval}（{result['n']}枚）\n")
        print(report(result))
        return
    if not args.image:
        parser.error("画像か --eval を指定してください")
    blocks = analyze_image(args.image)
    for n, b in enumerate(blocks, 1):
        first = (b.lines[0].text if b.lines else "")[:30]
        print(f"{n:3d} {b.route:6s} {tuple(round(v, 3) for v in b.bbox)} 行{len(b.lines or [])} {first}")
    if args.draw:
        cv2.imwrite(args.draw, cv2.cvtColor(draw(load_rgb(args.image), blocks), cv2.COLOR_RGB2BGR))
        print(f"→ {args.draw}")


if __name__ == "__main__":
    main()
