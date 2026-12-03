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
    左右の端がそろった横線が2本以上 ＋ 間に文字 → 表（\\hline・booktabs）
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
import statistics
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from common.ir import Bbox, Element, IRDocument, Page
from operator_ai.pipeline import Block, Line

LAYOUT_OCR = ("tesseract", "up2")  # レイアウト解析に使う OCR（固定。DESIGN.md）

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
HLINE_ALIGN = 0.006
# 横線だけの表の最小の幅（行の高さの何倍か）。上下に重なった分数の線（同じ長さのことがある）を表にしない
HLINE_CHAIN_MIN_WIDTH = 5.0
# 枠の無いグラフ：軸の長さの最小（行の高さの何倍か）と、内側で OCR の行が占めてよい面積の割合の最大
GRAPH_MIN_AXIS = 4.0
GRAPH_MAX_TEXT = 0.3
GRAPH_MIN_INK = 0.002  # 内側の墨の割合の最小（点だけのグラフは墨が少ない）
HLINE_MAX_GAP = 0.8
# 線と線の間に「文字がある」とみなす、墨の割合の最小
MIN_INK_BETWEEN = 0.01
# 二値化：まわりの明るさの平均より、これだけ暗ければ墨
INK_CONTRAST = 12
# ページ全体を囲む枠（ビューアのページの縁）は無視する。ページの面積に対する割合
MAX_REGION_AREA = 0.6
# 分数の線と表の罫線を見分ける：横線の端から、このすき間（px）より先、行の高さのこの倍までに、同じ高さの墨があれば分数の線
INLINE_BAR_MIN_GAP = 4
INLINE_BAR_REACH = 1.5
INLINE_BAR_MAX_LENGTH = 0.25  # 分数の線とみなす横線の長さの最大（ページの幅に対する割合）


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


def is_inline_bar(seg: Segment, ink: np.ndarray, line_height: float) -> bool:
    """横線が、数式の分数の線（・根号の上の線）か。分数の線は、同じ高さのすぐ左右に「=」やほかの項の墨がある。
    表の罫線は、端の先が空白か縦の罫線（端にくっついている）なので、すき間をあけて墨が続くかで見分ける"""
    height, width = ink.shape
    if not seg.horizontal or line_height <= 0 or seg.x1 - seg.x0 > INLINE_BAR_MAX_LENGTH * width:
        return False  # 長い線（図・表・コードの枠）は分数の線にしない
    y0, y1 = max(0, seg.y0 - 1), min(height, seg.y1 + 1)
    gap = max(INLINE_BAR_MIN_GAP, int(seg.y1 - seg.y0) + 2)
    reach = int(INLINE_BAR_REACH * line_height)
    left = ink[y0:y1, max(0, seg.x0 - reach):max(0, seg.x0 - gap)]
    right = ink[y0:y1, min(width, seg.x1 + gap):min(width, seg.x1 + reach)]
    return bool(left.any() or right.any())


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
                 ink: np.ndarray) -> list[Region]:
    """罫線から表・図・枠付きコードの範囲を見つける。line_boxes は OCR の行の箱（px）、ink は ink_mask"""
    height, width = ink.shape
    tol = max(3.0, EDGE_TOLERANCE * min(width, height))
    line_h = statistics.median(b[3] - b[1] for b in line_boxes) if line_boxes else 0.0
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
            # 四方を囲む枠：中が文字の行で埋まっていれば枠付きのコード、墨はあっても文字が少なければ枠付きのグラフ
            kind = "figure" if _has_drawing(box, line_boxes, ink, tol) else "code"
        elif len(hs) >= 2:
            kind = "table"  # 縦線が一部だけの表
        elif is_axes(hs, vs, box, line_boxes, ink, tol, line_h):
            kind = "figure"  # 枠の無いグラフ（横軸と縦軸が左下でつながった L 字）
        else:
            continue
        regions.append(Region(box, kind))
        used.update(members)

    # 2. 横線だけの表：左右の端がそろった横線を上から順につなぐ。線と線の間に文字が無ければ切る
    rest = sorted((s for i, s in enumerate(segments) if i not in used and s.horizontal
                   and s.x1 - s.x0 >= HLINE_CHAIN_MIN_WIDTH * line_h), key=lambda s: s.y0)
    rest = [s for s in rest if not any(_inside(_center((s.x0, s.y0, s.x1, s.y1)), r.bbox) for r in regions)]
    taken = [False] * len(rest)
    for i, first in enumerate(rest):
        if taken[i]:
            continue
        chain = [first]
        for j in range(i + 1, len(rest)):
            s, last = rest[j], chain[-1]
            if taken[j] or not (_near(s.x0, first.x0, HLINE_ALIGN * width) and _near(s.x1, first.x1, HLINE_ALIGN * width)):
                continue
            if s.y0 - last.y1 > HLINE_MAX_GAP * height:
                break
            between = (first.x0, last.y1 + 2, first.x1, s.y0 - 2)
            if not any(_inside(_center(b), between) for b in line_boxes) and _ink_ratio(ink, between) < MIN_INK_BETWEEN:
                break
            chain.append(s)
            taken[j] = True
        if len(chain) >= 2:
            taken[i] = True
            box = (float(min(s.x0 for s in chain)), float(chain[0].y0), float(max(s.x1 for s in chain)), float(chain[-1].y1))
            regions.append(Region(box, "table"))
    return regions


def is_axes(hs: list[Segment], vs: list[Segment], box: tuple[float, float, float, float],
            line_boxes: list[tuple[float, float, float, float]], ink: np.ndarray, tol: float, line_h: float) -> bool:
    """横線1本と縦線1本が左下でつながった L 字で、内側に文字でない墨（点・線）があるか（枠の無いグラフの軸）"""
    if len(hs) != 1 or len(vs) != 1 or line_h <= 0:
        return False
    h, v = hs[0], vs[0]
    if not (_near(v.x0, h.x0, tol) and _near(v.y1, h.y1, tol)):
        return False  # 左下の角でつながっていない
    if h.x1 - h.x0 < GRAPH_MIN_AXIS * line_h or v.y1 - v.y0 < GRAPH_MIN_AXIS * line_h:
        return False
    x0, y0, x1, y1 = box
    return _has_drawing((x0 + tol, y0, x1, y1 - tol), line_boxes, ink, 0)


def _has_drawing(box: tuple[float, float, float, float], line_boxes: list[tuple[float, float, float, float]],
                 ink: np.ndarray, margin: float) -> bool:
    """box の中に、文字の行の外の墨（グラフの点・線）があり、文字の行が占める面積が少ないか"""
    x0, y0, x1, y1 = (int(round(v)) for v in (box[0] + margin, box[1] + margin, box[2] - margin, box[3] - margin))
    if x1 <= x0 or y1 <= y0:
        return False
    area = ink[max(0, y0):y1, max(0, x0):x1].copy()
    texts = [b for b in line_boxes if _inside(_center(b), box)]
    for b in texts:
        area[max(0, int(b[1]) - y0):max(0, int(b[3]) + 1 - y0), max(0, int(b[0]) - x0):max(0, int(b[2]) + 1 - x0)] = False
    if area.size == 0 or area.mean() < GRAPH_MIN_INK:
        return False  # 文字のほかに墨が無い（グラフの点・線が無い）
    return sum(_area(b) for b in texts) < GRAPH_MAX_TEXT * (x1 - x0) * (y1 - y0)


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


def analyze(image: np.ndarray, paragraphs: Page, lines: Page) -> list[Block]:
    """画像と up2 の段落・行（どちらも IR の Page）からブロックを作る。返すのは読み順"""
    height, width = image.shape[:2]
    all_lines = ocr_lines(lines)
    para_boxes = [el.bbox for el in paragraphs.elements]
    line_boxes = [_px(ln.bbox, width, height) for ln in all_lines]
    line_height = statistics.median(b[3] - b[1] for b in line_boxes) if line_boxes else 0.0
    ink = ink_mask(image)
    segments = [sg for sg in find_segments(ink, line_height) if not is_inline_bar(sg, ink, line_height)]
    regions = find_regions(segments, line_boxes, ink)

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
