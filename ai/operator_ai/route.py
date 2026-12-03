"""
② オペレータの振り分け（ルール）。レイアウト解析のブロックのうち route="text" のものを、text / code / math に分け直し、
up2 が1行ずつに割ったコード・数式の切れ端を1つのブロックにまとめる。

  layout.analyze ─▶ list[Block] ─▶ assign_routes ─▶ list[Block]（route が text / code / math / table / figure）

決めごと（手がかりは OCR の文字と、段の中での位置。画像は見ない）
- 数式：段の中で真ん中に寄っていて、日本語が少なく、記号が多いか OCR の自信度が低い。キャプション（「表1」「図2」）と
  数字だけのもの（ページ番号・表の数字）は除く
- コード：真ん中に寄っておらず、日本語が少なく、行の半分以上がコードらしい書き方（return・if・;・{ など）
- まとめる：上下が近く（行の高さの1.5倍以内）横に重なる code 同士・math 同士を1つにする（読み順で隣でなくてもよい）。
  数式は、横に並んだ切れ端もまとめる。まとめた範囲の中に入る文字のブロック（OCR が読み違えたコードの行など）も吸い込む

使い方（ai/ で）:
    python -m operator_ai.route 画像.png --draw out.png   # 1枚をレイアウト解析して振り分け、ブロックを画像に描く
    python -m operator_ai.route --eval val                 # レイアウト解析だけと、振り分け後を比べる

コードから使うとき:
    from operator_ai.route import route_image
    blocks = route_image("画像.png")    # -> list[Block]（読み順。route は text / code / math / table / figure）
"""

import argparse
import re
import statistics
from pathlib import Path

from common.ir import Bbox
from operator_ai.pipeline import Block, Line

JAPANESE = re.compile(r"[぀-ヿ一-鿿]")
# コードらしい書き方（image_dataset のコードは C・Python・アセンブリ・シェル）
# 記号の書き方はそれだけでコードらしい。単語（if・for・print など）はふつうの英文にも出てくるので、
# 短い行（CODE_MAX_WORDS 語以下）か、すぐ後にかっこが続くとき（「if (」「print(」）だけ数える
CODE_SYMBOLS = re.compile(r"(\bnp\.|\bself\.|%r|\$ ?\.?/|[;{}]|==|!=|\+=|->|^\w+:$)")
CODE_WORDS = re.compile(
    r"(\breturn\b|\bif\b|\bfor\b|\bwhile\b|\bclass\b|\bdef\b|\bint\b|\bchar\b|\bvoid\b|\bimport\b|\bprint|\bmain\b"
    r"|\bself\b|\bmov|\bpush|\bpop|\badd[ql]?\b|\bcmp|\bjmp\b|\bgcc\b)"
)
CODE_CALL = re.compile(r"\b(if|for|while|print|printf|return|def|main)\s*\(")
CODE_MAX_WORDS = 6


def is_code_line(line: str) -> bool:
    """コードらしい1行か"""
    if CODE_SYMBOLS.search(line) or CODE_CALL.search(line):
        return True
    return bool(CODE_WORDS.search(line)) and len(line.split()) <= CODE_MAX_WORDS
CAPTION = re.compile(r"^\s*(表|図|Table|Fig\.?|Figure)\s*\d")
NUMBER = re.compile(r"^[\d\s.,%+\-()]*$")
NUMBER_TOKEN = re.compile(r"(?<![\w.])[-+]?\d+(\.\d+)?%?(?![\w.])")
TABLE_NUMBER = re.compile(r"\d\d|\d\.\d|%")
ENUMERATED = re.compile(r"^\s*(\(\d{1,2}\)|\d{1,2}\))\s*\S")

# 別行立ての（段の真ん中あたりに1つだけ置かれた）ブロックとみなす条件（ページの幅に対する割合）：
# 段の真ん中からのずれの最大、段の左端からの字下げの最小、段の右端からの空きの最小
CENTER_TOLERANCE = 0.15
CENTER_MIN_INDENT = 0.06
CENTER_MIN_RIGHT = 0.03
# 日本語の割合がこれ未満なら、数式・コードの候補
MAX_JAPANESE = 0.15
MAX_JAPANESE_MATH = 0.5  # 真ん中に寄っていて自信度が低いときは、OCR が数式を仮名に読み違えたものとみなす
# 数式：記号の割合の最小か、OCR の自信度の最大
MATH_MIN_SYMBOLS = 0.15
MATH_MAX_CONFIDENCE = 0.8
# コード：コードらしい行の割合の最小。OCR の自信度は見ない（printf("%d\\n", x); のような記号の多い行は 0.3 くらいになる）
CODE_MIN_LINES = 0.5
# 罫線の無い表：数字が2つ以上ある行がこの数以上で、行の半分以上
TABLE_MIN_NUMBER_ROWS = 2
# まとめる：上下のすき間の最大（行の高さの何倍か）と、数式が横に並ぶときの左右のすき間の最大（上下のすき間の何倍か）
MERGE_MAX_GAP = 1.5
MERGE_MAX_ROW_GAP = 2.0
# コードは、間の1行を OCR が読み違えてもつながるように、上下のすき間を何倍まで許すか
CODE_GAP_FACTOR = 1.5
# 数式の箱を広げる：墨のかたまりまでのすき間の最大（行の高さの何倍か）と、取り込むかたまりの高さの最大（行の何行分か）
MATH_EXPAND_GAP = 1.0
MATH_MAX_PIECE_LINES = 3.0
# 別行立てでなくても数式にする：日本語が少なく、記号がこの割合以上で、OCR の自信度が低い（数式を読み違えた文字の並び）
MATH_GARBLED_SYMBOLS = 0.3
# どのブロックにも入っていない墨を探す前に消す、長い直線の長さ（ページの幅・高さに対する割合）。
# ページの縁（ビューアの背景との境目）が墨になり、太らせると数式とつながって大きなかたまりになるのを防ぐ。分数の線はこれより短い
FREE_INK_MAX_RULE = 0.2
# 「表N」のキャプションの下の、罫線の無い表（キャプションから墨で探す）
TABLE_CAPTION = re.compile(r"^\s*(表|Table)\s*[\d０-９]")
CAPTION_TABLE_FIRST_GAP = 4.0  # キャプションから表の1行目までのすき間の最大（行の高さの何倍か）
CAPTION_TABLE_ROW_GAP = 1.5  # 表の行と行のすき間の最大（行の高さの何倍か）
CAPTION_TABLE_COLUMN_GAP = 1.5  # 列の間とみなす横の空白の最小（行の高さの何倍か）
CAPTION_TABLE_SPAN_TOLERANCE = 0.03  # 表の行が、1行目（見出し）の左右の端からはみ出してよい幅（ページの幅に対する割合）
CAPTION_TABLE_MIN_SPLIT_ROWS = 2  # 2列以上に分かれる行の最小数（見出しを含む）
CAPTION_TABLE_MIN_ROW = 0.3  # 表の行とみなす墨の高さの最小（行の高さの何倍か）
TABLE_MERGE_GAP = 2.0  # 表どうしをまとめる上下のすき間の最大（行の高さの何倍か）
TABLE_MERGE_OVERLAP = 0.8  # 横の範囲の重なりの最小（狭いほうの表の幅に対する割合）
HEADER_ONLY_TABLE_LINES = 3.0  # 罫線から見つけた表を墨の行まで広げるのは、この高さ（行の何行分か）以下のとき（見出しの行だけの表）
# OCR が読まなかった数式とみなす墨のかたまりの高さの最小（行の何行分か。小さな汚れ・点を拾わないように）
UNREAD_MATH_MIN_LINES = 0.6
# 同じく幅の最小（行の高さの何倍か）。ページ番号（1〜3桁）を拾わないように
UNREAD_MATH_MIN_WIDTH = 3.0
# ページのいちばん上・下にある、読まれなかったかたまりを数式にしない幅の最大（行の高さの何倍か）。ページ番号・柱を除く
PAGE_NUMBER_MAX_WIDTH = 6.5  # 墨の幅で5行分。かたまりは横に1.5行分太らせて測るので、その分を足す
PAGE_MARGIN_BAND = 0.12  # ページの上・下の端からこの割合の帯の中だけ見る


def features(block: Block) -> dict:
    text = "".join((block.text or "").split())
    n = max(1, len(text))
    confs = [ln.confidence for ln in block.lines or [] if ln.confidence is not None]
    lines = [ln.text.strip() for ln in block.lines or [] if ln.text.strip()]
    return {
        "text": text,
        "japanese": len(JAPANESE.findall(text)) / n,
        "symbols": sum(c.isascii() and not c.isalnum() for c in text) / n,
        "confidence": statistics.mean(confs) if confs else None,
        "code_lines": sum(is_code_line(ln) for ln in lines) / max(1, len(lines)),
    }


def column_of(block: Block, blocks: list[Block]) -> tuple[float, float]:
    """ブロックが入っている段の左右の端。ブロックの真ん中の x を横切る文字のブロック全部の、左端の最小と右端の最大"""
    cx = (block.bbox[0] + block.bbox[2]) / 2
    crossing = [b for b in blocks if b is not block and b.kind == "text" and b.bbox[0] <= cx <= b.bbox[2]]
    texts = crossing or [b for b in blocks if b.kind == "text"] or [block]
    return min(b.bbox[0] for b in texts), max(b.bbox[2] for b in texts)


def is_alone(block: Block, blocks: list[Block], left: float, right: float) -> bool:
    """同じ高さ（段の中）に、ほかの文字のブロックが無いか"""
    x0, y0, x1, y1 = block.bbox
    for b in blocks:
        if b is block or b.kind != "text":
            continue
        y_overlap = min(y1, b.bbox[3]) - max(y0, b.bbox[1])
        if y_overlap > 0.5 * min(y1 - y0, b.bbox[3] - b.bbox[1]) and b.bbox[2] > left and b.bbox[0] < right:
            return False
    return True


def is_display(block: Block, blocks: list[Block]) -> bool:
    """別行立てか：段の左端から字下げされ、右端にも届かず、段の真ん中あたりにあり、同じ高さにほかの文字のブロックが無い
    （段の幅は近くの段落の長さで変わるので、真ん中からのずれは大きめに許す）"""
    left, right = column_of(block, blocks)
    x0, y0, x1, y1 = block.bbox
    if x0 - left < CENTER_MIN_INDENT or right - x1 < CENTER_MIN_RIGHT or abs((x0 + x1) / 2 - (left + right) / 2) > CENTER_TOLERANCE:
        return False
    return is_alone(block, blocks, left, right)


def is_number_table(block: Block) -> bool:
    """罫線の無い表：数字が2つ以上並ぶ行が2行以上あり、行の半分以上を占める。
    数字は空白で区切られたもの（セル）だけ数える（「X={72,0}」「51+e+8」のような数式の中の数字は数えない）"""
    lines = [ln.text for ln in block.lines or [] if ln.text.strip()]
    rows = 0
    for ln in lines:
        numbers = [w for w in ln.split() if NUMBER_TOKEN.fullmatch(w)]
        # 表らしい数字（2桁以上・小数・%）が1つは要る（分数の分子・分母の「1 1 1」「2 3 4」だけの行は数えない）
        rows += len(numbers) >= 2 and any(TABLE_NUMBER.search(w) for w in numbers)
    return rows >= TABLE_MIN_NUMBER_ROWS and rows * 2 >= len(lines)


def route_of(block: Block, blocks: list[Block]) -> str:
    """route="text" のブロックを text / code / math / table のどれにするか"""
    if is_number_table(block):
        return "table"
    f = features(block)
    if not f["text"] or NUMBER.match(f["text"]) or CAPTION.match(block.text or ""):
        return "text"
    centered = is_display(block, blocks)
    conf = f["confidence"]
    low_conf = conf is not None and conf < MATH_MAX_CONFIDENCE
    if centered:
        if f["japanese"] < MAX_JAPANESE and (f["symbols"] >= MATH_MIN_SYMBOLS or low_conf):
            return "math"
        if f["japanese"] < MAX_JAPANESE_MATH and conf is not None and conf < 0.7:
            return "math"
        return "text"
    if ENUMERATED.match(block.text or "") and f["japanese"] < MAX_JAPANESE and \
            (f["symbols"] >= MATH_MIN_SYMBOLS or low_conf) and f["code_lines"] < CODE_MIN_LINES:
        return "math"  # 左端に番号の付いた別行立ての数式（「(1) lim … = …」）。字下げが無いので is_display にならない
    if f["japanese"] < MAX_JAPANESE and f["code_lines"] >= CODE_MIN_LINES:
        return "code"
    if f["japanese"] < MAX_JAPANESE and f["symbols"] >= MATH_GARBLED_SYMBOLS and low_conf:
        return "math"
    return "text"


def _line_height(blocks: list[Block]) -> float:
    heights = [ln.bbox[3] - ln.bbox[1] for b in blocks for ln in b.lines or []]
    return statistics.median(heights) if heights else 0.02


def _merge(a: Block, b: Block) -> Block:
    lines = sorted([*(a.lines or []), *(b.lines or [])], key=lambda ln: (ln.bbox[1], ln.bbox[0]))
    box = (min(a.bbox[0], b.bbox[0]), min(a.bbox[1], b.bbox[1]), max(a.bbox[2], b.bbox[2]), max(a.bbox[3], b.bbox[3]))
    return Block(bbox=box, kind=a.kind, route=a.route, label=a.label, lines=lines)


def _close(a: Block, b: Block, gap: float) -> bool:
    """上下に並んで近い（横に重なる）か、数式なら横に並んで近い（上下に重なる）"""
    ax0, ay0, ax1, ay1 = a.bbox
    bx0, by0, bx1, by1 = b.bbox
    x_overlap = min(ax1, bx1) - max(ax0, bx0)
    y_overlap = min(ay1, by1) - max(ay0, by0)
    limit = gap * CODE_GAP_FACTOR if a.route == "code" else gap
    stacked = x_overlap > 0 and max(by0 - ay1, ay0 - by1) <= limit
    side_by_side = (a.route == "math" and y_overlap >= 0.5 * min(ay1 - ay0, by1 - by0)
                    and max(bx0 - ax1, ax0 - bx1) <= MERGE_MAX_ROW_GAP * gap)
    return stacked or side_by_side


def merge_fragments(blocks: list[Block]) -> list[Block]:
    """近くにある code 同士・math 同士を1つにする（読み順で隣でなくてもよい）。まとめた範囲の中に真ん中が入る
    文字のブロック（OCR が読み違えたコードの行など）も吸い込む。まとめたブロックは、一番前のもとのブロックの位置に置く"""
    gap = MERGE_MAX_GAP * _line_height(blocks)
    parent = list(range(len(blocks)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(blocks):
        for j in range(i + 1, len(blocks)):
            b = blocks[j]
            if a.route == b.route and a.route in ("code", "math") and _close(a, b, gap):
                parent[find(j)] = find(i)

    groups: dict[int, list[int]] = {}
    for i, b in enumerate(blocks):
        if b.route in ("code", "math"):
            groups.setdefault(find(i), []).append(i)
    merged: dict[int, Block] = {}
    absorbed: set[int] = set()
    for members in groups.values():
        block = blocks[members[0]]
        for i in members[1:]:
            block = _merge(block, blocks[i])
        for i, b in enumerate(blocks):
            cx, cy = (b.bbox[0] + b.bbox[2]) / 2, (b.bbox[1] + b.bbox[3]) / 2
            if (i not in members and b.route == "text" and i not in absorbed
                    and block.bbox[0] <= cx <= block.bbox[2] and block.bbox[1] <= cy <= block.bbox[3]):
                block = _merge(block, b)
                absorbed.add(i)
        merged[members[0]] = block
        absorbed.update(members[1:])
    return [merged.get(i, b) for i, b in enumerate(blocks) if i not in absorbed]


def _free_ink(blocks: list[Block], image, dilate: tuple[int, int]):
    """どのブロックにも入っていない墨を dilate（横, 縦 px）で太らせたもののかたまり。(x0, y0, x1, y1)（0〜1）の並び"""
    import cv2
    import numpy as np

    from operator_ai.layout import ink_mask

    height, width = image.shape[:2]
    ink = ink_mask(image).astype(np.uint8)
    for b in blocks:
        x0, y0 = int(b.bbox[0] * width), int(b.bbox[1] * height)
        x1, y1 = int(np.ceil(b.bbox[2] * width)), int(np.ceil(b.bbox[3] * height))
        ink[max(0, y0 - 1):y1 + 1, max(0, x0 - 1):x1 + 1] = 0
    long_h = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(2, int(width * FREE_INK_MAX_RULE))), np.uint8))
    long_v = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((max(2, int(height * FREE_INK_MAX_RULE)), 1), np.uint8))
    ink[(long_h > 0) | (long_v > 0)] = 0
    ink = cv2.dilate(ink, np.ones((max(1, dilate[1]), max(1, dilate[0])), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    return [(x / width, y / height, (x + w) / width, (y + h) / height) for x, y, w, h, _ in stats[1:n]]


def find_unread_math(blocks: list[Block], image) -> list[Block]:
    """OCR が何も読まなかった、別行立ての墨のかたまりを、文字の無い数式のブロックにして読み順に入れる"""
    from operator_ai.layout import reading_order

    height, width = image.shape[:2]
    line = _line_height(blocks)
    px = line * height
    found = []
    for x0, y0, x1, y1 in _free_ink(blocks, image, (int(px * 1.5), max(1, int(px * 0.3)))):
        h, w = y1 - y0, x1 - x0
        if not (UNREAD_MATH_MIN_LINES * line <= h <= MATH_MAX_PIECE_LINES * line and w >= UNREAD_MATH_MIN_WIDTH * line):
            continue  # 小さなかたまり（ページ番号など）は数式にしない
        if x0 <= 0.005 or y0 <= 0.005 or x1 >= 0.995 or y1 >= 0.995:
            continue  # 画面の端（ビューアの縁など）
        candidate = Block(bbox=(round(x0, 5), round(y0, 5), round(x1, 5), round(y1, 5)), kind="text", route="math", lines=[])
        outermost = (all(b.bbox[1] < y0 for b in blocks) and y0 > 1 - PAGE_MARGIN_BAND) or \
                    (all(b.bbox[3] > y1 for b in blocks) and y1 < PAGE_MARGIN_BAND)
        if outermost and w < PAGE_NUMBER_MAX_WIDTH * line:
            continue  # ページのいちばん上・下の、幅の狭いかたまり（ページ番号「- 9 -」・柱など）
        if is_display(candidate, blocks):
            found.append(candidate)
    return reading_order(blocks, found) if found else blocks


def _ink_rows(ink, x0: int, x1: int, y_start: int, y_end: int) -> list[tuple[int, int]]:
    """x0〜x1 の範囲で、墨のある行（上下の範囲 (y0, y1) px）を上から順に"""
    import numpy as np

    has = ink[y_start:y_end, x0:x1].any(axis=1)
    rows, start = [], None
    for y, v in enumerate(np.append(has, False)):
        if v and start is None:
            start = y
        elif not v and start is not None:
            rows.append((y_start + start, y_start + y))
            start = None
    return rows


def _row_segments(ink, y0: int, y1: int, x0: int, x1: int, min_gap: int) -> list[tuple[int, int]]:
    """1行の墨を、min_gap px 以上の横の空白で区切った (x0, x1) px の並び"""
    import numpy as np

    cols = np.flatnonzero(ink[y0:y1, x0:x1].any(axis=0))
    if cols.size == 0:
        return []
    segments, start, last = [], cols[0], cols[0]
    for c in cols[1:]:
        if c - last > min_gap:
            segments.append((x0 + start, x0 + last + 1))
            start = c
        last = c
    segments.append((x0 + start, x0 + last + 1))
    return segments


def _carve(blocks: list[Block], box: Bbox) -> tuple[list[Block], list[Line]]:
    """box の中に真ん中がある行を、ブロックから抜き出す。残った行は box の上と下で別のブロックにする"""
    from operator_ai.layout import _center, _inside, sort_lines

    out, taken = [], []
    for b in blocks:
        if b.route in ("table", "figure"):
            out.append(b)
            continue
        if not b.lines:
            if not _inside(_center(b.bbox), box):
                out.append(b)
            continue
        inside = [ln for ln in b.lines if _inside(_center(ln.bbox), box)]
        if not inside:
            out.append(b)
            continue
        taken += inside
        for part in ([ln for ln in b.lines if _center(ln.bbox)[1] < box[1]], [ln for ln in b.lines if _center(ln.bbox)[1] > box[3]]):
            if part:
                y = _union_box([ln.bbox for ln in part])
                out.append(Block(bbox=(b.bbox[0], y[1], b.bbox[2], y[3]), kind=b.kind, route=b.route, label=b.label,
                                 lines=sort_lines(part)))
    return out, taken


def find_captioned_tables(blocks: list[Block], image) -> list[Block]:
    """「表N」のキャプションのすぐ下にある、罫線の無い表を墨から見つける（セルに文章が入った表、段落に混ざった表）。
    キャプションの下の墨の行を、1行目（見出し）の左右の端からはみ出さず、行の間が詰まっている間だけ取る。
    2列以上に分かれる行が2行以上あれば表にし、その中の行をまわりのブロックから抜き出す"""
    import cv2
    import numpy as np

    from operator_ai.layout import ink_mask, reading_order, sort_lines

    height, width = image.shape[:2]
    line = _line_height(blocks)
    px = max(2, int(line * height))
    ink = ink_mask(image).astype(np.uint8)
    long_h = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(2, int(width * FREE_INK_MAX_RULE))), np.uint8))
    long_v = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((max(2, int(height * FREE_INK_MAX_RULE)), 1), np.uint8))
    ink[(long_h > 0) | (long_v > 0)] = 0

    captions = [ln for b in blocks if b.route == "text" for ln in b.lines or [] if TABLE_CAPTION.match(ln.text)]
    for cap in sorted(captions, key=lambda ln: ln.bbox[1]):
        left, right = column_of(Block(bbox=cap.bbox, kind="text", route="text"), blocks)
        x0, x1 = int(left * width), int(np.ceil(right * width))
        y_start = int(np.ceil(cap.bbox[3] * height)) + 1
        min_row = max(2, int(CAPTION_TABLE_MIN_ROW * px))  # 罫線の切れ端・点などの低い墨は行にしない
        rows = [r for r in _ink_rows(ink, x0, x1, y_start, min(height, y_start + int(px * (CAPTION_TABLE_FIRST_GAP + 1))))
                if r[1] - r[0] >= min_row]
        if not rows:
            continue
        first = rows[0]
        if first[0] - y_start > CAPTION_TABLE_FIRST_GAP * px:
            continue
        head = _row_segments(ink, first[0], first[1], x0, x1, int(CAPTION_TABLE_COLUMN_GAP * px))
        if len(head) < 2:
            continue
        tol = int(CAPTION_TABLE_SPAN_TOLERANCE * width)
        span = (head[0][0] - tol, head[-1][1] + tol)
        taken_rows, split_rows, prev_end = [first], 1, first[1]
        for r in _ink_rows(ink, x0, x1, first[1], height):
            if r[1] - r[0] < min_row:
                continue
            if r[0] - prev_end > CAPTION_TABLE_ROW_GAP * px:
                break
            segs = _row_segments(ink, r[0], r[1], x0, x1, int(CAPTION_TABLE_COLUMN_GAP * px))
            if not segs or segs[0][0] < span[0] or segs[-1][1] > span[1]:
                break
            taken_rows.append(r)
            split_rows += len(segs) >= 2
            prev_end = r[1]
        if split_rows < CAPTION_TABLE_MIN_SPLIT_ROWS:
            continue
        box = (round(max(0, head[0][0]) / width, 5), round(taken_rows[0][0] / height, 5),
               round(min(width, head[-1][1]) / width, 5), round(taken_rows[-1][1] / height, 5))
        found = [b for b in blocks if b.route in ("table", "figure") and _overlap_share(b.bbox, box) > 0.3]
        if any(b.route == "figure" for b in found):
            continue  # 図がすでにある
        if found and (box[3] <= max(b.bbox[3] for b in found) + line
                      or any(b.bbox[3] - b.bbox[1] > HEADER_ONLY_TABLE_LINES * line for b in found)):
            continue  # 罫線から見つけた表がすでにある（見出しの行だけの表でなければ、そのままにする）
        # 罫線から見つけた表が見出しの行だけ（セルに文章が入った行に罫線が無い）なら、墨で見つけた行まで広げる
        old_lines = [ln for b in found for ln in b.lines or []]
        box = _union_box([box] + [b.bbox for b in found])
        blocks = [b for b in blocks if not any(b is f for f in found)]
        blocks, lines = _carve(blocks, box)
        table = Block(bbox=box, kind="table", route="table", lines=sort_lines(old_lines + lines))
        blocks = reading_order(blocks, [table])
    return blocks


def merge_tables(blocks: list[Block]) -> list[Block]:
    """上下に近く（すき間が行の TABLE_MERGE_GAP 倍以下）、横の範囲がほぼ同じ表どうしを1つにする
    （罫線の付き方で、見出しの部分と本体が別の表に分かれたもの）。間の文字（行の名前など）も吸い込む。
    間にキャプション（「表2」）があれば別の表"""
    from operator_ai.layout import sort_lines

    line = _line_height(blocks)
    changed = True
    while changed:
        changed = False
        tables = sorted((b for b in blocks if b.route == "table"), key=lambda b: b.bbox[1])
        for a, b in zip(tables, tables[1:]):
            gap = b.bbox[1] - a.bbox[3]
            shared = min(a.bbox[2], b.bbox[2]) - max(a.bbox[0], b.bbox[0])
            narrower = min(a.bbox[2] - a.bbox[0], b.bbox[2] - b.bbox[0])
            if not (-line <= gap <= TABLE_MERGE_GAP * line and shared >= TABLE_MERGE_OVERLAP * narrower):
                continue
            box = _union_box([a.bbox, b.bbox])
            between = [c for c in blocks if c is not a and c is not b and c.route != "figure"
                       and box[1] <= (c.bbox[1] + c.bbox[3]) / 2 <= box[3] and c.bbox[0] >= box[0] - line and c.bbox[2] <= box[2] + line]
            if any(CAPTION.match(c.text or "") for c in between):
                continue
            lines = [ln for c in (a, b, *between) for ln in c.lines or []]
            table = Block(bbox=_union_box([box] + [c.bbox for c in between]), kind="table", route="table",
                          lines=sort_lines(lines))
            gone = {id(a), id(b), *(id(c) for c in between)}
            at = next(i for i, c in enumerate(blocks) if id(c) in gone)
            blocks = [c for c in blocks if id(c) not in gone]
            blocks.insert(min(at, len(blocks)), table)
            changed = True
            break
    return blocks


def _overlap_share(a: Bbox, b: Bbox) -> float:
    """a と b の重なりの、小さいほうの面積に対する割合"""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return w * h / smaller if smaller > 0 else 0.0


def expand_math(blocks: list[Block], image) -> list[Block]:
    """数式の箱を、上下・横の近くにある、どのブロックにも入っていない墨のかたまりまで広げる
    （OCR が数式の1行を読めず、箱が小さくなるのを防ぐ。分数の上下・添え字・2行目など）"""
    height = image.shape[0]
    line = _line_height(blocks)
    reach = max(2, int(line * height / 2))
    pieces = [p for p in _free_ink(blocks, image, (reach, reach)) if p[3] - p[1] <= MATH_MAX_PIECE_LINES * line]
    out = []
    for b in blocks:
        if b.route == "math":
            x0, y0, x1, y1 = b.bbox
            grown = True
            while grown:
                grown = False
                for p in pieces:
                    near_y = max(p[1] - y1, y0 - p[3]) <= MATH_EXPAND_GAP * line
                    near_x = max(p[0] - x1, x0 - p[2]) <= MATH_EXPAND_GAP * line
                    inside = x0 <= p[0] and p[2] <= x1 and y0 <= p[1] and p[3] <= y1
                    if near_y and near_x and not inside:
                        x0, y0, x1, y1 = min(x0, p[0]), min(y0, p[1]), max(x1, p[2]), max(y1, p[3])
                        grown = True
            b = Block(bbox=(round(x0, 5), round(y0, 5), round(x1, 5), round(y1, 5)), kind=b.kind, route=b.route,
                      label=b.label, lines=b.lines)
        out.append(b)
    return out


def _is_math_line(line: Line, block: Block) -> bool:
    """段落の中の1行が、別行立ての数式らしいか：段落の左端から字下げされ、右端にも届かず、
    日本語が少なく、記号が多いか OCR の自信度が低い"""
    x0, _, x1, _ = line.bbox
    if x0 - block.bbox[0] < CENTER_MIN_INDENT or block.bbox[2] - x1 < CENTER_MIN_RIGHT:
        return False
    f = features(Block(bbox=line.bbox, kind="text", route="text", lines=[line]))
    if not f["text"] or NUMBER.match(f["text"]) or CAPTION.match(line.text):
        return False
    low_conf = f["confidence"] is not None and f["confidence"] < MATH_MAX_CONFIDENCE
    return f["japanese"] < MAX_JAPANESE and (f["symbols"] >= MATH_MIN_SYMBOLS or low_conf)


def split_math_lines(blocks: list[Block]) -> list[Block]:
    """OCR が段落に混ぜて読んだ別行立ての数式の行を、段落から切り出す（段落の上・数式・段落の下の3つに分ける）"""
    out = []
    for b in blocks:
        lines = b.lines or []
        if b.route != "text" or len(lines) < 2:
            out.append(b)
            continue
        flags = [_is_math_line(ln, b) for ln in lines]
        if not any(flags) or all(flags):
            out.append(b)
            continue
        k = 0
        while k < len(lines):
            j = k
            while j < len(lines) and flags[j] == flags[k]:
                j += 1
            part = lines[k:j]
            box = _union_box([ln.bbox for ln in part])
            if not flags[k]:
                box = (b.bbox[0], box[1], b.bbox[2], box[3])  # 段落の切れ端は段落の左右の端のまま
            out.append(Block(bbox=box, kind="text", route="math" if flags[k] else "text", label=b.label, lines=part))
            k = j
    return out


def _union_box(boxes: list[Bbox]) -> Bbox:
    return min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)


def assign_routes(blocks: list[Block], image=None) -> list[Block]:
    """route="text" のブロックを text / code / math に分け、コード・数式の切れ端をまとめる（ほかの route はそのまま）。
    image（RGB の numpy 配列）を渡すと、数式の箱を OCR が読めなかった墨まで広げる"""
    blocks = split_math_lines(blocks)
    routed = []
    for b in blocks:
        if b.route == "text":
            route = route_of(b, blocks)
            b = Block(bbox=b.bbox, kind="table" if route == "table" else b.kind, route=route, label=b.label,
                      lines=b.lines)
        routed.append(b)
    merged = merge_fragments(routed)
    if image is None:
        return merged
    # 罫線の無い表をキャプションから探してから、読めなかった数式を足し、読めた数式の切れ端ともう一度まとめる
    merged = merge_tables(find_captioned_tables(merged, image))
    return expand_math(merge_fragments(find_unread_math(merged, image)), image)


def route_image(image_path: str) -> list[Block]:
    """画像1枚をレイアウト解析して振り分ける（入口）"""
    from operator_ai import layout
    from operator_ai.score_all import run_tesseract

    ocr = run_tesseract(layout.LAYOUT_OCR[1], str(image_path))
    image = layout.load_rgb(image_path)
    return assign_routes(layout.analyze(image, ocr.paragraphs.pages[0], ocr.lines.pages[0]), image)


# ---------------------------------------------------------------------------
# 採点
# ---------------------------------------------------------------------------

def evaluate(dataset: str, limit: int | None = None) -> dict:
    """レイアウト解析だけ（layout）と、振り分けた後（route）を、段落の切り方と route の当たり具合で比べる"""
    import cv2

    from common.ir import IRDocument, load_ir
    from evaluation.metrics import Counts, count_document, match, summarize
    from operator_ai import layout

    root = Path("image_dataset/data") / dataset
    cache = Path("operator_ai/data") / dataset / "ocr" / layout.LAYOUT_OCR[0] / layout.LAYOUT_OCR[1]
    counts = {"layout": Counts(), "route": Counts()}
    kinds = {k: {"layout": [0, 0, 0], "route": [0, 0, 0]} for k in ("math", "code", "table", "figure")}
    truths = sorted((root / "truth").glob("*.ir.json"))[:limit]
    for path in truths:
        case = path.name.removesuffix(".ir.json")
        truth = load_ir(str(path))
        gt = truth.pages[0]
        image = cv2.cvtColor(cv2.imread(str(next(root.glob(f"images/{case}.*")))), cv2.COLOR_BGR2RGB)
        before = layout.analyze(image, load_ir(str(cache / f"{case}.ir.json")).pages[0],
                                load_ir(str(cache / f"{case}.lines.ir.json")).pages[0])
        for name, blocks in (("layout", before), ("route", assign_routes(before, image))):
            pred = IRDocument(source=case, extractor=name, pages=[layout.to_page(blocks, gt.width, gt.height)])
            count_document(pred, truth, counts[name])
            pairs = {j: i for i, j in match([b.bbox for b in blocks], [el.bbox for el in gt.elements])}
            for b in blocks:
                if b.route in kinds:
                    kinds[b.route][name][2] += 1
            for j, el in enumerate(gt.elements):
                if el.label in kinds:
                    kinds[el.label][name][0] += 1
                    if j in pairs and blocks[pairs[j]].route == el.label:
                        kinds[el.label][name][1] += 1
    return {"n": len(truths), "summary": {k: summarize(v) for k, v in counts.items()}, "kinds": kinds}


def report(result: dict) -> str:
    rows = ["| | precision | recall | f1 | miou | order_acc |", "|---|---|---|---|---|---|"]
    for name, title in (("layout", "レイアウト解析だけ"), ("route", "振り分け・まとめた後")):
        s = result["summary"][name]
        rows.append(f"| {title} | " + " | ".join(f"{s[k]:.3f}" for k in ("precision", "recall", "f1", "miou", "order_acc")) + " |")
    rows += ["", "route まで当たったか（正解の箱と対応し、route がラベルと同じ）", "",
             "| route | 正解の数 | レイアウト解析だけ（再現率 / 適合率） | 振り分け・まとめた後（再現率 / 適合率） |", "|---|---|---|---|"]
    for key, by in result["kinds"].items():
        cells = []
        for name in ("layout", "route"):
            n_gt, ok, n_pred = by[name]
            cells.append(f"{ok / max(n_gt, 1):.2f} / {ok / max(n_pred, 1):.2f}")
        rows.append(f"| {key} | {by['route'][0]} | {cells[0]} | {cells[1]} |")
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="② オペレータの振り分け（ルール）")
    parser.add_argument("image", nargs="?", help="振り分ける画像")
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
    import cv2

    from operator_ai import layout

    blocks = route_image(args.image)
    for n, b in enumerate(blocks, 1):
        first = (b.lines[0].text if b.lines else "")[:30]
        print(f"{n:3d} {b.route:6s} {tuple(round(v, 3) for v in b.bbox)} 行{len(b.lines or [])} {first}")
    if args.draw:
        cv2.imwrite(args.draw, cv2.cvtColor(layout.draw(layout.load_rgb(args.image), blocks), cv2.COLOR_RGB2BGR))
        print(f"→ {args.draw}")


if __name__ == "__main__":
    main()
