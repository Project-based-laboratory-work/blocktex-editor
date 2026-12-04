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
HIRAGANA_KANJI = re.compile(r"[぀-ゟ一-鿿]")
# コードらしい書き方（image_dataset のコードは C・Python・アセンブリ・シェル）
CODE_PATTERN = re.compile(
    r"(\breturn\b|\bif\b|\bfor\b|\bwhile\b|\bclass\b|\bdef\b|\bint\b|\bchar\b|\bvoid\b|\bimport\b|\bprint|\bmain\b"
    r"|\bself\b|\bnp\.|\bmov|\bpush|\bpop|\badd[ql]?\b|\bcmp|\bjmp\b|%r|\$ ?\.?/|\bgcc\b|[;{}]|==|!=|\+=|->|^\w+:$)"
)
# 問題の番号（「(1)」「(6)」）で始まる行は、数式の行とみなしてコードらしい行に数えない
# （OCR が「=」を「==」「!=」と読み違え、コードの書き方に当たってしまう）
PROBLEM_NUMBER = re.compile(r"^\s*[(（]\d{1,2}[)）]")
# 中身の短い {…}（集合の {x_k}・{e} など）は、コードの { } として数えない（シェルの ${HOME} は除く）
SET_BRACES = re.compile(r"(?<!\$)\{[^{};\s]{1,4}\}")
CAPTION = re.compile(r"^\s*(表|図|Table|Fig\.?|Figure)\s*\d")
NUMBER = re.compile(r"^[\d\s.,%+\-()]*$")
NUMBER_TOKEN = re.compile(r"(?<![\w.])[-+]?\d+(\.\d+)?%?(?![\w.])")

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
# 数式の箱を墨に合わせ直す：Σ と添字・分数の上下をつなぐための、墨を太らせる幅（行の高さの何倍か。横, 縦）と、
# 元の箱から上下に広げてよい幅の最大（行の何行分か。前後の文の行まで取り込まないように）
MATH_FIT_DILATE = (0.5, 0.25)
MATH_FIT_MAX_GROW = 1.2
MATH_FIT_TEXT_JAPANESE = 0.3  # ひらがな・漢字がこの割合以上（2字以上）の行は文の行（数式のかたまりとして取り込まない）
MATH_FIT_ROW_GAP = 5.0  # 箱の上下の範囲に収まる墨は、横のすき間がこれ以下（行の何行分か）なら取り込む（連立の右の「∴ a=…」など）
MATH_FIT_TALL, MATH_FIT_TALL_MAX = 1.8, 4.0  # これ以上の高さ（行の何行分か）のかたまりは、箱に半分以上かかっていれば数式に取り込む（連立の { など。高さの最大も）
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
HEADER_ONLY_TABLE_LINES = 3.0  # 罫線から見つけた表を墨の行まで広げるのは、この高さ（行の何行分か）以下のとき（見出しの行だけの表）
# OCR が読まなかった数式とみなす墨のかたまりの高さの最小（行の何行分か。小さな汚れ・点を拾わないように）
UNREAD_MATH_MIN_LINES = 0.6
# 同じく幅の最小（行の高さの何倍か）。ページ番号（1〜3桁）を拾わないように
UNREAD_MATH_MIN_WIDTH = 3.0
# 図のすぐそばとみなす、図からの距離の最大（行の高さの何倍か）。グラフの目盛りの数字を数式にしないように
FIGURE_MARGIN = 1.0
# ページ番号・フッター：ページの下の端からこの割合の中にあり、ほかのどのブロックよりも下にある墨は数式にしない
FOOTER_ZONE = 0.06
# 表どうしをまとめる（決算短信のような、罫線から見つけた表が切れたもの）
TABLE_OVERLAP = 0.5  # 小さいほうの面積のこの割合以上が重なる表は1つにする（大きな表の中の、数字の列の下の横線だけの細い表など）
TABLE_EDGE_TOLERANCE = 0.03  # 上下に並ぶ表の左右の端がそろっているとみなすずれの最大（ページの幅に対する割合）
HEADER_BAND_LINES = 4.0  # 見出しの帯とみなす表の高さの最大（行の何行分か）
HEADER_BAND_GAP = 5.0  # 見出しの帯と本体の間のすき間の最大（行の高さの何倍か）
TABLE_TAIL_GAP = 1.5  # 表のすぐ下に続く行とみなす、上の行とのすき間の最大（行の高さの何倍か）
TABLE_TAIL_PAD = 0.5  # 取り込んだ最後の行の下に足す余白（行の高さの何倍か。OCR の行の箱は字の下の端まで届かないことがある）
# 表の行の値（「1, 053, 806」「△28,310」「A841」「ー」）。OCR は △ を A・人 と読むことがある
TABLE_VALUE = re.compile(r"([△▲A人]?\d{1,3}(, ?\d{3})+|[△▲A人]?\d+(\.\d+)?|[ー－—―-])$")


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
        "code_lines": sum(map(is_code_line, lines)) / max(1, len(lines)),
    }


def is_code_line(text: str) -> bool:
    """コードらしい行か。問題の番号で始まる行と、集合の {…} だけが当たる行は数えない（数式の行）"""
    return not PROBLEM_NUMBER.match(text) and bool(CODE_PATTERN.search(SET_BRACES.sub("", text)))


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


def _is_wide_number(word: str) -> bool:
    """2桁以上の整数か、小数・%。「01」「0001」のような0で始まる整数は、行列の 0・1 を OCR がつなげて読んだものとみなす"""
    digits = word.strip("+-()")
    return "." in digits or digits.endswith("%") or (len(digits) >= 2 and not digits.startswith("0"))


def _is_number_row(text: str) -> bool:
    """表の行らしいか：空白で区切られた数字が2つ以上あり、その半分以上が2桁以上か小数・%。
    1桁の整数が多い行（「1 2 3」「2 2 2」「1 0 0 1」）は、分数の分子・分母、積分の上下の端、行列の成分を
    OCR が1行に読んだものとみなす"""
    numbers = [w for w in text.split() if NUMBER_TOKEN.fullmatch(w)]
    return len(numbers) >= 2 and sum(map(_is_wide_number, numbers)) * 2 >= len(numbers)


def is_number_table(block: Block) -> bool:
    """罫線の無い表：数字が2つ以上並ぶ行が2行以上あり、行の半分以上を占める。
    数字は空白で区切られたもの（セル）だけ数える（「X={72,0}」「51+e+8」のような数式の中の数字は数えない）。
    1桁の整数が多い行は数えない（_is_number_row）"""
    lines = [ln.text for ln in block.lines or [] if ln.text.strip()]
    rows = sum(_is_number_row(ln) for ln in lines)
    return rows >= TABLE_MIN_NUMBER_ROWS and rows * 2 >= len(lines)


def is_digit_array(block: Block) -> bool:
    """行列の成分・分数の並びらしいか：数字が2つ以上並ぶ行が2行以上あり、行の半分以上を占め、
    その数字の半分より多くが1桁の整数（is_number_table の表とは逆）"""
    lines = [ln.text for ln in block.lines or [] if ln.text.strip()]
    rows = [[w for w in ln.split() if NUMBER_TOKEN.fullmatch(w)] for ln in lines]
    rows = [r for r in rows if len(r) >= 2]
    numbers = [w for r in rows for w in r]
    return (len(rows) >= TABLE_MIN_NUMBER_ROWS and len(rows) * 2 >= len(lines)
            and sum(map(_is_wide_number, numbers)) * 2 < len(numbers))


def route_of(block: Block, blocks: list[Block]) -> str:
    """route="text" のブロックを text / code / math / table のどれにするか"""
    if is_number_table(block):
        return "table"
    f = features(block)
    if f["japanese"] < MAX_JAPANESE and is_digit_array(block):
        return "math"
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


def near_figure(box: Bbox, blocks: list[Block], line: float) -> bool:
    """図に重なるか、図から FIGURE_MARGIN 行分以内にあるか（グラフの目盛りの数字・軸の名前は図の外側すぐそばにある）"""
    m = FIGURE_MARGIN * line
    return any(b.route == "figure" and box[0] < b.bbox[2] + m and box[2] > b.bbox[0] - m
               and box[1] < b.bbox[3] + m and box[3] > b.bbox[1] - m for b in blocks)


def find_unread_math(blocks: list[Block], image) -> list[Block]:
    """OCR が何も読まなかった、別行立ての墨のかたまりを、文字の無い数式のブロックにして読み順に入れる。
    図の中・図のすぐそばのかたまり（グラフの目盛りの数字など）は数式にしない"""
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
        if near_figure((x0, y0, x1, y1), blocks, line):
            continue  # グラフの目盛りの数字・軸の名前
        if y0 >= 1 - FOOTER_ZONE and all(y0 >= b.bbox[3] for b in blocks):
            continue  # ページ番号（「— 12 —」）・フッター
        candidate = Block(bbox=(round(x0, 5), round(y0, 5), round(x1, 5), round(y1, 5)), kind="text", route="math", lines=[])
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


def _with_table(blocks: list[Block], old: list[Block], box: Bbox) -> list[Block]:
    """old の表を消し、box の中に真ん中がある文字の行をまわりのブロックから抜き出して、1つの表にして読み順に入れる"""
    from operator_ai.layout import reading_order, sort_lines

    old_lines = [ln for b in old for ln in b.lines or []]
    rest = [b for b in blocks if not any(b is o for o in old)]
    rest, taken = _carve(rest, box)
    box = tuple(round(v, 5) for v in box)
    return reading_order(rest, [Block(bbox=box, kind="table", route="table", lines=sort_lines(old_lines + taken))])


def join_tables(blocks: list[Block]) -> list[Block]:
    """罫線から見つけた表が切れたものを1つにする（決算短信の財務表など）。
    1. 重なる表：小さいほうの TABLE_OVERLAP 以上が重なる表は1つにする（数字の列の下の短い横線だけの、中身の無い細い表は消える）
    2. 見出しの帯と本体：左右の端がそろい、上の表が低く（HEADER_BAND_LINES 行分以下）、間が近い（HEADER_BAND_GAP 行分以内）なら
       1つにし、間に挟まった文字の行（区分の見出し・「四半期純利益」の行）も取り込む。間にキャプション（「表2」）があればつながない
    3. すぐ下に続く行：表の下の、行の間が詰まった（TABLE_TAIL_GAP 行分以内）、左に項目名・右端の値が表の右端にそろう行を取り込む
       （罫線から見つけた表は最後の横線で終わるが、その下に合計の行が続く）"""
    line = _line_height(blocks)
    changed = True
    while changed:
        changed = False
        tables = [b for b in blocks if b.route == "table"]
        for i, a in enumerate(tables):
            for b in tables[i + 1:]:
                upper, lower = (a, b) if a.bbox[1] <= b.bbox[1] else (b, a)
                gap = lower.bbox[1] - upper.bbox[3]
                aligned = (abs(upper.bbox[0] - lower.bbox[0]) <= TABLE_EDGE_TOLERANCE
                           and abs(upper.bbox[2] - lower.bbox[2]) <= TABLE_EDGE_TOLERANCE)
                band = (aligned and upper.bbox[3] - upper.bbox[1] <= HEADER_BAND_LINES * line
                        and -line <= gap <= HEADER_BAND_GAP * line)
                if band and _caption_between(blocks, upper, lower):
                    band = False
                if _overlap_share(a.bbox, b.bbox) >= TABLE_OVERLAP or band:
                    blocks = _with_table(blocks, [a, b], _union_box([a.bbox, b.bbox]))
                    changed = True
                    break
            if changed:
                break
    for table in [b for b in blocks if b.route == "table"]:
        x0, y0, x1, y1 = table.bbox
        below = sorted((ln for b in blocks if b.route == "text" for ln in b.lines or [] if ln.bbox[1] >= y1 - line / 2),
                       key=lambda ln: ln.bbox[1])
        bottom, limit = y1, 1.0
        for ln in below:
            if ln.bbox[1] - bottom > TABLE_TAIL_GAP * line:
                limit = ln.bbox[1]
                break
            text = ln.text.strip()
            is_row = (ln.bbox[0] >= x0 - TABLE_EDGE_TOLERANCE and ln.bbox[0] < (x0 + x1) / 2
                      and abs(ln.bbox[2] - x1) <= TABLE_EDGE_TOLERANCE and bool(TABLE_VALUE.search(text))
                      and not text[0].isdigit())
            if not is_row:
                limit = ln.bbox[1]
                break
            bottom = max(bottom, ln.bbox[3])
        if bottom > y1:
            bottom = min(bottom + TABLE_TAIL_PAD * line, limit)  # 次の行（取り込まない行）にはかからない
            blocks = _with_table(blocks, [table], (x0, y0, x1, bottom))
    return blocks


def _caption_between(blocks: list[Block], upper: Block, lower: Block) -> bool:
    """2つの表の間の文字の行に、表のキャプション（「表2」）があるか"""
    return any(upper.bbox[3] <= (ln.bbox[1] + ln.bbox[3]) / 2 <= lower.bbox[1] and TABLE_CAPTION.match(ln.text)
               for b in blocks if b.route == "text" for ln in b.lines or [])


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


def _ink_blobs(image, line: float):
    """墨（長い罫線は除く）を MATH_FIT_DILATE だけ太らせてつないだかたまりごとの、太らせる前の墨の箱 (x0, y0, x1, y1) px"""
    import cv2
    import numpy as np

    from operator_ai.layout import ink_mask

    height, width = image.shape[:2]
    ink = ink_mask(image).astype(np.uint8)
    long_h = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, max(2, int(width * FREE_INK_MAX_RULE))), np.uint8))
    long_v = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((max(2, int(height * FREE_INK_MAX_RULE)), 1), np.uint8))
    ink[(long_h > 0) | (long_v > 0)] = 0
    px = line * height
    kernel = np.ones((max(1, int(px * MATH_FIT_DILATE[1])), max(1, int(px * MATH_FIT_DILATE[0]))), np.uint8)
    n, labels = cv2.connectedComponents(cv2.dilate(ink, kernel), connectivity=8)
    ys, xs = np.nonzero(ink)
    owner = labels[ys, xs]
    boxes = {}
    for k in range(1, n):
        sel = owner == k
        if sel.any():
            boxes[k] = (int(xs[sel].min()), int(ys[sel].min()), int(xs[sel].max()) + 1, int(ys[sel].max()) + 1)
    return list(boxes.values())


def _has_text_line(box, blocks: list[Block], width: int, height: int) -> bool:
    """box（px）の中に真ん中がある、数式でないブロックの行に、日本語の文の行があるか"""
    for b in blocks:
        if b.route == "math":
            continue
        for ln in b.lines or []:
            cx, cy = (ln.bbox[0] + ln.bbox[2]) / 2 * width, (ln.bbox[1] + ln.bbox[3]) / 2 * height
            text = "".join(ln.text.split())
            kana = len(HIRAGANA_KANJI.findall(text))  # カタカナは数えない（OCR が = を「ニ」、- を「ー」と読む）
            if box[0] <= cx <= box[2] and box[1] <= cy <= box[3] and kana >= 2 and kana / len(text) >= MATH_FIT_TEXT_JAPANESE:
                return True
    return False


def fit_math_to_ink(blocks: list[Block], image) -> list[Block]:
    """数式の箱を、墨のかたまりに合わせ直す。OCR は Σ の下の添字を次の行・ブロックに入れたり、前の文の行の添字を
    数式の行に入れたりするので、箱が上下にずれて、上に切れ端が入り下が切れる。
    箱に重なる墨のかたまり（Σ と添字・分数の上下は太らせるとつながる）のうち、上下の真ん中が箱の中にあるものだけで箱を作り直す。
    ほかのかたまりの一部でしかない小さな数式のブロック（文の行の中の Σ の添字だけ）は消す。
    数式に取り込んだ行は、ほかの文のブロックから抜く"""
    height, width = image.shape[:2]
    line = _line_height(blocks)
    blobs = _ink_blobs(image, line)
    grow = MATH_FIT_MAX_GROW * line * height
    out = list(blocks)
    done: set[int] = set()  # 合わせ直した数式のブロック（id）
    for _ in range(3 * len(blocks)):  # 前に合わせた箱に削られたブロックは、新しいブロックとしてもう一度合わせる
        b = next((o for o in out if o.route == "math" and id(o) not in done), None)
        if b is None:
            break
        x0, y0, x1, y1 = b.bbox[0] * width, b.bbox[1] * height, b.bbox[2] * width, b.bbox[3] * height
        regions = [(o.bbox[0] * width, o.bbox[1] * height, o.bbox[2] * width, o.bbox[3] * height)
                   for o in out if o.route in ("table", "figure")]
        free = [p for p in blobs if not any(p[0] < r[2] and p[2] > r[0] and p[1] < r[3] and p[3] > r[1] for r in regions)]
        touching = [p for p in free if p[0] < x1 and p[2] > x0 and p[1] < y1 and p[3] > y0]
        owned = [p for p in touching if y0 <= (p[1] + p[3]) / 2 <= y1 and p[1] >= y0 - grow and p[3] <= y1 + grow]
        # 連立の { や行列のかっこでくくった数行：OCR が1行目だけ数式にしても、かっこごと（数行のかたまり）取り込む
        owned += [p for p in touching if p not in owned and p[3] - p[1] >= MATH_FIT_TALL * line * height
                  and p[3] - p[1] <= MATH_FIT_TALL_MAX * line * height
                  and min(p[3], y1) - max(p[1], y0) >= 0.5 * (y1 - y0)]
        # 箱が数式の一部（分母の字だけなど）：箱の真ん中を含むかたまりが文の行でなければ、そのかたまりごと取り込む
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        owned += [p for p in touching if p not in owned and p[0] <= cx <= p[2] and p[1] <= cy <= p[3]
                  and p[3] - p[1] <= MATH_FIT_TALL_MAX * line * height and not _has_text_line(p, out, width, height)]
        k = next(i for i, o in enumerate(out) if o is b)
        if not owned:
            if touching and (y1 - y0) < line * height:  # 文の行の Σ の添字だけのかけら
                out = out[:k] + out[k + 1:]
            done.add(id(b))
            continue
        gap = MATH_FIT_ROW_GAP * line * height
        grown = True
        while grown:  # 同じ高さに並ぶ続き（∴ a=… など）まで横に広げる
            bx0, by0 = min(p[0] for p in owned), min(p[1] for p in owned)
            bx1, by1 = max(p[2] for p in owned), max(p[3] for p in owned)
            more = [p for p in free if p not in owned and by0 <= p[1] and p[3] <= by1
                    and max(p[0] - bx1, bx0 - p[2]) <= gap]
            owned += more
            grown = bool(more)
        px_box = (min(p[0] for p in owned), min(p[1] for p in owned), max(p[2] for p in owned), max(p[3] for p in owned))
        if _has_text_line(px_box, [o for o in out if o is not b], width, height):
            # 広げると文の行まで入る：文の行の中の数式のかけら（Σ の添字など）なら消し、そうでなければ元の箱のまま
            if (y1 - y0) < line * height:
                out = out[:k] + out[k + 1:]
            done.add(id(b))
            continue
        box = tuple(round(v / d, 5) for v, d in zip(px_box, (width, height, width, height)))
        before, taken_before = _carve(out[:k], box)
        after, taken_after = _carve(out[k + 1:], box)
        lines = sorted([*(b.lines or []), *taken_before, *taken_after], key=lambda ln: (ln.bbox[1], ln.bbox[0]))
        fitted = Block(bbox=box, kind=b.kind, route=b.route, label=b.label, lines=lines)
        done.add(id(fitted))
        out = [*before, fitted, *after]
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
    # 罫線の無い表をキャプションから探し、切れた表をまとめてから、読めなかった数式を足し、読めた数式の切れ端ともう一度まとめる
    merged = join_tables(find_captioned_tables(merged, image))
    return fit_math_to_ink(expand_math(merge_fragments(find_unread_math(merged, image)), image), image)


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
