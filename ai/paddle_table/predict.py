"""
表の画像 → チーム共通のIRの表の要素（cells・aligns・row_rules・col_rules）を、PaddleOCR の表認識で作る。

    python -m paddle_table.predict <表の画像> [--ocr paddle|easyocr]

  1. 列の範囲: PaddleOCR の TableRecognitionPipelineV2 のセルの箱（HTML の td と合えばそれと、合わなければ箱の左端の集まりから）
  2. 行とセルの中身: PaddleOCR の文字の行（PP-OCRv6 の認識）を、同じ高さに並ぶものごとに1行にし、セルの中の折り返しだけつなぐ
     （rows_from_lines）。--ocr easyocr ならセルの中身は EasyOCR で読み直す
  3. 罫線・列の揃え: image_table（ikumi）の element_from_spans を呼ぶ（中は変えない）。罫線は detect_rules、
     値の列の揃えは value_aligns で決め直す

IR には結合セルが無いので、colspan・rowspan のセルは左上のマスに文字を入れ、残りのマスは空文字にする。
"""

import argparse
import json
import re
from html.parser import HTMLParser

from PIL import Image

from common.ir import Element
from image_table.predict import LINE_SHARE, element_from_spans, ink_of

# 文字の検出・認識のモデル。表の既定（PP-OCRv4_server_rec_doc）は中国語向けで、日本語のかなを読み違える。
# 試験用の表 100 個で、認識を v5 → v6 にするとセルの文字 0.965 → 0.969（v5 は「す」を落としやすい）。
# 検出も v6 にすると 0.925 に下がったので、検出は v5 のまま
TEXT_DET_MODEL = "PP-OCRv5_server_det"
TEXT_REC_MODEL = "PP-OCRv6_medium_rec"
# TableRecognitionPipelineV2.predict に渡すオプション。表の形を、構造のモデル（SLANeXt）ではなくセルの検出
# （RT-DETR）の箱から作る。折り返しのある表 171 個で、形 0.690 → 0.971・セルの文字 0.670 → 0.973（2026-12-03）。
# 構造のモデルは、セルの中で折り返した2行目を別の行にしがち。use_e2e_*（表全体を1つのモデルで読む）は悪かった
PREDICT_OPTIONS = {"use_wired_table_cells_trans_to_html": True, "use_wireless_table_cells_trans_to_html": True}
# 揃えを調べるとき、列の範囲を両側に広げる画素数（隣の列や縦の罫線までは届かない幅）
ALIGN_MARGIN = 3
# 罫線を調べるとき、行・列の範囲を両側から縮める画素数
RULE_MARGIN = 3
# この長さ（px）以上続く横線・縦線は罫線とみなし、文字の範囲を測るときに除く
LINE_MIN_PX = 40
BOX_SUPPORT = 0.25  # セルの箱から列を作るとき、一番多い列の箱の数のこの割合以上の箱が左端をそろえていれば列


class _TableHTML(HTMLParser):
    """<tr><td colspan rowspan>…</td></tr> を、行ごとの (文字, colspan, rowspan) の並びにする"""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[tuple[str, int, int]]] = []
        self._cell: list[str] | None = None
        self._span = (1, 1)

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.rows.append([])
        elif tag in ("td", "th"):
            a = dict(attrs)
            self._cell, self._span = [], (int(a.get("colspan") or 1), int(a.get("rowspan") or 1))

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._cell is not None:
            if not self.rows:
                self.rows.append([])
            self.rows[-1].append((" ".join("".join(self._cell).split()), *self._span))
            self._cell = None

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)


def html_to_grid(html: str) -> tuple[list[list[str]], list[tuple[int, int, int, int]]]:
    """HTML → (マス目の文字, td ごとの (行, 列, rowspan, colspan))。td の並びは HTML に出てくる順（セルの箱と同じ順）"""
    parser = _TableHTML()
    parser.feed(html)
    taken: set[tuple[int, int]] = set()
    placed: list[tuple[int, int, int, int]] = []
    texts: dict[tuple[int, int], str] = {}
    for r, row in enumerate(parser.rows):
        c = 0
        for text, colspan, rowspan in row:
            while (r, c) in taken:
                c += 1
            for dr in range(rowspan):
                for dc in range(colspan):
                    taken.add((r + dr, c + dc))
            texts[(r, c)] = text
            placed.append((r, c, rowspan, colspan))
            c += colspan
    if not taken:
        return [], []
    n_rows = max(r for r, _ in taken) + 1
    n_cols = max(c for _, c in taken) + 1
    cells = [[texts.get((r, c), "") for c in range(n_cols)] for r in range(n_rows)]
    return cells, placed


def text_ink(ink):
    """墨から、長い横線・縦線（罫線）を消したもの。文字の線はこれより短い（200dpi で1文字 30px くらい）"""
    import cv2
    import numpy as np

    mask = ink.astype(np.uint8)
    lines = np.zeros_like(mask)
    for kernel in ((1, LINE_MIN_PX), (LINE_MIN_PX, 1)):
        lines |= cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones(kernel, np.uint8))
    return ink & ~lines.astype(bool)


def _tight(ink, box) -> tuple[float, float, float, float] | None:
    """セルの箱の中の文字の墨を囲む四角（px）。箱の幅（高さ）の半分以上続く線（罫線）は除く。墨が無ければ None"""
    import numpy as np

    h, w = ink.shape
    x0, y0 = max(0, int(box[0])), max(0, int(box[1]))
    x1, y1 = min(w, int(np.ceil(box[2]))), min(h, int(np.ceil(box[3])))
    part = ink[y0:y1, x0:x1].copy()
    if part.size == 0:
        return None
    part[part.mean(1) > LINE_SHARE, :] = False
    part[:, part.mean(0) > LINE_SHARE] = False
    # 罫線の交わる角に残る1画素だけの墨は数えない（2画素以上ある行・列だけ）
    ys, xs = np.flatnonzero(part.sum(1) >= 2), np.flatnonzero(part.sum(0) >= 2)
    if not len(ys) or not len(xs):  # 墨が縦にも横にも1画素ずつしか続かない（点だけ）
        return None
    return x0 + xs[0], y0 + ys[0], x0 + xs[-1] + 1, y0 + ys[-1] + 1


def spans_from_boxes(placed: list[tuple[int, int, int, int]], boxes: list, n_rows: int, n_cols: int, ink=None):
    """行の範囲と列の範囲（image_table と同じ (始まり, 終わり) の並び、px）を作る。箱と td の数が合わなければ None。
    セルの箱が1つも無い行・列（全部が空のセル）の範囲は None にする。

    PaddleOCR のセルの箱は隣のセルと接していて罫線を含むので、そのままだと image_table の罫線・揃えの求め方
    （範囲の「間」の空白に線があるか、範囲の中で文字がどちらに寄るか）が使えない。そこで ink（墨）を渡すと、
    セルの箱を中の文字の墨まで縮めてから範囲を作る。文字の無い行・列だけセルの箱のまま使う。結合したセルは使わない"""
    if len(placed) != len(boxes):
        return None
    text_rows: list[list[float]] = [[] for _ in range(n_rows)]
    text_cols: list[list[float]] = [[] for _ in range(n_cols)]
    box_rows: list[list[float]] = [[] for _ in range(n_rows)]
    box_cols: list[list[float]] = [[] for _ in range(n_cols)]
    for (r, c, rowspan, colspan), box in zip(placed, boxes):
        tight = _tight(ink, box) if ink is not None else None
        if rowspan == 1:
            box_rows[r] += [box[1], box[3]]
            text_rows[r] += [tight[1], tight[3]] if tight else []
        if colspan == 1:
            box_cols[c] += [box[0], box[2]]
            text_cols[c] += [tight[0], tight[2]] if tight else []
    rows = [t or b for t, b in zip(text_rows, box_rows)]
    cols = [t or b for t, b in zip(text_cols, box_cols)]
    return [(min(v), max(v)) if v else None for v in rows], [(min(v), max(v)) if v else None for v in cols]


def _union(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """重なる区間をまとめ、始まりの順に並べる"""
    out: list[tuple[float, float]] = []
    for a, b in sorted(intervals):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _clusters(values: list[float], gap: float) -> list[list[float]]:
    """並べた値を、間が gap より開くところで分ける"""
    groups: list[list[float]] = []
    for v in sorted(values):
        if groups and v - groups[-1][-1] <= gap:
            groups[-1].append(v)
        else:
            groups.append([v])
    return groups


def grid_from_boxes(boxes: list, lines: list[tuple[str, list[float]]]):
    """セルの箱の数が HTML の td と合わないときの行・列の範囲。HTML は使わず、箱の左端・上端の集まりから作る。

    列：箱の左端が集まるところ（一番多い列の BOX_SUPPORT 以上の箱がある）を列の始まりにし、
        その列に入る文字の行の左端〜右端を列の範囲にする（罫線を含まない）
    行：箱の上端が集まるところごとに、その箱の上〜下（rows_from_lines で「同じ箱か」を見るのに使う）
    作れなければ None"""
    import statistics

    if not boxes:
        return None
    height = statistics.median(b[3] - b[1] for b in boxes)
    gap = max(4.0, 0.5 * height)
    lefts = [g for g in _clusters([b[0] for b in boxes], gap)]
    most = max(len(g) for g in lefts)
    starts = [statistics.median(g) for g in lefts if len(g) >= max(2, BOX_SUPPORT * most)]
    if len(starts) < 2:
        return None
    edges = starts[1:] + [float("inf")]
    found: dict[int, list[float]] = {}
    for t, (x0, _, x1, _) in lines:
        if not t.strip():
            continue
        cx = (x0 + x1) / 2
        c = max((k for k, a in enumerate(starts) if a <= cx), default=0)
        if x0 < starts[c] - gap or x1 > edges[c] + gap:
            continue  # いくつかの列にまたがる見出し（結合セル）は、列の範囲に入れない
        a, b = found.get(c, [x0, x1])
        found[c] = [min(a, x0), max(b, x1)]
    cols = [tuple(found[c]) for c in range(len(starts)) if c in found]
    if len(cols) < 2:
        return None
    rows = []
    for g in _clusters([b[1] for b in boxes], gap):
        members = [b for b in boxes if g[0] <= b[1] <= g[-1]]
        rows.append((min(b[1] for b in members), statistics.median(b[3] for b in members)))
    return rows, cols


def spans_from_lines(lines: list[tuple[str, list[float]]]):
    """セルの箱が使えないときの行・列の範囲。OCR の行の箱を縦・横に投げて、重なるものをまとめる。
    折り返したセルは行が分かれるが、あとで merge_wrapped_rows がつなぎ直す"""
    boxes = [b for t, b in lines if t.strip()]
    if not boxes:
        return None
    return _union([(b[1], b[3]) for b in boxes]), _union([(b[0], b[2]) for b in boxes])


def match_boxes(cells: list[list[str]], placed: list[tuple[int, int, int, int]], n_boxes: int):
    """セルの箱と対応する td の並び。PaddleOCR は罫線の無い表で、文字のあるセルの箱だけを返すことがあるので、
    数が合わなければ文字のあるセルだけで合わせてみる。それでも合わなければ None"""
    if len(placed) == n_boxes:
        return placed
    filled = [p for p in placed if cells[p[0]][p[1]]]
    return filled if len(filled) == n_boxes else None


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def reading_order(items: list[tuple[float, float, float, str]]) -> list[str]:
    """(上, 下, 左, 文字) の並び → 上から、同じ高さ（上下の重なりが低いほうの高さの半分以上）なら左から"""
    lines: list[list[tuple[float, float, float, str]]] = []
    for item in sorted(items, key=lambda it: (it[0] + it[1]) / 2):
        last = lines[-1][-1] if lines else None
        if last and _overlap(item[0], item[1], last[0], last[1]) >= 0.5 * min(item[1] - item[0], last[1] - last[0]):
            lines[-1].append(item)
        else:
            lines.append([item])
    return [it[3] for line in lines for it in sorted(line, key=lambda it: it[2])]


def shrink(spans: list, margin: float) -> list:
    """範囲を両側から margin ずつ縮める（短すぎる範囲は真ん中の1点にする）"""
    out = []
    for a, b in spans:
        m = min(margin, (b - a) / 2)
        out.append((a + m, b - m))
    return out


def _longest_run(mask) -> int:
    """1次元の真偽の並びで、True が途切れずに続く一番長い長さ"""
    import numpy as np

    padded = np.concatenate(([0], mask.astype(np.int8), [0]))
    edges = np.flatnonzero(np.diff(padded))
    return int((edges[1::2] - edges[0::2]).max(initial=0))


def detect_rules(ink, rows: list, cols: list) -> tuple[list[bool], list[bool]]:
    """(行の境目ごとの横線の有無, 列の境目ごとの縦線の有無)。境目の考え方は image_table（rules）と同じで、
    行（列）の範囲の間の空白に、表の幅（高さ）の LINE_SHARE 以上**途切れずに続く**線があるか。

    image_table との違い：
      - 文字の範囲は罫線のすぐそばの1画素まで含むことがあり、そのままだと境目の空白から線が外れて見落とすので、
        範囲を RULE_MARGIN 画素ずつ縮めてから調べる
      - 縮めると文字の一番下の行（セリフで墨が詰まる）が境目に入り、墨の量だけだと線と取り違えるので、
        墨の量ではなく途切れずに続く長さで決める"""
    import numpy as np

    from image_table.predict import boundaries

    rows, cols = shrink(rows, RULE_MARGIN), shrink(cols, RULE_MARGIN)
    x0, x1 = int(cols[0][0]), int(np.ceil(cols[-1][1]))
    y0, y1 = int(rows[0][0]), int(np.ceil(rows[-1][1]))
    width, height = max(1, x1 - x0), max(1, y1 - y0)
    # 墨の量が足りない行（列）は線になりえないので、先に除いてから続く長さを数える（速さのため）
    row_share = ink[:, x0:x1].mean(1)
    col_share = ink[y0:y1, :].mean(0)
    row_rules = [any(_longest_run(ink[y, x0:x1]) > LINE_SHARE * width for y in range(a, b) if row_share[y] > LINE_SHARE)
                 for a, b in boundaries(rows, ink.shape[0])]  # fmt: skip
    col_rules = [any(_longest_run(ink[y0:y1, x]) > LINE_SHARE * height for x in range(a, b) if col_share[x] > LINE_SHARE)
                 for a, b in boundaries(cols, ink.shape[1])]  # fmt: skip
    return row_rules, col_rules


def drop_empty(cells: list[list[str]]) -> list[list[str]]:
    """全部のセルが空の行・列を除く（PaddleOCR が表の端に空の行・列を足すことがある）"""
    cells = [row for row in cells if any(row)]
    keep = [c for c in range(len(cells[0]) if cells else 0) if any(row[c] for row in cells)]
    return [[row[c] for c in keep] for row in cells]


def join_wrapped(first: str, second: str) -> str:
    """折り返した2行の文字をつなぐ。英数字どうしなら空白を挟み、日本語はそのままつなぐ"""
    if not first or not second:
        return first or second
    ascii_end = first[-1].isascii() and first[-1].isalnum()
    ascii_start = second[0].isascii() and second[0].isalnum()
    return f"{first} {second}" if ascii_end and ascii_start else first + second


# 値のセル（数字・「－」だけ）。数字は折り返さないので、下の行にあれば続きではなく別の行
VALUE = re.compile(r"[△▲+\-−－–—(（]*[\d.,，．\s]*\d[\d.,，．\s]*[%％)）]*|[\-−－–—一ー]")
CONTINUE_GAP = 1.0  # 同じセルの箱の中の2つの文字の行を続きとみなす、行の間のすき間の上限（文字の高さに対する割合）
WRAP_GAP = 1.0  # 別々のセルの箱に分かれた2つの文字の行を、折り返しの続きとみなすすき間の上限
INDENT_TOLERANCE = 0.5  # 左端の差がこれ（文字の高さに対する割合）以下なら、同じ字下げ


def _rule_between(ink, y0: float, y1: float, x0: float, x1: float) -> bool:
    """y0〜y1 の間（前後 RULE_MARGIN 画素を含む）に、x0〜x1 の幅の LINE_SHARE 以上途切れずに続く横線があるか"""
    import numpy as np

    a, b = max(0, int(y0) - RULE_MARGIN), min(ink.shape[0], int(np.ceil(y1)) + RULE_MARGIN)
    xa, xb = max(0, int(x0)), min(ink.shape[1], int(np.ceil(x1)))
    width = max(1, xb - xa)
    return any(_longest_run(ink[y, xa:xb]) > LINE_SHARE * width for y in range(a, b) if ink[y, xa:xb].mean() > LINE_SHARE)


def _column_of(x0: float, x1: float, cols: list) -> int:
    cx = (x0 + x1) / 2
    return max(range(len(cols)), key=lambda c: (_overlap(x0, x1, *cols[c]), -abs(cx - (cols[c][0] + cols[c][1]) / 2)))


def line_bands(lines: list[tuple[str, list[float]]]) -> list[list[tuple[float, float, float, float, str]]]:
    """文字の行（文字, 箱）→ 同じ高さに並ぶものの組（帯）の並び。上から。
    帯の上下の範囲と、文字の行の高さの半分以上重なれば同じ帯"""
    items = sorted(((b[1], b[3], b[0], b[2], t.strip()) for t, b in lines if t.strip()), key=lambda it: (it[0] + it[1]) / 2)
    bands: list[list] = []
    for it in items:
        if bands:
            top, bottom = min(b[0] for b in bands[-1]), max(b[1] for b in bands[-1])
            if _overlap(it[0], it[1], top, bottom) >= 0.5 * (it[1] - it[0]):
                bands[-1].append(it)
                continue
        bands.append([it])
    return bands


def _extents(band: list, cols: list) -> dict[int, tuple[float, float]]:
    """帯の中の文字の、列ごとの左端・右端"""
    out: dict[int, tuple[float, float]] = {}
    for it in band:
        c = _column_of(it[2], it[3], cols)
        a, b = out.get(c, (it[2], it[3]))
        out[c] = (min(a, it[2]), max(b, it[3]))
    return out


def _value_between(upper: list, lower: list, height: float) -> bool:
    """2行に折り返した項目名の横に、値が2行の真ん中の高さで1つだけ書いてある（決算短信の
    「事業の取得による支出／（取得時の…純額）」の横の「△12,113」）。値の真ん中が、上の項目名と下の項目名の
    真ん中どうしの間にあり、どちらからも文字の高さの 1/4 以上離れている"""
    labels_up = [(it[0] + it[1]) / 2 for it in upper if not VALUE.fullmatch(it[4])]
    labels_low = [(it[0] + it[1]) / 2 for it in lower if not VALUE.fullmatch(it[4])]
    values = [(it[0] + it[1]) / 2 for it in upper + lower if VALUE.fullmatch(it[4])]
    if not labels_up or not labels_low or not values:
        return False
    a, b = max(labels_up) + 0.25 * height, min(labels_low) - 0.25 * height
    return a < b and all(a < v < b for v in values)


def _first_word_width(texts: list[str], width: float) -> float:
    """下の行の最初の1語の幅（px）の見積もり。英数字なら空白までの語、日本語なら1字"""
    text = " ".join(texts).strip()
    if not text:
        return 0.0
    word = text.split()[0] if text[0].isascii() else text[0]
    return width * len(word) / max(1, len(text))


def _aligned(upper: tuple[float, float], lower: tuple[float, float], lower_texts: list[str], tolerance: float,
             right_end: float, left_only: bool = False) -> bool:
    """下の文字の行が、上の文字の行の折り返しの続きに見えるか（セルの中で折り返した文字は、セルの揃えでそろう）。
    真ん中・右でそろうなら続き（left_only なら見ない。見出しの改行など）。
    左でそろうときは、決算短信の同じ字下げの別の行（「四半期純利益」の下の「営業活動による…への調整」）と見分けるため、
    幅が足りずに折り返したように見えるか（下の行が、上の行に下の行の最初の1語を足した長さを超えない）も見る。
    right_end はその列の文字の右端の一番右"""
    if not left_only and (abs(upper[1] - lower[1]) <= tolerance
                          or abs((upper[0] + upper[1]) - (lower[0] + lower[1])) / 2 <= tolerance):
        return True
    if abs(upper[0] - lower[0]) > tolerance:
        return False
    lower_width = lower[1] - lower[0]
    word = _first_word_width(lower_texts, lower_width)
    if lower_width > (upper[1] - upper[0]) + word + tolerance:
        return False
    # left_only（上に値がある・別々の箱）なら、上の行に下の行の最初の1語を足すと列の右端（right_end）を超える
    # （入りきらないから折り返した）ことも見る。決算短信の「その他の収益・費用計」の下の「金融収益・費用：」は超えない
    return not left_only or upper[1] + word >= right_end - tolerance


def rows_from_lines(lines: list[tuple[str, list[float]]], cols: list, ink, box_rows: list | None = None):
    """文字の行から表の行を組む。返すのは (cells, rows)。

    PaddleOCR のセルの検出は、行の間が狭く横線の無い表（決算短信など）で2行を1つのセルにまとめる。
    そこで、同じ高さに並ぶ文字の行（帯）を1行ずつの候補にし、上の帯の続き（セルの中の折り返し）だけをつなぐ。
    下の帯を上の帯の続きとみなす条件（全部）：
      - 間に横線が無い
      - 下の帯の文字は、どれも上の帯の同じ列に文字があり、左端がそろう（字下げが同じ）。値（数字・「－」）ではない
      - すき間が狭い：同じセルの箱の中なら文字の高さの CONTINUE_GAP 倍以下。別々の箱なら WRAP_GAP 倍以下で、
        しかも上の帯で文字のある列のどれかが、下の帯では空（折り返さなかったセル）
    box_rows（セルの箱から作った行の範囲）が無いときは、どの帯も別々の箱にあるとみなす"""
    import statistics

    bands = line_bands(lines)
    if not bands:
        return [], []
    height = statistics.median(it[1] - it[0] for band in bands for it in band)
    x0, x1 = cols[0][0], cols[-1][1]
    right_ends: dict[int, float] = {}  # 列ごとの、文字の右端の一番右
    for band in bands:
        for c, (_, b) in _extents(band, cols).items():
            right_ends[c] = max(right_ends.get(c, b), b)

    def box_row(band):
        if not box_rows:
            return None
        top, bottom = min(b[0] for b in band), max(b[1] for b in band)
        overlaps = [_overlap(top, bottom, *r) for r in box_rows]
        best = max(range(len(box_rows)), key=lambda r: overlaps[r])
        return best if overlaps[best] > 0 else None

    groups: list[list[list]] = [[bands[0]]]
    for band in bands[1:]:
        upper = groups[-1][-1]
        # 比べる相手は、今の行（つないだ帯の全部）の列ごとの一番下の文字の行
        up_cols: dict[int, tuple[float, float]] = {}
        for b in groups[-1]:
            up_cols.update(_extents(b, cols))
        low_cols = _extents(band, cols)
        low_texts: dict[int, list[str]] = {}
        for it in sorted(band, key=lambda it: it[2]):
            low_texts.setdefault(_column_of(it[2], it[3], cols), []).append(it[4])
        top, bottom = min(b[0] for b in band), max(b[1] for b in upper)
        gap = top - bottom
        tolerance = INDENT_TOLERANCE * height
        # 上の帯に値がある（表の本体の行）なら、文字の右端・真ん中がたまたまそろっても続きとはみなさない
        # （決算短信の「期末残高」と次の「資本剰余金」は、字下げと字数の違いで右端がそろう）
        # ただし同じセルの箱の中で、上に値が無い（項目名・見出しだけ）なら、真ん中・右でそろうのも続きとみなす
        same_box = box_rows is not None and box_row(band) is not None and box_row(band) == box_row(upper)
        up_values = any(VALUE.fullmatch(it[4]) for b in groups[-1] for it in b) or not same_box
        aligned = (not any(VALUE.fullmatch(it[4]) for it in band)
                   and all(c in up_cols and _aligned(up_cols[c], low_cols[c], low_texts.get(c, []), tolerance, right_ends[c], left_only=up_values)
                           for c in low_cols))  # fmt: skip
        if _value_between(upper, band, height):
            continued = gap <= CONTINUE_GAP * height
        elif same_box:
            continued = aligned and gap <= CONTINUE_GAP * height
        else:
            continued = aligned and gap <= WRAP_GAP * height and len(low_cols) < len(up_cols)
        if continued and not _rule_between(ink, bottom, top, x0, x1):
            groups[-1].append(band)
        else:
            groups.append([band])

    cells, rows = [], []
    for group in groups:
        items = [it for band in group for it in band]
        found: dict[int, list] = {}
        for it in items:
            found.setdefault(_column_of(it[2], it[3], cols), []).append((it[0], it[1], it[2], it[4]))
        row = []
        for c in range(len(cols)):
            text = ""
            for t in reading_order(found.get(c, [])):
                text = join_wrapped(text, t)
            row.append(text)
        cells.append(row)
        rows.append((min(it[0] for it in items), max(it[1] for it in items)))
    return cells, rows

# PaddleOCR の文字の認識は中国語と一緒に学習していて、日本語の字を中国の字形で返すことがある（決算短信で見たもの）
GLYPHS = str.maketrans({"增": "増", "剩": "剰", "卻": "却", "產": "産", "壳": "売", "·": "・"})
DASHES = {"一", "ー", "－", "−", "-", "―", "—"}  # 値の列で、これだけのセルは「—」（値なし）


def clean_cells(cells: list[list[str]]) -> list[list[str]]:
    """字形を日本語に直し、値の列（文字のあるセルの半分以上が数字）で「一」などだけのセルを「—」にする"""
    cells = [[t.translate(GLYPHS) for t in row] for row in cells]
    for c in range(len(cells[0]) if cells else 0):
        texts = [row[c] for row in cells if row[c] and row[c] not in DASHES]
        if texts and sum(bool(VALUE.fullmatch(t)) for t in texts) >= 0.5 * len(texts):
            for row in cells:
                if row[c] in DASHES:
                    row[c] = "—"
    return cells


def tighten_rows(ink, rows: list, cols: list) -> list:
    """文字の行の箱から作った行の範囲を、罫線を消した墨のある高さまで縮める。OCR の箱は上下に余白があり、
    行の間が狭い表では隣の行の文字の墨まで入って、揃えの測り方（左右の余白）が狂う。墨が無ければそのまま"""
    import numpy as np

    x0, x1 = max(0, int(cols[0][0])), int(np.ceil(cols[-1][1]))
    out = []
    for top, bottom in rows:
        a, b = max(0, int(top)), min(ink.shape[0], int(np.ceil(bottom)))
        ys = np.flatnonzero(ink[a:b, x0:x1].sum(1) >= 2)
        out.append((a + ys[0], a + ys[-1] + 1) if len(ys) else (top, bottom))
    return out


def value_aligns(ink, rows: list, cols: list, cells: list[list[str]], aligns: list[str]) -> list[str]:
    """値の列（文字のあるセルの半分以上が数字）は、値のセルだけで揃えを決め直す。
    決算短信の表は見出しが数字より広く真ん中に組まれていて、見出しまで入れると右揃えの数字の列が「真ん中」「左」になる。
    値の文字数が全部同じ列は、値だけでは揃えが分からないので、元の答え（見出しも入れたもの）のまま"""
    from image_table.predict import aligns as measure

    out = list(aligns)
    for c in range(len(cols)):
        filled = [r for r in range(len(rows)) if cells[r][c]]
        values = [r for r in filled if VALUE.fullmatch(cells[r][c]) and cells[r][c] not in DASHES]
        if len(values) < 2 or len(values) < 0.5 * len(filled) or len({len(cells[r][c]) for r in values}) < 2:
            continue
        out[c] = measure(text_ink(ink), [rows[r] for r in values], [cols[c]])[0]
    return out


def merge_wrapped_rows(cells: list[list[str]], rows: list, row_rules: list[bool]):
    """セルの中で折り返した文字を、PaddleOCR が別の行に分けたものをつなぎ直す。

    行 r を上の行 r-1 の続きとみなす条件：間に横線が無い・空のセルが1つ以上ある・文字のあるセルが1つ以上あり、
    その全部で上の行の同じ列にも文字がある（数字の列は折り返さないので、続きの行ではそこが空になる）。
    返すのは (cells, rows)。row_rules は image_table と同じく行の数 + 1 個（境目ごと）"""
    out_cells, out_rows = [list(cells[0])], [rows[0]]
    for r in range(1, len(cells)):
        row, above = cells[r], out_cells[-1]
        filled = [c for c, t in enumerate(row) if t]
        continued = (not row_rules[r] and len(filled) < len(row) and filled
                     and all(c < len(above) and above[c] for c in filled))  # fmt: skip
        if continued:
            out_cells[-1] = [join_wrapped(a, b) for a, b in zip(above, row)] + above[len(row):]
            out_rows[-1] = (out_rows[-1][0], rows[r][1])
        elif any(row):
            out_cells.append(list(row))
            out_rows.append(rows[r])
    return out_cells, out_rows


class PaddleTable:
    """モデルの読み込みは重い（初回はダウンロードもある）ので、最初に1回だけ作って使い回す"""

    def __init__(self, text_det_model: str = TEXT_DET_MODEL, text_rec_model: str = TEXT_REC_MODEL, **predict_options) -> None:
        """predict_options は TableRecognitionPipelineV2.predict にそのまま渡す（試すとき用）"""
        from paddleocr import TableRecognitionPipelineV2

        self.predict_options = {**PREDICT_OPTIONS, **predict_options}

        self.pipeline = TableRecognitionPipelineV2(
            use_doc_orientation_classify=False, use_doc_unwarping=False, use_layout_detection=False,
            text_detection_model_name=text_det_model, text_recognition_model_name=text_rec_model,
        )  # fmt: skip

    def raw(self, image: Image.Image) -> dict | None:
        """PaddleOCR の結果のうち、表1つ分（pred_html・cell_box_list）。表が見つからなければ None"""
        import numpy as np

        bgr = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
        for result in self.pipeline.predict(bgr, **self.predict_options):
            tables = result.json.get("res", result.json).get("table_res_list", [])
            if tables:
                return tables[0]
        return None

    def element(self, image: Image.Image, bbox=(0.0, 0.0, 1.0, 1.0), reader=None) -> Element:
        """表の画像 → IRの表の要素。reader（EasyOCR の Reader）を渡すと、セルの中身は EasyOCR で読み直す"""
        return element_from_raw(image, self.raw(image), bbox=bbox, reader=reader)


def element_from_raw(image: Image.Image, table: dict | None, bbox=(0.0, 0.0, 1.0, 1.0), reader=None) -> Element:
    """PaddleOCR の結果（PaddleTable.raw）→ IRの表の要素。PaddleOCR を動かし直さずに試せるよう分けてある"""
    if table is None:
        return Element(kind="table", bbox=bbox, label="table")
    cells, placed = html_to_grid(table.get("pred_html") or "")
    if not cells:
        return Element(kind="table", bbox=bbox, label="table")
    ink = ink_of(image)
    ocr = table.get("table_ocr_pred") or {}
    lines = list(zip(ocr.get("rec_texts", []), ocr.get("rec_boxes", [])))
    boxes = table.get("cell_box_list", [])
    matched = match_boxes(cells, placed, len(boxes))
    spans = spans_from_boxes(matched, boxes, len(cells), len(cells[0]), text_ink(ink)) if matched else None
    if spans is not None:
        # 範囲の無い行・列（全部が空のセル）は除く
        keep_r = [r for r, v in enumerate(spans[0]) if v is not None]
        keep_c = [c for c, v in enumerate(spans[1]) if v is not None]
        cells = [[cells[r][c] for c in keep_c] for r in keep_r]
        spans = ([spans[0][r] for r in keep_r], [spans[1][c] for c in keep_c]) if keep_r and keep_c else None
    if spans is None and lines:
        # セルの箱が td と対応しない（決算短信の表のように、PaddleOCR の HTML の行・列がずれるときなど）：
        # HTML は使わず、セルの箱の位置から行・列を作る
        spans = grid_from_boxes(boxes, lines)
    if spans is None:
        # セルの箱も使えない（PaddleOCR が文字の行の箱をそのまま返したときなど）：OCR の行の箱から範囲を作る
        # ただし文字の検出が隣のセルの文字を1行にまとめると列がくっつくので、列の数が HTML（空の列を除く）と
        # 合わないときは使わず、HTML の文字のまま返す（罫線・揃えは書かない）
        spans = spans_from_lines(lines)
        html_cells = drop_empty(cells)
        if spans is None or not html_cells or len(spans[1]) != len(html_cells[0]):
            return Element(kind="table", bbox=bbox, cells=clean_cells(html_cells), label="table")
    rows, cols = spans
    if lines:
        cells, rows = rows_from_lines(lines, cols, ink, rows)
        rows = tighten_rows(text_ink(ink), rows, cols)
        # 文字が1つも入らなかった列（セルの箱が余分に作った列）は除く
        keep = [c for c in range(len(cols)) if any(row[c] for row in cells)]
        if keep and len(keep) < len(cols):
            cells, cols = [[row[c] for c in keep] for row in cells], [cols[c] for c in keep]
    else:
        cells, rows = merge_wrapped_rows(cells, rows, detect_rules(ink, rows, cols)[0])
    # 揃えは列の中の文字の左端・右端で決める。範囲が文字ぴったりだと、端の薄い画素が範囲の外に出て
    # どのセルも「列の幅いっぱい」に見えてしまうので、少し広げて渡す
    el = element_from_spans(image, rows, shrink(cols, -ALIGN_MARGIN), bbox=bbox, reader=reader)
    el.row_rules, el.col_rules = detect_rules(ink, rows, cols)
    if el.aligns and len(cells) == len(rows):
        el.aligns = value_aligns(ink, rows, shrink(cols, -ALIGN_MARGIN), cells, el.aligns)
    if reader is None:
        el.cells = clean_cells(cells)
    return el


def main() -> None:
    parser = argparse.ArgumentParser(description="表の画像を、PaddleOCR で IR の表の要素（JSON）にする")
    parser.add_argument("image")
    parser.add_argument("--ocr", choices=("paddle", "easyocr"), default="paddle", help="セルの中身を読む OCR")
    args = parser.parse_args()
    with Image.open(args.image) as image:
        image.load()
    reader = None
    if args.ocr == "easyocr":
        from image_table.predict import get_reader

        reader = get_reader()
    el = PaddleTable().element(image, reader=reader)
    fields = ("cells", "aligns", "row_rules", "col_rules")
    print(json.dumps({k: getattr(el, k) for k in fields}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    import os

    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")  # 毎回のモデル置き場の確認（遅い）を省く
    main()
