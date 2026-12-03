"""
表の画像 → チーム共通のIRの表の要素（cells・aligns・row_rules・col_rules）を、PaddleOCR の表認識で作る。

    python -m paddle_table.predict <表の画像> [--ocr paddle|easyocr]

  1. 行・列の形とセルの箱: PaddleOCR の TableRecognitionPipelineV2（表の HTML と、セルごとの箱を返す）
  2. セルの中身: PaddleOCR の文字認識（既定。日本語も読める PP-OCRv5）か、セルの箱を EasyOCR で読む（--ocr easyocr）
  3. 罫線・列の揃え: image_table（ikumi）と同じやり方（image_table.predict.element_from_spans を呼ぶ。中は変えない）

IR には結合セルが無いので、colspan・rowspan のセルは左上のマスに文字を入れ、残りのマスは空文字にする。
"""

import argparse
import json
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
    if not len(ys):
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


def assign_lines(lines: list[tuple[str, list[float]]], rows: list, cols: list) -> list[list[str]]:
    """OCR が読んだ1行ずつ（文字, 箱 px）を、行・列の範囲に入れてマス目の文字にする。

    PaddleOCR の表の HTML の文字は、セルの箱に入らなかった行（折り返した2行目など）を落としたり、
    隣のセルに入れたりする。そこで文字は自分で入れ直す。
      列：横の重なりが一番大きい列（重ならなければ真ん中が一番近い列）
      行：縦の重なりが一番大きい行。重ならなければ、その行より上で一番近い行（セルの文字は上に揃えて組むので、
          どの行にも入らない行は、上のセルの折り返し）
    セルの中は、上から、同じ高さなら左から並べる"""
    found: dict[tuple[int, int], list[tuple[float, float, str]]] = {}
    for text, (x0, y0, x1, y1) in lines:
        if not text.strip():
            continue
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        col = max(range(len(cols)), key=lambda c: (_overlap(x0, x1, *cols[c]), -abs(cx - (cols[c][0] + cols[c][1]) / 2)))
        y_overlaps = [_overlap(y0, y1, *r) for r in rows]
        if max(y_overlaps) > 0:
            row = max(range(len(rows)), key=lambda r: y_overlaps[r])
        else:
            above = [r for r in range(len(rows)) if rows[r][0] <= cy]
            row = above[-1] if above else 0
        found.setdefault((row, col), []).append((y0, y1, x0, text.strip()))
    cells = [["" for _ in cols] for _ in rows]
    for (r, c), items in found.items():
        text = ""
        for t in reading_order(items):
            text = join_wrapped(text, t)
        cells[r][c] = text
    return cells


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
        table = self.raw(image)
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
        if spans is None:
            # セルの箱が td と対応しない（PaddleOCR が文字の行の箱をそのまま返したときなど）：OCR の行の箱から範囲を作る
            # ただし文字の検出が隣のセルの文字を1行にまとめると列がくっつくので、列の数が HTML（空の列を除く）と
            # 合わないときは使わず、HTML の文字のまま折り返しだけつなぎ直す（罫線・揃えは書かない）
            spans = spans_from_lines(lines)
            html_cells = drop_empty(cells)
            if spans is None or not html_cells or len(spans[1]) != len(html_cells[0]):
                dummy = [(0, 0)] * len(html_cells)
                merged = merge_wrapped_rows(html_cells, dummy, [False] * (len(html_cells) + 1))[0] if html_cells else []
                return Element(kind="table", bbox=bbox, cells=merged, label="table")
        rows, cols = spans
        if lines:
            cells = assign_lines(lines, rows, cols)
        cells, rows = merge_wrapped_rows(cells, rows, detect_rules(ink, rows, cols)[0])
        # 揃えは列の中の文字の左端・右端で決める。範囲が文字ぴったりだと、端の薄い画素が範囲の外に出て
        # どのセルも「列の幅いっぱい」に見えてしまうので、少し広げて渡す
        el = element_from_spans(image, rows, shrink(cols, -ALIGN_MARGIN), bbox=bbox, reader=reader)
        el.row_rules, el.col_rules = detect_rules(ink, rows, cols)
        if reader is None:
            el.cells = cells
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
