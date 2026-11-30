"""AIの専門家が読む「特徴」（数字の並び）を作る。

    区切りの専門家   : 隣り合う2行の組   → pair_features   （PAIR_FEATURE_NAMES の数）
    ラベルの専門家   : 1ブロック         → block_features  （BLOCK_FEATURE_NAMES の数）
    文中の数式の専門家: 段落の1文字ずつ   → char_features   （1文字あたり CHAR_FEATURE_NAMES の数）＋ 文字そのもの

学習データ（build_dataset.py・inline_math_data.py が保存する JSON）と、実際に使うとき（抽出器・オペレータ）で、
必ずこのファイルの同じ関数を通す。入力は「記録」（record）という辞書にそろえてある:

    row_record(行, ページの情報)    → 行の記録     （座標はページの幅・高さで割った 0〜1）
    ctx_record(ページの情報)        → ページの記録 （本文の文字サイズ・段の左端と右端）
    block_record(ブロック, ページ)  → ブロックの記録

特徴の値は、長さを本文の文字サイズで割るなど、文書の大きさ（10pt / 12pt、A4 など）によらない数にしている。
"""

import math
from functools import lru_cache
import re
import statistics
import unicodedata

from common.ir import normalize_bbox
from hybrid_extractor.extract import (
    LIST_HEAD,
    Block,
    PageContext,
    is_math,
    is_mono,
    row_font,
    row_kind,
    visible,
)

# =====================================================================
# 記録（学習データと、実際に使うときで共通の形）
# =====================================================================


def ctx_record(ctx: PageContext) -> dict:
    """ページの情報。段の左端・右端は 0〜1 にする（キーは段の番号の文字列。JSON にするため）"""
    return {
        "width": ctx.width,
        "height": ctx.height,
        "body": ctx.body,
        "two_column": ctx.two_column,
        "margins": {str(col): x / ctx.width for col, x in ctx.margins.items()},
        "rights": {str(col): x / ctx.width for col, x in ctx.rights.items()},
    }


def row_record(row: dict, ctx: PageContext) -> dict:
    """1行（横につないだもの）の記録"""
    return {
        "bbox": list(normalize_bbox(row["bbox"], ctx.width, ctx.height)),
        "text": row["text"],
        "size": round(row["size"], 2),
        "font": row_font(row),
        "kind": row_kind(row),          # "text" / "math" / "code"
        "list_head": bool(LIST_HEAD.match(row["text"].lstrip())),
        "indented": ctx.indented(row),  # 段の左端より字下げされている
        "column": ctx.column(row["bbox"]),
        "n_chars": len(visible(row["chars"])),
        # 行の頭だけ書体が違う（description の見出し語など）。記号・番号で始まる行は数えない（list_head で見る）
        "styled": not LIST_HEAD.match(row["text"].lstrip()) and styled_start(visible(row["chars"])),
        # 行の頭の短い語の後に、ほかの空きより大きい空きがある（見出し語と本文が同じ書体の description など）
        "gapped": not LIST_HEAD.match(row["text"].lstrip()) and gapped_start(visible(row["chars"])),
    }


def block_record(block: Block, width: float, height: float) -> dict:
    """1ブロックの記録（build_dataset.py の docs/<id>.json の blocks と同じ形。label などは足さない）"""
    return {
        "kind": block.kind,
        "bbox": list(normalize_bbox(block.bbox, width, height)),
        "text": block.text,
        "font_size": block.font_size,
        "bold": block.bold,
        "font": block.font,
        "mono_ratio": block.mono_ratio,
        "math_ratio": block.math_ratio,
        "n_rows": block.n_rows,
        "first_indent": block.first_indent,
        "list_head": block.list_head,
        "rows": row_starts(block, width),
    }


STYLED_RUN_MAX = 0.6   # 「書体が変わって始まる」: 行の頭の違う書体の部分が、行のこの割合以下（行の全部が違えば見出しなど）


def styled_start(row: list[dict]) -> bool:
    """行の頭の連続した文字の書体が、その行で一番多い書体と違うか（太字・ゴシック・斜体などの見出し語で始まる）。
    書体の名前の一覧は使わず、同じ行の中で比べるだけ（見たことのない書体でも効く）"""
    fonts = [ch["font"] for ch in row]
    head = 1
    while head < len(fonts) and fonts[head] == fonts[0]:
        head += 1
    if head < 2 or head > STYLED_RUN_MAX * len(fonts):   # 1文字だけ（記号）や、行のほとんどが同じ書体なら数えない
        return False
    if any(ch.get("math_char") for ch in row[:head]):     # 数式（$n_x$ など）で始まる行は、見出し語ではない
        return False
    main = max(set(fonts), key=fonts.count)
    # 頭の書体が行の残りにも出てくるなら、見出し語ではなく文中の装飾（「changes *the season*…」の斜体など）
    return fonts[0] != main and fonts[0] not in fonts[head:]


GAP_WORD = 0.15   # 文字のサイズのこの割合以上の空きを、語の間の空きと数える
GAP_MIN = 0.45    # 「頭の語の後の空き」は、文字のサイズのこの割合以上（和文の英字の前後の空き 0.25 より大きい）
GAP_RATIO = 1.3   # 行のほかの語の間の空き（の真ん中の値）のこの倍以上
GAP_HEAD_MAX = 15  # 頭の語の文字の数の上限


def gapped_start(row: list[dict]) -> bool:
    """行の頭の短い語（2〜15文字、行の6割以下）の後に、行のほかの語の間より大きい空きがあるか。
    description の見出し語は、本文と同じ書体でも後ろに空き（\\labelsep）がある（和文の本文には空きがほぼ無い）。
    小文字で始まる行（前の行からの文の続き。「pected. The …」の文の終わりの空き）と、数式で始まる行は数えない"""
    if len(row) < 4:
        return False
    size = statistics.median(ch["size"] for ch in row)
    gaps = [b["bbox"][0] - a["bbox"][2] for a, b in zip(row, row[1:])]
    first = next((i for i, g in enumerate(gaps) if g >= GAP_WORD * size), None)
    if first is None:
        return False
    head = first + 1
    if head < 2 or head > GAP_HEAD_MAX or head > STYLED_RUN_MAX * len(row):
        return False
    if row[0]["c"].islower() or any(ch.get("math_char") for ch in row[:head]):
        return False
    rest = [g for g in gaps[head:] if g >= GAP_WORD * size]
    return gaps[first] >= GAP_MIN * size and (not rest or gaps[first] >= GAP_RATIO * statistics.median(rest))


def row_starts(block: Block, width: float) -> list[list[float]]:
    """ブロックの行ごとの [左端（0〜1）, 太字の語で始まるか, 記号・番号で始まるか, 書体が変わって始まるか, 頭の語の後に空きがあるか]。
    箇条書きを、見出し語の単語ではなく見た目で見分けるため（description の「太字の見出し語＋説明」が縦に続く、
    記号がそろった位置で繰り返す）。太字で始まっても、行の全部が太字なら（見出し）数えない"""
    rows: list[list[tuple[dict, tuple]]] = [[]]
    for ch, deco in zip(block.chars, block.decorations or [()] * len(block.chars)):
        if ch["c"] == "\n" and ch["bbox"] is None:
            rows.append([])
        elif ch["bbox"] is not None and not ch["c"].isspace():
            rows[-1].append((ch, deco))
    out = []
    for row in rows:
        if not row:
            continue
        text = "".join(ch["c"] for ch, _ in row)
        bold = ["bold" in d for _, d in row]
        bold_start = bold[0] and not all(bold)
        marker = text[0] in BULLETS or bool(ENUM_HEAD.match(text + " ")) or bool(re.match(r"^\(?\d{1,2}[.)]", text))
        chars = [ch for ch, _ in row]
        styled = not marker and styled_start(chars)
        gapped = not marker and gapped_start(chars)
        out.append([round(row[0][0]["bbox"][0] / width, 5), float(bold_start), float(marker), float(styled), float(gapped)])
    return out


# =====================================================================
# 小さい道具
# =====================================================================

ROW_KINDS = ["text", "math", "code"]
GROUP_KINDS = ["text", "list", "math", "code"]
BLOCK_KINDS = ["text", "table", "figure"]

SENTENCE_END = set("。．.!?！？:：")
COMMA = set("、，,")
BULLETS = set("•◦▪‣∙·∗★☆■□◆◇―–—-*・>▶►✓")
SECTION_NUMBER = re.compile(r"^\d+(\.\d+)*\.?\s")
CAPTION_HEAD = re.compile(r"^(図|表|Figure|Fig\.|Table)\s*\d")
ENUM_HEAD = re.compile(r"^(\(?\d{1,2}[.)]|\(?[a-z][.)]|\([ivx]+\))\s")
DIGITS_ONLY = re.compile(r"^[\s\-–—]*[0-9ivxlc]+[\s\-–—]*$", re.IGNORECASE)


def one_hot(value: str, choices: list[str]) -> list[float]:
    return [float(value == c) for c in choices]


def clip(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def is_cjk(c: str) -> bool:
    return ord(c) >= 0x3000


def char_mix(text: str) -> list[float]:
    """文字の種類の割合: 数字・英字・日本語など・記号"""
    shown = [c for c in text if not c.isspace()]
    if not shown:
        return [0.0, 0.0, 0.0, 0.0]
    n = len(shown)
    digits = sum(c.isdigit() for c in shown)
    ascii_letters = sum(c.isascii() and c.isalpha() for c in shown)
    cjk = sum(is_cjk(c) for c in shown)
    return [digits / n, ascii_letters / n, cjk / n, (n - digits - ascii_letters - cjk) / n]


# =====================================================================
# 区切りの専門家: 隣り合う2行
# =====================================================================


def group_kind_of(first: dict) -> str:
    """ブロックの1行目の記録から決める、ブロックの種類（extract.group_kind と同じ決め方）"""
    return "list" if first["kind"] == "text" and first["list_head"] else first["kind"]


PAIR_FEATURE_NAMES = [
    "gap", "dx_prev", "dx_first", "dright", "prev_short", "prev_indent", "next_indent",
    "prev_size", "next_size", "size_ratio", "prev_height", "next_height", "same_font", "same_column", "x_overlap",
    *[f"prev_{k}" for k in ROW_KINDS], *[f"next_{k}" for k in ROW_KINDS], *[f"group_{k}" for k in GROUP_KINDS],
    "prev_list_head", "next_list_head", "prev_end_sentence", "prev_end_comma", "next_tiny", "log_next_chars",
    # 行の頭だけ書体が違う（2026-11-30。description の項目の切れ目と、段落の切れ目を見分ける。前の重みは先頭の手がかりだけを使う）
    "first_styled", "prev_styled", "next_styled",
    # 行の頭の語の後に空きがある（2026-11-30。見出し語と本文が同じ書体のとき）
    "first_gapped", "prev_gapped", "next_gapped",
]


def pair_features(first: dict, prev: dict, nxt: dict, ctx: dict) -> list[float]:
    """「今のブロック（1行目 first、最後の行 prev）」に、次の行 nxt が続くか、を判断する手がかり。

    長さは本文の文字サイズ（body）で割る。例: gap = 1.0 は「本文の文字1つ分すき間がある」"""
    w, h, body = ctx["width"], ctx["height"], ctx["body"]
    p, n, f = prev["bbox"], nxt["bbox"], first["bbox"]

    def margin(rec: dict) -> float:
        return ctx["margins"].get(str(rec["column"]), rec["bbox"][0])

    def right(rec: dict) -> float:
        return ctx["rights"].get(str(rec["column"]), rec["bbox"][2])

    overlap = min(p[2], n[2]) - max(p[0], n[0])
    narrow = max(1e-6, min(p[2] - p[0], n[2] - n[0]))
    text_p, text_n = prev["text"].strip(), nxt["text"].strip()
    return [
        clip((n[1] - p[3]) * h / body, -5, 10),             # 行の間のすき間
        clip((n[0] - p[0]) * w / body, -20, 20),             # 前の行との左端のずれ（字下げ）
        clip((n[0] - f[0]) * w / body, -20, 20),             # ブロックの1行目との左端のずれ（箇条書きの続きの行）
        clip((n[2] - p[2]) * w / body, -40, 40),             # 右端のずれ
        clip((right(prev) - p[2]) * w / body, 0, 40),        # 前の行が段の右端より手前で終わっている（段落の最後の行）
        clip((p[0] - margin(prev)) * w / body, -5, 20),      # 前の行の、段の左端からの字下げ
        clip((n[0] - margin(nxt)) * w / body, -5, 20),       # 次の行の、段の左端からの字下げ
        prev["size"] / body,
        nxt["size"] / body,
        nxt["size"] / max(prev["size"], 1e-6),
        (p[3] - p[1]) * h / body,
        (n[3] - n[1]) * h / body,
        float(prev["font"] == nxt["font"] or not prev["font"] or not nxt["font"]),
        float(prev["column"] == nxt["column"]),
        clip(overlap / narrow, -1, 1),                       # 横の重なり（2段組の別の段なら負）
        *one_hot(prev["kind"], ROW_KINDS),
        *one_hot(nxt["kind"], ROW_KINDS),
        *one_hot(group_kind_of(first), GROUP_KINDS),
        float(prev["list_head"]),
        float(nxt["list_head"]),
        float(bool(text_p) and text_p[-1] in SENTENCE_END),  # 前の行が文の終わりで終わる
        float(bool(text_p) and text_p[-1] in COMMA),
        float(nxt["n_chars"] <= 3),                          # 数式の断片のような短い行
        math.log1p(nxt["n_chars"]),
        # ブロックの1行目と次の行がどちらも見出し語で始まる → description の項目が続く。次だけなら新しいブロック。古い記録では 0
        float(bool(first.get("styled"))),
        float(bool(prev.get("styled"))),
        float(bool(nxt.get("styled"))),
        float(bool(first.get("gapped"))),
        float(bool(prev.get("gapped"))),
        float(bool(nxt.get("gapped"))),
    ]


# =====================================================================
# ラベルの専門家: 1ブロック
# =====================================================================


def doc_body(pages: list[dict]) -> tuple[float, str]:
    """文書の本文の文字サイズと書体（文字数で重みをつけた一番多いもの）。pages は {"blocks": [記録, ...]} の並び"""
    sizes: dict[float, int] = {}
    fonts: dict[str, int] = {}
    for page in pages:
        for b in page["blocks"]:
            if b["kind"] != "text" or not b.get("text"):
                continue
            n = len(b["text"])
            if b.get("font_size"):
                sizes[b["font_size"]] = sizes.get(b["font_size"], 0) + n
            if b.get("font"):
                fonts[b["font"]] = fonts.get(b["font"], 0) + n
    body = max(sizes, key=lambda s: sizes[s]) if sizes else 10.0
    font = max(fonts, key=lambda f: fonts[f]) if fonts else ""
    return body, font


BLOCK_FEATURE_NAMES = [
    "size_ratio", "bold", "body_font", "mono", "math", "log_rows", "first_indent", "list_head",
    "x0", "y0", "x1", "y1", "width", "height", "off_center", "log_len",
    "first_digit", "first_upper", "first_lower", "first_cjk", "first_bullet", "section_number", "caption_head",
    "enum_head", "ends_sentence", "ends_colon", "digits_only",
    "mix_digit", "mix_ascii", "mix_cjk", "mix_symbol",
    *[f"kind_{k}" for k in BLOCK_KINDS], "first_page", "top_zone", "bottom_zone",
    "gap_above", "gap_below", "prev_size_ratio", "next_size_ratio", "prev_same_font", "next_same_font",
    "prev_mono", "next_mono", "prev_list_head", "next_list_head", "prev_is_table", "next_is_table",
    "prev_is_figure", "next_is_figure", "repeats",
    # 箇条書きを見た目で見分ける手がかり（2026-11-28 に足した。前の重みは先頭の52個だけを使う）
    "rows_bold_start", "items_hanging", "markers_aligned", "indent_from_text_left", "bold_start_rows",
    # 行の頭だけ書体が違う（太字に限らない。jsarticle の description の見出し語はゴシックの普通の太さ。2026-11-30。前の重みは先頭の57個）
    "rows_styled_start", "styled_start_rows",
    # 行の頭の語の後に空きがある行の割合と数（2026-11-30。前の重みは先頭の59個）
    "rows_gapped_start", "gapped_start_rows",
    # 文書の中で、ほかに「見出し語で始まる」ブロックがいくつあるか、そのうち見出し語で始まる行が2つ以上あるもの（description の箇条書き）がいくつあるか
    "doc_head_blocks", "doc_multi_head_blocks",
]


def block_features(blocks: list[dict], i: int, page: dict, doc: dict) -> list[float]:
    """ページの i 番目のブロック（読み順）の手がかり。前後のブロックも少し見る。
    page は {"page", "width", "height"}、doc は {"body", "font", "repeated"}（repeated: 複数ページの上に出る文字）"""
    b = blocks[i]
    body, h = doc["body"], page["height"]
    x0, y0, x1, y1 = b["bbox"]
    text = (b.get("text") or "").strip()
    first = text[:1]
    prev = blocks[i - 1] if i > 0 else None
    nxt = blocks[i + 1] if i + 1 < len(blocks) else None

    def size_ratio(other: dict | None) -> float:
        if other is None or not other.get("font_size") or not b.get("font_size"):
            return 1.0
        return other["font_size"] / b["font_size"]

    return [
        (b.get("font_size") or body) / body,
        float(bool(b.get("bold"))),
        float(b.get("font") == doc["font"]),
        b.get("mono_ratio", 0.0),
        b.get("math_ratio", 0.0),
        math.log1p(b.get("n_rows", 0)),
        clip(b.get("first_indent", 0.0) / body, -10, 10),
        float(bool(b.get("list_head"))),
        x0, y0, x1, y1, x1 - x0,
        clip((y1 - y0) * h / body, 0, 60),
        abs((x0 + x1) / 2 - 0.5),
        math.log1p(len(text)),
        float(first.isdigit()),
        float(first.isascii() and first.isupper()),
        float(first.isascii() and first.islower()),
        float(bool(first) and is_cjk(first)),
        float(first in BULLETS),
        float(bool(SECTION_NUMBER.match(text))),
        float(bool(CAPTION_HEAD.match(text))),
        float(bool(ENUM_HEAD.match(text))),
        float(bool(text) and text[-1] in SENTENCE_END),
        float(bool(text) and text[-1] in ":："),
        float(bool(DIGITS_ONLY.match(text))),
        *char_mix(text),
        *one_hot(b["kind"], BLOCK_KINDS),
        float(page["page"] == 1),
        float(y1 < 0.15),
        float(y0 > 0.88),
        clip((y0 - prev["bbox"][3]) * h / body, -5, 20) if prev else 20.0,
        clip((nxt["bbox"][1] - y1) * h / body, -5, 20) if nxt else 20.0,
        size_ratio(prev),
        size_ratio(nxt),
        float(prev is not None and prev.get("font") == b.get("font")),
        float(nxt is not None and nxt.get("font") == b.get("font")),
        prev.get("mono_ratio", 0.0) if prev else 0.0,
        nxt.get("mono_ratio", 0.0) if nxt else 0.0,
        float(bool(prev and prev.get("list_head"))),
        float(bool(nxt and nxt.get("list_head"))),
        float(bool(prev and prev["kind"] == "table")),
        float(bool(nxt and nxt["kind"] == "table")),
        float(bool(prev and prev["kind"] == "figure")),     # キャプションは図・表のすぐ隣にある
        float(bool(nxt and nxt["kind"] == "figure")),
        float(text in doc["repeated"]),
        *list_layout(b, blocks, page, body),
        *doc_heads(b, doc),
    ]


def list_layout(b: dict, blocks: list[dict], page: dict, body: float) -> list[float]:
    """箇条書きの見た目の手がかり（行ごとの記録 rows から）:
    - rows_bold_start: 太字の語で始まる行の割合
    - items_hanging: 太字の語で始まり、ほかの行より左に出ている（ぶら下げの）行の数（description の項目の数）
    - markers_aligned: 記号・番号で始まる行のうち、最初の記号と同じ位置にそろっている行の数（記号の種類は問わない）
    - indent_from_text_left: ブロックの左端が、ページの本文の左端からどれだけ右にあるか（文字の数。箇条書きは字下げされる）
    - bold_start_rows: 太字の語で始まる行の数。description の箇条書きは項目ごとに1行ずつあるが、
      「太字の語で始まる段落」は最初の1行だけ（jsarticle の description はぶら下げにならないので、items_hanging では見分けられない）
    - rows_styled_start / styled_start_rows: 行の頭だけ書体が違う行の割合と数（太字に限らない。古い記録（値が3つ）では 0）
    - rows_gapped_start / gapped_start_rows: 行の頭の語の後に空きがある行の割合と数（古い記録（値が4つ以下）では 0）
    rows の無い古い記録では 0"""
    rows = b.get("rows") or []
    w = page["width"]
    unit = body / w   # 本文の文字1つの幅（0〜1）
    if not rows:
        return [0.0] * 9
    bold_rows = [r for r in rows if r[1]]
    others = [r[0] for r in rows if not r[1]]
    base = statistics.median(others) if others else None
    hanging = sum(1 for r in bold_rows if base is not None and r[0] < base - 0.5 * unit)
    markers = [r[0] for r in rows if r[2]]
    aligned = sum(1 for x in markers if abs(x - markers[0]) <= 0.3 * unit) if len(markers) >= 2 else 0
    # 本文の左端: 同じ段（ページの左半分 / 右半分）の文字のブロックの左端の、下から4分の1
    half = b["bbox"][0] >= 0.5
    lefts = sorted(o["bbox"][0] for o in blocks if o["kind"] == "text" and (o["bbox"][0] >= 0.5) == half)
    text_left = lefts[len(lefts) // 4] if lefts else b["bbox"][0]
    return [
        len(bold_rows) / len(rows),
        math.log1p(hanging),
        math.log1p(aligned),
        clip((b["bbox"][0] - text_left) / unit, -5, 20),
        math.log1p(len(bold_rows)),
        sum(1 for r in rows if len(r) > 3 and r[3]) / len(rows),
        math.log1p(sum(1 for r in rows if len(r) > 3 and r[3])),
        sum(1 for r in rows if len(r) > 4 and r[4]) / len(rows),
        math.log1p(sum(1 for r in rows if len(r) > 4 and r[4])),
    ]


def head_rows(b: dict) -> tuple[bool, int]:
    """(1行目が見出し語で始まるか, 見出し語で始まる行の数)。見出し語: 太字の語・書体が変わる・後ろに空きがある（記号・番号は除く）"""
    heads = [bool(r[1] or (len(r) > 3 and r[3]) or (len(r) > 4 and r[4])) and not r[2] for r in b.get("rows") or []]
    return bool(heads and heads[0]), sum(heads)


def doc_heads(b: dict, doc: dict) -> list[float]:
    """文書の中の、このブロック以外の「見出し語で始まる」ブロックの数と、「見出し語で始まる行が2つ以上」のブロックの数。
    1つの文書の中では同じ書き方が繰り返されるので、ほかに description の箇条書きがあれば、このブロックもそうである見込みが上がる"""
    starts, n = head_rows(b) if b["kind"] == "text" else (False, 0)   # doc_info は文字のブロックだけを数える
    return [math.log1p(max(0, doc.get("head_blocks", 0) - starts)),
            math.log1p(max(0, doc.get("multi_head_blocks", 0) - (n >= 2)))]


def doc_info(pages: list[dict]) -> dict:
    """block_features に渡す、文書全体の情報"""
    body, font = doc_body(pages)
    seen: dict[str, set[int]] = {}
    for page in pages:
        for b in page["blocks"]:
            text = (b.get("text") or "").strip()
            if b["kind"] == "text" and text and len(text) <= 60 and b["bbox"][3] <= 0.15:
                seen.setdefault(text, set()).add(page["page"])
    heads = [head_rows(b) for page in pages for b in page["blocks"] if b["kind"] == "text"]
    return {"body": body, "font": font, "repeated": {t for t, on in seen.items() if len(on) >= 2},
            "head_blocks": sum(1 for starts, _ in heads if starts), "multi_head_blocks": sum(1 for _, n in heads if n >= 2)}


# =====================================================================
# 文中の数式の専門家: 1文字ずつ
# =====================================================================

BB_FONT = re.compile(r"MSBM|BBold|DoubleStruck", re.IGNORECASE)
BF_FONT = re.compile(r"CMBX|CMMIB|Bold", re.IGNORECASE)
CJK_FONT = re.compile(r"Mincho|Gothic|HaranoAji|IPA|Hiragino|CJK|Ryumin|Meiryo|MS-", re.IGNORECASE)
OPERATORS = set("=+-−×·÷±<>≤≥≠≈≡∼∝/|")
ACCENT_CHARS = set("¯ˉˆ⃗˜˙")

CHAR_FEATURE_NAMES = [
    "space", "newline", "math_font", "mono_font", "bold_font", "bb_font", "cjk_font",
    "ascii_lower", "ascii_upper", "digit", "cjk", "greek", "math_symbol", "operator", "bracket", "punct", "accent",
    "size_ratio", "small", "base_shift", "italic_flag", "bold_flag", "gap_before", "gap_after", "x_in_line",
    "prev_math_font", "next_math_font",
]


@lru_cache(maxsize=4096)
def char_category_flags_cached(c: str) -> tuple[float, ...]:
    """char_category_flags と同じ（同じ文字は何度も出てくるので、1回計算したら覚えておく）"""
    return tuple(char_category_flags(c))


@lru_cache(maxsize=256)
def font_flags(font: str) -> tuple[float, float, float]:
    """書体の名前から分かる (太字の数式・黒板太字・和文)。書体の種類は少ないので覚えておく"""
    return float(bool(BF_FONT.search(font))), float(bool(BB_FONT.search(font))), float(bool(CJK_FONT.search(font)))


def char_category_flags(c: str) -> list[float]:
    o = ord(c[0]) if c else 0
    return [
        float(c.isascii() and c.islower()),
        float(c.isascii() and c.isupper()),
        float(c.isdigit()),
        float(is_cjk(c)),
        float(0x370 <= o <= 0x3FF or c in "ℓ∂"),
        float(0x2190 <= o <= 0x22FF or 0x2A00 <= o <= 0x2AFF),
        float(c in OPERATORS),
        float(c in "()[]{}"),
        float(bool(c) and unicodedata.category(c[0]).startswith("P") and c not in "()[]{}"),
        float(c in ACCENT_CHARS),
    ]


def line_baselines(chars: list[dict]) -> list[float | None]:
    """文字ごとの「その行のベースライン」（行の大きい文字のベースラインの中央値）。行は改行で区切る"""
    out: list[float | None] = [None] * len(chars)
    start = 0
    for k in range(len(chars) + 1):
        if k == len(chars) or chars[k]["c"] == "\n":
            line = [ch for ch in chars[start:k] if ch["bbox"] is not None and not ch["c"].isspace()]
            if line:
                big = max(ch["size"] for ch in line)
                base = statistics.median(ch["baseline"] for ch in line if ch["size"] >= big * 0.9)
                for j in range(start, k):
                    out[j] = base
            start = k + 1
    return out


def char_features(chars: list[dict], block_size: float, width: float, height: float) -> list[list[float]]:
    """ブロックの文字の並びの、1文字ずつの手がかり。
    chars は inline_math_data.py の記録（bbox・baseline は 0〜1）か、抽出器の文字（pt）を to_char_records で直したもの"""
    bases = line_baselines(chars)
    size = block_size or 10.0
    maths = [is_math(ch) for ch in chars]   # 前後の文字でも使うので、1回だけ求める
    feats = []
    for k, ch in enumerate(chars):
        synthetic = ch["bbox"] is None
        prev = chars[k - 1] if k > 0 else None
        nxt = chars[k + 1] if k + 1 < len(chars) else None
        if synthetic:
            gap_before = gap_after = 0.0
            shift = 0.0
            x_in_line = 0.0
        else:
            gap_before = clip((ch["bbox"][0] - prev["bbox"][2]) * width / size, -3, 5) if prev and prev["bbox"] else 0.0
            gap_after = clip((nxt["bbox"][0] - ch["bbox"][2]) * width / size, -3, 5) if nxt and nxt["bbox"] else 0.0
            shift = clip((ch["baseline"] - bases[k]) * height / size, -1.5, 1.5) if bases[k] is not None else 0.0
            x_in_line = ch["bbox"][0]
        feats.append([
            float(synthetic and ch["c"] != "\n"),
            float(ch["c"] == "\n"),
            float(maths[k]),      # 数式の文字（書体の名前＋短い斜体の英字・ギリシャ文字。extract.mark_char_kinds）
            float(is_mono(ch)),   # 等幅（送り幅で決める）
            *font_flags(ch["font"]),
            *char_category_flags_cached(ch["c"]),
            (ch["size"] / size) if not synthetic else 1.0,
            float(not synthetic and ch["size"] < size * 0.85),
            shift,                                           # ベースラインのずれ（上付きは負、下付きは正）
            float(bool(ch.get("flags", 0) & 2)),
            float(bool(ch.get("flags", 0) & 16)),
            gap_before,
            gap_after,
            x_in_line,
            float(k > 0 and maths[k - 1]),
            float(k + 1 < len(chars) and maths[k + 1]),
        ])
    return feats


def to_char_records(chars: list[dict], width: float, height: float) -> list[dict]:
    """抽出器の文字（pt）を、inline_math_data.py の記録と同じ形（bbox・baseline は 0〜1）にする"""
    out = []
    for ch in chars:
        synthetic = ch["bbox"] is None
        out.append({
            "c": ch["c"], "font": ch["font"], "size": ch["size"], "flags": ch.get("flags", 0),
            "mono_char": is_mono(ch), "math_char": is_math(ch),
            "bbox": None if synthetic else list(normalize_bbox(ch["bbox"], width, height)),
            "baseline": None if synthetic else ch["baseline"] / height,
        })
    return out


def block_char_size(chars: list[dict]) -> float:
    """ブロックの文字サイズ（見えている文字で一番多い大きさ）。extract.make_block の font_size と同じ決め方"""
    counts: dict[float, int] = {}
    for ch in chars:
        if ch["bbox"] is not None and not ch["c"].isspace():
            counts[round(ch["size"], 1)] = counts.get(round(ch["size"], 1), 0) + 1
    return max(counts, key=lambda s: counts[s]) if counts else 10.0


# =====================================================================
# 見出しのレベルの手がかり（レベルの専門家。2026-11-28）
# =====================================================================

LEVEL_FEATURE_NAMES = [
    "size_ratio", "rank_0", "rank_1", "rank_2", "rank_3plus", "rank_norm", "n_sizes", "ratio_to_max", "is_body_size",
    "bold", "gap_above", "gap_below", "two_column", "body_font", "log_len",
]


def is_heading_like(b: dict, body: float) -> bool:
    """見出しらしいブロック（ラベルの答えを使わずに選ぶ。学習のときと使うときで同じになるように）:
    文字のブロックで、1〜2行、短く、太字か本文より大きい。キャプション・番号だけの行は除く"""
    text = (b.get("text") or "").strip()
    return (b["kind"] == "text" and 0 < len(text) <= 60 and b.get("n_rows", 1) <= 2 and not CAPTION_HEAD.match(text)
            and not DIGITS_ONLY.match(text) and (bool(b.get("bold")) or (b.get("font_size") or 0) >= body * 1.05))


def heading_sizes(pages: list[dict], body: float) -> list[float]:
    """文書の中の見出しらしいブロックの大きさの種類（大きい順。0.3pt 以内は同じ大きさとみなす）"""
    sizes = sorted({round(b["font_size"], 1) for p in pages for b in p["blocks"]
                    if is_heading_like(b, body) and b.get("font_size")}, reverse=True)
    out: list[float] = []
    for s in sizes:
        if not out or out[-1] - s > 0.3:
            out.append(s)
    return out


def level_features(blocks: list[dict], i: int, page: dict, doc: dict) -> list[float]:
    """見出しのレベルの手がかり。doc は {"body", "font", "sizes"（heading_sizes）, "two_column"（段組らしさ）}。
    本文の何倍かだけでは、文書クラスや段組で大きさが変わる（jsarticle の2段組では subsection が本文と同じ大きさ）ので、
    文書の中での大きさの順位と、上下の空きも見る"""
    b = blocks[i]
    body, h = doc["body"], page["height"]
    size = b.get("font_size") or body
    sizes = doc["sizes"] or [size]
    rank = next((k for k, s in enumerate(sizes) if abs(s - size) <= 0.3), len(sizes))
    prev = blocks[i - 1] if i > 0 else None
    nxt = blocks[i + 1] if i + 1 < len(blocks) else None
    return [
        size / body,
        *[float(rank == k) for k in range(3)], float(rank >= 3),
        rank / max(1, len(sizes) - 1),
        min(len(sizes), 4) / 4,
        size / max(sizes),
        float(abs(size - body) <= 0.3),
        float(bool(b.get("bold"))),
        clip((b["bbox"][1] - prev["bbox"][3]) * h / body, -5, 20) if prev else 20.0,
        clip((nxt["bbox"][1] - b["bbox"][3]) * h / body, -5, 20) if nxt else 20.0,
        doc["two_column"],
        float(b.get("font") == doc["font"]),
        math.log1p(len((b.get("text") or "").strip())),
    ]


def level_doc_info(pages: list[dict]) -> dict:
    """level_features に渡す、文書全体の情報"""
    body, font = doc_body(pages)
    texts = [b for p in pages for b in p["blocks"] if b["kind"] == "text" and b.get("n_rows", 1) >= 2]
    narrow = sum(1 for b in texts if b["bbox"][2] - b["bbox"][0] < 0.45) / len(texts) if texts else 0.0
    return {"body": body, "font": font, "sizes": heading_sizes(pages, body), "two_column": narrow}
