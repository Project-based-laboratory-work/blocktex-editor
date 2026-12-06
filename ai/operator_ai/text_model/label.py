"""
ブロックのラベル（title / author / date / other / caption / list / heading / paragraph）と見出しレベルを決める。

決め方は image_rule_based（chihiro）の分類のルールを import して使い、文字の大きさと太字を画像から測った値に替える。
  - other：ページの上下の端の中央にある、数字などの短い 1 行（ページ番号。is_page_number）
  - title・author・date：ページの上の、中央に置かれた短い行の並び（title_labels。rule_based の決めごとを import）
  - caption：「図1」「表2」「Figure 3」などで始まり、100 文字以内
  - list：箇条書きの印（common/blocks.py の LIST_MARKER_PATTERNS と、OCR がよく読み違える印）で始まる行が 2 行以上。
          または「・」「•」「–」などの記号の印で始まる 1 行（番号の印の 1 行は番号付きの見出しの決めごとに任せる）
  - heading：（文字の大きさが本文の 1.3 倍以上 または 太字）かつ 50 文字以内で、見出しの形をしている
             （1 行・文の終わり方をしていない・数字以外の文字が 2 つ以上・コードの記号が無い。looks_like_heading）。
             または、番号で始まる 1 行（「3 実験」「4.1 CPU の評価」）で、30 文字以内・文の終わり方をしていない
  - paragraph：それ以外
見出しレベルは番号の深さ（「3」→1、「3.2」→2）。番号が無ければ None（common/blocks.py が大きさの順で付ける）。

文字の大きさは read.py が画像から測る（行ごとの、文字の上端からベースラインまでの高さの中央値。bold_detector と同じ測り方）。
OCR の行の箱の高さは使わない。本文の行は g・y の下に出る部分で箱が高く、大文字だけの見出し（CHAPTER I など）は低く出て、
サンプルのスクショで見出しが本文の 1.17〜1.22 倍にしかならなかったため。
太字は bold_detector の BoxResult.bold（箱の過半数の行が太字か）。2〜3 文字の行でも、そのまま使う
（太字でない行の比は最大 1.16 で、閾値 1.2 に届かなかったため。README「弱点」）。
"""

import re
from typing import Any, Sequence

import numpy as np

from common.blocks import LIST_MARKER_PATTERNS
from image_rule_based.image_classifier import (
    CAPTION_MAX_CHARS,
    CAPTION_PATTERN,
    HEADING_MAX_CHARS,
    HEADING_SIZE_RATIO,
    SENTENCE_END_PATTERN,
    heading_level,
    is_numbered_heading,
)
from rule_based.rule_based_classifier import (
    DATE_PATTERN,
    TITLE_CENTER_TOLERANCE,
    TITLE_MAX_GAP_RATIO,
    TITLE_MAX_WIDTH_RATIO,
)

Bbox = tuple[float, float, float, float]

# 太字だけを理由に見出しにするときの、形の決めごと（looks_like_bold_heading）
MIN_BOLD_HEADING_LETTERS = 2  # 数字以外の文字（日本語・英字）がこれ以上
LETTER_PATTERN = re.compile(r"[^\W\d_]")
CODE_SYMBOL_PATTERN = re.compile(r"[=;{}<>]")
LARGE_SENTENCE_END_PATTERN = re.compile(r"[。．、，,;:：]$")  # 大きい字の見出しでも文とみなす終わり方（「.」は略語があるので入れない）
TITLE_MAX_LINES = 3  # 題名部分の候補にする箱の行の数の上限

# 箇条書き。OCR は印をよく読み違える（val：「–」→「ー」「—」「-」、「•」→「e」「。」「°」「"」、「・」→「.」）
JAPANESE = r"[぀-ヿ㐀-鿿]"
OCR_DASH_PATTERN = re.compile(r"^[ー—–―\-−‐]+\s*(?=\S)")  # 後ろに空白が無くてもよい
OCR_BULLET_PATTERN = re.compile(rf"^[e。°\"”“.]\s*(?={JAPANESE})")  # すぐ後ろが日本語のときだけ
SYMBOL_MARKERS = ("dot", "bullet", "dash")  # 1 行だけでも箇条書きにする印（番号の印は除く）
MIN_LIST_MARKER_LINES = 2

# ページ番号（other）
PAGE_NUMBER_PATTERN = re.compile(r"^[\s\-–—ー−‐]*([0-9A-Za-z]{1,4})[\s\-–—ー−‐]*$")  # 「3」「- 12 -」。数字の読み違い（n・ou）も入れる
PAGE_TOP_EDGE = 0.08  # 箱の下端がこれより上
PAGE_BOTTOM_EDGE = 0.85  # 箱の上端がこれより下
PAGE_NUMBER_CENTER_TOLERANCE = 0.1  # 横の中央からのずれ


def median(values: Sequence[float]) -> float | None:
    values = [v for v in values if v]
    return float(np.median(values)) if values else None


def is_fragment(text: str) -> bool:
    """「2」「+ ORE」のような切れ端か、コードの行か"""
    return len(LETTER_PATTERN.findall(text)) < MIN_BOLD_HEADING_LETTERS or CODE_SYMBOL_PATTERN.search(text) is not None


def looks_like_heading(text: str) -> bool:
    """太字だけを理由に見出しにしてよい形か。val で、太字で見出しにした箱がコードの行・切れ端・文・
    見出しと本文がくっついた箱ばかりだったため（README「val で確かめたこと」）"""
    return (
        "\n" not in text  # 1 行
        and SENTENCE_END_PATTERN.search(text) is None  # 文の終わり方をしていない
        and not is_fragment(text)
    )


def label_block(
    lines: Sequence[str], height: float | None, body_height: float | None, bold: Any = None
) -> tuple[str | None, int | None]:
    """(label, level)。height はブロックの文字の大きさ、body_height は本文の文字の大きさ（同じ単位）。
    文字が無ければ (None, None)"""
    text = "\n".join(line.strip() for line in lines if line.strip())
    if not text:
        return None, None

    if CAPTION_PATTERN.match(text) and len(text) <= CAPTION_MAX_CHARS:
        return "caption", None
    if is_list(text.split("\n")):
        return "list", None

    # 大きい字は、切れ端と「。」「、」などで終わる文だけ除く（「ESQ.」で終わる見出し・見出しが 2 つくっついた箱を
    # 落とさないため）。太字だけのときは形の決めごとを全部かける
    is_large = (bool(body_height and height and height >= HEADING_SIZE_RATIO * body_height)
                and not is_fragment(text) and LARGE_SENTENCE_END_PATTERN.search(text) is None)  # fmt: skip
    is_bold = bool(bold is not None and bold.bold) and looks_like_heading(text)
    if ((is_large or is_bold) and len(text) <= HEADING_MAX_CHARS) or is_numbered_heading(text):
        return "heading", heading_level(text)
    return "paragraph", None


def list_marker(line: str) -> tuple[str, int] | None:
    """行頭の箇条書きの印の (種類, 印の長さ)。common/blocks.py の印が先、次に OCR の読み違え（"dash"・"bullet"）"""
    line = line.lstrip()
    for pattern, name in LIST_MARKER_PATTERNS:
        if match := pattern.match(line):
            if name == "number" and line[match.end():match.end() + 1].isdigit():
                return None  # 「10.4」「0.1データセット」は小数・節の番号で、印ではない（表の中の数字の行）
            return name, match.end()
    if match := OCR_DASH_PATTERN.match(line):
        return "dash", match.end()
    if match := OCR_BULLET_PATTERN.match(line):
        return "bullet", match.end()
    return None


def is_list(rows: Sequence[str]) -> bool:
    """印で始まる行が 2 行以上、または 1 行目が記号の印で始まる箱（2 行目以降の印は OCR が落とすことが多い。val）"""
    rows = [row for row in rows if row.strip()]
    if not rows:
        return False
    markers = [list_marker(row) for row in rows]
    if sum(m is not None for m in markers) >= MIN_LIST_MARKER_LINES:
        return True
    return markers[0] is not None and markers[0][0] in SYMBOL_MARKERS


def normalize_list_lines(lines: Sequence[str]) -> list[str]:
    """読み違えた印を、common/blocks.py が項目の区切りに使う印に直す（「ー次に」→「– 次に」、「eさらに」→「• さらに」）。
    正しい印・印の無い行（折り返し）はそのまま。行の数は変えない"""
    out = []
    for line in lines:
        stripped = line.strip()
        if any(pattern.match(stripped) for pattern, _ in LIST_MARKER_PATTERNS) or (m := list_marker(stripped)) is None:
            out.append(line)
        else:
            out.append(("– " if m[0] == "dash" else "• ") + stripped[m[1]:])
    return out


def is_page_number(text: str, box: Bbox) -> bool:
    """ページの上下の端の、横の中央にある、数字などの短い 1 行か（val の other は全部ページ番号）"""
    x0, y0, x1, y1 = box
    return (
        "\n" not in text.strip()
        and PAGE_NUMBER_PATTERN.match(text.strip()) is not None
        and abs((x0 + x1) / 2 - 0.5) <= PAGE_NUMBER_CENTER_TOLERANCE
        and (y0 >= PAGE_BOTTOM_EDGE or y1 <= PAGE_TOP_EDGE)
    )


def title_labels(
    boxes: Sequence[Bbox], texts: Sequence[str], heights: Sequence[float | None], body_height: float | None
) -> dict[int, str]:
    """ページの上の題名部分（題名・著者・日付）を探し、{番号: "title" | "author" | "date"} で返す。無ければ空。

    Tanimoto さんの rule_based（PDF）の _title_blocks と同じ考え方で、決めごとの数字と日付の形は import して使う。
      上から順に「中央に置かれた・幅の狭い・短い 1 行」が近い間隔で続く間を候補にし、
      その中に本文の 1.3 倍以上の文字があれば、一番大きいものを title、日付の形を date、残りを author にする。
    rule_based は 1 ページ目だけを見るが、文字のモデルには何ページ目か分からないので、代わりに
    「題名の下に著者か日付の行が続くこと」を条件にする（中央に置かれた章の見出し CHAPTER I などを題名にしないため）。
    boxes は 0〜1、texts は 1 行の文字（複数行の箱は "\n" を含む）、heights は文字の大きさ（body_height と同じ単位）。
    """
    if not body_height:
        return {}
    candidates: list[int] = []
    for i in sorted(range(len(boxes)), key=lambda k: boxes[k][1]):
        x0, _, x1, _ = boxes[i]
        text = texts[i].strip()
        centered = abs((x0 + x1) / 2 - 0.5) <= TITLE_CENTER_TOLERANCE
        narrow = x1 - x0 <= TITLE_MAX_WIDTH_RATIO
        rows = [row.strip() for row in text.split("\n") if row.strip()]
        # レイアウト解析が著者と日付を 1 つの箱にまとめることが多い（val）ので、1 行ずつが短ければ 3 行までの箱も候補にする
        short = 0 < len(rows) <= TITLE_MAX_LINES and all(len(row) <= HEADING_MAX_CHARS for row in rows)
        short = short and heights[i] is not None
        if not (centered and narrow and short):
            if candidates:
                break
            continue  # 題名より上のヘッダーなどは飛ばす
        if candidates:
            gap_limit = max(boxes[k][3] - boxes[k][1] for k in candidates) * TITLE_MAX_GAP_RATIO
            if boxes[i][1] - boxes[candidates[-1]][3] > gap_limit:
                break
        candidates.append(i)

    if not candidates:
        return {}
    title = max(candidates, key=lambda k: heights[k])
    rest = candidates[candidates.index(title) + 1:]
    if heights[title] < HEADING_SIZE_RATIO * body_height or not rest:
        return {}
    labels = {title: "title"}
    for k in rest:  # 著者と日付がまとまった箱は author（1 つの箱にはラベルを 1 つしか付けられない）
        rows = [row for row in texts[k].split("\n") if row.strip()]
        labels[k] = "date" if all(DATE_PATTERN.search(row) for row in rows) else "author"
    return labels
