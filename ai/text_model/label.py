"""
ブロックのラベル（heading / paragraph / caption）と見出しレベルを決める。

決め方は image_rule_based（chihiro）の分類のルールを import して使い、文字の大きさと太字を画像から測った値に替える。
  - caption：「図1」「表2」「Figure 3」などで始まり、100 文字以内
  - heading：（文字の大きさが本文の 1.3 倍以上 または 太字）かつ 50 文字以内。
             太字だけが理由のときは、1 行・文の終わり方をしていない・数字以外の文字が 2 つ以上・コードの記号が無いこと。
             または、番号で始まる 1 行（「3 実験」「4.1 CPU の評価」）で、30 文字以内・文の終わり方をしていない
  - paragraph：それ以外
見出しレベルは番号の深さ（「3」→1、「3.2」→2）。番号が無ければ None（common/blocks.py が大きさの順で付ける）。

文字の大きさは OCR の行の箱の高さ（中央値）。本文の大きさは、本文に選んだ箱の行の高さの中央値。
太字は bold_detector の BoxResult.bold（箱の過半数の行が太字か）。2〜3 文字の行でも、そのまま使う
（太字でない行の比は最大 1.16 で、閾値 1.2 に届かなかったため。README「弱点」）。
"""

import re
from typing import Any, Sequence

import numpy as np

from image_rule_based.image_classifier import (
    CAPTION_MAX_CHARS,
    CAPTION_PATTERN,
    HEADING_MAX_CHARS,
    HEADING_SIZE_RATIO,
    SENTENCE_END_PATTERN,
    heading_level,
    is_numbered_heading,
)

Bbox = tuple[float, float, float, float]

# 太字だけを理由に見出しにするときの、形の決めごと（looks_like_bold_heading）
MIN_BOLD_HEADING_LETTERS = 2  # 数字以外の文字（日本語・英字）がこれ以上
LETTER_PATTERN = re.compile(r"[^\W\d_]")
CODE_SYMBOL_PATTERN = re.compile(r"[=;{}<>]")


def line_height(boxes: Sequence[Bbox]) -> float | None:
    heights = [y1 - y0 for _, y0, _, y1 in boxes if y1 > y0]
    return float(np.median(heights)) if heights else None


def page_line_height(blocks: Sequence[Sequence[Bbox]]) -> float | None:
    """ブロックの行の箱の高さ全部の中央値"""
    return line_height([box for boxes in blocks for box in boxes])


def looks_like_bold_heading(text: str) -> bool:
    """太字だけを理由に見出しにしてよい形か。val で、太字で見出しにした箱がコードの行・切れ端・文・
    見出しと本文がくっついた箱ばかりだったため（README「val で確かめたこと」）"""
    return (
        "\n" not in text  # 1 行
        and SENTENCE_END_PATTERN.search(text) is None  # 文の終わり方をしていない
        and len(LETTER_PATTERN.findall(text)) >= MIN_BOLD_HEADING_LETTERS  # 「2」「+ ORE」のような切れ端でない
        and CODE_SYMBOL_PATTERN.search(text) is None  # コードの行でない
    )


def label_block(
    lines: Sequence[str], boxes: Sequence[Bbox], body_height: float | None, bold: Any = None
) -> tuple[str | None, int | None]:
    """(label, level)。文字が無ければ (None, None)"""
    text = "\n".join(line.strip() for line in lines if line.strip())
    if not text:
        return None, None

    if CAPTION_PATTERN.match(text) and len(text) <= CAPTION_MAX_CHARS:
        return "caption", None

    height = line_height(boxes)
    is_large = bool(body_height and height and height >= HEADING_SIZE_RATIO * body_height)
    is_bold = bool(bold is not None and bold.bold) and looks_like_bold_heading(text)
    if ((is_large or is_bold) and len(text) <= HEADING_MAX_CHARS) or is_numbered_heading(text):
        return "heading", heading_level(text)
    return "paragraph", None
