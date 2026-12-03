"""
コードのブロックの、行頭の空白（字下げ）を戻す。

OCR は行頭の空白を落とすので、行の箱の左端の位置から空白の数を決める。
コードは等幅の書体なので、1 文字の幅 ＝ 行の箱の幅 ÷ 文字の数（行ごとの値の中央値）。
空白の数 ＝ （その行の左端 − ブロックで一番左の行の左端）÷ 1 文字の幅 を四捨五入。
"""

from typing import Sequence

import numpy as np

Bbox = tuple[float, float, float, float]


def char_width(lines: Sequence[str], boxes: Sequence[Bbox]) -> float | None:
    """1 文字の幅（箱と同じ単位）。行頭・行末の空白は箱に入らないので数えない"""
    widths = [(x1 - x0) / len(text.strip()) for text, (x0, _, x1, _) in zip(lines, boxes) if text.strip() and x1 > x0]
    return float(np.median(widths)) if widths else None


def restore_indent(lines: Sequence[str], boxes: Sequence[Bbox]) -> list[str]:
    """字下げの空白を足した行。行の数・順は変えない。測れなければ行頭の空白を落としたまま返す"""
    stripped = [text.strip() for text in lines]
    width = char_width(stripped, boxes)
    lefts = [box[0] for text, box in zip(stripped, boxes) if text]
    if not width or not lefts:
        return stripped
    left = min(lefts)
    return [" " * max(0, round((box[0] - left) / width)) + text if text else "" for text, box in zip(stripped, boxes)]
