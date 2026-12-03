"""
本文の箱を、ラベルを使わずに仮に選ぶ（natsuko さんと合意した決めごと、DESIGN.md「太字のモデル」）。

  1. 行の高さ（ブロックの行の箱の高さの中央値）が、ページの全部の行の高さの中央値から ±BODY_HEIGHT_TOLERANCE の中の箱
  2. そのうち 2 行以上の箱を選ぶ（見出しはふつう 1 行なので、本文の箱に見出しが混じりにくい）
  3. 2 の行が合わせて MIN_BODY_LINES 行に届かなければ、1 行の箱も入れる（会話文・段落の少ないページ）
  4. それでも MIN_BODY_LINES 行に届かなければ、本文は選ばない（judge を呼ばない）

基準は行ごとの太さの中央値なので、見出しが少し混じっても動かない。足りるかどうかは、箱の数ではなく行の数で決める。
2026-12-02 に「2 行以上の箱が 3 つ以上」から変えた。サンプルの会話文のページと、val の日本語 76 ページのうち 55 ページで、
本文を選べなかったため。
"""

import numpy as np

Box = tuple[float, float, float, float]

BODY_HEIGHT_TOLERANCE = 0.15
MIN_BODY_LINES = 5


def line_height(lines: list[Box]) -> float:
    return float(np.median([y1 - y0 for _, y0, _, y1 in lines]))


def select_body(blocks: list[list[Box]]) -> list[int]:
    """blocks[i] = ブロック i の行の箱（座標の単位は何でもよい）→ 本文とみなすブロックの番号。足りなければ空"""
    heights = [y1 - y0 for lines in blocks for _, y0, _, y1 in lines]
    if not heights:
        return []
    page = float(np.median(heights))
    near = [i for i, lines in enumerate(blocks) if lines and abs(line_height(lines) - page) <= BODY_HEIGHT_TOLERANCE * page]

    def count(ids: list[int]) -> int:
        return sum(len(blocks[i]) for i in ids)

    multi = [i for i in near if len(blocks[i]) >= 2]
    if count(multi) >= MIN_BODY_LINES:
        return multi
    return near if count(near) >= MIN_BODY_LINES else []
