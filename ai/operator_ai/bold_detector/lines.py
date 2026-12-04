"""
箱（段落の箱でよい）を行に分ける。

箱の中で、横 1 列ごとに文字の画素があるかを見て（投影プロファイル）、文字の無い帯で切る。
i の点や「ー」のように行の中で上下に離れた部分は、帯が細い（一番高い帯の高さの MIN_LINE_GAP 倍未満）ので切らない。
基準を帯の高さの中央値にすると、i・j の点の小さい帯が中央値を下げ、点が別の行に分かれることがあった（issue #86）。
"""

import numpy as np

from operator_ai.bold_detector.stroke import Box, crop, to_ink

MIN_LINE_GAP = 0.2  # 一番高い帯の高さのこの倍より細い空白の帯では切らない


def runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """True が続く区間の (始め, 終わり+1) の並び"""
    padded = np.concatenate([[False], flags, [False]]).astype(np.int8)
    change = np.flatnonzero(np.diff(padded))
    return list(zip(change[::2].tolist(), change[1::2].tolist()))


def split_lines(gray: np.ndarray, box: Box, min_gap: float = MIN_LINE_GAP) -> list[Box]:
    """箱 → 上から順の行の箱（元の画像の px、文字にぴったり）。文字が無ければ空"""
    ink = to_ink(crop(gray, box, pad=0))
    if ink is None:
        return []
    bands = runs(ink.any(axis=1))
    gap = max(1.0, min_gap * float(max(b - a for a, b in bands)))
    merged = [list(bands[0])]
    for a, b in bands[1:]:
        if a - merged[-1][1] < gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])

    left, top = max(0, int(box[0])), max(0, int(box[1]))
    lines = []
    for a, b in merged:
        cols = np.flatnonzero(ink[a:b].any(axis=0))
        lines.append((left + int(cols[0]), top + a, left + int(cols[-1]) + 1, top + b))
    return lines
