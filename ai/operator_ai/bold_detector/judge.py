"""
オペレータから呼ばれる入り口。候補の箱が太字かを、本文の箱の線の太さと比べて決める。

    from operator_ai.bold_detector import judge
    results = judge(image_path, candidates=[box1, box2], body=[box3, box4, box5])
    results[0].bold            # 箱の大半の行が太字か（測れなければ None）
    results[0].lines[0].bold   # 1 行目が太字か

箱はどれも IR と同じ 0〜1 の (x0, y0, x1, y1)。返り値は candidates と同じ順。
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from operator_ai.bold_detector.lines import split_lines
from operator_ai.bold_detector.stroke import Box, Stroke, load_gray, measure

# 本文の何倍の太さから太字にするか。初めは ikumi さんの image_ai と同じ 1.25 だったが、2026-12-02 に 1.2 にした。
# 手元のフォント（ヒラギノ角ゴ・明朝 W3/W6、Arial、Times New Roman、Georgia）で描いた画像で、14px の太字が 1.09〜1.22、
# サンプルのスクショ（eng・jphorizon の 10 枚）で太字でない 302 行が最大 1.16 だったため
BOLD_RATIO = 1.2
# True なら、線の太さを文字の大きさ（上端からベースラインまで）で割った値で比べる。
# サンプルのスクショで、大きいだけの普通の字の見出し（CHAPTER I など）が、割らないと 1.35〜1.46 で太字になったため True
RELATIVE = True
MIN_HEIGHT_RATIO = 0.5  # 文字の大きさが本文のこの倍より小さい行は測らない（切れ端・ルビ。割ると比が跳ねる）


@dataclass
class LineResult:
    bbox: Box  # 行の箱（0〜1）
    bold: bool | None  # 太字か。測れなかったら None
    ratio: float | None  # 本文の太さとの比


@dataclass
class BoxResult:
    bbox: Box  # 渡された箱（0〜1）
    lines: list[LineResult]  # 上から順の行
    bold: bool | None  # 測れた行の過半数が太字か。1 行も測れなければ None


def to_px(box: Box, w: int, h: int) -> Box:
    x0, y0, x1, y1 = box
    return (x0 * w, y0 * h, x1 * w, y1 * h)


def to_unit(box: Box, w: int, h: int) -> Box:
    x0, y0, x1, y1 = box
    return (x0 / w, y0 / h, x1 / w, y1 / h)


def value(s: Stroke, relative: bool) -> float:
    return s.relative if relative else s.stroke


def judge(
    image: str | Path | np.ndarray,
    candidates: list[Box],
    body: list[Box],
    bold_ratio: float = BOLD_RATIO,
    relative: bool = RELATIVE,
) -> list[BoxResult]:
    """image は画像のパスか、グレースケールの配列"""
    gray = image if isinstance(image, np.ndarray) else load_gray(str(image))
    h, w = gray.shape[:2]

    body_strokes = [
        s for box in body for line in split_lines(gray, to_px(box, w, h)) if (s := measure(gray, line)) is not None
    ]
    base = float(np.median([value(s, relative) for s in body_strokes])) if body_strokes else None
    body_height = float(np.median([s.height for s in body_strokes])) if body_strokes else 0.0

    results = []
    for box in candidates:
        lines = []
        for line in split_lines(gray, to_px(box, w, h)):
            s = measure(gray, line)
            if s is None or not base or s.height < MIN_HEIGHT_RATIO * body_height:
                lines.append(LineResult(to_unit(line, w, h), None, None))
                continue
            ratio = value(s, relative) / base
            lines.append(LineResult(to_unit(line, w, h), ratio >= bold_ratio, ratio))
        measured = [line.bold for line in lines if line.bold is not None]
        bold = sum(measured) > len(measured) / 2 if measured else None
        results.append(BoxResult(tuple(box), lines, bold))
    return results
