"""
文字のモデルの入り口。② オペレータから text・code のブロックを受け取り、ラベル・見出しレベル・太字を付けて返す。

    from text_model import read_text
    results = read_text(image_path, blocks)   # blocks: ページの text・code のブロック全部（読み順）
    results[0].label, results[0].level, results[0].bold, results[0].lines

渡すもの・返すものは operator_ai の DESIGN.md「文字のモデル」（natsuko・chihiro が合意）に合わせる。
TextBlock・Line・TextResult は operator_ai/pipeline.py と同じ形（オペレータ側の型をそのまま渡せる）。
OCR はしない（文字は ① オペレータが選んだ OCR で読んである）。行の数は変えない。
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np

from bold_detector import judge
from bold_detector.body import select_body
from bold_detector.stroke import load_gray
from text_model.code import restore_indent
from text_model.label import label_block, page_line_height

Bbox = tuple[float, float, float, float]


class LineLike(Protocol):
    text: str
    bbox: Bbox  # 0〜1


class TextBlockLike(Protocol):
    bbox: Bbox  # 0〜1
    lines: Sequence[LineLike]  # OCR の行（上から順）
    code: bool  # ② オペレータがコードと決めたブロックか


@dataclass
class TextResult:
    """1 ブロック分の結果。operator_ai/pipeline.py の TextResult と同じ項目"""

    lines: list[str]  # 整えた後の行。渡した lines と同じ数・同じ順
    label: str | None = None
    level: int | None = None  # label="heading" のときだけ
    bold: Any = None  # bold_detector の BoxResult。呼ばなかった・コードのブロックは None


@dataclass
class Line:
    """テスト・単体で試すとき用。operator_ai/pipeline.py の Line と同じ項目"""

    text: str
    bbox: Bbox
    confidence: float | None = None


@dataclass
class TextBlock:
    """テスト・単体で試すとき用。operator_ai/pipeline.py の TextBlock と同じ項目"""

    bbox: Bbox
    lines: list[Line] = field(default_factory=list)
    code: bool = False


def line_boxes(block: TextBlockLike) -> list[Bbox]:
    return [tuple(line.bbox) for line in block.lines]


def read_text(image: str | Path | np.ndarray, blocks: Sequence[TextBlockLike]) -> list[TextResult]:
    """image は画像のパスか、グレースケールの配列。返り値は blocks と同じ数・同じ順"""
    texts = [i for i, b in enumerate(blocks) if not b.code]

    # 1. 本文の箱を、ラベルを使わずに仮に選ぶ（コードのブロックは入れない）
    body = [texts[k] for k in select_body([line_boxes(blocks[i]) for i in texts])]

    # 2. 太字のモデル。本文が選べなければ呼ばない（bold は全部 None）
    bold: dict[int, Any] = {}
    if body and texts:
        gray = image if isinstance(image, np.ndarray) else load_gray(str(image))
        boxes = judge(gray, [tuple(blocks[i].bbox) for i in texts], [tuple(blocks[i].bbox) for i in body])
        bold = dict(zip(texts, boxes))

    # 3. ラベルと見出しレベル。文字の大きさは本文の箱の行の高さと比べる
    body_height = page_line_height([line_boxes(blocks[i]) for i in body] or [line_boxes(blocks[i]) for i in texts])

    results = []
    for i, block in enumerate(blocks):
        lines = [line.text for line in block.lines]
        if block.code:
            results.append(TextResult(restore_indent(lines, line_boxes(block)), "code"))
            continue
        label, level = label_block(lines, line_boxes(block), body_height, bold.get(i))
        results.append(TextResult(lines, label, level, bold.get(i)))
    return results
