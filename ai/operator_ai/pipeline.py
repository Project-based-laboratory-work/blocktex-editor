"""
2段のオペレータ（① ページ単位 ＋ ② ブロック単位）の入出力の形。設計の説明は DESIGN.md。

  画像 → ① オペレータ（OCR の設定を選ぶ）→ OCR で読む ＋ レイアウト解析（tesseract:up2）
       → ② オペレータ（ブロックごとにモデルを決めて呼ぶ）→ ラベル付きIR

オペレータが返すのはラベル付きIR（common/ir.py の IRDocument）だけ。新しい形は作らない。
各モデル（太字・表・数式・図・文字）はオペレータが呼び、返ってきたものを IR に書くのはオペレータ。
このファイルの Block・Plan は、② オペレータの中で使う「どのモデルに回すか」の一覧（デバッグ・テスト用に外からも見られる）。
"""

from dataclasses import dataclass
from typing import Literal

from common.ir import Bbox, Kind, Label

# ② オペレータがブロックを回す先
#   text   … 文字のモデル（chihiro）→ 太字のモデル（bold_detector、chihiro）
#   code   … 文字のモデル（字下げの空白を戻す）。太字のモデルには回さない
#   table  … 表のモデル（ikumi の image_table.predict.table_element）
#   math   … 数式のモデル（ikumi の math_ocr）
#   figure … モデルは呼ばない（IR には kind="figure" と bbox だけ書く。切り抜きは後ろの common/figures.py）
Route = Literal["text", "code", "table", "math", "figure"]

# 太字のモデルの基準にする本文の箱の最小数（bold_detector の設計「本文の箱は 3 つ以上」）。
# これより少ないページでは judge を呼ばず、bold・runs は書かない
MIN_BODY_BOXES = 3
# 本文の箱にする条件：行の高さが、ページの文字のブロックの行の高さの中央値から ±この割合の中
BODY_HEIGHT_TOLERANCE = 0.15
# OCR の行と、太字のモデルが切った行を対応させるときの、上下の重なりの最小値（低いほうの行の高さに対する割合）
LINE_MATCH_MIN_OVERLAP = 0.5


@dataclass
class Line:
    """① が選んだ OCR で読んだ1行。行の箱は Tesseract の line_num、EasyOCR の検出の箱から作る"""

    text: str
    bbox: Bbox  # 0〜1（IR と同じ）
    confidence: float | None = None  # OCR の自信度（0〜1）。取れなければ None


@dataclass
class Block:
    """レイアウト解析で見つけた1ブロックと、② オペレータの振り分け"""

    bbox: Bbox  # 0〜1（IR と同じ (x0, y0, x1, y1)、左上原点）
    kind: Kind  # IR の kind（text / table / figure）
    route: Route
    label: Label | None = None  # 文字のモデルが返したラベル（heading / paragraph / code …）。呼ぶ前・決められなければ None
    lines: list[Line] | None = None  # route が text・code のときの行（上から順）。IR の text は "\n" でつないだもの
    is_body: bool = False  # 太字のモデルの基準（body）に渡す本文の箱か

    @property
    def text(self) -> str | None:
        return None if self.lines is None else "\n".join(line.text for line in self.lines)


@dataclass
class Plan:
    """② オペレータの振り分けの結果（1ページ分）"""

    image_path: str
    width: int  # px
    height: int
    ocr: str  # ① が選んだ OCR と設定（例 "tesseract:invert"）。IR の params にも残す
    blocks: list[Block]  # 読み順
