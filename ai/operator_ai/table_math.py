"""表のモデル・数式のモデル（ikumi）を、② オペレータから呼べる形にする（DESIGN.md「表のモデル」「数式のモデル」）。

    from operator_ai.assemble import Models, build_ir
    from operator_ai.table_math import read_math, read_table
    doc = build_ir(plan, Models(read_table=read_table, read_math=read_math))

中身は image_ai（ikumi の通しの自作AI）と同じ：
- 表：image_table の表AI（セル・罫線・揃え）。セルの文字は EasyOCR で読む
- 数式：math_ocr の数式AI。複数行の数式は行の間の空白で1行ずつに切り、align* の & を付けて `\\\\` でつなぐ

重みは最初に呼んだときに1回だけ読み込む（image_ai と同じ場所。表 image_table/checkpoints/split/、
数式 math_ocr/checkpoints/v4_im2latex/。数式の重みはリリース math-ocr-v4 にもある）。
"""

from __future__ import annotations

from PIL import Image

from common.ir import Bbox, Element

# 数式の切り抜きに足す白い余白（画素。image_ai が数式を切り抜くときと同じ）。オペレータは bbox ちょうどで切り抜く。
# 表には足さない：bbox ちょうどの表に白い余白を足すと、表AIが行・列の数を外す（synth_all の表 11 個で 11/11 → 5/11）
PAD = 4


def prepare(crop: Image.Image, pad: int = PAD) -> Image.Image:
    """切り抜き → 白地に黒い文字の灰色の画像（ダークモードは白黒を反転）、周りに白い余白を足す。
    image_ai は灰色の画像で読み、数式AIは白地の数式で学習している"""
    from PIL import ImageOps

    gray = crop.convert("L")
    corners = sorted(gray.getpixel((x, y)) for x in (0, gray.width - 1) for y in (0, gray.height - 1))
    if (corners[1] + corners[2]) / 2 < 128:  # 四隅が暗い → ダークモード
        gray = ImageOps.invert(gray)
    out = Image.new("L", (gray.width + 2 * pad, gray.height + 2 * pad), 255)
    out.paste(gray, (pad, pad))
    return out


def read_table(crop: Image.Image, bbox: Bbox) -> Element:
    """切り抜いた表 → kind="table" の Element（cells・aligns・col_rules・row_rules）"""
    from image_ai.pipeline import TABLE_CHECKPOINT, _reader, _table_model
    from image_table.predict import table_element

    return table_element(prepare(crop, pad=0), _table_model(TABLE_CHECKPOINT), bbox, _reader())


def read_math(crop: Image.Image) -> str | None:
    """切り抜いた数式（ブロック1つ）→ LaTeX（$ なし）。読めなかったら None"""
    import torch

    from image_ai.pipeline import MATH_CHECKPOINT, _math_model, align_mark, math_lines
    from math_ocr.dataset import preprocess

    model, vocab = _math_model(MATH_CHECKPOINT)
    parts = math_lines(prepare(crop), None)
    with torch.no_grad():
        ids = model.generate(torch.stack([preprocess(part) for part in parts]))
    rows = [vocab.decode(row.tolist()[1:]).strip() for row in ids]
    rows = [r for r in rows if r]
    if not rows:
        return None
    if len(rows) == 1:
        return rows[0]
    return " \\\\\n".join(align_mark(r) for r in rows)
