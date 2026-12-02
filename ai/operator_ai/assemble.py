"""
② オペレータの最後：振り分けたブロック（Plan）から、各モデルを呼んでラベル付きIRを書く（DESIGN.md「オペレータが返すもの」）。

    python -m operator_ai.assemble 画像 [--out 出力.ir.json]   # 1枚をラベル付きIRにする
    python -m operator_ai.assemble --eval val                    # 保存した up2 の結果で採点する

モデルはまだ揃っていないので、Models に渡したものだけ呼ぶ。渡さなかった・失敗したモデルのブロックは、
DESIGN.md の表の「モデルを呼ばなかった・失敗したとき」のとおりに書く（OCR の文字のまま、表は箱だけ、数式は tex なし）。
"""

import argparse
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from common.ir import Bbox, Element, IRDocument, Page, Run, denormalize_bbox, to_dict, validate
from operator_ai.pipeline import LINE_MATCH_MIN_OVERLAP, Block, Line, Plan, TextBlock, TextResult

ReadText = Callable[[str, list[TextBlock]], list[TextResult]]
ReadTable = Callable[[Image.Image, Bbox], Element]  # 切り抜いた表 → kind="table" の Element
ReadMath = Callable[[Image.Image], "str | None"]  # 切り抜いた数式 → LaTeX（$ なし）か None


@dataclass
class Models:
    """オペレータが呼ぶモデル。None のモデルは呼ばない"""

    read_text: ReadText | None = None  # 文字のモデル（chihiro。中で太字のモデルも呼ぶ）
    read_table: ReadTable | None = None  # 表のモデル（image_table.predict.table_element などを包んだもの）
    read_math: ReadMath | None = None  # 数式のモデル（ikumi の math_ocr）


# ---------------------------------------------------------------------------
# 太字の結果を runs にする（DESIGN.md「返ってきたものを IR に書く決めごと」）
# ---------------------------------------------------------------------------

def _overlap(a: Bbox, b: Bbox) -> float:
    """上下の重なりを、低いほうの行の高さで割ったもの"""
    shared = min(a[3], b[3]) - max(a[1], b[1])
    lower = min(a[3] - a[1], b[3] - b[1])
    return shared / lower if lower > 0 else 0.0


def bold_lines(ocr_lines: list[Line], box_result: Any) -> list[bool] | None:
    """OCR の行ごとに太字か。1行でも太字のモデルの行と対応しなければ None"""
    measured = list(getattr(box_result, "lines", None) or [])
    out = []
    for line in ocr_lines:
        best = max(measured, key=lambda m: _overlap(line.bbox, m.bbox), default=None)
        if best is None or _overlap(line.bbox, best.bbox) < LINE_MATCH_MIN_OVERLAP:
            return None
        out.append(best.bold is True)
    return out


def bold_runs(texts: list[str], bolds: list[bool]) -> list[Run] | None:
    """行の文字と行ごとの太字から runs を作る。太字の行が無ければ None。"\\n" は装飾なしの run に入れる"""
    if not any(bolds):
        return None
    pieces: list[tuple[str, bool]] = []
    for k, (text, bold) in enumerate(zip(texts, bolds)):
        if k > 0:
            pieces.append(("\n", False))
        if text:
            pieces.append((text, bold))
    runs: list[Run] = []
    for text, bold in pieces:
        if runs and (runs[-1].bold is True) == bold:
            runs[-1].text += text
        else:
            runs.append(Run(text=text, bold=True if bold else None))
    return runs


# ---------------------------------------------------------------------------
# ブロック → 要素
# ---------------------------------------------------------------------------

def text_element(block: Block, result: TextResult | None) -> Element:
    """text・code・math（文字のまま）のブロックを要素にする"""
    lines = block.lines or []
    texts = [ln.text for ln in lines]
    label = "code" if block.route == "code" else None
    if block.route == "math":
        label = "math"
    if result is None:
        return Element(kind="text", bbox=block.bbox, text="\n".join(texts), label=label)

    if len(result.lines) == len(texts):
        texts = result.lines
    if block.route == "text":
        label = result.label
    el = Element(kind="text", bbox=block.bbox, text="\n".join(texts), label=label,
                 level=result.level if label == "heading" else None)
    box = result.bold
    if box is not None and label != "code":
        el.bold = box.bold if isinstance(getattr(box, "bold", None), bool) else None
        bolds = bold_lines(lines, box)
        if bolds is not None:
            el.runs = bold_runs(texts, bolds)
    return el


def crop(image: Image.Image, bbox: Bbox) -> Image.Image:
    x0, y0, x1, y1 = denormalize_bbox(bbox, image.width, image.height)
    return image.crop((int(x0), int(y0), int(round(x1)), int(round(y1))))


def build_ir(plan: Plan, models: Models | None = None, image: Image.Image | None = None) -> IRDocument:
    """Plan からラベル付きIRを作る。モデルの中の例外は params["errors"] に残し、ページは止めない"""
    models = models or Models()
    errors: list[str] = []

    text_results: dict[int, TextResult] = {}
    text_ids = [i for i, b in enumerate(plan.blocks) if b.route in ("text", "code")]
    if models.read_text and text_ids:
        asked = [TextBlock(bbox=plan.blocks[i].bbox, lines=plan.blocks[i].lines or [], code=plan.blocks[i].route == "code")
                 for i in text_ids]
        try:
            got = models.read_text(plan.image_path, asked)
            if len(got) != len(asked):
                raise ValueError(f"{len(asked)} ブロック渡して {len(got)} 個返ってきた")
            text_results = dict(zip(text_ids, got))
        except Exception as e:  # noqa: BLE001  モデルの失敗でページを止めない
            errors.append(f"text: {type(e).__name__}: {e}")

    needs_image = (models.read_table and any(b.route == "table" for b in plan.blocks)) or \
                  (models.read_math and any(b.route == "math" for b in plan.blocks))
    if needs_image and image is None:
        image = Image.open(plan.image_path).convert("RGB")

    elements = []
    for i, block in enumerate(plan.blocks):
        if block.route == "figure":
            elements.append(Element(kind="figure", bbox=block.bbox, label="figure"))
        elif block.route == "table":
            el = Element(kind="table", bbox=block.bbox, label="table")
            if models.read_table:
                try:
                    el = replace(models.read_table(crop(image, block.bbox), block.bbox), bbox=block.bbox, label="table")
                except Exception as e:  # noqa: BLE001
                    errors.append(f"table {i}: {type(e).__name__}: {e}")
            elements.append(el)
        else:
            el = text_element(block, text_results.get(i))
            if block.route == "math" and models.read_math:
                try:
                    tex = models.read_math(crop(image, block.bbox))
                    el.tex = tex.strip() if isinstance(tex, str) and tex.strip() else None
                except Exception as e:  # noqa: BLE001
                    errors.append(f"math {i}: {type(e).__name__}: {e}")
            elements.append(el)

    params: dict[str, Any] = {"ocr": plan.ocr}
    if errors:
        params["errors"] = errors
    page = Page(page=1, width=plan.width, height=plan.height, unit="px", elements=elements)
    return IRDocument(source=Path(plan.image_path).name, extractor="operator", structurer="operator",
                      pages=[page], params=params)


def plan_image(image_path: str) -> Plan:
    """画像1枚をレイアウト解析して振り分ける（OCR は今はレイアウト解析と同じ tesseract:up2）"""
    from operator_ai import layout
    from operator_ai.route import assign_routes
    from operator_ai.score_all import run_tesseract

    ocr = run_tesseract(layout.LAYOUT_OCR[1], str(image_path))
    image = layout.load_rgb(image_path)
    blocks = assign_routes(layout.analyze(image, ocr.paragraphs.pages[0], ocr.lines.pages[0]), image)
    return Plan(image_path=str(image_path), width=image.shape[1], height=image.shape[0],
                ocr=":".join(layout.LAYOUT_OCR), blocks=blocks)


def run(image_path: str, models: Models | None = None) -> IRDocument:
    """入口：画像 → ラベル付きIR"""
    return build_ir(plan_image(image_path), models)


# ---------------------------------------------------------------------------
# 採点（保存した up2 の結果を使う）
# ---------------------------------------------------------------------------

LABELS_TO_REPORT = ("code", "math", "table", "figure")


def evaluate(dataset: str, limit: int | None = None) -> dict:
    """モデルを呼ばない（全部「呼ばなかったとき」の書き方）ラベル付きIRを、正解と比べる"""
    import cv2

    from common.ir import load_ir
    from evaluation.metrics import Counts, count_document, label_scores, summarize
    from operator_ai import layout
    from operator_ai.route import assign_routes

    root = Path("image_dataset/data") / dataset
    cache = Path("operator_ai/data") / dataset / "ocr" / layout.LAYOUT_OCR[0] / layout.LAYOUT_OCR[1]
    counts = Counts()
    problems = 0
    truths = sorted((root / "truth").glob("*.ir.json"))[:limit]
    for path in truths:
        case = path.name.removesuffix(".ir.json")
        truth = load_ir(str(path))
        gt = truth.pages[0]
        image_path = next(root.glob(f"images/{case}.*"))
        image = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)
        blocks = assign_routes(layout.analyze(image, load_ir(str(cache / f"{case}.ir.json")).pages[0],
                                              load_ir(str(cache / f"{case}.lines.ir.json")).pages[0]), image)
        plan = Plan(image_path=str(image_path), width=int(gt.width), height=int(gt.height),
                    ocr=":".join(layout.LAYOUT_OCR), blocks=blocks)
        doc = build_ir(plan)
        problems += len(validate(doc))
        count_document(doc, truth, counts)
    labels = label_scores(counts)
    return {"n": len(truths), "summary": summarize(counts), "problems": problems,
            "labels": {k: v for k, v in labels.items() if k in LABELS_TO_REPORT}}


def report(result: dict) -> str:
    s = result["summary"]
    keys = ("precision", "recall", "f1", "miou", "order_acc", "cer", "label_acc")
    rows = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys),
            "| " + " | ".join("—" if s[k] is None else f"{s[k]:.3f}" for k in keys) + " |",
            "", f"IR の決めごとに合わない要素: {result['problems']}", "",
            "| label | 正解の数 | 予測の数 | 見つけた割合 | recall | precision | f1 |", "|---|---|---|---|---|---|---|"]
    for label, v in result["labels"].items():
        cells = ["—" if v[k] is None else f"{v[k]:.2f}" for k in ("found_rate", "recall", "precision", "f1")]
        rows.append(f"| {label} | {v['n_gt']} | {v['n_pred']} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="② オペレータ：振り分けたブロックからラベル付きIRを書く")
    parser.add_argument("image", nargs="?", help="IR にする画像")
    parser.add_argument("--out", help="IR の保存先（省くと標準出力）")
    parser.add_argument("--eval", help="採点するデータセット（例: val）")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if args.eval:
        result = evaluate(args.eval, args.limit)
        print(f"{args.eval}（{result['n']}枚）\n")
        print(report(result))
        return
    if not args.image:
        parser.error("画像か --eval を指定してください")
    text = json.dumps(to_dict(run(args.image)), ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
