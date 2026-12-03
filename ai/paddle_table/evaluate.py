"""
PaddleOCR の表認識を、image_table（ikumi）と同じ試験用の表・同じ物差し（evaluation/metrics.py の table_counts）で採点する。

    python -m image_table.team_tables --out paddle_table/data/team --tables 500   # 試験用の表（image_table と同じ作り方・同じ seed）
    python -m paddle_table.evaluate paddle_table/data/team [--limit 100] [--easyocr]

--easyocr を付けると、セルの中身を PaddleOCR ではなく EasyOCR（image_table と同じ読み方）でも読んで並べる。
外れた表は paddle_table/data/<名前>.errors.jsonl に書く（見直し用）。
"""

import argparse
import json
import os
import time
from pathlib import Path

from PIL import Image

from common.ir import Element
from evaluation.metrics import Counts, normalize_text, summarize, table_counts
from paddle_table.predict import TEXT_DET_MODEL, TEXT_REC_MODEL, PaddleTable

KEYS = ["table_shape_acc", "table_align_acc", "table_rule_acc", "table_cell_acc"]


def load_gt(path: Path) -> Element:
    label = json.loads(path.read_text(encoding="utf-8"))
    return Element(kind="table", bbox=(0, 0, 1, 1), cells=label["cells"], aligns=label["aligns"],
                   row_rules=label["row_rules"], col_rules=label["col_rules"])  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dir", type=Path, help="image_table.team_tables で作ったディレクトリ")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--easyocr", action="store_true", help="セルの中身を EasyOCR で読んだものも採点する")
    parser.add_argument("--det", default=TEXT_DET_MODEL, help="PaddleOCR の文字の検出のモデル")
    parser.add_argument("--rec", default=TEXT_REC_MODEL, help="PaddleOCR の文字の認識のモデル")
    parser.add_argument("--option", action="append", default=[], metavar="名前",
                        help="TableRecognitionPipelineV2.predict に渡すオプション（いくつでも）。名前だけなら True、名前=false で False")
    parser.add_argument("--wrap-only", action="store_true", help="セルの中で折り返す表だけを採点する")
    args = parser.parse_args()

    options = {o.split("=")[0]: o.split("=")[-1].lower() != "false" for o in args.option}
    table = PaddleTable(args.det, args.rec, **options)
    readers = {"PaddleOCR（表も文字も）": None}
    if args.easyocr:
        from image_table.predict import get_reader

        readers["PaddleOCR（表）＋ EasyOCR（文字）"] = get_reader()
    counts = {n: Counts() for n in readers}
    seconds = {n: 0.0 for n in readers}
    labels = sorted((args.dir / "labels").glob("*.json"))
    if args.wrap_only:
        labels = [p for p in labels if json.loads(p.read_text(encoding="utf-8")).get("wrap")]
    labels = labels[: args.limit]
    errors_path = args.dir.parent / f"{args.dir.name}.errors.jsonl"
    with errors_path.open("w", encoding="utf-8") as errors:
        for path in labels:
            gt = load_gt(path)
            with Image.open(args.dir / "images" / f"{path.stem}.png") as image:
                image.load()
            for name, reader in readers.items():
                start = time.time()
                pred = table.element(image, reader=reader)
                seconds[name] += time.time() - start
                if pred.cells is None:
                    pred.cells = []  # 表が見つからなかったときも、外れとして数える
                table_counts(pred, gt, counts[name])
                shape_ok = len(pred.cells) == len(gt.cells) and all(len(p) == len(g) for p, g in zip(pred.cells, gt.cells))
                cells_ok = shape_ok and all(normalize_text(p) == normalize_text(g)
                                            for pr, gr in zip(pred.cells, gt.cells) for p, g in zip(pr, gr))  # fmt: skip
                rules_ok = pred.row_rules == gt.row_rules and pred.col_rules == gt.col_rules
                if not (shape_ok and cells_ok and rules_ok and pred.aligns == gt.aligns):
                    errors.write(json.dumps({"name": path.stem, "ocr": name, "shape_ok": shape_ok,
                                             "pred": {k: getattr(pred, k) for k in ("cells", "aligns", "row_rules", "col_rules")},
                                             "gt": {k: getattr(gt, k) for k in ("cells", "aligns", "row_rules", "col_rules")}},
                                            ensure_ascii=False) + "\n")  # fmt: skip

    options = "、".join(args.option) or "既定"
    print(f"{args.dir}: {len(labels)} 個の表、文字は {args.det} ＋ {args.rec}、オプション {options}（外れた表は {errors_path}）")
    print(f"{'':<34}" + "".join(f"{k.removeprefix('table_'):>12}" for k in KEYS) + f"{'秒/表':>10}")
    for name in readers:
        s = summarize(counts[name])
        print(f"{name:<30}" + "".join(f"{s[k] or 0:>12.3f}" for k in KEYS) + f"{seconds[name] / max(1, len(labels)):>10.2f}")


if __name__ == "__main__":
    os.environ.setdefault("PYTHONWARNINGS", "ignore")
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    main()
