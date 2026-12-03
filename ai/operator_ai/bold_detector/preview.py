"""
本物のスクショで太字のモデルを確かめるための道具。判定を画像に描いて保存し、行ごとの比を表示する。

    python -m operator_ai.bold_detector.preview ../ocr/sample/eng ../ocr/sample/jphorizon --out 出力先 [--absolute]

  1. tesseract:up2 で読み、Tesseract の段落（block_num, par_num）をブロック、line_num を行とする
     （レイアウト解析の本番は natsuko さんの layout.py。ここでは main にある tesseract_ocr だけを使う）
  2. body.select_body で本文の箱を仮に選び、全部のブロックを候補にして judge に渡す
  3. 描く：ブロックは灰色の枠、本文に選んだブロックは青い枠、
     太字の行は赤、太字でない行は緑、測れなかった行は黄色。行の右に本文との比を書く
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from operator_ai.bold_detector.body import select_body
from operator_ai.bold_detector.judge import BOLD_RATIO, judge
from operator_ai.bold_detector.stroke import load_gray
from image_common.preprocess import apply_preprocess
from tesseract_ocr.ir_adapter import DEFAULT_LANG, DEFAULT_OEM, DEFAULT_PSM, run_tesseract
from tesseract_ocr.presets import PRESETS

PRESET = "up2"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}

GREY, BLUE, RED, GREEN, YELLOW = (160, 160, 160), (220, 120, 0), (0, 0, 230), (0, 170, 0), (0, 200, 230)  # BGR


def tesseract_blocks(image_path: Path) -> tuple[list[tuple], list[list[tuple]], list[str]]:
    """→ (ブロックの箱, ブロックごとの行の箱, ブロックの最初の行の文字)。座標は元の画像の px"""
    settings = PRESETS[PRESET]
    with Image.open(image_path) as image:
        rgb = image.convert("RGB")
    processed, scale = apply_preprocess(rgb, settings["preprocess"])
    data = run_tesseract(processed, DEFAULT_LANG, settings["tesseract"].get("psm", DEFAULT_PSM),
                         settings["tesseract"].get("oem", DEFAULT_OEM)).data  # fmt: skip

    groups: dict[tuple, dict[int, list[int]]] = {}
    for i, word in enumerate(data["text"]):
        if word.strip():
            groups.setdefault((data["block_num"][i], data["par_num"][i]), {}).setdefault(data["line_num"][i], []).append(i)

    def box(idx: list[int]) -> tuple:
        return (min(data["left"][i] for i in idx) / scale, min(data["top"][i] for i in idx) / scale,
                max(data["left"][i] + data["width"][i] for i in idx) / scale,
                max(data["top"][i] + data["height"][i] for i in idx) / scale)  # fmt: skip

    boxes, lines, firsts = [], [], []
    for by_line in groups.values():
        words = list(by_line.values())
        boxes.append(box([i for w in words for i in w]))
        lines.append([box(w) for w in words])
        firsts.append(" ".join(data["text"][i] for i in words[0])[:40])
    return boxes, lines, firsts


def rect(img: np.ndarray, b: tuple, color: tuple, thickness: int) -> None:
    cv2.rectangle(img, (int(b[0]), int(b[1])), (int(np.ceil(b[2])), int(np.ceil(b[3]))), color, thickness)


def preview(image_path: Path, out_dir: Path, relative: bool) -> None:
    gray = load_gray(str(image_path))
    h, w = gray.shape
    boxes, lines, firsts = tesseract_blocks(image_path)
    body = select_body(lines)
    unit = [(x0 / w, y0 / h, x1 / w, y1 / h) for x0, y0, x1, y1 in boxes]
    results = judge(gray, unit, [unit[i] for i in body], relative=relative)

    canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    print(f"\n== {image_path.name}  ブロック {len(boxes)}・本文 {len(body)}")
    for i, (b, r) in enumerate(zip(boxes, results)):
        rect(canvas, b, BLUE if i in body else GREY, 2 if i in body else 1)
        for line in r.lines:
            px = (line.bbox[0] * w, line.bbox[1] * h, line.bbox[2] * w, line.bbox[3] * h)
            color = YELLOW if line.bold is None else RED if line.bold else GREEN
            rect(canvas, px, color, 2 if line.bold else 1)
            if line.ratio is not None:
                cv2.putText(canvas, f"{line.ratio:.2f}", (int(px[2]) + 3, int(px[3]) - 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)  # fmt: skip
        ratios = " ".join("-" if x.ratio is None else f"{x.ratio:.2f}" for x in r.lines)
        mark = "太字" if r.bold else "    " if r.bold is False else "不明"
        print(f"  {mark} {'本文' if i in body else '    '} [{ratios}] {firsts[i]}")
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / f"{image_path.stem}.png"), canvas)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+", type=Path, help="画像かフォルダ")
    parser.add_argument("--out", type=Path, required=True, help="描いた画像の保存先")
    parser.add_argument("--absolute", action="store_true", help="線の太さを文字の大きさで割らずに比べる")
    args = parser.parse_args()
    relative = not args.absolute
    print(f"太字：本文の {BOLD_RATIO} 倍以上（relative={relative}）")
    for p in args.inputs:
        for image_path in sorted(p.iterdir()) if p.is_dir() else [p]:
            if image_path.suffix.lower() in IMAGE_SUFFIXES:
                preview(image_path, args.out, relative)


if __name__ == "__main__":
    main()
