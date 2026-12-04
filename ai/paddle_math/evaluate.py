"""
PaddleOCR の数式の認識（paddle_math）を、math_ocr（ikumi）と同じ画像・同じ物差しで採点する。

    # 1. synth_all（evaluation/data/synth_all、40文書）の正解の数式の bbox で切り抜いて読む
    python -m paddle_math.evaluate synth [--models PP-FormulaNet_plus-S ...]
    # 2. math_ocr.compare_pix2tex の試験データ（ikumi からもらう pix2tex_cmp/。real・pdf・im2latex）
    python -m paddle_math.evaluate cmp paddle_math/data/pix2tex_cmp [--sets pdf] [--limit 100]

どちらも math_ocr の数式AI（v4、リリース math-ocr-v4 の重みを math_ocr/checkpoints/v4_im2latex/best.pt に置く）と並べる。
物差し:
  - トークン誤り率：チームの物差し（evaluation/metrics.py の tex_tokens と edit_distance。書き方の違いも誤りに数える）
  - 文字列の一致：書き方をそろえて（math_ocr.im2latex_eval.canonical）から完全に同じか
  - 見た目の一致：答えと正解を同じ方法（pdflatex）で画像にして、ほぼ同じ画像になるか（math_ocr.compare_pix2tex と同じ）
PaddleOCR の答えは paddle_math/data/<名前>.<モデル>.tsv に書く（画像名・PaddleOCR の答えそのまま（JSON の文字列）・秒数）。
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from PIL import Image

from evaluation.metrics import edit_distance, tex_tokens
from paddle_math.predict import MODEL, PaddleMath, finish, tidy

DATA = Path("paddle_math/data")
SYNTH = Path("evaluation/data/synth_all")
MATH_CHECKPOINT = Path("math_ocr/checkpoints/v4_im2latex/best.pt")
SETS = ["real", "pdf", "im2latex"]


def synth_items(root: Path = SYNTH) -> list[tuple[str, Image.Image, str]]:
    """synth_all の正解の数式 → (名前, 切り抜き, 正解の LaTeX)。オペレータと同じく bbox ちょうどで切り抜く"""
    items = []
    for gt_path in sorted((root / "cases").glob("*/gt.labeled.json")):
        doc = json.loads(gt_path.read_text(encoding="utf-8"))
        for page in doc["pages"]:
            number = page.get("page", 1)
            elements = [e for e in page["elements"] if e.get("label") == "math" and e.get("tex")]
            if not elements:
                continue
            with Image.open(gt_path.parent / f"page-{number}.png") as image:
                image = image.convert("RGB")
            w, h = image.size
            for k, e in enumerate(elements):
                x0, y0, x1, y1 = e["bbox"]
                crop = image.crop((round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h)))
                items.append((f"{gt_path.parent.name}-{number}-{k}", crop, e["tex"]))
    return items


def for_look(latex: str) -> str:
    """見た目の一致のために画像にする形。compare_pix2tex と同じく書き方をそろえ（空白の指定・& を消す）、
    複数行（\\\\ がある）なら gathered で包む"""
    from math_ocr.im2latex_eval import canonical
    from math_ocr.tokenizer import detokenize

    s = detokenize(canonical(latex)) or "\\relax"
    return f"\\begin{{gathered}} {s} \\end{{gathered}}" if "\\\\" in s else s


def scores(preds: list[str], golds: list[str], displays: list[bool], look: bool) -> dict:
    from math_ocr.compare_pix2tex import render_all, same_look
    from math_ocr.im2latex_eval import canonical

    errors = sum(edit_distance(tex_tokens(p), tex_tokens(g)) for p, g in zip(preds, golds))
    tokens = sum(len(tex_tokens(g)) for g in golds)
    exact = sum(canonical(p) == canonical(g) for p, g in zip(preds, golds))
    out = {"ter": errors / max(1, tokens), "exact": exact / max(1, len(golds))}
    if look:
        gold_images = render_all([for_look(g) for g in golds], displays)
        pred_images = render_all([for_look(p) for p in preds], displays)
        usable = [k for k, g in enumerate(gold_images) if g is not None]
        out["look"] = sum(same_look(pred_images[k], gold_images[k]) for k in usable) / max(1, len(usable))
    return out


def run_paddle(model: PaddleMath, names: list[str], images, out: Path, fix_tail: bool = True) -> tuple[list[str], float]:
    """PaddleOCR で読んで tsv に書く（途中で止まっても続きから）。答えと1個あたりの秒数を返す。
    答えは finish（tidy と、最後の句読点を画像に合わせる）を通す。fix_tail=False なら tidy だけ"""
    done = {}
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            name, raw, sec = line.split("\t")
            done[name] = (json.loads(raw) if raw.startswith('"') else raw, float(sec))  # 古い行は JSON にしていない
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        for name, image in zip(names, images):
            if name in done:
                continue
            image = image() if callable(image) else image
            start = time.perf_counter()
            raw = model.raw(image)
            sec = time.perf_counter() - start
            done[name] = (raw, sec)
            f.write(f"{name}\t{json.dumps(raw, ensure_ascii=False)}\t{sec:.4f}\n")  # \neq の \n を改行と取り違えない
            f.flush()
    if fix_tail:
        preds = [finish(done[n][0], image() if callable(image) else image) for n, image in zip(names, images)]
    else:
        preds = [tidy(done[n][0]) for n in names]
    return preds, sum(done[n][1] for n in names) / max(1, len(names))


def print_row(who: str, s: dict, seconds: float | None, count: int) -> None:
    look = f"{s['look']:>10.1%}" if "look" in s else f"{'':>10}"
    sec = f"{seconds:>10.3f}" if seconds is not None else f"{'':>10}"
    print(f"  {who:<30}{s['ter']:>10.3f}{s['exact']:>10.1%}{look}{sec}{count:>7}", flush=True)


def header(title: str) -> None:
    print(f"\n{title}")
    print(f"  {'':<30}{'誤り率':>8}{'文字列':>8}{'見た目':>8}{'秒/個':>8}{'件数':>6}")


def synth(args: argparse.Namespace) -> None:
    from operator_ai.table_math import read_math

    items = synth_items()[: args.limit]
    names, crops, golds = [n for n, _, _ in items], [c for _, c, _ in items], [g for _, _, g in items]
    displays = [True] * len(items)
    header(f"synth_all の数式 {len(items)} 個（正解の bbox で切り抜く）")
    if MATH_CHECKPOINT.exists():
        start = time.perf_counter()
        preds = [read_math(c) or "" for c in crops]
        print_row("math_ocr v4（operator_ai.table_math）", scores(preds, golds, displays, not args.no_look),
                  (time.perf_counter() - start) / max(1, len(crops)), len(items))  # fmt: skip
    for name in args.models:
        model = PaddleMath(name)
        preds, sec = run_paddle(model, names, crops, DATA / f"synth_all.{name}.tsv", not args.no_fix_tail)
        print_row(name, scores(preds, golds, displays, not args.no_look), sec, len(items))


def cmp(args: argparse.Namespace) -> None:
    from math_ocr.compare_pix2tex import ours

    for set_name in args.sets:
        gold_path = args.dir / set_name / "gold.tsv"
        if not gold_path.exists():
            continue
        rows = [line.split("\t") for line in gold_path.read_text(encoding="utf-8").splitlines()][: args.limit]
        names, displays, golds = [r[0] for r in rows], [r[1] == "1" for r in rows], [r[2] for r in rows]
        image_dir = args.dir / set_name / "images"
        header(f"{args.dir.name}/{set_name} {len(rows)} 個")
        if MATH_CHECKPOINT.exists():
            preds, sec = ours(MATH_CHECKPOINT, image_dir, names)
            print_row("math_ocr v4（自作）", scores(preds, golds, displays, not args.no_look), sec, len(rows))
        pix_path = args.dir / set_name / "pix2tex.tsv"
        if pix_path.exists():
            pix = {}
            for line in pix_path.read_text(encoding="utf-8").splitlines():
                n, latex, sec = (line.split("\t") + ["", "0"])[:3]
                pix[n] = (latex, float(sec))
            if all(n in pix for n in names):
                print_row("pix2tex", scores([pix[n][0] for n in names], golds, displays, not args.no_look),
                          sum(pix[n][1] for n in names) / max(1, len(names)), len(rows))  # fmt: skip
        for name in args.models:
            model = PaddleMath(name)
            images = [lambda n=n: Image.open(image_dir / n).convert("RGB") for n in names]
            preds, sec = run_paddle(model, names, images, DATA / f"{args.dir.name}.{set_name}.{name}.tsv", not args.no_fix_tail)
            print_row(name, scores(preds, golds, displays, not args.no_look), sec, len(rows))


def main() -> None:
    parser = argparse.ArgumentParser(description="PaddleOCR の数式の認識を math_ocr と同じ物差しで採点する")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("synth", "cmp"):
        p = sub.add_parser(name)
        if name == "cmp":
            p.add_argument("dir", type=Path, help="math_ocr.compare_pix2tex prepare で作ったディレクトリ")
            p.add_argument("--sets", nargs="+", default=SETS, choices=SETS)
        p.add_argument("--models", nargs="+", default=[MODEL], help="PaddleOCR の数式のモデル（PP-FormulaNet_plus-S/M/L など）")
        p.add_argument("--limit", type=int, default=None)
        p.add_argument("--no-look", action="store_true", help="見た目の一致（pdflatex で画像にする）を測らない")
        p.add_argument("--no-fix-tail", action="store_true", help="最後の句読点を画像に合わせない（tidy だけ）")
    args = parser.parse_args()
    synth(args) if args.command == "synth" else cmp(args)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONWARNINGS", "ignore")
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    main()
