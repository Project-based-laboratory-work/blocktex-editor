"""
評価用のデータセットを作る。1ケース = ランダムな文書1つ（PDF + 正解のラベル付きIR）。

    python -m evaluation.make_dataset --out evaluation/data/synth_v1 --docs 20
    python -m evaluation.make_dataset --out evaluation/data/synth_all --docs 40 --features all            # 全部入り（各機能は半分くらいの文書に）
    python -m evaluation.make_dataset --out evaluation/data/synth_table --docs 20 --features table --rate 1  # 全文書に表
    python -m evaluation.make_dataset --out evaluation/data/fonts_dev --docs 40 --features all --seed 1      # 書体も混ぜる（段階1）

--features で文書に入れるもの（synth_doc.FEATURES）を選び、--rate でそれぞれを入れる文書の割合を決める。
入れたかどうかは tags（has_table など）に残すので、評価で「表がある文書」「無い文書」に分けて比べられる。
fonts を選ぶと、その文書の書体（和文・欧文・等幅・T1 fontenc）を tags（font_ja など）に残す。
layout を選ぶと、文書クラス・エンジン・用紙・向き・文字サイズ・余白を tags（cls / engine など）に残す。
styles を選ぶと、見出し・箇条書きの書き方と、quote・色やリンクを入れたかを tags（heading_style など）に残す。

出力:
    <out>/manifest.json               全ケースの一覧と tags（評価で「英語だけ」などに分けて集計するのに使う）
    <out>/cases/<id>/input.pdf        モデルに渡すPDF
    <out>/cases/<id>/gt.labeled.json  正解（ラベル付きIR）
    <out>/cases/<id>/source.tex       元のTeX（デバッグ用）
    <out>/cases/<id>/page-<n>.png     ページの画像（評価サイトで、正解と予測の枠を重ねる下絵）
"""
import argparse
import json
import random
import shutil
import subprocess
import tempfile
from datetime import date
from pathlib import Path

import pymupdf

from common.ir import save_ir
from evaluation.ground_truth import build_ground_truth, compile_tex
from evaluation.images import SITE_DPI, render_pages
from evaluation.marks import read_marks
from evaluation.synth_doc import (
    FEATURES, Fonts, Layout, SourceBlock, Styles, document_files, random_document, random_fonts, random_layout, random_styles,
)

# 正解の範囲の幅（ground_truth.py の BASELINE_TOLERANCE・MATH_TOLERANCE）を決めたときの、本文の文字の大きさの上限(pt)
REFERENCE_EM = 12.0

# 機能ごとの tags の名前（入れたかどうか）。two_column だけは段の数にする
FEATURE_TAGS = {
    "title": "has_title",
    "decoration": "has_decoration",
    "table": "has_table",
    "figure": "has_figure",
    "math": "has_math",
    "code": "has_code",
    "page_number": "has_page_number",
    "header": "has_header",
}


def measure_column_widths(pdf_path: str, blocks: list[SourceBlock]) -> None:
    """折り返す列の正解の列幅を、コンパイルしたPDFで測って入れる（layout の文書）。
    列幅は、見出しのセルの両端の目印（cw{id}s / cw{id}e）の間に、左右の余白（\\tabcolsep。ページの頭の目印 tcs / tce で測る）を足し、
    ページの幅で割った値（エディタ web/src/tex.ts と同じ決まり）。文書クラスの拡大（\\mag）や用紙の違いも、測るのでそのまま入る"""
    targets = [b for b in blocks if b.measured_wrap_col is not None]
    if not targets:
        return
    marks = read_marks(pdf_path)
    tabcolsep = marks["tce"].x - marks["tcs"].x
    with pymupdf.open(pdf_path) as doc:
        page_widths = [page.rect.width for page in doc]
    for block in targets:
        start, end = marks[f"cw{block.id}s"], marks[f"cw{block.id}e"]
        width = (end.x - start.x + 2 * tabcolsep) / page_widths[start.page - 1]
        block.col_widths = [round(width, 4) if c == block.measured_wrap_col else None for c in range(len(block.col_widths))]


def document_scale(pdf_path: str) -> float:
    """正解の範囲（ベースラインからの幅）を広げる倍率。本文の文字が 12pt より大きい文書（ページの頭の目印 ems / eme で
    1em を測る）だけ、その比率で広げる。12pt 以下と、目印の無い文書（layout を使わない文書）は 1"""
    marks = read_marks(pdf_path)
    if "ems" not in marks or "eme" not in marks:
        return 1.0
    return max(1.0, (marks["eme"].x - marks["ems"].x) / REFERENCE_EM)


def make_case(rng: random.Random, lang: str, case_dir: Path, features: set[str] | None = None, enabled: set[str] | None = None) -> dict:
    """1ケース分を case_dir に作り、そのケースの tags を返す。コンパイルに失敗したら subprocess.CalledProcessError。
    features はこの文書に入れるもの（None なら synth_doc の既定）。enabled はデータセット全体で選んだもので、
    その分の tags（has_table など）を付ける"""
    fonts = random_fonts(rng) if features is not None and "fonts" in features else None
    two_column = features is not None and "two_column" in features
    layout = random_layout(rng, lang, two_column) if features is not None and "layout" in features else None
    styles = random_styles(rng, layout.cls if layout else "jsarticle") if features is not None and "styles" in features else None
    tex, blocks = random_document(rng, lang, features, fonts, layout, styles)
    case_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:  # .aux や .log などは、ここに出して最後に消す
        passes = 2 if styles is not None and styles.toc else 1  # 目次の中身は2回目のコンパイルで出る
        pdf = compile_tex(tex, Path(tmp), document_files(blocks), layout.engine if layout else "uplatex", passes)
        measure_column_widths(str(pdf), blocks)
        doc = build_ground_truth(str(pdf), blocks, source="input.pdf", two_column=two_column, scale=document_scale(str(pdf)))
        shutil.copy(pdf, case_dir / "input.pdf")
    render_pages(str(case_dir / "input.pdf"), case_dir, SITE_DPI)
    (case_dir / "source.tex").write_text(tex, encoding="utf-8")
    save_ir(doc, str(case_dir / "gt.labeled.json"))
    labels = {el.label for page in doc.pages for el in page.elements}
    tags = {
        "lang": lang,
        "pages": len(doc.pages),
        "has_list": "list" in labels,
        "has_title": "title" in labels,
        "has_decoration": any(b.decorations for b in blocks),
    }
    for feature in sorted(enabled or set()):
        if feature == "two_column":
            tags["columns"] = 2 if two_column else 1
        elif feature == "fonts":
            tags.update((fonts or Fonts()).tags())  # 書体を混ぜなかった文書は既定の書体
        elif feature == "styles":
            tags.update((styles or Styles()).tags())  # 書き方を変えなかった文書は普通の見出し・itemize
        elif feature == "layout":
            # 組版を変えなかった文書は jsarticle・uplatex・A4（文字サイズは本文から分からないので "-"）
            tags.update(layout.tags() if layout else {**Layout().tags(), "font_size": "-", "margin": "-"})
        elif feature not in ("title", "decoration"):
            tags[FEATURE_TAGS[feature]] = feature in (features or set())
    return tags


def parse_features(text: str | None) -> set[str] | None:
    """--features の値。"all" は全部、None（指定なし）は synth_doc の既定"""
    if text is None:
        return None
    features = set(FEATURES) if text == "all" else {f for f in text.split(",") if f}
    unknown = features - set(FEATURES)
    if unknown:
        raise SystemExit(f"不明な features {sorted(unknown)}（使えるのは {FEATURES} と all）")
    return features


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="評価用のデータセット（PDF + 正解のラベル付きIR）を作る")
    parser.add_argument("--out", required=True, help="データセットのフォルダ（例: evaluation/data/synth_v1）")
    parser.add_argument("--docs", type=int, default=20, help="作る文書の数")
    parser.add_argument("--seed", type=int, default=0, help="同じ seed なら同じデータセットになる")
    parser.add_argument("--langs", default="ja,en", help="文書の言語。カンマ区切りで、順番に交互に使う")
    parser.add_argument(
        "--features",
        help=f"文書に入れるもの。カンマ区切りで {','.join(FEATURES)}、または all。"
        "指定しなければ、ときどきタイトル・著者・日付と、文中の装飾だけ",
    )
    parser.add_argument("--rate", type=float, default=0.5, help="--features のそれぞれを入れる文書の割合（1 なら全文書）")
    args = parser.parse_args(argv)

    out = Path(args.out)
    langs = args.langs.split(",")
    enabled = parse_features(args.features)
    cases = []
    for i in range(args.docs):
        case_id = f"{i:04d}"
        lang = langs[i % len(langs)]
        rng = random.Random(args.seed * 1_000_003 + i)  # ケースごとに種を変える（1件だけ作り直しても同じ文書になる）
        features = None if enabled is None else {f for f in sorted(enabled) if rng.random() < args.rate}
        try:
            tags = make_case(rng, lang, out / "cases" / case_id, features, enabled)
        except subprocess.CalledProcessError:
            print(f"{case_id}: TeXのコンパイルに失敗したので飛ばす")
            continue
        cases.append({"id": case_id, "tags": tags})

    manifest = {
        "name": out.name,
        "created": date.today().isoformat(),
        "generator": {
            "script": "evaluation.make_dataset",
            "seed": args.seed,
            "langs": langs,
            "features": sorted(enabled) if enabled is not None else None,
            "rate": args.rate if enabled is not None else None,
        },
        "cases": cases,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(cases)}件を {out} に作った")


if __name__ == "__main__":
    main()
