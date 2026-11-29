"""学習データを作る。1文書 = 1つのJSON（抽出器のブロック + 正解のラベル + ルールの答え）。

    python -m hybrid_extractor.build_dataset --out hybrid_extractor/data/train --docs 1000 --seed 0
    python -m hybrid_extractor.build_dataset --out hybrid_extractor/data/val --docs 200 --seed 1

流れ（1文書ごと）:
    doc_gen でランダムな文書の TeX を作る
      → PDF にする（uplatex → dvipdfmx。目印を残す）
      → 目印から正解のラベル付きIRを作る（evaluation.ground_truth）
      → 自分の抽出器（extract.py）でブロックを取り出す
      → ブロックごとに、一番重なる正解の要素のラベルを付ける（ブロックの面積の半分以上が重なるときだけ）
      → ルール分類器（rules.py）の答えも一緒に保存する（AIと比べるため）

出力（<out>/）:
    docs/<id>.json   ブロックの一覧（下の形）
    pdfs/<id>.pdf    元のPDF（目で確かめる用）
    manifest.json    作った文書の一覧と、ラベルごとの数

docs/<id>.json の形:
    {
      "id": "0000", "lang": "ja", "style": {...},
      "pages": [
        {"page": 1, "width": 595.28, "height": 841.89,
         "blocks": [
           {"kind": "text", "bbox": [0.13, 0.16, 0.5, 0.18],   ← ページの幅・高さで割った 0〜1
            "text": "1 はじめに", "font_size": 14.5, "bold": true, "font": "HaranoAjiGothic-Medium",
            "mono_ratio": 0.0, "math_ratio": 0.0, "n_rows": 1, "first_indent": 0.0, "list_head": false,
            "label": "heading", "level": 1, "overlap": 0.98, "rule_label": "heading"},
           ...
         ]}
      ]
    }
    label が null のブロックは、どの正解ともあまり重ならなかったもの（学習・評価には使わない）。

    区切りの専門家（行と行をつなぐか）の学習データも、各ページに入れる:
        "rows":  [{"bbox", "text", "size", "font", "kind", "list_head", "indented", "column", "n_chars"}, ...]
                 表・図を除いた行（横につないだもの）を読み順に。kind は "text" / "math" / "code"
        "pairs": [{"prev": 0, "next": 1, "same": true, "rule_same": true, "prev_group_kind": "text"}, ...]
                 隣り合う2行。same が正解（同じブロックの続きか。どちらかの行が正解と重ならなければ null）、
                 rule_same がルール（rule_continues）の答え
        "ctx":   {"width", "height", "body", "two_column", "margins", "rights"}  ページの情報（features.ctx_record）
"""

import argparse
import json
import random
import shutil
import subprocess
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import pymupdf

from common.ir import IRDocument, normalize_bbox
from evaluation.ground_truth import build_ground_truth, compile_tex
from hybrid_extractor.doc_gen import add_variant_args, document_files, random_document, variant_from_args
from hybrid_extractor.extract import PageRows, extract_blocks, group_kind, group_rows, page_rows
from hybrid_extractor.features import block_record, ctx_record, row_record
from hybrid_extractor.rules import label_pages

MIN_OVERLAP = 0.5  # ブロックの面積のこの割合以上が正解の要素と重なっていれば、その要素のラベルを付ける


def overlap_ratio(inner: tuple, outer: tuple) -> float:
    """inner の面積のうち、outer と重なっている割合（0〜1）"""
    w = min(inner[2], outer[2]) - max(inner[0], outer[0])
    h = min(inner[3], outer[3]) - max(inner[1], outer[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = (inner[2] - inner[0]) * (inner[3] - inner[1])
    return w * h / area if area > 0 else 0.0


def match_labels(gt: IRDocument, page_no: int, bbox: tuple) -> tuple[str | None, int | None, float]:
    """ブロック（正規化した bbox）に、一番重なる正解の要素のラベル・見出しレベル・重なりの割合を返す"""
    best, best_ratio = None, 0.0
    for el in gt.pages[page_no - 1].elements:
        r = overlap_ratio(bbox, el.bbox)
        if r > best_ratio:
            best, best_ratio = el, r
    if best is None or best_ratio < MIN_OVERLAP:
        return None, None, round(best_ratio, 3)
    return best.label, best.level, round(best_ratio, 3)


def owner(gt: IRDocument, page_no: int, bbox: tuple) -> int | None:
    """行（正規化した bbox）が、どの正解の要素に入っているか（要素の添字）。どれにも半分以上入らなければ None"""
    best, best_ratio = None, 0.0
    for k, el in enumerate(gt.pages[page_no - 1].elements):
        r = overlap_ratio(bbox, el.bbox)
        if r > best_ratio:
            best, best_ratio = k, r
    return best if best_ratio >= MIN_OVERLAP else None


def row_records(gt: IRDocument, page_no: int, pr: PageRows) -> tuple[list[dict], list[dict]]:
    """区切りの専門家の学習データ: 行の一覧と、隣り合う2行の組（正解で同じブロックか・ルールでつないだか）。
    行の記録は features.row_record（実際に使うときと同じ関数）で作る"""
    ctx = pr.ctx
    rule_group: dict[int, int] = {}
    for g, group in enumerate(group_rows(pr.rows, ctx)):
        for row in group:
            rule_group[id(row)] = g
    rows, owners = [], []
    for row in pr.rows:
        record = row_record(row, ctx)
        owners.append(owner(gt, page_no, tuple(record["bbox"])))
        rows.append(record)
    pairs = []
    for i in range(1, len(pr.rows)):
        a, b = owners[i - 1], owners[i]
        pairs.append({
            "prev": i - 1,
            "next": i,
            "same": None if a is None or b is None else a == b,   # 正解: 同じブロックの続きか
            "rule_same": rule_group[id(pr.rows[i - 1])] == rule_group[id(pr.rows[i])],
            "prev_group_kind": group_kind(pr.rows[i - 1]),
        })
    return rows, pairs


def boundary_continues(path: str):
    """区切りの専門家（AI）。並列で動く作り手ごとに1回だけ読む"""
    from hybrid_extractor.ai_experts import boundary_expert

    if path not in _BOUNDARY:
        _BOUNDARY[path] = boundary_expert(Path(path))
    return _BOUNDARY[path]


_BOUNDARY: dict = {}


def make_doc(args: tuple[int, int, str, str]) -> dict | None:
    """1文書分を作って保存し、manifest に載せる情報を返す。コンパイルに失敗したら None"""
    index, seed, lang, out, *rest = args
    variant = rest[0] if rest else None
    boundary = rest[1] if len(rest) > 1 else None
    doc_id = f"{index:05d}"
    rng = random.Random(seed * 1_000_003 + index)
    tex, blocks, style = random_document(rng, lang, variant)
    out_dir = Path(out)
    with tempfile.TemporaryDirectory() as tmp:
        try:
            pdf = compile_tex(tex, Path(tmp), document_files(blocks))
        except subprocess.CalledProcessError:
            return None
        gt = build_ground_truth(str(pdf), blocks, source=f"{doc_id}.pdf", two_column=style.two_column)
        # ブロックの切り方は、使うときと同じにする（--boundary。AI の区切りの専門家）。学習データだけルールで切ると、
        # AI で切った（行をよくつないだ）ブロックが学習で見たことのない形になり、ラベルの専門家が外す（FINDINGS.md 4.10）
        pages = extract_blocks(str(pdf), boundary_continues(boundary)) if boundary else extract_blocks(str(pdf))
        rule_labels = label_pages(pages)
        with pymupdf.open(pdf) as opened:
            page_infos = [page_rows(p) for p in opened]
            rows_by_page = [row_records(gt, p.number + 1, pr) for p, pr in zip(opened, page_infos)]
            ctx_by_page = [ctx_record(pr.ctx) for pr in page_infos]
        shutil.copy(pdf, out_dir / "pdfs" / f"{doc_id}.pdf")

    record_pages = []
    counts: Counter = Counter()
    for page, labeled, (rows, pairs), ctx in zip(pages, rule_labels, rows_by_page, ctx_by_page):
        records = []
        for block, rule_label in labeled:
            bbox = normalize_bbox(block.bbox, page.width, page.height)
            label, level, ratio = match_labels(gt, page.page, bbox)
            counts[label or "(none)"] += 1
            records.append({
                **block_record(block, page.width, page.height),
                "label": label,
                "level": level,
                "overlap": ratio,
                "rule_label": rule_label,
            })
        record_pages.append({"page": page.page, "width": page.width, "height": page.height, "blocks": records,
                             "rows": rows, "pairs": pairs, "ctx": ctx})

    doc = {"id": doc_id, "lang": lang, "style": asdict(style), "pages": record_pages}
    (out_dir / "docs" / f"{doc_id}.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return {"id": doc_id, "lang": lang, "pages": len(record_pages), "counts": dict(counts)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="hybrid_extractor の学習データを作る")
    parser.add_argument("--out", required=True, help="出力先（例: hybrid_extractor/data/train）")
    parser.add_argument("--docs", type=int, default=100, help="作る文書の数")
    parser.add_argument("--seed", type=int, default=0, help="同じ seed なら同じデータになる。train と val は変える")
    parser.add_argument("--workers", type=int, default=8, help="同時に作る数（CPUのコア数まで）")
    add_variant_args(parser)
    parser.add_argument("--boundary", help="ブロックを切るのに使う区切りの専門家の重み（例: hybrid_extractor/checkpoints/lgbm_s0/boundary.lgb）。"
                                           "無ければルールで切る")
    args = parser.parse_args(argv)
    variant = variant_from_args(args)

    out = Path(args.out)
    (out / "docs").mkdir(parents=True, exist_ok=True)
    (out / "pdfs").mkdir(parents=True, exist_ok=True)
    jobs = [(i, args.seed, ["ja", "en"][i % 2], str(out), variant, args.boundary) for i in range(args.docs)]
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for k, result in enumerate(pool.map(make_doc, jobs), start=1):
            if result is None:
                print(f"{jobs[k - 1][0]:05d}: TeXのコンパイルに失敗したので飛ばす")
            else:
                results.append(result)
            if k % 50 == 0:
                print(f"{k}/{args.docs}")

    total: Counter = Counter()
    for r in results:
        total.update(r["counts"])
    manifest = {"seed": args.seed, "variant": asdict(variant), "boundary": args.boundary, "docs": results, "label_counts": dict(total.most_common())}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(results)}文書を {out} に作った")
    for label, n in total.most_common():
        print(f"  {label:10} {n}")


if __name__ == "__main__":
    main()
