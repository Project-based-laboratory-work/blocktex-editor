"""処理速度の比較（ルール / MLP の専門家 / LightGBM の専門家）。

同じ PDF を、ほかの処理が動いていない状態で何回か処理し、1ページあたりの秒数（平均 ± ばらつき）と、
専門家ごとの内わけ（区切り・ラベル・見出しのレベル・それ以外）を出す。最初の1回は読み込み（重み・ライブラリ）のぶんなので数えない。

    python -m hybrid_extractor.speed --dataset evaluation/data/hybrid_fonts --models rule ai:wide_lay ai:lgbm_s0
"""

import argparse
import cProfile
import json
import pstats
import statistics
import time
from pathlib import Path

import pymupdf

from evaluation.models import predict
from hybrid_extractor.generalization import model_spec

# 内わけに出す関数（cProfile の名前）→ 表に出す名前
PARTS = {
    "continues": "区切りの専門家",   # ai_experts.boundary_expert の中の関数（行ごとに呼ばれる）
    "judge": "ラベルの専門家",        # ai_experts.label_experts の中の関数（ブロック×専門家ごとに呼ばれる）
    "heading_levels_ai": "見出しのレベルの専門家",
    "read_math": "数式を読む",
}


def pdfs_of(dataset: Path, n: int) -> list[str]:
    return sorted(str(p) for p in dataset.glob("cases/*/input.pdf"))[:n]


def measure(name: str, pdfs: list[str], repeats: int) -> dict:
    spec = model_spec(name)
    pages = sum(pymupdf.open(p).page_count for p in pdfs)
    predict(spec, pdfs[0])   # 読み込みのぶんを除く
    times = []
    profiler = cProfile.Profile()
    for _ in range(repeats):
        started = time.perf_counter()
        profiler.enable()
        for p in pdfs:
            predict(spec, p)
        profiler.disable()
        times.append((time.perf_counter() - started) / pages)
    stats = pstats.Stats(profiler)
    parts = {label: 0.0 for label in PARTS.values()}
    for (_, _, func), (_, _, _, cumulative, _) in stats.stats.items():
        if func in PARTS:
            parts[PARTS[func]] += cumulative / pages / repeats
    total = statistics.mean(times)
    parts["それ以外（抽出・特徴づくりなど）"] = max(0.0, total - sum(parts.values()))
    return {"sec_per_page": total, "std": statistics.stdev(times) if len(times) > 1 else 0.0, "parts": parts}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="処理速度の比較")
    parser.add_argument("--dataset", default="evaluation/data/hybrid_fonts")
    parser.add_argument("--models", nargs="+", default=["rule", "ai:wide_lay", "ai:lgbm_s0"])
    parser.add_argument("--docs", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", help="結果を JSON で保存する")
    args = parser.parse_args(argv)
    pdfs = pdfs_of(Path(args.dataset), args.docs)
    results = {}
    for name in args.models:
        r = measure(name, pdfs, args.repeats)
        results[name] = r
        parts = "  ".join(f"{k} {v * 1000:.1f}ms" for k, v in r["parts"].items() if v > 0)
        print(f"  {name:16} 1ページ {r['sec_per_page'] * 1000:6.1f}ms ±{r['std'] * 1000:.1f}   内わけ: {parts}", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
