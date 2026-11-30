"""学習データの正解のまちがいを探す（Confident Learning。精度を上げる手法.md 6.8、FINDINGS.md 4.22）。

正解は目印（pdf:dest）から自動で作るので、目印とブロックの重なりがずれると、正解のラベルがまちがう。
学習データを5つに分け、ほかの4つで学習したモデル（ラベルごとの LightGBM）で残りの1つを答える（交差検証。自分の答えを覚えていない）。
ラベル j の例で、モデルの j の自信の平均を「j らしさのしきい値」t_j とし、
正解が i なのに、ほかのラベル j の自信が t_j 以上（i より大きい）の例を「正解がまちがっていそうな例」とする（Northcutt ら 2021）。

    python -m hybrid_extractor.label_noise --data-prefix wide_styled2_ai_ --split train --show 40
"""

import argparse
import json
from collections import Counter

import numpy as np

from hybrid_extractor import train as T
from hybrid_extractor.features import block_features, doc_info
from hybrid_extractor.gbdt import PARAMS

FOLDS = 5


def examples(docs: list[dict]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """専門家が決めるブロック（表・図の領域とタイトル部分を除く）の特徴・正解・どこの何か"""
    x, y, where = [], [], []
    for doc in docs:
        info = doc_info(doc["pages"])
        for page in doc["pages"]:
            blocks = page["blocks"]
            for i, b in enumerate(blocks):
                if b["label"] is None or b["kind"] in ("table", "figure") or b["rule_label"] in T.SURE_LABELS:
                    continue
                x.append(block_features(blocks, i, page, info))
                y.append(b["label"])
                where.append(f"{doc['id']} p{page['page']} [{b['label']}] {(b.get('text') or '')[:50]!r}")
    return np.array(x, dtype=np.float32), np.array(y), where


def out_of_fold(x: np.ndarray, y: np.ndarray, names: list[str]) -> np.ndarray:
    import lightgbm as lgb

    yi = np.array([names.index(v) for v in y])
    fold = np.random.default_rng(0).integers(0, FOLDS, len(y))
    probs = np.zeros((len(y), len(names)))
    for f in range(FOLDS):
        tr, te = fold != f, fold == f
        # 多クラスの LightGBM は分けによって大きくずれた（正解率 0.66〜0.997）ので、本物の専門家と同じ「1つずつ（one-vs-rest）」にする
        for k in range(len(names)):
            model = lgb.train({**PARAMS, "objective": "binary", "verbose": -1, "seed": 0, "num_threads": 8},
                              lgb.Dataset(x[tr], (yi[tr] == k).astype(float)), num_boost_round=200)
            probs[te, k] = model.predict(x[te])
        print(f"  分け {f + 1}/{FOLDS}: 正解率 {(probs[te].argmax(1) == yi[te]).mean():.4f}", flush=True)
    return probs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="学習データの正解のまちがいを探す（Confident Learning）")
    parser.add_argument("--data-prefix", default="wide_styled2_ai_")
    parser.add_argument("--split", default="train")
    parser.add_argument("--show", type=int, default=40, help="自信の差の大きい順に出す例の数")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    T.SETTINGS["prefix"] = args.data_prefix
    x, y, where = examples(T.load_docs(args.split))
    names = sorted(set(y))
    print(f"ブロック {len(y)} 個、ラベル {names}", flush=True)
    probs = out_of_fold(x, y, names)
    yi = np.array([names.index(v) for v in y])
    thresholds = np.array([probs[yi == k, k].mean() for k in range(len(names))])
    issues = []
    for n in range(len(y)):
        above = [k for k in range(len(names)) if k != yi[n] and probs[n, k] >= thresholds[k] and probs[n, k] > probs[n, yi[n]]]
        if above:
            k = max(above, key=lambda j: probs[n, j])
            issues.append((probs[n, k] - probs[n, yi[n]], n, names[k]))
    issues.sort(reverse=True)
    pairs = Counter((y[n], said) for _, n, said in issues)
    print(f"\n正解がまちがっていそうな例: {len(issues)} 個（{len(issues) / len(y):.2%}）")
    for (gold, said), c in pairs.most_common():
        print(f"  正解 {gold:9} → モデル {said:9} {c}")
    print(f"\n自信の差の大きい順に {args.show} 個:")
    for margin, n, said in issues[:args.show]:
        print(f"  {margin:.2f} → {said:9} {where[n]}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"pairs": {f"{g}->{s}": c for (g, s), c in pairs.items()},
                       "issues": [{"margin": float(m), "said": s, "where": where[n]} for m, n, s in issues]},
                      f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
