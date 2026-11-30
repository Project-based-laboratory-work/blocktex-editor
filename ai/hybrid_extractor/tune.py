"""LightGBM の専門家の設定を、ランダムに探す（FINDINGS.md 4.19）。

MLP の頃は設定（エポック・層の幅・学習率）がほとんど効かなかった（3 節）が、LightGBM（gbdt.PARAMS）はまだ探していない。
葉の数・学習率・葉の最小の例の数・行と列の抜き取り・L2 の重みを、ランダムに N 通り選び、
  - ラベル: 8人の専門家を学習し、オペレータで決めた正解率（train.operator_decide）
  - 区切り: 正解率
を検証用データで測って、一番良い設定を選ぶ。テストは、選んだ設定と今の設定（gbdt.PARAMS）だけで測る
（テストで選ぶと点数が高めに出る）。重みは保存しない。

    python -m hybrid_extractor.tune --data-prefix wide_styled_ai_ --trials 30
"""

import argparse
import json
import random
import time

import numpy as np

from hybrid_extractor import train as T
from hybrid_extractor.gbdt import PARAMS

SPACE = {
    "num_leaves": [15, 31, 63, 127],
    "learning_rate": [0.02, 0.05, 0.1],
    "min_data_in_leaf": [5, 20, 50, 100],
    "feature_fraction": [0.5, 0.7, 0.8, 1.0],
    "bagging_fraction": [0.6, 0.8, 1.0],
    "lambda_l2": [0.0, 1.0, 10.0],
}


def fit(params: dict, x, y, xv, yv):
    import lightgbm as lgb

    train_set = lgb.Dataset(x, y)
    return lgb.train({**params, "objective": "binary", "verbose": -1, "seed": 0, "num_threads": 8}, train_set,
                     num_boost_round=3000, valid_sets=[lgb.Dataset(xv, yv, reference=train_set)],
                     callbacks=[lgb.early_stopping(50, verbose=False)])


def label_score(params: dict, data: dict, splits: list[str]) -> dict:
    """ラベルの専門家8人を学習し、splits（"val" や テストの名前）ごとのオペレータの正解率"""
    train, val = data["train"], data["val"]
    probs = {s: {} for s in splits}
    for target in T.LABEL_TARGETS:
        model = fit(params, train["x"], (train["labels"] == target).astype(float), val["x"],
                    (val["labels"] == target).astype(float))
        for s in splits:
            probs[s][target] = model.predict(data[s]["x"], num_iteration=model.best_iteration)
    out = {}
    for s in splits:
        decided = T.operator_decide(probs[s], data[s])
        gold = data[s]["labels"]
        out[s] = {"acc": float((decided == gold).mean()),
                  "list": float((decided[gold == "list"] == "list").mean()),
                  "list_precision": float((gold[decided == "list"] == "list").mean()) if (decided == "list").any() else 0.0}
    return out


def boundary_score(params: dict, data: dict, splits: list[str]) -> dict:
    (x, y), (xv, yv) = data["train"], data["val"]
    model = fit(params, x, y, xv, yv)
    return {s: float(((model.predict(data[s][0], num_iteration=model.best_iteration) >= 0.5) == (data[s][1] > 0.5)).mean())
            for s in splits}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="LightGBM の専門家の設定をランダムに探す")
    parser.add_argument("--data-prefix", default="wide_styled_ai_")
    parser.add_argument("--tests", nargs="+", default=["alt_text_styled_ai_test", "real_text_styled_ai_test"],
                        help="テスト（data/ の中の名前。<prefix>test はいつも入る）")
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--out", default=str(T.DATA / "tune_result.json"))
    args = parser.parse_args(argv)
    rng = random.Random(0)
    base = {k: PARAMS[k] for k in ("num_leaves", "learning_rate", "feature_fraction", "bagging_fraction")}
    base |= {"bagging_freq": 1, "min_data_in_leaf": 20, "lambda_l2": 0.0}
    trials = [base] + [{**{k: rng.choice(v) for k, v in SPACE.items()}, "bagging_freq": 1} for _ in range(args.trials)]
    T.SETTINGS["prefix"] = args.data_prefix
    tests = ["test"] + args.tests
    print("データを読む", flush=True)
    docs = {"train": T.load_docs("train"), "val": T.load_docs("val"), "test": T.load_docs("test")}
    T.SETTINGS["prefix"] = ""
    for t in args.tests:
        docs[t] = T.load_docs(t)
    labels = {s: T.label_examples(d) for s, d in docs.items()}
    pairs = {s: T.boundary_examples(d)[:2] for s, d in docs.items()}
    report = {"labels": [], "boundary": []}
    for kind, score, data in (("labels", label_score, labels), ("boundary", boundary_score, pairs)):
        print(f"\n== {kind}（検証用データで選ぶ）", flush=True)
        for k, params in enumerate(trials):
            started = time.perf_counter()
            val = score(params, data, ["val"])["val"]
            v = val["acc"] if kind == "labels" else val
            report[kind].append({"params": params, "val": v})
            print(f"  {'今の設定' if k == 0 else f'試し{k:2d}'}  検証 {v:.4f}  {time.perf_counter() - started:5.1f}秒  {params}", flush=True)
        best = max(report[kind], key=lambda r: r["val"])
        print(f"  一番良い設定: 検証 {best['val']:.4f}（今の設定 {report[kind][0]['val']:.4f}）")
        for name, params in (("今の設定", trials[0]), ("一番良い設定", best["params"])):
            result = score(params, data, tests)
            report[f"{kind}_test_{name}"] = result
            print(f"  テスト {name}: " + "  ".join(f"{t} {r['acc']:.4f}（箇条書き {r['list']:.3f}・適合率 {r['list_precision']:.3f}）"
                                                   if kind == "labels" else f"{t} {r:.4f}" for t, r in result.items()), flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
