"""精度を上げる手法の比較（区切り・ラベル・見出しのレベルの専門家）。

比べるもの（docs/精度を上げる手法.md の推奨）:
  mlp        今の MLP（種 3つの平均 ± 標準偏差）
  lgbm       勾配ブースティングの決定木（LightGBM。種 3つ）
  mlp+platt / mlp+temp   ラベルの専門家の確率の目盛り合わせ（検証用データで合わせる。Platt: a·z+b、温度: z/T）
  mlp×3 / lgbm×3 / mlp+lgbm   アンサンブル（確率の平均）
学習は wide の材料（data/wide_train・wide_val）。テストは、学習と同じ材料（wide_test）と、見たことのない中身
（alt_text_test・real_text_test。build_dataset --content で作る）。重みは保存しない。

    python -m hybrid_extractor.methods
"""

import json
import statistics
from pathlib import Path

import numpy as np

from hybrid_extractor.nn import predict_binary, train_binary
from hybrid_extractor.train import (
    DATA,
    LABEL_TARGETS,
    LEVELS,
    boundary_examples,
    label_examples,
    level_examples,
    load_docs,
    operator_decide,
)

SEEDS = [0, 1, 2]
TESTS = ["wide_test", "alt_text_test", "real_text_test"]


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-z))


def bce(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def fit_temperature(z: np.ndarray, y: np.ndarray) -> float:
    """検証用データの交差エントロピーが一番小さくなる温度 T（確率 = σ(z / T)）"""
    grid = np.exp(np.linspace(np.log(0.25), np.log(8), 60))
    return float(min(grid, key=lambda t: bce(sigmoid(z / t), y)))


def fit_platt(z: np.ndarray, y: np.ndarray, steps: int = 3000, lr: float = 0.05) -> tuple[float, float]:
    """確率 = σ(a·z + b) の a, b を、検証用データの交差エントロピーで合わせる（Platt scaling。勾配降下）。
    pos_weight で学習した専門家は自信が「はい」の側にずれているので、温度（a だけ）ではなく、ずらす分 b も合わせる"""
    a, b = 1.0, 0.0
    for _ in range(steps):
        p = sigmoid(a * z + b)
        a -= lr * float(((p - y) * z).mean())
        b -= lr * float((p - y).mean())
    return a, b


class Booster:
    """LightGBM の学習結果を、確率を返す形にする（scikit-learn を使わない lgb.train の結果を包む）"""

    def __init__(self, booster):
        self.booster = booster

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        p = self.booster.predict(x, num_iteration=self.booster.best_iteration)
        return np.stack([1 - p, p], axis=1)


def train_lgbm(x: np.ndarray, y: np.ndarray, xv: np.ndarray, yv: np.ndarray, seed: int) -> Booster:
    """勾配ブースティングの決定木（2値）。検証用データの損失が 50 回続けて良くならなければ止める"""
    import lightgbm as lgb

    params = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 31, "bagging_fraction": 0.8, "bagging_freq": 1,
              "feature_fraction": 0.8, "seed": seed, "verbose": -1}
    train_set = lgb.Dataset(x, y)
    booster = lgb.train(params, train_set, num_boost_round=2000, valid_sets=[lgb.Dataset(xv, yv, reference=train_set)],
                        callbacks=[lgb.early_stopping(50, verbose=False)])
    return Booster(booster)


def mean_std(values: list[float]) -> str:
    return f"{statistics.mean(values):.4f}±{statistics.stdev(values) if len(values) > 1 else 0:.4f}"


# ---- 1人の専門家（区切り）・オペレータで選ぶ専門家たち（ラベル・レベル）を、手法ごとに学習して確率を返す ----


def expert_probs(method: str, x, y, xv, yv, tests: dict, seed: int) -> tuple[np.ndarray, dict]:
    """(検証用データの確率, テストごとの確率)"""
    if method == "mlp":
        model, std, _ = train_binary(x, y, xv, yv, seed=seed, log=False)
        return predict_binary(model, std, xv), {k: predict_binary(model, std, t) for k, t in tests.items()}
    model = train_lgbm(x, y, xv, yv, seed)
    return model.predict_proba(xv)[:, 1], {k: model.predict_proba(t)[:, 1] for k, t in tests.items()}


def run() -> dict:
    print("データを読む")
    docs = {s: load_docs(s) for s in ["wide_train", "wide_val", *TESTS]}
    results: dict = {}

    # ---- 区切り ----
    b = {s: boundary_examples(d)[:2] for s, d in docs.items()}
    (x, y), (xv, yv) = b["wide_train"], b["wide_val"]
    probs = {m: [] for m in ("mlp", "lgbm")}
    for m in probs:
        for seed in SEEDS:
            probs[m].append(expert_probs(m, x, y, xv, yv, {t: b[t][0] for t in TESTS}, seed)[1])
    print("\n区切り（正解率）")
    results["boundary"] = {}
    for name, runs in [("mlp", probs["mlp"]), ("lgbm", probs["lgbm"])]:
        row = {t: mean_std([float(((r[t] >= 0.5) == (b[t][1] > 0.5)).mean()) for r in runs]) for t in TESTS}
        results["boundary"][name] = row
        print(f"  {name:12} " + "  ".join(f"{t} {v}" for t, v in row.items()))
    for name, runs in [("mlp×3", probs["mlp"]), ("lgbm×3", probs["lgbm"]), ("mlp+lgbm", probs["mlp"] + probs["lgbm"])]:
        row = {t: f"{float(((np.mean([r[t] for r in runs], axis=0) >= 0.5) == (b[t][1] > 0.5)).mean()):.4f}" for t in TESTS}
        results["boundary"][name] = row
        print(f"  {name:12} " + "  ".join(f"{t} {v}" for t, v in row.items()))

    # ---- ラベル（オペレータ） ----
    lab = {s: label_examples(d) for s, d in docs.items()}
    train, val = lab["wide_train"], lab["wide_val"]
    per = {m: [] for m in ("mlp", "lgbm")}   # 手法 → 種ごとの {"val": {ラベル: 確率}, テスト: {ラベル: 確率}}
    for m in per:
        for seed in SEEDS:
            out = {"val": {}, **{t: {} for t in TESTS}}
            for target in LABEL_TARGETS:
                yy = (train["labels"] == target).astype(np.float32)
                yyv = (val["labels"] == target).astype(np.float32)
                pv, pt = expert_probs(m, train["x"], yy, val["x"], yyv, {t: lab[t]["x"] for t in TESTS}, seed)
                out["val"][target] = pv
                for t in TESTS:
                    out[t][target] = pt[t]
            per[m].append(out)

    def calibrated(run: dict, kind: str) -> dict:
        """ラベルの専門家ごとに、検証用データで目盛りを合わせた確率"""
        out = {t: {} for t in TESTS}
        for target in LABEL_TARGETS:
            zv = logit(run["val"][target])
            yv_ = (val["labels"] == target).astype(np.float32)
            if kind == "temp":
                temp = fit_temperature(zv, yv_)
                f = lambda p, t=temp: sigmoid(logit(p) / t)
            else:
                a, b0 = fit_platt(zv, yv_)
                f = lambda p, a=a, b0=b0: sigmoid(a * logit(p) + b0)
            for t in TESTS:
                out[t][target] = f(run[t][target])
        return out

    def scores(prob_sets: list[dict]) -> dict:
        """種ごとの確率の集まり → テストごとの (全体, 箇条書き, 段落) の正解率"""
        out = {}
        for t in TESTS:
            data = lab[t]
            accs, lists, paras = [], [], []
            for probs_t in prob_sets:
                decided = operator_decide(probs_t[t], data)
                accs.append(float((decided == data["labels"]).mean()))
                lists.append(float((decided[data["labels"] == "list"] == "list").mean()))
                paras.append(float((decided[data["labels"] == "paragraph"] == "paragraph").mean()))
            out[t] = {"acc": mean_std(accs), "list": mean_std(lists), "paragraph": mean_std(paras)}
        return out

    def averaged(runs: list[dict]) -> dict:
        return {t: {target: np.mean([r[t][target] for r in runs], axis=0) for target in LABEL_TARGETS} for t in TESTS}

    variants = {
        "mlp": per["mlp"],
        "lgbm": per["lgbm"],
        "mlp+temp": [calibrated(r, "temp") for r in per["mlp"]],
        "mlp+platt": [calibrated(r, "platt") for r in per["mlp"]],
        "lgbm+platt": [calibrated(r, "platt") for r in per["lgbm"]],
        "mlp×3": [averaged(per["mlp"])],
        "lgbm×3": [averaged(per["lgbm"])],
        "mlp+lgbm": [averaged(per["mlp"] + per["lgbm"])],
    }
    print("\nラベル（オペレータで決めた正解率 / 箇条書き / 段落）")
    results["labels"] = {}
    for name, sets in variants.items():
        row = scores(sets)
        results["labels"][name] = row
        print(f"  {name:12} " + "  ".join(f"{t} {v['acc']} / {v['list']} / {v['paragraph']}" for t, v in row.items()))

    # ---- 見出しのレベル（番号の無い見出し） ----
    lev = {s: level_examples(d) for s, d in docs.items()}
    tr, va = lev["wide_train"], lev["wide_val"]
    print("\n見出しのレベル（番号の無い見出しの正解率）")
    results["levels"] = {"rule": {t: f"{float((lev[t]['rule'] == lev[t]['y']).mean()):.4f}" for t in TESTS}}
    print(f"  {'rule':12} " + "  ".join(f"{t} {v}" for t, v in results["levels"]["rule"].items()))
    level_runs = {m: [] for m in ("mlp", "lgbm")}
    for m in level_runs:
        for seed in SEEDS:
            probs_t = {t: [] for t in TESTS}
            for level in LEVELS:
                _, pt = expert_probs(m, tr["x"], (tr["y"] == level).astype(np.float32), va["x"],
                                     (va["y"] == level).astype(np.float32), {t: lev[t]["x"] for t in TESTS}, seed)
                for t in TESTS:
                    probs_t[t].append(pt[t])
            level_runs[m].append({t: np.stack(v, axis=1) for t, v in probs_t.items()})
    for name, runs in [("mlp", level_runs["mlp"]), ("lgbm", level_runs["lgbm"])]:
        row = {t: mean_std([float((np.array(LEVELS)[r[t].argmax(1)] == lev[t]["y"]).mean()) for r in runs]) for t in TESTS}
        results["levels"][name] = row
        print(f"  {name:12} " + "  ".join(f"{t} {v}" for t, v in row.items()))
    for name, runs in [("mlp×3", level_runs["mlp"]), ("mlp+lgbm", level_runs["mlp"] + level_runs["lgbm"])]:
        row = {t: f"{float((np.array(LEVELS)[np.mean([r[t] for r in runs], axis=0).argmax(1)] == lev[t]['y']).mean()):.4f}"
               for t in TESTS}
        results["levels"][name] = row
        print(f"  {name:12} " + "  ".join(f"{t} {v}" for t, v in row.items()))
    return results


if __name__ == "__main__":
    out = run()
    (DATA / "methods_result.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"保存した: {DATA / 'methods_result.json'}")
