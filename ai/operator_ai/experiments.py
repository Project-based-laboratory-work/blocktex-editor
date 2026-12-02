"""
学習版オペレータ（進め方5）の精度を上げるための実験。いろいろなやり方を、同じものさしで比べる。

使い方（ai/ で）:
    python -m operator_ai.experiments 1     # 実験1（何を予想させるか・どの設定から選ぶか）
      → operator_ai/results/val/analysis/experiments/exp1.md

ものさし（README の「CER と f1 の重み（仮）」）:
  - val で、文書ごとに5分割の交差検証。乱数3通りの平均
  - やり方ごとに、CER の重み w をいくつか試し、どの乱数でも f1 が単独ベスト以上になる w のうち、
    cer_page の平均が一番良いものを、そのやり方の結果とする（やり方ごとに一番良い w で比べる）

ここで良かったやり方だけを train.py に入れる。
"""

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import GroupKFold

from operator_ai.analyze import Case, pooled, single_best, team_scores
from operator_ai.evaluate import RESULTS, md_table, page_score
from operator_ai.features import FEATURES
from operator_ai.train import document, load_data

OUT = RESULTS / "analysis" / "experiments"
DEFAULT = "tesseract:up2"  # val の単独ベスト。「差」はこの設定との差
WEIGHTS = [1.0, 0.98, 0.96, 0.94, 0.92, 0.9, 0.85, 0.8, 0.7]
SEEDS = (0, 1, 2)


@dataclass
class Config:
    name: str
    target: str = "score"  # "score": 点そのもの / "diff": DEFAULT との点の差
    candidates: list[str] | None = None  # 選べる設定（None なら全部）
    features: list[str] = field(default_factory=lambda: list(FEATURES))
    forest: dict = field(default_factory=dict)  # モデルの引数（既定は train.py と同じ）
    model: str = "forest"  # "forest": ランダムフォレスト / "extra": ExtraTrees / "hgb": 勾配ブースティング（設定ごとに1つ）
    margin: float = 0.0  # DEFAULT より「この点だけ良くなる」と予想したときだけ、ほかの設定に替える（慎重さ）
    note: str = ""


def forest(cfg: Config, seed: int):
    if cfg.model == "hgb":
        params = {"learning_rate": 0.05, "max_iter": 300, "min_samples_leaf": 20, **cfg.forest}
        return MultiOutputRegressor(HistGradientBoostingRegressor(random_state=seed, **params), n_jobs=-1)
    params = {"n_estimators": 300, "min_samples_leaf": 5, "n_jobs": -1, **cfg.forest}
    return (ExtraTreesRegressor if cfg.model == "extra" else RandomForestRegressor)(random_state=seed, **params)


def picks(cfg: Config, cases: list[Case], settings: list[str], feats: dict, w: float, seed: int,
          folds: int = 5) -> dict[str, str]:
    cands = cfg.candidates or settings
    x = np.array([[float(feats[c.name][k]) for k in cfg.features] for c in cases])
    y = np.array([[page_score(c, s, w) for s in cands] for c in cases])
    if cfg.target == "diff":
        y = y - np.array([[page_score(c, DEFAULT, w)] for c in cases])
    weight = np.array([c.chars for c in cases], float) if w == 1 else None  # train.py と同じ
    out: dict[str, str] = {}
    groups = [document(c.name) for c in cases]
    for tr, te in GroupKFold(n_splits=folds).split(x, y, groups):
        model = forest(cfg, seed).fit(x[tr], y[tr], sample_weight=None if weight is None else weight[tr])
        pred = model.predict(x[te]).reshape(len(te), -1)
        if cfg.margin:
            d = cands.index(DEFAULT)
            pred = pred - pred[:, [d]]  # DEFAULT との差にそろえる
            pred[:, d] = -cfg.margin  # ほかの設定は、DEFAULT より margin 以上良いと予想したときだけ選ばれる
        for i, j in zip(te, pred.argmin(axis=1)):
            out[cases[i].name] = cands[j]
    return out


def run(cfg: Config, cases, settings, feats, weights=WEIGHTS, seeds=SEEDS) -> dict:
    """そのやり方を、重みごと・乱数ごとに交差検証して、ものさしで一番良い重みの結果を返す"""
    best = single_best(cases, settings)
    base_cer = pooled(cases, lambda c: best)
    base_f1 = team_scores([c.settings[best] for c in cases])["f1"]
    oracle = pooled(cases, lambda c: c.best(settings))
    rows = []
    for w in weights:
        cers, f1s = [], []
        for seed in seeds:
            p = picks(cfg, cases, settings, feats, w, seed)
            cers.append(pooled(cases, lambda c: p[c.name]))
            f1s.append(team_scores([c.settings[p[c.name]] for c in cases])["f1"])
        rows.append({"w": w, "cer": float(np.mean(cers)), "f1": float(np.mean(f1s)), "f1_min": min(f1s),
                     "ok": min(f1s) >= base_f1})
    ok = [r for r in rows if r["ok"]]
    chosen = min(ok, key=lambda r: (round(r["cer"], 4), -r["f1"])) if ok else None
    return {"cfg": cfg, "rows": rows, "chosen": chosen,
            "gap": None if chosen is None else (base_cer - chosen["cer"]) / (base_cer - oracle)}


def report(title: str, intro: list[str], results: list[dict], cases, settings) -> str:
    best = single_best(cases, settings)
    base_cer = pooled(cases, lambda c: best)
    base_f1 = team_scores([c.settings[best] for c in cases])["f1"]
    out = [f"# {title}", "", *intro, "",
           f"基準: 単独ベスト `{best}`（cer_page {base_cer:.4f}、f1 {base_f1}）。"
           f"オラクル cer_page {pooled(cases, lambda c: c.best(settings)):.4f}。"
           "参考: ルール版（chihiro、PR #67）は cer_page 0.1125、f1 0.5794（差の埋まり具合 18%）。",
           "", "## まとめ（やり方ごとに、ものさしで一番良い w）", ""]
    out.append(md_table([{
        "やり方": r["cfg"].name,
        "w": "-" if r["chosen"] is None else r["chosen"]["w"],
        "cer_page": "-" if r["chosen"] is None else round(r["chosen"]["cer"], 4),
        "f1": "-" if r["chosen"] is None else round(r["chosen"]["f1"], 4),
        "差の埋まり具合": "-" if r["gap"] is None else f"{r['gap']:.0%}",
        "メモ": r["cfg"].note,
    } for r in results]))
    out += ["", "w が「-」のものは、どの重みでも f1 が単独ベストを下回った。", "", "## 重みごとの結果", ""]
    for r in results:
        out += [f"### {r['cfg'].name}", "", md_table([{
            "w": x["w"], "cer_page（平均）": round(x["cer"], 4), "f1（平均）": round(x["f1"], 4),
            "f1（一番低い乱数）": x["f1_min"], "条件": "○" if x["ok"] else "×",
        } for x in r["rows"]]), ""]
    return "\n".join(out)


# ---------------------------------------------------------------------------
# 実験
# ---------------------------------------------------------------------------

def exp1(cases, settings, feats) -> str:
    """何を予想させるか（点そのもの / up2 との差）と、どの設定から選ぶか"""
    two = [DEFAULT, "easyocr:up2_lowtext"]
    three = [*two, "tesseract:invert"]
    four = [*three, "tesseract:base"]
    configs = [
        Config("A. 点を予想・10設定から（今の train.py）"),
        Config("B. up2 との差を予想・10設定から", target="diff"),
        Config("C. 点を予想・2設定から", candidates=two, note="up2 / easyocr:up2_lowtext"),
        Config("D. up2 との差を予想・2設定から", target="diff", candidates=two, note="up2 / easyocr:up2_lowtext"),
        Config("E. up2 との差を予想・3設定から", target="diff", candidates=three, note="D ＋ tesseract:invert"),
        Config("F. up2 との差を予想・4設定から", target="diff", candidates=four, note="E ＋ tesseract:base"),
    ]
    results = [run(c, cases, settings, feats) for c in configs]
    return report("実験1：何を予想させるか・どの設定から選ぶか", [
        "- 点を予想：設定ごとの点（w × CER ＋（1 − w）×（1 − f1））そのものを予想し、一番小さい設定を選ぶ",
        f"- up2 との差を予想：「その設定の点 − `{DEFAULT}` の点」を予想する。画像の難しさ（どの設定でも点が悪い）を引いて、"
        "設定どうしの違いだけを覚えさせる",
        "- 2設定：分析で、`tesseract:up2` と `easyocr:up2_lowtext` の2択だけで伸ばせる余地の70%に届いたため",
    ], results, cases, settings)


OLD_FEATURES = FEATURES[: FEATURES.index("center_gap") + 1]  # 実験2より前の12個
NEW_FEATURES = FEATURES[len(OLD_FEATURES):]


def exp2(cases, settings, feats) -> str:
    """特徴量を足す（features.py に 2026-11-30 に足した8個）"""
    two = [DEFAULT, "easyocr:up2_lowtext"]
    three = [*two, "tesseract:invert"]
    configs = [
        Config("B. 差・10設定・前の12個", target="diff", features=OLD_FEATURES, note="実験1の B"),
        Config("B+. 差・10設定・20個", target="diff"),
        Config("D. 差・2設定・前の12個", target="diff", candidates=two, features=OLD_FEATURES, note="実験1の D"),
        Config("D+. 差・2設定・20個", target="diff", candidates=two),
        Config("E+. 差・3設定・20個", target="diff", candidates=three),
    ]
    results = [run(c, cases, settings, feats) for c in configs]
    # 足した特徴量が使われているか（B+ を val 全部で学習したときの重要度）
    cfg = configs[1]
    x = np.array([[float(feats[c.name][k]) for k in cfg.features] for c in cases])
    y = np.array([[page_score(c, s, 0.94) - page_score(c, DEFAULT, 0.94) for s in settings] for c in cases])
    imp = forest(cfg, 0).fit(x, y).feature_importances_
    ranked = sorted(zip(cfg.features, imp), key=lambda t: -t[1])
    md = report("実験2：特徴量を足す", [
        "features.py に、Tesseract が崩れる画像（縮小・灰色の地・暗い帯など）の手がかりになりそうな8個を足した:",
        "`contrast`（文字と地の明るさの差）、`bg_noise`（地のざらつき）、`band_brightness`（ビューアの帯の明るさ）、"
        "`sharpness`（文字のくっきりさ）、`stroke_width`（線の太さ）、`char_height_iqr`（文字の高さのばらつき）、"
        "`line_gap_rel`（行のすき間 ÷ 文字の高さ）、`saturation`（色の鮮やかさ）",
    ], results, cases, settings)
    return md + "\n".join(["", "## 特徴量の重要度（B+ を val 全部で学習、w = 0.94）", "",
                           md_table([{"特徴量": k, "重要度": round(v, 3), "足したもの": "○" if k in NEW_FEATURES else ""}
                                     for k, v in ranked]), ""])


def exp3(cases, settings, feats) -> str:
    """モデルの細かい設定（葉の最低枚数・1回に見る特徴量の数）と、替えるときの慎重さ（margin）"""
    configs = [Config("B+（実験2。葉5・全部の特徴量）", target="diff")]
    configs += [Config(f"葉 {n}", target="diff", forest={"min_samples_leaf": n}) for n in (1, 10, 20, 40)]
    configs += [Config(f"特徴量 {m}", target="diff", forest={"max_features": m}) for m in ("sqrt", 0.5)]
    configs += [Config(f"margin {m}", target="diff", margin=m, note="予想で up2 より m 以上良いときだけ替える")
                for m in (0.005, 0.01, 0.02)]
    results = [run(c, cases, settings, feats) for c in configs]
    return report("実験3：モデルの細かい設定と、替えるときの慎重さ", [
        "どれも実験2の B+（up2 との差を予想・10設定・20個の特徴量）から1か所だけ変えたもの。",
        "- 葉の最低枚数（`min_samples_leaf`）：大きいほど、少ない画像だけに当てはまる細かいルールを作らない",
        "- 特徴量の数（`max_features`）：木を作るとき、分かれ目ごとに見る特徴量の数。少ないほど木どうしが似なくなる",
        "- margin：予想で up2 より m 以上良くなるときだけ、ほかの設定に替える。予想の小さな差で替えて外すのを減らす",
    ], results, cases, settings)


TRAIN = Path("operator_ai/data/train")  # train（seed 0、2000文書）の採点表・特徴量。git 管理外
EXP4_WEIGHTS = [1.0, 0.96, 0.94, 0.92, 0.9, 0.85, 0.8]


def fit_predict(cfg: Config, train_cases, train_feats, test_cases, test_feats, w: float, seed: int) -> dict[str, str]:
    """train の画像全部で学習し、別の画像（val）で選ぶ"""
    cands = cfg.candidates or list(train_cases[0].settings)
    x = np.array([[float(train_feats[c.name][k]) for k in cfg.features] for c in train_cases])
    y = np.array([[page_score(c, s, w) for s in cands] for c in train_cases])
    if cfg.target == "diff":
        y = y - np.array([[page_score(c, DEFAULT, w)] for c in train_cases])
    weight = np.array([c.chars for c in train_cases], float) if w == 1 else None
    model = forest(cfg, seed).fit(x, y, sample_weight=weight)
    xt = np.array([[float(test_feats[c.name][k]) for k in cfg.features] for c in test_cases])
    pred = model.predict(xt).reshape(len(test_cases), -1)
    return {c.name: cands[j] for c, j in zip(test_cases, pred.argmin(axis=1))}


def holdout(cfg, train_cases, train_feats, val_cases, val_feats, settings, weights=EXP4_WEIGHTS, seeds=SEEDS) -> dict:
    """重みは train の中の交差検証だけで選び（val を見ない）、その重みで train 全部で学習して val で測る"""
    chosen = run(cfg, train_cases, settings, train_feats, weights=weights, seeds=(0,))["chosen"]
    w = chosen["w"] if chosen else 1.0
    best = single_best(val_cases, settings)
    base_cer = pooled(val_cases, lambda c: best)
    base_f1 = team_scores([c.settings[best] for c in val_cases])["f1"]
    oracle = pooled(val_cases, lambda c: c.best(settings))
    cers, f1s = [], []
    for seed in seeds:
        p = fit_predict(cfg, train_cases, train_feats, val_cases, val_feats, w, seed)
        cers.append(pooled(val_cases, lambda c: p[c.name]))
        f1s.append(team_scores([c.settings[p[c.name]] for c in val_cases])["f1"])
    cer = float(np.mean(cers))
    return {"cfg": cfg, "w": w, "w_found": chosen is not None, "cer": cer, "f1": float(np.mean(f1s)),
            "f1_min": min(f1s), "ok": min(f1s) >= base_f1, "gap": (base_cer - cer) / (base_cer - oracle)}


def load_train(settings, folder: Path = TRAIN):
    from operator_ai.analyze import load
    from operator_ai.evaluate import load_features

    train_cases, train_settings, _ = load(folder / "scores.csv")
    train_feats = load_features(folder / "features.csv")
    if train_settings != settings:
        raise SystemExit(f"エラー: train と val で設定が違う（{train_settings} と {settings}）")
    return train_cases, train_feats


def holdout_table(results) -> str:
    return md_table([{
        "やり方": r["cfg"].name, "w（train で選んだ）": r["w"] if r["w_found"] else "1.0（条件を満たす w なし）",
        "cer_page": round(r["cer"], 4), "f1": round(r["f1"], 4), "f1（一番低い乱数）": r["f1_min"],
        "f1 ≥ 単独ベスト": "○" if r["ok"] else "×", "差の埋まり具合": f"{r['gap']:.0%}",
    } for r in results])


def exp4(val_cases, settings, val_feats) -> str:
    """学習データを増やす: train（約5600枚）で学習し、val（850枚）で測る"""
    train_cases, train_feats = load_train(settings)
    configs = [
        Config("B+（実験2。葉5）", target="diff"),
        Config("葉 1（実験3で一番）", target="diff", forest={"min_samples_leaf": 1}),
        Config("特徴量 sqrt（実験3で f1 が一番）", target="diff", forest={"max_features": "sqrt"}),
        Config("A. 点を予想・前の12個（最初の train.py）", features=OLD_FEATURES),
    ]
    results = [holdout(c, train_cases, train_feats, val_cases, val_feats, settings) for c in configs]

    # 学習データの量を変える（文書の数で切る。いちばん良かったやり方で）
    top = min((r for r in results if r["ok"]), key=lambda r: r["cer"], default=results[0])
    docs = sorted({document(c.name) for c in train_cases})
    curve = []
    for frac in (0.15, 0.3, 0.6, 1.0):
        keep = set(docs[: max(5, int(len(docs) * frac))])
        sub = [c for c in train_cases if document(c.name) in keep]
        r = holdout(top["cfg"], sub, train_feats, val_cases, val_feats, settings)
        curve.append({"train の文書": len(keep), "train の画像": len(sub), "w": r["w"],
                      "cer_page": round(r["cer"], 4), "f1": round(r["f1"], 4), "f1 ≥ 単独ベスト": "○" if r["ok"] else "×",
                      "差の埋まり具合": f"{r['gap']:.0%}"})

    best = single_best(val_cases, settings)
    out = [
        "# 実験4：学習データを増やす（train で学習し、val で測る）", "",
        f"- 学習：train（`{TRAIN}`、seed 0、画像 {len(train_cases)} 枚・文書 {len(docs)} 個）。"
        "val とは別の文書。EasyOCR の5設定は IS計算サーバの GPU で読んだ（val は CPU で読んだ）",
        "- 重み w は、train の中の交差検証（文書ごとに5分割、乱数1通り）で、f1 が train の単独ベスト以上になる中で"
        " cer_page が一番良いものを選んだ。**val は重みを選ぶのにも使っていない**",
        "- その w で train 全部で学習し、val の850枚で選んで測った（乱数3通りの平均）",
        "",
        f"基準（val）: 単独ベスト `{best}`（cer_page {pooled(val_cases, lambda c: best):.4f}、"
        f"f1 {team_scores([c.settings[best] for c in val_cases])['f1']}）。"
        f"オラクル cer_page {pooled(val_cases, lambda c: c.best(settings)):.4f}。"
        "参考: ルール版（chihiro、PR #67）は cer_page 0.1125、f1 0.5794（18%）。",
        "", "## やり方ごとの結果（val）", "",
        holdout_table(results),
        "", f"## 学習データの量を変える（{top['cfg'].name}）", "", md_table(curve), "",
    ]
    return "\n".join(out)


def exp5(val_cases, settings, val_feats) -> str:
    """モデルの種類を変える（train で学習し、val で測る。実験4と同じ測り方）"""
    train_cases, train_feats = load_train(settings)
    sqrt = {"max_features": "sqrt"}
    configs = [
        Config("ランダムフォレスト・sqrt（今の train.py）", target="diff", forest=sqrt),
        Config("ランダムフォレスト・sqrt・木1000本", target="diff", forest={**sqrt, "n_estimators": 1000}),
        Config("ExtraTrees・sqrt", target="diff", model="extra", forest=sqrt),
        Config("ExtraTrees・全部の特徴量", target="diff", model="extra"),
        Config("勾配ブースティング（設定ごとに1つ）", target="diff", model="hgb"),
        Config("勾配ブースティング・ゆっくり（学習率 0.02、600回）", target="diff", model="hgb",
               forest={"learning_rate": 0.02, "max_iter": 600}),
    ]
    results = [holdout(c, train_cases, train_feats, val_cases, val_feats, settings) for c in configs]
    best = single_best(val_cases, settings)
    return "\n".join([
        "# 実験5：モデルの種類を変える（train で学習し、val で測る）", "",
        "- 測り方は実験4と同じ（重み w は train の中の交差検証で選び、train 全部で学習して val の850枚で測る。乱数3通りの平均）",
        "- どれも「up2 との差」を予想・特徴量20個",
        "- ExtraTrees：ランダムフォレストの仲間。分かれ目の値もランダムに決めるので、木どうしがもっと似なくなる",
        "- 勾配ブースティング（HistGradientBoosting）：前の木の間違いを次の木で直していくやり方。設定ごとに1つずつ作る",
        "",
        f"基準（val）: 単独ベスト `{best}`（cer_page {pooled(val_cases, lambda c: best):.4f}、"
        f"f1 {team_scores([c.settings[best] for c in val_cases])['f1']}）。"
        f"オラクル cer_page {pooled(val_cases, lambda c: c.best(settings)):.4f}。",
        "", holdout_table(results), "",
    ])


TRAIN2 = Path("operator_ai/data/train2")  # 追加の train（seed 3、2000文書）。git 管理外


def load_trains(settings, folders=(TRAIN, TRAIN2)):
    """いくつかの train をまとめる。どのデータも文書の名前が doc_000000 から始まるので、2つ目からは
    名前の前にフォルダ名を付ける（train2_doc_000000_p1_v0。document() は train2_doc_000000 になる）"""
    from dataclasses import replace

    cases, feats = [], {}
    for k, folder in enumerate(folders):
        c, f = load_train(settings, folder)
        prefix = "" if k == 0 else f"{folder.name}_"
        cases += [replace(x, name=prefix + x.name) for x in c]
        feats.update({prefix + name: v for name, v in f.items()})
    return cases, feats


def exp6(val_cases, settings, val_feats) -> str:
    """学習データをさらに増やす: train（seed 0）＋ train2（seed 3）で学習し、val で測る"""
    train_cases, train_feats = load_trains(settings)
    sqrt = {"max_features": "sqrt"}
    configs = [
        Config("ランダムフォレスト・sqrt", target="diff", forest=sqrt),
        Config("ExtraTrees・全部の特徴量（実験5で一番）", target="diff", model="extra"),
        Config("ExtraTrees・全部・葉 2", target="diff", model="extra", forest={"min_samples_leaf": 2}),
        Config("ExtraTrees・全部・葉 10", target="diff", model="extra", forest={"min_samples_leaf": 10}),
    ]
    results = [holdout(c, train_cases, train_feats, val_cases, val_feats, settings) for c in configs]

    # 学習データの量を変える（2つの train の文書を混ぜてから切る）
    top = min((r for r in results if r["ok"]), key=lambda r: r["cer"], default=results[0])
    docs = sorted({document(c.name) for c in train_cases})
    np.random.default_rng(0).shuffle(docs)
    curve = []
    for n in (500, 1000, 2000, 3000, len(docs)):
        keep = set(docs[:n])
        sub = [c for c in train_cases if document(c.name) in keep]
        r = holdout(top["cfg"], sub, train_feats, val_cases, val_feats, settings)
        curve.append({"train の文書": len(keep), "train の画像": len(sub), "w": r["w"],
                      "cer_page": round(r["cer"], 4), "f1": round(r["f1"], 4), "f1 ≥ 単独ベスト": "○" if r["ok"] else "×",
                      "差の埋まり具合": f"{r['gap']:.0%}"})
    best = single_best(val_cases, settings)
    return "\n".join([
        "# 実験6：学習データをさらに増やす（train ＋ train2 で学習し、val で測る）", "",
        f"- 学習：train（seed 0、2000文書）＋ train2（seed 3、2000文書）、画像 {len(train_cases)} 枚・文書 {len(docs)} 個。"
        "val（seed 1）・test（seed 2）とは別の文書",
        "- 測り方は実験4・5と同じ（重み w は train の中の交差検証で選び、train 全部で学習して val の850枚で測る。乱数3通りの平均）",
        "",
        f"基準（val）: 単独ベスト `{best}`（cer_page {pooled(val_cases, lambda c: best):.4f}、"
        f"f1 {team_scores([c.settings[best] for c in val_cases])['f1']}）。"
        f"オラクル cer_page {pooled(val_cases, lambda c: c.best(settings)):.4f}。",
        "", "## やり方ごとの結果（val）", "", holdout_table(results), "",
        f"## 学習データの量を変える（{top['cfg'].name}。2つの train の文書を混ぜて切る）", "", md_table(curve), "",
    ])


TRAIN3 = Path("operator_ai/data/train3")  # 追加の train（seed 4、4000文書）。git 管理外


def exp7(val_cases, settings, val_feats) -> str:
    """学習データをもう一度増やす: train ＋ train2 ＋ train3（8000文書）で学習し、val で測る"""
    train_cases, train_feats = load_trains(settings, (TRAIN, TRAIN2, TRAIN3))
    configs = [
        Config("ExtraTrees・葉5（今の train.py）", target="diff", model="extra"),
        Config("ExtraTrees・葉2", target="diff", model="extra", forest={"min_samples_leaf": 2}),
        Config("ExtraTrees・葉5・木600本", target="diff", model="extra", forest={"n_estimators": 600}),
    ]
    results = [holdout(c, train_cases, train_feats, val_cases, val_feats, settings) for c in configs]
    docs = sorted({document(c.name) for c in train_cases})
    np.random.default_rng(0).shuffle(docs)
    curve = []
    for n in (1000, 2000, 4000, 6000, len(docs)):
        keep = set(docs[:n])
        sub = [c for c in train_cases if document(c.name) in keep]
        r = holdout(configs[0], sub, train_feats, val_cases, val_feats, settings)
        curve.append({"train の文書": len(keep), "train の画像": len(sub), "w": r["w"],
                      "cer_page": round(r["cer"], 4), "f1": round(r["f1"], 4), "f1 ≥ 単独ベスト": "○" if r["ok"] else "×",
                      "差の埋まり具合": f"{r['gap']:.0%}"})
    best = single_best(val_cases, settings)
    return "\n".join([
        "# 実験7：学習データをもう一度増やす（train ＋ train2 ＋ train3 で学習し、val で測る）", "",
        f"- 学習：train（seed 0、2000文書）＋ train2（seed 3、2000文書）＋ train3（seed 4、4000文書）、"
        f"画像 {len(train_cases)} 枚・文書 {len(docs)} 個。val（seed 1）・test（seed 2）とは別の文書",
        "- 測り方は実験4〜6と同じ（重み w は train の中の交差検証で選び、train 全部で学習して val の850枚で測る。乱数3通りの平均）",
        "",
        f"基準（val）: 単独ベスト `{best}`（cer_page {pooled(val_cases, lambda c: best):.4f}、"
        f"f1 {team_scores([c.settings[best] for c in val_cases])['f1']}）。"
        f"オラクル cer_page {pooled(val_cases, lambda c: c.best(settings)):.4f}。",
        "", "## やり方ごとの結果（val）", "", holdout_table(results), "",
        f"## 学習データの量を変える（{configs[0].name}。3つの train の文書を混ぜて切る）", "", md_table(curve), "",
    ])


EXPERIMENTS = {"1": exp1, "2": exp2, "3": exp3, "4": exp4, "5": exp5, "6": exp6, "7": exp7}


def main(argv: list[str] | None = None) -> str:
    parser = argparse.ArgumentParser(description="学習版オペレータの実験")
    parser.add_argument("experiment", choices=list(EXPERIMENTS))
    parser.add_argument("--scores", type=Path, default=RESULTS / "scores.csv")
    parser.add_argument("--features", type=Path, default=RESULTS / "features.csv")
    args = parser.parse_args(argv)
    cases, settings, _, feats, _ = load_data(args.scores, args.features, 5)
    md = EXPERIMENTS[args.experiment](cases, settings, feats)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"exp{args.experiment}.md"
    path.write_text(md, encoding="utf-8")
    print(md)
    print(f"\n{path} に書きました")
    return md


if __name__ == "__main__":
    main()
