"""
オペレータAIの進め方5: 学習版オペレータ。

画像の特徴量（features.py）から、設定ごとの「点」（小さいほど良い）を予想するモデルを学習し、
予想が一番小さい設定を選ぶ。正確には、点そのものではなく「学習データの単独ベスト（tesseract:up2）との点の差」を
予想させる（実験1。どの設定でも難しい画像・易しい画像の差を、モデルが覚えなくてよくなる）。点は evaluate.py の --weights と同じ
    点 ＝ w × CER（1 で頭打ち）＋（1 − w）×（1 − f1）
で、w は CER の重み。既定の WEIGHT は仮の値（README の「CER と f1 の重み（仮）」。chihiro とはまだ相談していない）。

使い方（ai/ で）:
    python -m operator_ai.train                       # val で交差検証して点数を出し、val 全部で学習したモデルを保存
    python -m operator_ai.train --scores operator_ai/data/train/scores.csv operator_ai/data/train2/scores.csv \
                                --features operator_ai/data/train/features.csv operator_ai/data/train2/features.csv
                                                      # train ＋ train2（約1万1千枚）で学習（実験6。こちらが本命）。val で測るのは
                                                      # python -m operator_ai.evaluate operator_ai.train:choose
    python -m operator_ai.train --model tree          # 決定木（深さ --depth）。木をそのまま書き出すので、ルール版の参考になる
    python -m operator_ai.train --weight 0.9          # CER の重みを変える
    python -m operator_ai.train --sweep               # 重みをいくつか試して、仮の決め方で1つ選ぶ（学習・保存はしない）
      --scores   operator_ai/results/val/scores.csv    （既定）
      --features operator_ai/results/val/features.csv  （既定）
      --save     operator_ai/data/models/train.joblib  （既定。git管理外）
      --out      結果を Markdown で書き出す先

val の点数は「交差検証」で出す: 文書（doc_XXXXXX）ごとに --folds 個に分け、1つを抜いて残りで学習し、
抜いた文書の画像で選ぶ。同じ文書のページ・別バージョンは似ているので、学習と評価に分かれないようにする。
val 全部で学習したモデルを、そのまま val で evaluate にかけてはいけない（答えを見て解いたのと同じになる）。

保存したモデルは、evaluate やルール版と同じ「特徴量の dict → 設定の名前」の関数で使える:
    python -m operator_ai.evaluate operator_ai.train:choose --scores ... --features ...   # 学習に使っていない画像で
"""

import argparse
from dataclasses import replace
from functools import cache
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeRegressor, export_text

from operator_ai.analyze import Case, load, pooled, single_best, team_scores
from operator_ai.evaluate import RESULTS, load_features, md_table, page_score, summary, weighted_rows
from operator_ai.features import FEATURES

MODEL_PATH = Path("operator_ai/data/models/train.joblib")  # ai/ で実行する
SEED = 0
# CER の重み w の仮の値（2026-11-30、natsuko の案。chihiro とはまだ相談していない）。
# 「f1 を単独ベストより下げない」中で、cer_page が一番良い重み。README の「CER と f1 の重み（仮）」。
# 実験4（train の中の交差検証で選んだ。val は見ていない）で 0.92 → 0.9、実験6（train ＋ train2）で 0.94
WEIGHT = 0.94
SWEEP = [1.0, 0.98, 0.96, 0.94, 0.92, 0.9, 0.85, 0.8, 0.75, 0.7]
SWEEP_SEEDS = (0, 1, 2)  # 結果が乱数でぶれるので、何通りかの乱数の平均で比べる


def document(case: str) -> str:
    """doc_000123_p2_v1 → doc_000123（交差検証で同じ文書を同じ組に入れるため）"""
    return case.split("_p")[0]


def to_x(rows: list[dict]) -> np.ndarray:
    return np.array([[float(f[k]) for k in FEATURES] for f in rows])  # True/False は 1/0


def make_model(kind: str, depth: int | None, seed: int = SEED):
    if kind == "tree":
        return DecisionTreeRegressor(max_depth=depth or 4, min_samples_leaf=10, random_state=seed)
    # ExtraTrees: ランダムフォレストの仲間で、分かれ目の値もランダムに決める（実験5・6でランダムフォレストより良かった）
    return ExtraTreesRegressor(n_estimators=300, max_depth=depth, min_samples_leaf=5, n_jobs=-1, random_state=seed)


def targets(cases: list[Case], settings: list[str], w: float) -> tuple[np.ndarray, np.ndarray | None]:
    """y[画像, 設定] = 点 − 単独ベストの点（その画像での差）。w = 1（CER だけ）のときは、評価（誤りの数を足してから割る）に
    合わせて文字数で重みを付ける。どの設定からも同じ数を引くので、予想が一番小さい設定は「差」でも「点」でも同じ意味"""
    base = single_best(cases, settings)
    y = np.array([[page_score(c, s, w) - page_score(c, base, w) for s in settings] for c in cases])
    weight = np.array([c.chars for c in cases], float) if w == 1 else None
    return y, weight


def fit(model, x: np.ndarray, y: np.ndarray, weight: np.ndarray | None):
    return model.fit(x, y, sample_weight=weight)


def cross_val_picks(cases, settings, features, w, kind, depth, folds, seed: int = SEED) -> dict[str, str]:
    """交差検証で、画像ごとに「その画像の文書を見ずに学習したモデル」が選んだ設定"""
    x = to_x([features[c.name] for c in cases])
    y, weight = targets(cases, settings, w)
    groups = [document(c.name) for c in cases]
    picks: dict[str, str] = {}
    for train_idx, test_idx in GroupKFold(n_splits=folds).split(x, y, groups):
        model = fit(make_model(kind, depth, seed), x[train_idx], y[train_idx],
                    None if weight is None else weight[train_idx])
        for i, j in zip(test_idx, model.predict(x[test_idx]).argmin(axis=1)):
            picks[cases[i].name] = settings[j]
    return picks


def load_many(scores: list[Path], features_paths: list[Path]):
    """いくつかの採点表・特徴量をまとめる。どのデータも文書の名前が doc_000000 から始まるので、2つ目からは
    名前の前にフォルダ名を付ける（operator_ai/data/train2/ → train2_doc_000000_p1_v0）"""
    if len(scores) != len(features_paths):
        raise SystemExit("エラー: --scores と --features の数が違います")
    cases, settings, skipped, features = [], None, [], {}
    for k, (sc, fp) in enumerate(zip(scores, features_paths)):
        c, st, sk = load(sc)
        if settings is not None and st != settings:
            raise SystemExit(f"エラー: {sc} の設定がほかと違います")
        settings = st
        prefix = "" if k == 0 else f"{sc.parent.name}_"
        cases += [replace(x, name=prefix + x.name) for x in c]
        skipped += [{**r, "case": prefix + r["case"]} for r in sk]
        features.update({prefix + n: v for n, v in load_features(fp).items()})
    return cases, settings, skipped, features


def names(paths) -> str:
    return "・".join(f"`{p}`" for p in (paths if isinstance(paths, (list, tuple)) else [paths]))


def load_data(scores: Path | list[Path], features_path: Path | list[Path], folds: int):
    as_list = lambda p: list(p) if isinstance(p, (list, tuple)) else [p]
    cases, settings, skipped, features = load_many(as_list(scores), as_list(features_path))
    missing = [c.name for c in cases if c.name not in features]
    if missing:
        raise SystemExit(f"エラー: {features_path} に無い画像があります（{missing[:3]} など {len(missing)} 枚）")
    n_docs = len({document(c.name) for c in cases})
    if n_docs < folds:
        raise SystemExit(f"エラー: 文書が {n_docs} 個しかなく、{folds} 個に分けられません（--folds を減らす）")
    return cases, settings, skipped, features, n_docs


def sweep(scores: Path, features_path: Path, weights: list[float] = SWEEP, kind: str = "forest",
          depth: int | None = None, folds: int = 5, seeds=SWEEP_SEEDS) -> tuple[str, float | None]:
    """重みの仮の決め方: 交差検証で、どの乱数でも f1 が単独ベスト以上になる重みのうち、
    cer_page の平均が一番良いもの（同じなら f1 の平均が高いほう）。返り値は (Markdown, 選んだ重み)"""
    cases, settings, _, features, n_docs = load_data(scores, features_path, folds)
    best = single_best(cases, settings)
    base_cer = pooled(cases, lambda c: best)
    base_f1 = team_scores([c.settings[best] for c in cases])["f1"]
    rows = []
    for w in weights:
        cers, f1s = [], []
        for seed in seeds:
            pick = cross_val_picks(cases, settings, features, w, kind, depth, folds, seed)
            cers.append(pooled(cases, lambda c: pick[c.name]))
            f1s.append(team_scores([c.settings[pick[c.name]] for c in cases])["f1"])
        rows.append({"w": w, "cer": sum(cers) / len(cers), "f1": sum(f1s) / len(f1s), "f1_min": min(f1s),
                     "ok": min(f1s) >= base_f1})
    ok = [r for r in rows if r["ok"]]
    chosen = min(ok, key=lambda r: (round(r["cer"], 4), -r["f1"]))["w"] if ok else None
    out = [
        f"# 学習版の CER の重み w を選ぶ（画像 {len(cases)} 枚・文書 {n_docs} 個、{names(scores)}）",
        "",
        f"モデル: {kind}、文書ごとに {folds} 分割の交差検証、乱数 {len(seeds)} 通り（{', '.join(map(str, seeds))}）の平均。",
        f"条件: どの乱数でも f1 が単独ベスト（`{best}`、cer_page {base_cer:.4f}、f1 {base_f1}）以上。"
        "その中で cer_page の平均が一番良い重みを選ぶ。",
        "",
        md_table([{
            "CER の重み w": r["w"],
            "cer_page（平均）": round(r["cer"], 4),
            "f1（平均）": round(r["f1"], 4),
            "f1（一番低い乱数）": r["f1_min"],
            "条件": "○" if r["ok"] else "×（f1 が下がる）",
            "選んだ": "◀" if r["w"] == chosen else "",
        } for r in rows]),
        "",
        f"選んだ重み: **w = {chosen}**" if chosen is not None else "条件を満たす重みが無い。",
        "",
    ]
    return "\n".join(out), chosen


def train(scores: Path, features_path: Path, w: float = WEIGHT, kind: str = "forest", depth: int | None = None,
          folds: int = 5, save: Path | None = MODEL_PATH) -> str:
    cases, settings, skipped, features, n_docs = load_data(scores, features_path, folds)

    name = f"学習版（{kind}、交差検証）"
    best = single_best(cases, settings)
    picks = {
        f"単独ベスト（{best}）": {c.name: best for c in cases},
        name: cross_val_picks(cases, settings, features, w, kind, depth, folds),
        "オラクル（上限）": {c.name: c.best(settings) for c in cases},
    }
    base = pooled(cases, lambda c: best)
    oracle = pooled(cases, lambda c: c.best(settings))
    out = [
        f"# 学習版オペレータ（画像 {len(cases)} 枚・文書 {n_docs} 個、{names(scores)}）",
        "",
        f"モデル: {kind}（深さ {depth or ('4' if kind == 'tree' else '制限なし')}）、CER の重み w = {w}、"
        f"文書ごとに {folds} 分割の交差検証。",
        "",
        md_table([summary(n, cases, p, base, oracle) for n, p in picks.items()]),
        "",
        "差の埋まり具合 ＝（単独ベスト − オペレータ）÷（単独ベスト − オラクル）。CER（cer_page）で測る。",
        "",
        f"## 点（w = {w}）での比較",
        "",
        md_table(weighted_rows(w, cases, settings, {name: picks[name]})),
        "",
    ]

    # 全部で学習したモデル（学習に使っていない画像で使う用）
    x = to_x([features[c.name] for c in cases])
    y, weight = targets(cases, settings, w)
    model = fit(make_model(kind, depth), x, y, weight)
    if kind == "tree":
        out += [f"## 決定木（全部で学習。葉の値は設定ごとの「{best} との点の差」の予想）", "",
                f"設定の順: {', '.join(settings)}", "",
                "```", export_text(model, feature_names=FEATURES, decimals=3), "```", ""]
    else:
        ranked = sorted(zip(FEATURES, model.feature_importances_), key=lambda t: -t[1])
        out += ["## 特徴量の重要度（全部で学習した ExtraTrees）", "",
                md_table([{"特徴量": k, "重要度": round(v, 3)} for k, v in ranked]), ""]
    if save:
        save.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": model, "settings": settings, "features": FEATURES, "weight": w, "kind": kind}, save)
        out += [f"全部で学習したモデルを `{save}` に保存した。", ""]
    if skipped:
        out += [f"エラーがあった {len({r['case'] for r in skipped})} 枚は外した（`analyze.py` と同じ）。", ""]
    return "\n".join(out)


@cache
def _saved(path: str) -> dict:
    return joblib.load(path)


def choose(f: dict, path: Path = MODEL_PATH) -> str:
    """保存したモデルで、特徴量の dict から設定を選ぶ（evaluate・本番で使う形）"""
    saved = _saved(str(path))
    if saved["features"] != FEATURES:
        raise SystemExit("エラー: 保存したモデルと features.py の特徴量が違います。train で学習し直してください。")
    return saved["settings"][int(saved["model"].predict(to_x([f]))[0].argmin())]


def main(argv: list[str] | None = None) -> str:
    parser = argparse.ArgumentParser(description="学習版オペレータ（進め方5）を学習し、交差検証で評価する")
    parser.add_argument("--scores", type=Path, nargs="+", default=[RESULTS / "scores.csv"],
                        help="採点表（いくつか並べるとまとめて学習する。--features も同じ順で並べる）")
    parser.add_argument("--features", type=Path, nargs="+", default=[RESULTS / "features.csv"])
    parser.add_argument("--model", choices=["forest", "tree"], default="forest")
    parser.add_argument("--depth", type=int, help="木の深さ（tree の既定 4、forest の既定は制限なし）")
    parser.add_argument("--weight", type=float, default=WEIGHT, help=f"CER の重み w（0〜1。f1 の重みは 1 − w。既定 {WEIGHT} は仮）")
    parser.add_argument("--sweep", action="store_true",
                        help=f"重みを {SWEEP} で試し、f1 を単独ベストより下げない中で CER が一番良い重みを選ぶ（学習・保存はしない）")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--save", type=Path, default=MODEL_PATH, help="学習したモデルの保存先")
    parser.add_argument("--no-save", action="store_true", help="モデルを保存しない")
    parser.add_argument("--out", type=Path, help="結果を Markdown で書き出す先（省略すると画面に出すだけ）")
    args = parser.parse_args(argv)
    if not 0 <= args.weight <= 1:
        parser.error("--weight は 0〜1 の数")
    if args.sweep:
        md = sweep(args.scores, args.features, SWEEP, args.model, args.depth, args.folds)[0]
    else:
        md = train(args.scores, args.features, args.weight, args.model, args.depth, args.folds,
                   None if args.no_save else args.save)
    print(md)
    if args.out:
        args.out.write_text(md, encoding="utf-8")
    return md


if __name__ == "__main__":
    main()
