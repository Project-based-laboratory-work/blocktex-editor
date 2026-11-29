"""勾配ブースティングの決定木（LightGBM）の専門家。MLP（nn.py）の代わりに使える。

専門家の手がかりは「数の並び」（表の形のデータ）なので、決定木が向いている。区切り・ラベル・見出しのレベルの専門家で、
MLP より間違いが半分〜3分の1になった（FINDINGS.md 4.9）。手がかりの標準化（そろえる）は要らない。

保存の形: <名前>.lgb（LightGBM のモデルの文字列）と <名前>.lgb.json（n_in・ラベルなどの情報）
"""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

PARAMS = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 31, "bagging_fraction": 0.8, "bagging_freq": 1,
          "feature_fraction": 0.8, "verbose": -1}
MAX_ROUNDS = 2000
EARLY_STOP = 50   # 検証用データの損失が、この回数続けて良くならなければ止める


def train_gbdt(x: np.ndarray, y: np.ndarray, xv: np.ndarray, yv: np.ndarray, seed: int = 0):
    """2値の勾配ブースティング。決定木を1本ずつ、前の木の間違いを直すように足していく"""
    import lightgbm as lgb

    train_set = lgb.Dataset(x, y)
    return lgb.train({**PARAMS, "seed": seed}, train_set, num_boost_round=MAX_ROUNDS,
                     valid_sets=[lgb.Dataset(xv, yv, reference=train_set)],
                     callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])


def predict_gbdt(booster, x: np.ndarray) -> np.ndarray:
    return booster.predict(np.asarray(x, dtype=np.float64), num_iteration=booster.best_iteration)


def save_gbdt(path: Path, booster, config: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(path), num_iteration=booster.best_iteration)
    Path(str(path) + ".json").write_text(json.dumps({**config, "rounds": booster.best_iteration}, ensure_ascii=False),
                                         encoding="utf-8")


@lru_cache(maxsize=None)
def load_gbdt(path: Path):
    """(LightGBM のモデル, 情報)"""
    import lightgbm as lgb

    booster = lgb.Booster(model_file=str(path))
    config = json.loads(Path(str(path) + ".json").read_text(encoding="utf-8"))
    return booster, config


def gbdt_prob(booster, features: list[float]) -> float:
    return float(booster.predict(np.array([features], dtype=np.float64))[0])
