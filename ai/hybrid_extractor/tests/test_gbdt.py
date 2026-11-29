"""LightGBM の専門家（gbdt.py）と、ai_experts の読み分けのテスト。lightgbm が無い環境では飛ばす"""
import numpy as np
import pytest

pytest.importorskip("lightgbm")

from hybrid_extractor.ai_experts import expert_path, label_experts, load_expert, load_expert_many  # noqa: E402
from hybrid_extractor.gbdt import load_gbdt, predict_gbdt, save_gbdt, train_gbdt  # noqa: E402


def test_train_save_and_load_gbdt(tmp_path):
    # 「1つ目の手がかりが正なら はい」を学べること
    rng = np.random.default_rng(0)
    x = rng.normal(size=(800, 4)).astype(np.float32)
    y = (x[:, 0] > 0).astype(np.float32)
    booster = train_gbdt(x[:600], y[:600], x[600:], y[600:], seed=0)
    assert ((predict_gbdt(booster, x[600:]) >= 0.5) == (y[600:] > 0)).mean() >= 0.95

    save_gbdt(tmp_path / "labels" / "list.lgb", booster, {"n_in": 4, "label": "list"})
    loaded, config = load_gbdt(tmp_path / "labels" / "list.lgb")
    assert config["n_in"] == 4 and config["label"] == "list"
    # 拡張子なしの名前からは .lgb を選び、確率の関数として読める
    path = expert_path(tmp_path / "labels" / "list")
    assert path.suffix == ".lgb"
    prob, _ = load_expert(path)
    assert prob([2.0, 0.0, 0.0, 0.0]) > 0.5 > prob([-2.0, 0.0, 0.0, 0.0])
    # .lgb が無ければ .pt を選ぶ
    assert expert_path(tmp_path / "labels" / "code").suffix == ".pt"


def test_batched_judging_matches_one_by_one(tmp_path):
    # まとめて判定（judge_many・precompute）しても、1ブロックずつ judge を呼んだときと同じ答えになること
    from hybrid_extractor.experts import DocInfo
    from hybrid_extractor.operator_rules import precompute

    rng = np.random.default_rng(1)
    x = rng.normal(size=(600, 5)).astype(np.float32)
    for label, col in (("list", 0), ("code", 1)):
        y = (x[:, col] > 0).astype(np.float32)
        save_gbdt(tmp_path / f"{label}.lgb", train_gbdt(x[:500, :4], y[:500], x[500:, :4], y[500:]), {"n_in": 4, "label": label})
    many, _ = load_expert_many(tmp_path / "list.lgb")
    prob, _ = load_expert(tmp_path / "list.lgb")
    assert np.allclose(many(x[:10, :4]), [prob(row) for row in x[:10, :4].tolist()])

    blocks = [object() for _ in range(7)]
    info = DocInfo(10.0, "cmr", {id(b): rng.normal(size=5).tolist() for b in blocks})   # 手がかりは5個、重みは先頭4個を読む
    experts = label_experts(tmp_path)
    fast = precompute(experts, info)
    for slow_e, fast_e in zip(experts, fast):
        assert fast_e.name == slow_e.name
        assert np.allclose([fast_e.judge(b, info) for b in blocks], [slow_e.judge(b, info) for b in blocks])
