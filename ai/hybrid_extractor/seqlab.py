"""ラベル・見出しのレベルを「並び」で決める手法と、学習の工夫の比較（FINDINGS.md 4.12）。

比べるもの（ラベル。どれも同じ手がかり 57 個。表・図の領域とタイトル部分は、オペレータと同じく決まったラベルに固定）:
  今の作り
    lgbm_ovr        ラベルごとの LightGBM（1対その他）→ 一番自信のある専門家（0.5 未満なら段落）。今の lgbm_ai と同じ
  見直し役（後処理。今の専門家の自信はそのまま使う）
    +crf_count      CRF の見直し役。遷移の点数は学習データで数える（学習しない）。遷移の強さ λ だけ検証用データで選ぶ
    +crf_learn      CRF の見直し役。自信の log → 放出の点数の重みと、遷移の点数を学習する
    +stack          並びの重ね合わせ: 前後2ブロックずつの専門家の自信も手がかりにした、2段目の LightGBM
  モデルとして（1つのモデルで全部のラベル）
    lgbm_multi      多クラスの LightGBM（ラベルの専門家を1つにまとめる）
    mlp             多クラスの MLP（交差エントロピー。下の工夫の比べる相手）
    mlp_crf         MLP ＋ CRF（遷移もいっしょに学習）
    gru / gru_crf   双方向 GRU（文書の中のブロックの並びを前後から読む）＋ 1つずつ / ＋ CRF
  学習の工夫（mlp に1つずつ足す）
    +ls             ラベル平滑化（正解を 0.9、ほかを少しずつにする）
    +focal          focal loss（当たっている例の損失を小さくして、難しい例に集中する。γ=2）
    +mixup          mixup（2つの例の手がかりと正解を混ぜた例で学習する）
    +cos            コサインの学習率（最初 2 エポックで上げ、あとはなだらかに下げる）
    +swa            SWA（後半のエポックの重みを平均する）
    +rdrop          R-Drop（ドロップアウトを変えて2回予測し、2つの答えが近くなるようにする）
見出しのレベル（番号の無い見出し）: 今の LightGBM（レベルごと）と、それに CRF の見直し役（番号のある見出しは固定）。
速さ: 1文書あたりのミリ秒（手がかりを作った後の部分だけ）。今の専門家の呼び方（1ブロックずつ）と、まとめて呼ぶ場合も比べる。

学習は AI の区切りで切ったブロック（data/wide_ai_train・wide_ai_val）。テストは wide_ai_test・alt_text_ai_test・real_text_ai_test
（build_dataset --boundary で作る）。重みは保存しない。

    python -m hybrid_extractor.seqlab
"""

import argparse
import json
import statistics
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from hybrid_extractor.crf import NEG, ChainCRF, count_transitions, viterbi
from hybrid_extractor.nn import Standardizer, set_seed
from hybrid_extractor.train import (DATA, LABEL_TARGETS, LEVELS, SURE_LABELS, THRESHOLD, label_examples, level_sequences,
                                    load_docs)

SEEDS = [0, 1, 2]
TRAIN, VAL = "wide_ai_train", "wide_ai_val"
TESTS = ["wide_ai_test", "alt_text_ai_test", "real_text_ai_test"]
LGB_PARAMS = {"learning_rate": 0.05, "num_leaves": 31, "bagging_fraction": 0.8, "bagging_freq": 1,
              "feature_fraction": 0.8, "verbose": -1, "num_threads": 4}
EPOCHS, PATIENCE, BATCH_DOCS, HIDDEN = 40, 8, 16, 128


# =====================================================================
# データ: 文書ごとのブロックの並び
# =====================================================================


def sequences(docs: list[dict]) -> dict:
    """label_examples を文書ごとに呼び、どの文書のブロックかの印（doc）を付けてつなぐ"""
    parts = [label_examples([d]) for d in docs]
    parts = [p for p in parts if len(p["labels"])]
    data = {k: np.concatenate([p[k] for p in parts]) for k in ("x", "labels", "rules", "kinds")}
    data["doc"] = np.concatenate([np.full(len(p["labels"]), i) for i, p in enumerate(parts)])
    data["spans"] = [np.flatnonzero(data["doc"] == i) for i in range(len(parts))]
    return data


def fixed_labels(data: dict) -> list[str | None]:
    """オペレータが専門家に聞かずに決めるラベル（表・図の領域はそのまま、タイトル部分はルール）。それ以外は None"""
    return [data["kinds"][k] if data["kinds"][k] in ("table", "figure")
            else data["rules"][k] if data["rules"][k] in SURE_LABELS else None for k in range(len(data["labels"]))]


def allowed_mask(data: dict, states: list[str], with_gold: bool = False) -> np.ndarray:
    """(ブロック数, 状態の数) の「このラベルになってよいか」。固定のブロックはそのラベルだけ、ほかは専門家のいるラベル。
    with_gold: 学習のとき、正解も必ず入れる（入れないと正解の並びの確率が 0 になって学習できない）"""
    index = {s: i for i, s in enumerate(states)}
    mask = np.zeros((len(data["labels"]), len(states)), dtype=bool)
    targets = [index[t] for t in LABEL_TARGETS]
    for k, fixed in enumerate(fixed_labels(data)):
        if fixed is not None:
            mask[k, index[fixed]] = True
        else:
            mask[k, targets] = True
        if with_gold:
            mask[k, index[data["labels"][k]]] = True
    return mask


def scores(pred: np.ndarray, data: dict) -> dict:
    gold = data["labels"]
    out = {"acc": float((pred == gold).mean())}
    for label in ("list", "paragraph", "heading", "code", "caption"):
        sel = gold == label
        if sel.any():
            out[label] = float((pred[sel] == label).mean())
    return out


def mean_std(values: list[float]) -> str:
    return f"{statistics.mean(values):.4f}±{statistics.stdev(values) if len(values) > 1 else 0:.4f}"


# =====================================================================
# 今の作り: ラベルごとの LightGBM（1対その他）
# =====================================================================


def train_lgb(x, y, xv, yv, params: dict, seed: int = 0):
    import lightgbm as lgb

    train_set = lgb.Dataset(x, y)
    return lgb.train({**LGB_PARAMS, **params, "seed": seed}, train_set, num_boost_round=2000,
                     valid_sets=[lgb.Dataset(xv, yv, reference=train_set)],
                     callbacks=[lgb.early_stopping(50, verbose=False)])


def ovr_models(train: dict, val: dict) -> dict:
    return {t: train_lgb(train["x"], (train["labels"] == t).astype(float), val["x"], (val["labels"] == t).astype(float),
                         {"objective": "binary"}) for t in LABEL_TARGETS}


def ovr_probs(models: dict, x: np.ndarray) -> np.ndarray:
    """(ブロック数, LABEL_TARGETS の数) の自信"""
    return np.stack([models[t].predict(x, num_iteration=models[t].best_iteration) for t in LABEL_TARGETS], axis=1)


def out_of_fold(train: dict, val: dict, folds: int = 3) -> np.ndarray:
    """学習用データの自信を、その文書を見ていない専門家で出す（見直し役・2段目の学習用。見た文書だと自信が高すぎる）"""
    probs = np.zeros((len(train["labels"]), len(LABEL_TARGETS)))
    fold_of = train["doc"] % folds
    for f in range(folds):
        part = {k: v[fold_of != f] for k, v in train.items() if isinstance(v, np.ndarray)}
        probs[fold_of == f] = ovr_probs(ovr_models(part, val), train["x"][fold_of == f])
    return probs


def operator_pick(probs: np.ndarray, data: dict) -> np.ndarray:
    """今のオペレータ: 固定のブロックはそのまま、ほかは一番自信のある専門家（0.5 未満なら段落）"""
    out = []
    for k, fixed in enumerate(fixed_labels(data)):
        best = int(probs[k].argmax())
        out.append(fixed if fixed is not None else LABEL_TARGETS[best] if probs[k, best] >= THRESHOLD else "paragraph")
    return np.array(out)


# =====================================================================
# 見直し役
# =====================================================================


def review_emissions(probs: np.ndarray, data: dict, states: list[str]) -> np.ndarray:
    """専門家の自信 → 放出の点数（状態ごと）。自信を足して 1 になるようにしてから log。なってはいけないラベルは NEG"""
    index = {s: i for i, s in enumerate(states)}
    emit = np.full((len(probs), len(states)), NEG)
    p = np.clip(probs, 1e-6, 1)
    p = p / p.sum(axis=1, keepdims=True)
    for j, t in enumerate(LABEL_TARGETS):
        emit[:, index[t]] = np.log(p[:, j])
    emit[~allowed_mask(data, states)] = NEG
    for k, fixed in enumerate(fixed_labels(data)):
        if fixed is not None:   # 固定のブロックは、そのラベルだけ 0（専門家のいない図・タイトルなども）
            emit[k, index[fixed]] = 0.0
    return emit


def decode_all(emit: np.ndarray, data: dict, trans: np.ndarray, start: np.ndarray, states: list[str],
               end: np.ndarray | None = None) -> np.ndarray:
    out = np.empty(len(data["labels"]), dtype=object)
    for span in data["spans"]:
        out[span] = [states[s] for s in viterbi(emit[span], trans, start, end)]
    return out.astype(str)


def gold_sequences(data: dict, states: list[str]) -> list[list[int]]:
    index = {s: i for i, s in enumerate(states)}
    return [[index[label] for label in data["labels"][span]] for span in data["spans"]]


def stack_features(probs: np.ndarray, data: dict, reach: int = 2) -> np.ndarray:
    """自分と、同じ文書の前後 reach ブロックずつの専門家の自信（文書の外は -1）"""
    cols = [probs]
    for d in [*range(-reach, 0), *range(1, reach + 1)]:
        shifted = np.full_like(probs, -1.0)
        for span in data["spans"]:
            src = span + d
            ok = (src >= span[0]) & (src <= span[-1])
            shifted[span[ok]] = probs[src[ok]]
        cols.append(shifted)
    return np.concatenate(cols, axis=1)


# =====================================================================
# モデルとして: 多クラスの MLP / GRU（＋ CRF）
# =====================================================================


class BlockNet(nn.Module):
    """ブロックの並び (B, L, 手がかり) → (B, L, 状態の数) の点数。gru=True なら双方向 GRU で前後のブロックを読む"""

    def __init__(self, n_in: int, k: int, gru: bool = False, crf: bool = False, dropout: float = 0.1):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(n_in, HIDDEN), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(HIDDEN, HIDDEN), nn.ReLU(), nn.Dropout(dropout))
        self.gru = nn.GRU(HIDDEN, HIDDEN // 2, batch_first=True, bidirectional=True) if gru else None
        self.out = nn.Linear(HIDDEN, k)
        self.crf = ChainCRF(k) if crf else None

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        if self.gru is not None:
            packed = nn.utils.rnn.pack_padded_sequence(h, mask.sum(1).cpu(), batch_first=True, enforce_sorted=False)
            h, _ = self.gru(packed)
            h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=x.shape[1])
        return self.out(h)


def batches(data: dict, std: Standardizer, states: list[str], with_gold: bool, order: list[int]):
    """文書を BATCH_DOCS 個ずつ、長さをそろえて (x, tags, mask, allowed) にする"""
    index = {s: i for i, s in enumerate(states)}
    x_all = std(data["x"])
    tags_all = np.array([index[label] for label in data["labels"]])
    allowed_all = allowed_mask(data, states, with_gold=with_gold)
    for b in range(0, len(order), BATCH_DOCS):
        spans = [data["spans"][i] for i in order[b:b + BATCH_DOCS]]
        length = max(len(s) for s in spans)
        x = np.zeros((len(spans), length, x_all.shape[1]), dtype=np.float32)
        tags = np.zeros((len(spans), length), dtype=np.int64)
        mask = np.zeros((len(spans), length), dtype=bool)
        allowed = np.ones((len(spans), length, len(states)), dtype=bool)
        for r, s in enumerate(spans):
            x[r, :len(s)], tags[r, :len(s)], mask[r, :len(s)], allowed[r, :len(s)] = x_all[s], tags_all[s], True, allowed_all[s]
        yield torch.tensor(x), torch.tensor(tags), torch.tensor(mask), torch.tensor(allowed)


def loss_of(model: BlockNet, x, tags, mask, allowed, trick: str) -> torch.Tensor:
    emit = model(x, mask)
    if model.crf is not None:
        return model.crf.nll(emit.masked_fill(~allowed, NEG), tags, mask)
    logits, gold = emit[mask], tags[mask]
    if trick == "ls":
        return F.cross_entropy(logits, gold, label_smoothing=0.1)
    if trick == "focal":
        logp = F.log_softmax(logits, dim=-1).gather(1, gold[:, None]).squeeze(1)
        return (-(1 - logp.exp()) ** 2 * logp).mean()
    if trick == "rdrop":
        logits2 = model(x, mask)[mask]
        ce = (F.cross_entropy(logits, gold) + F.cross_entropy(logits2, gold)) / 2
        p, q = F.log_softmax(logits, -1), F.log_softmax(logits2, -1)
        kl = (F.kl_div(p, q, log_target=True, reduction="batchmean") + F.kl_div(q, p, log_target=True, reduction="batchmean")) / 2
        return ce + 1.0 * kl
    return F.cross_entropy(logits, gold)


def mixup_loss(model: BlockNet, x, tags, mask, k: int, alpha: float = 0.2) -> torch.Tensor:
    """ブロックを1つずつの例として、2つを λ:(1-λ) で混ぜる（手がかりも正解も）。λ はベータ分布から"""
    feats = model.inp[0].weight.new_tensor(x[mask])
    gold = F.one_hot(tags[mask], k).float()
    lam = float(np.random.beta(alpha, alpha))
    perm = torch.randperm(len(feats))
    mixed = lam * feats + (1 - lam) * feats[perm]
    target = lam * gold + (1 - lam) * gold[perm]
    logits = model.out(model.inp(mixed))
    return -(target * F.log_softmax(logits, -1)).sum(-1).mean()


def predict_net(model: BlockNet, data: dict, std: Standardizer, states: list[str]) -> np.ndarray:
    model.eval()
    out = np.empty(len(data["labels"]), dtype=object)
    order = list(range(len(data["spans"])))
    with torch.no_grad():
        for b, (x, _, mask, allowed) in enumerate(batches(data, std, states, False, order)):
            emit = model(x, mask).masked_fill(~allowed, NEG).numpy()
            for r, i in enumerate(order[b * BATCH_DOCS:(b + 1) * BATCH_DOCS]):
                span = data["spans"][i]
                e = emit[r, :len(span)]
                path = model.crf.decode(e) if model.crf is not None else e.argmax(1).tolist()
                out[span] = [states[s] for s in path]
    return out.astype(str)


def train_net(train: dict, val: dict, states: list[str], seed: int, gru: bool = False, crf: bool = False,
              trick: str = "") -> tuple[BlockNet, Standardizer]:
    """検証用データの損失が一番小さいときの重みを残す（SWA だけは最後まで回し、後半の重みの平均を使う）"""
    set_seed(seed)
    std = Standardizer.fit(train["x"])
    model = BlockNet(train["x"].shape[1], len(states), gru=gru, crf=crf)
    lr = 2e-3 if trick == "cos" else 1e-3
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    steps = (len(train["spans"]) + BATCH_DOCS - 1) // BATCH_DOCS
    scheduler = None
    if trick == "cos":
        warm = 2 * steps
        total = EPOCHS * steps
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + np.cos(np.pi * (s - warm) / (total - warm))))
    swa = torch.optim.swa_utils.AveragedModel(model) if trick == "swa" else None
    best, best_loss, waited = None, float("inf"), 0
    for epoch in range(EPOCHS):
        model.train()
        order = np.random.permutation(len(train["spans"])).tolist()
        for x, tags, mask, allowed in batches(train, std, states, True, order):
            optimizer.zero_grad()
            loss = mixup_loss(model, x, tags, mask, len(states)) if trick == "mixup" else loss_of(model, x, tags, mask, allowed, trick)
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
        if swa is not None:
            if epoch >= EPOCHS // 2:
                swa.update_parameters(model)
            continue
        model.eval()
        with torch.no_grad():
            val_loss = float(np.mean([loss_of(model, *b, "").item()
                                      for b in batches(val, std, states, True, list(range(len(val["spans"]))))]))
        if val_loss < best_loss - 1e-4:
            best, best_loss, waited = {k: v.clone() for k, v in model.state_dict().items()}, val_loss, 0
        else:
            waited += 1
            if waited >= PATIENCE:
                break
    if swa is not None:
        return swa.module, std
    model.load_state_dict(best)
    return model, std


class ProbReviewer(nn.Module):
    """学習する CRF の見直し役: 専門家の自信の log（ラベルの数）→ 放出の点数（状態の数）は1層の全結合、遷移は ChainCRF"""

    def __init__(self, k: int):
        super().__init__()
        self.lin = nn.Linear(len(LABEL_TARGETS), k)
        self.crf = ChainCRF(k)


def review_inputs(probs: np.ndarray, data: dict, span) -> torch.Tensor:
    return torch.tensor(np.log(np.clip(probs[span], 1e-6, 1)), dtype=torch.float32)


def train_reviewer(oof: np.ndarray, train: dict, val_probs: np.ndarray, val: dict, states: list[str], seed: int) -> ProbReviewer:
    set_seed(seed)
    index = {s: i for i, s in enumerate(states)}
    model = ProbReviewer(len(states))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    allowed = {"train": allowed_mask(train, states, True), "val": allowed_mask(val, states, True)}

    def doc_loss(probs, data, which, span):
        emit = model.lin(review_inputs(probs, data, span)).masked_fill(~torch.tensor(allowed[which][span]), NEG)
        tags = torch.tensor([index[label] for label in data["labels"][span]])
        return model.crf.nll(emit[None], tags[None], torch.ones(1, len(span), dtype=torch.bool))

    best, best_loss, waited = None, float("inf"), 0
    for _ in range(EPOCHS):
        for i in np.random.permutation(len(train["spans"])):
            optimizer.zero_grad()
            doc_loss(oof, train, "train", train["spans"][i]).backward()
            optimizer.step()
        with torch.no_grad():
            val_loss = float(np.mean([doc_loss(val_probs, val, "val", s).item() for s in val["spans"]]))
        if val_loss < best_loss - 1e-4:
            best, best_loss, waited = {k: v.clone() for k, v in model.state_dict().items()}, val_loss, 0
        else:
            waited += 1
            if waited >= 3:
                break
    model.load_state_dict(best)
    return model


BIASES = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]   # 段落の点数に足す値の候補（検証用データで選ぶ）


def reviewer_decode(model: ProbReviewer, probs: np.ndarray, data: dict, states: list[str], bias: float = 0.0) -> np.ndarray:
    """bias: 段落の放出の点数に足す（段落寄りにする。学習する見直し役は箇条書きと言いすぎるので、それを戻す）"""
    allowed = allowed_mask(data, states)
    para = states.index("paragraph")
    out = np.empty(len(data["labels"]), dtype=object)
    with torch.no_grad():
        for span in data["spans"]:
            emit = model.lin(review_inputs(probs, data, span)).numpy()
            emit[:, para] += bias
            emit[~allowed[span]] = NEG
            out[span] = [states[s] for s in model.crf.decode(emit)]
    return out.astype(str)


# =====================================================================
# 見出しのレベル
# =====================================================================


def level_run(docs: dict, tests: list[str]) -> dict:
    lev = {s: level_sequences(d) for s, d in docs.items()}
    tr, va = lev[TRAIN], lev[VAL]
    free = tr["fixed"] == 0
    models = [train_lgb(tr["x"][free], (tr["y"][free] == level).astype(float), va["x"][va["fixed"] == 0],
                        (va["y"][va["fixed"] == 0] == level).astype(float), {"objective": "binary"}) for level in LEVELS]
    trans, start = count_transitions([list(tr["y"][s] - 1) for s in tr["spans"]], len(LEVELS))

    def decide(data: dict, lam: float | None) -> np.ndarray:
        p = np.stack([m.predict(data["x"], num_iteration=m.best_iteration) for m in models], axis=1)
        p = np.clip(p, 1e-6, 1)
        emit = np.log(p / p.sum(1, keepdims=True))
        for k, f in enumerate(data["fixed"]):
            if f:
                emit[k] = NEG
                emit[k, f - 1] = 0.0
        if lam is None:
            return emit.argmax(1) + 1
        out = np.zeros(len(data["y"]), dtype=int)
        for span in data["spans"]:
            out[span] = np.array(viterbi(emit[span], lam * trans, lam * start)) + 1
        return out

    def acc(data, pred):
        free = data["fixed"] == 0
        return float((pred[free] == data["y"][free]).mean())

    lam = max([0.0, 0.25, 0.5, 1.0, 1.5, 2.0], key=lambda l: acc(va, decide(va, l)))
    result = {"lgbm": {}, f"lgbm+crf(λ={lam})": {}}
    for t in tests:
        result["lgbm"][t] = f"{acc(lev[t], decide(lev[t], None)):.4f}"
        result[f"lgbm+crf(λ={lam})"][t] = f"{acc(lev[t], decide(lev[t], lam)):.4f}"
    return result


# =====================================================================
# まとめて動かす
# =====================================================================


def timed(fn, data: dict) -> tuple[np.ndarray, float]:
    started = time.perf_counter()
    out = fn(data)
    return out, (time.perf_counter() - started) / len(data["spans"]) * 1000


def run(tests: list[str], only: set[str] | None) -> dict:
    print("データを読む", flush=True)
    raw = {s: load_docs(s) for s in [TRAIN, VAL, *tests]}
    data = {s: sequences(d) for s, d in raw.items()}
    train, val = data[TRAIN], data[VAL]
    states = sorted(set(np.concatenate([d["labels"] for d in data.values()]).tolist()) | set(LABEL_TARGETS))
    index = {s: i for i, s in enumerate(states)}
    print(f"  学習 {len(train['labels'])} ブロック・{len(train['spans'])} 文書、状態 {len(states)}: {states}", flush=True)
    results: dict = {"labels": {}, "ms_per_doc": {}}

    def report(name: str, per_seed: list[dict], ms: float):
        row = {t: {k: mean_std([s[t][k] for s in per_seed]) for k in per_seed[0][t]} for t in tests}
        results["labels"][name] = row
        results["ms_per_doc"][name] = round(ms, 3)
        print(f"  {name:22} " + "  ".join(f"{t} {v['acc']} (箇条書き {v['list']})" for t, v in row.items())
              + f"  {ms:.2f}ms/文書", flush=True)

    want = lambda name: only is None or name in only

    # ---- 今の作りと見直し役 ----
    print("\nラベル（正解率。( ) は箇条書きの正解率）", flush=True)
    models = ovr_models(train, val)
    probs = {s: ovr_probs(models, data[s]["x"]) for s in [VAL, *tests]}
    ms_ovr = {}
    for t in tests:
        _, ms_ovr[t] = timed(lambda d: ovr_probs(models, d["x"]), data[t])
    ms_batch = statistics.mean(ms_ovr.values())
    # 今のオペレータは1ブロックずつ・専門家ごとに呼ぶ（gbdt_prob）。その場合の時間
    one = data[tests[0]]
    started = time.perf_counter()
    for span in one["spans"][:40]:
        for k in span:
            for m in models.values():
                m.predict(one["x"][k:k + 1], num_iteration=m.best_iteration)
    ms_rowwise = (time.perf_counter() - started) / 40 * 1000
    results["ms_per_doc"]["lgbm_ovr（1ブロックずつ呼ぶ）"] = round(ms_rowwise, 3)
    report("lgbm_ovr", [{t: scores(operator_pick(probs[t], data[t]), data[t]) for t in tests}], ms_batch)
    print(f"  {'':22} 同じ専門家を1ブロックずつ呼ぶと {ms_rowwise:.2f}ms/文書（今のオペレータの呼び方）", flush=True)

    trans, start = count_transitions(gold_sequences(train, states), len(states))
    emits = {s: review_emissions(probs[s], data[s], states) for s in [VAL, *tests]}
    grid = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5]
    val_acc = {lam: float((decode_all(emits[VAL], val, lam * trans, lam * start, states) == val["labels"]).mean())
               for lam in grid}
    lam = max(grid, key=val_acc.get)
    print(f"  {'':22} 遷移の強さ λ（検証用データの正解率）: " + "  ".join(f"{k} {v:.4f}" for k, v in val_acc.items()))
    per, ms = {}, []
    for t in tests:
        pred, m = timed(lambda d, t=t: decode_all(emits[t], d, lam * trans, lam * start, states), data[t])
        per[t] = scores(pred, data[t])
        ms.append(m)
    report(f"+crf_count(λ={lam})", [per], ms_batch + statistics.mean(ms))

    print("  （学習用データの自信を、見ていない専門家で出す）", flush=True)
    oof = out_of_fold(train, val)
    if want("crf_learn"):
        runs, ms = [], []
        for seed in SEEDS:
            reviewer = train_reviewer(oof, train, probs[VAL], val, states, seed)
            per = {}
            for t in tests:
                pred, m = timed(lambda d, t=t: reviewer_decode(reviewer, probs[t], d, states), data[t])
                per[t] = scores(pred, data[t])
                ms.append(m)
            runs.append(per)
        report("+crf_learn", runs, ms_batch + statistics.mean(ms))
        # 段落寄りにした CRF（段落の点数に b を足す。b は種ごとに検証用データで選ぶ）
        runs, chosen = [], []
        for seed in SEEDS:
            reviewer = train_reviewer(oof, train, probs[VAL], val, states, seed)
            b = max(BIASES, key=lambda g: float((reviewer_decode(reviewer, probs[VAL], val, states, g) == val["labels"]).mean()))
            chosen.append(b)
            runs.append({t: scores(reviewer_decode(reviewer, probs[t], data[t], states, b), data[t]) for t in tests})
        report(f"+crf_learn+段落寄り(b={chosen})", runs, ms_batch + statistics.mean(ms))
    if want("stack"):
        index_t = {t: i for i, t in enumerate(LABEL_TARGETS)}
        xs = stack_features(oof, train)
        xv = stack_features(probs[VAL], val)
        stack = train_lgb(np.concatenate([train["x"], xs], 1), np.array([index_t.get(l, 0) for l in train["labels"]]),
                          np.concatenate([val["x"], xv], 1), np.array([index_t.get(l, 0) for l in val["labels"]]),
                          {"objective": "multiclass", "num_class": len(LABEL_TARGETS)})
        para = LABEL_TARGETS.index("paragraph")

        def stack_pick(d: dict, p_in: np.ndarray, b: float) -> np.ndarray:
            p = np.log(np.clip(stack.predict(np.concatenate([d["x"], stack_features(p_in, d)], 1),
                                             num_iteration=stack.best_iteration), 1e-9, 1))
            p[:, para] += b
            return np.array([f if f is not None else LABEL_TARGETS[int(p[k].argmax())] for k, f in enumerate(fixed_labels(d))])

        per, ms = {}, []
        for t in tests:
            pred, m = timed(lambda d, t=t: stack_pick(d, probs[t], 0.0), data[t])
            per[t] = scores(pred, data[t])
            ms.append(m)
        report("+stack", [per], ms_batch + statistics.mean(ms))
        b = max([-1.0, -0.5, *BIASES], key=lambda g: float((stack_pick(val, probs[VAL], g) == val["labels"]).mean()))
        report(f"+stack+段落寄り(b={b})", [{t: scores(stack_pick(data[t], probs[t], b), data[t]) for t in tests}],
               ms_batch + statistics.mean(ms))

    # ---- モデルとして ----
    if want("lgbm_multi"):
        multi = train_lgb(train["x"], np.array([index[l] for l in train["labels"]]), val["x"],
                          np.array([index[l] for l in val["labels"]]), {"objective": "multiclass", "num_class": len(states)})
        per, ms = {}, []
        for t in tests:
            def go(d):
                p = multi.predict(d["x"], num_iteration=multi.best_iteration)
                p[~allowed_mask(d, states)] = -1
                return np.array(states)[p.argmax(1)]
            pred, m = timed(go, data[t])
            per[t] = scores(pred, data[t])
            ms.append(m)
        report("lgbm_multi", [per], statistics.mean(ms))

    nets = {"mlp": {}, "mlp_crf": {"crf": True}, "gru": {"gru": True}, "gru_crf": {"gru": True, "crf": True},
            "mlp+ls": {"trick": "ls"}, "mlp+focal": {"trick": "focal"}, "mlp+mixup": {"trick": "mixup"},
            "mlp+cos": {"trick": "cos"}, "mlp+swa": {"trick": "swa"}, "mlp+rdrop": {"trick": "rdrop"}}
    for name, kw in nets.items():
        if not want(name):
            continue
        runs, ms = [], []
        for seed in SEEDS:
            model, std = train_net(train, val, states, seed, **kw)
            per = {}
            for t in tests:
                pred, m = timed(lambda d: predict_net(model, d, std, states), data[t])
                per[t] = scores(pred, data[t])
                ms.append(m)
            runs.append(per)
        report(name, runs, statistics.mean(ms))

    # ---- 見出しのレベル ----
    if want("levels"):
        print("\n見出しのレベル（番号の無い見出しの正解率）", flush=True)
        results["levels"] = level_run(raw, tests)
        for name, row in results["levels"].items():
            print(f"  {name:22} " + "  ".join(f"{t} {v}" for t, v in row.items()), flush=True)
    return results


def main(argv: list[str] | None = None) -> None:
    global TRAIN, VAL
    parser = argparse.ArgumentParser(description="並びで決める手法と学習の工夫の比較")
    parser.add_argument("--train", default=TRAIN, help="学習用データの名前（data/ の中）")
    parser.add_argument("--val", default=VAL)
    parser.add_argument("--tests", nargs="+", default=TESTS)
    parser.add_argument("--only", nargs="+", help="この名前の手法だけ（lgbm_ovr と +crf_count はいつも出す）")
    parser.add_argument("--out", default=str(DATA / "seqlab_result.json"))
    args = parser.parse_args(argv)
    torch.set_num_threads(4)
    TRAIN, VAL = args.train, args.val
    out = run(args.tests, set(args.only) if args.only else None)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"保存した: {args.out}")


if __name__ == "__main__":
    main()
