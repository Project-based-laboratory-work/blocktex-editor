"""学習した重み（checkpoints/、train.py で作る）を読み込んで、AIの専門家にする。

    boundary_expert() → 区切りの専門家（extract.Continues の形。group_rows に渡す）
    label_experts()   → ラベルの専門家の一覧（experts.Expert の形。オペレータの AI モードが聞く）
    inline_expert()   → 文中の数式の専門家（experts.InlineMathExpert の形）

どれも、学習データと同じ features.py の関数で特徴を作ってから、モデルに通す。
torch が要るので、このファイルは AI を使うときだけ読み込む（ルールだけなら要らない）。
"""

import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from hybrid_extractor.experts import Expert, InlineMathExpert
from hybrid_extractor.extract import Block, Continues, PageContext
from hybrid_extractor.math_reader import include_function_name
from hybrid_extractor.features import (
    block_char_size,
    char_features,
    ctx_record,
    pair_features,
    row_record,
    to_char_records,
)
from hybrid_extractor.nn import MLP, CharTagger, Sequences, load_checkpoint, predict_tagger

CHECKPOINTS = Path(__file__).parent / "checkpoints"
MAX_LEN = 512       # train.py と同じ（文中の数式の専門家が一度に見る文字の数）
THRESHOLD = 0.5
# 文中の数式の専門家が「数式の文字」と言うしきい値。検証用データ（inline_val）で、数式のまとまりの F1 が一番良い値を選んだ
# （0.5: 0.920 / 0.7: 0.936 / 0.9: 0.944。ルール版は 0.932）。学習で「はい」の見逃しを重く数えた（pos_weight）ので、
# 0.5 では手を挙げすぎる（英文の中の1文字を数式と言う）
INLINE_THRESHOLD = 0.9


@lru_cache(maxsize=None)
def load_mlp(path: Path) -> tuple[MLP, object, dict]:
    ckpt = load_checkpoint(path)
    model = MLP(ckpt["config"]["n_in"], ckpt["config"]["hidden"])
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt["std"], ckpt["config"]


def load_expert(path: Path):
    """専門家の重みを読み、(手がかり → 確率 の関数, 情報) を返す。拡張子で形を読み分ける（.pt: MLP、.lgb: LightGBM）"""
    if path.suffix == ".lgb":
        from hybrid_extractor.gbdt import gbdt_prob, load_gbdt

        booster, config = load_gbdt(path)
        return (lambda f, b=booster: gbdt_prob(b, f)), config
    model, std, config = load_mlp(path)
    return (lambda f, m=model, s=std: mlp_prob(m, s, f)), config


def load_expert_many(path: Path):
    """load_expert のまとめて判定する版: (手がかりの並び（ブロックの数 × 手がかり）→ 確率の並び の関数, 情報)"""
    if path.suffix == ".lgb":
        from hybrid_extractor.gbdt import load_gbdt

        booster, config = load_gbdt(path)
        return (lambda x, b=booster: b.predict(np.asarray(x, dtype=np.float64))), config
    model, std, config = load_mlp(path)

    def many(x, m=model, s=std):
        with torch.no_grad():
            return torch.sigmoid(m(torch.tensor(s(np.asarray(x, dtype=np.float32))))).numpy()

    return many, config


def expert_path(base: Path) -> Path:
    """拡張子なしの名前（checkpoints/boundary など）から、ある方の重み（.lgb を優先、無ければ .pt）"""
    lgb = base.with_suffix(".lgb")
    return lgb if lgb.exists() else base.with_suffix(".pt")


def mlp_prob(model: MLP, std, features: list[float]) -> float:
    with torch.no_grad():
        x = torch.tensor(std(np.array([features], dtype=np.float32)))
        return float(torch.sigmoid(model(x))[0])


# ---- 区切りの専門家 ----


def boundary_expert(path: Path = CHECKPOINTS / "boundary.pt") -> Continues:
    """「今のブロック（group）」に、次の行（row）が続く自信を返す関数。
    ブロックの1行目・最後の行・次の行の記録と、ページの記録から特徴を作る（train.boundary_examples と同じ）。
    同じフォルダに boundary.ensemble.json（{"members": ["../hard2/boundary.lgb", ...]}。フォルダからの相対）があれば、
    その重みの自信とも平均する（アンサンブル。FINDINGS.md 4.27）"""
    files = [path]
    extra = path.parent / "boundary.ensemble.json"
    if extra.exists():
        files += [(path.parent / m).resolve() for m in json.loads(extra.read_text(encoding="utf-8"))["members"]]
    parts = []
    for file in files:
        prob, config = load_expert(file)
        parts.append((prob, config.get("n_in")))   # n_in の無い古い重みは全部渡す（[:None] は全部）
    records: dict[int, dict] = {}   # 同じ行の記録は作り直さない（行の id → 記録）
    contexts: dict[int, dict] = {}

    def continues(group: list[dict], gkind: str, row: dict, ctx: PageContext) -> float:
        if id(ctx) not in contexts:
            contexts.clear()
            records.clear()
            contexts[id(ctx)] = ctx_record(ctx)

        def rec(r: dict) -> dict:
            if id(r) not in records:
                records[id(r)] = row_record(r, ctx)
            return records[id(r)]

        # 手がかりは後ろに足していくので、前に学習した重みには、学習したときの数（n_in）だけ先頭から渡す
        features = pair_features(rec(group[0]), rec(group[-1]), rec(row), contexts[id(ctx)])
        return sum(prob(features[:n_in]) for prob, n_in in parts) / len(parts)

    return continues


# ---- ラベルの専門家 ----


def platt(p, a: float, b: float):
    """自信 p の目盛り合わせ sigmoid(a·logit(p) + b)。a=1, b=0 なら p のまま"""
    if a == 1.0 and b == 0.0:
        return p
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return 1 / (1 + np.exp(-(a * np.log(p / (1 - p)) + b)))


def label_experts(directory: Path = CHECKPOINTS / "labels") -> list[Expert]:
    """ラベルごとの専門家。特徴はオペレータが前もって文書全体で作り、DocInfo.features に入れておく
    （前後のブロックや、文書の本文の文字サイズを見るため）。
    directory に ensemble.json（{"members": ["../../hard2/labels", ...]}。directory からの相対）があれば、
    同じラベルの専門家をそのフォルダからも読み、自信を平均する（アンサンブル。FINDINGS.md 4.24）。
    calibration.json（{ラベル: [a, b]}）があれば、平均した自信 p を sigmoid(a·logit(p) + b) に直す（目盛り合わせ。calibrate.py、4.25）"""
    calibration = {}
    if (directory / "calibration.json").exists():
        calibration = json.loads((directory / "calibration.json").read_text(encoding="utf-8"))
    members = [directory]
    if (directory / "ensemble.json").exists():
        extra = json.loads((directory / "ensemble.json").read_text(encoding="utf-8"))["members"]
        members += [(directory / m).resolve() for m in extra]
    experts = []
    names = sorted({p.with_suffix("").name for p in [*directory.glob("*.pt"), *directory.glob("*.lgb")]})
    for name in names:
        parts = []
        for folder in members:
            prob, config = load_expert(expert_path(folder / name))
            many, _ = load_expert_many(expert_path(folder / name))
            parts.append((prob, many, config["n_in"]))
        label = config["label"]
        a, b = calibration.get(label, (1.0, 0.0))

        # 特徴は後ろに足していくので、前に学習した重みには、学習したときの数（n_in）だけ先頭から渡す
        def judge(block: Block, info, parts=parts) -> float:
            features = info.features[id(block)]
            return float(platt(sum(prob(features[:n_in]) for prob, _, n_in in parts) / len(parts), a, b))

        def judge_many(features: list[list[float]], parts=parts) -> list[float]:
            x = np.asarray(features)
            return platt(sum(np.asarray(many(x[:, :n_in])) for _, many, n_in in parts) / len(parts), a, b).tolist()

        experts.append(Expert(f"{label}_ai", label, judge, judge_many))
    return experts


# ---- 文中の数式の専門家 ----


@lru_cache(maxsize=None)
def load_tagger(path: Path) -> tuple[CharTagger, object, dict]:
    model, std, extra = load_tagger_with_extra(path)
    return model, std, extra["vocab"]


@lru_cache(maxsize=None)
def load_tagger_with_extra(path: Path) -> tuple[CharTagger, object, dict]:
    """重みと、保存したそのほかの情報（語彙 vocab、検証用データで選んだしきい値 threshold など）"""
    ckpt = load_checkpoint(path)
    c = ckpt["config"]
    model = CharTagger(c["vocab_size"], c["n_feat"], d_model=c["d_model"], layers=c["layers"], heads=c["heads"],
                       max_len=c["max_len"])
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt["std"], ckpt["extra"]


# 2つの数式のかけらの間にあっても、1つの数式としてつないでよい文字（空白・演算子・かっこ・区切り）
JOIN = re.compile(r"[\s=+\-−×·÷±<>≤≥≠≈≡∼∝/|,.:;()\[\]{}′']")


def spans_from_probs(chars: list[dict], probs: np.ndarray, threshold: float = THRESHOLD,
                     max_gap: int = 1) -> list[tuple[int, int]]:
    """1文字ずつの「数式か」の確率から、数式の範囲を作る。

    1. 確率が threshold 以上の文字が続くところを、数式のかけらにする（改行では切る）
    2. 隣り合う2つのかけらの間が、空白・演算子・かっこ（JOIN）だけで、空白以外が max_gap 文字以下なら、つなぐ。
       数式の中の空白（r = 1 の前後の空白）は確率が低くなりやすく、そのままだと数式が割れるため
    3. 前の関数名（sin・log・lim。ルール版と同じ include_function_name）を入れる
    4. 前後の空白を外し、見える文字が無ければ捨てる"""
    runs: list[list[int]] = []
    k = 0
    while k < len(chars):
        if probs[k] < threshold or chars[k]["c"] == "\n":
            k += 1
            continue
        start = k
        while k < len(chars) and probs[k] >= threshold and chars[k]["c"] != "\n":
            k += 1
        runs.append([start, k])
    merged: list[list[int]] = []
    for run in runs:
        if merged:
            between = chars[merged[-1][1]:run[0]]
            letters = [ch for ch in between if not ch["c"].isspace()]
            same_line = all(ch["c"] != "\n" for ch in between)  # 改行をまたいではつながない
            if same_line and len(letters) <= max_gap and all(JOIN.fullmatch(ch["c"]) for ch in between):
                merged[-1][1] = run[1]
                continue
        merged.append(run)
    spans = []
    for start, end in merged:
        while start < end and chars[start]["c"].isspace():
            start += 1
        while end > start and chars[end - 1]["c"].isspace():
            end -= 1
        if not any(ch["bbox"] is not None and not ch["c"].isspace() for ch in chars[start:end]):
            continue
        size = max(ch["size"] for ch in chars[start:end] if ch["bbox"] is not None)
        spans.append((include_function_name(chars, start, size), end))
    return spans


def inline_expert(path: Path = CHECKPOINTS / "inline_math.pt") -> InlineMathExpert:
    model, std, extra = load_tagger_with_extra(path)
    vocab = extra["vocab"]
    # 蒸留した生徒（train.py distill）は、検証用データで選び直したしきい値を一緒に保存している
    threshold = extra.get("threshold", INLINE_THRESHOLD)

    def pieces(chars: list[dict], width: float, height: float) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """段落の文字を、MAX_LEN 文字ずつの (文字の ID, 手がかり) の並びにする"""
        recs = to_char_records(chars, width, height)
        feats = np.array(char_features(recs, block_char_size(recs), width, height), dtype=np.float32)
        ids = np.array([vocab.get(ch["c"], 1) for ch in chars])
        cut = range(0, len(chars), MAX_LEN)
        return [ids[k:k + MAX_LEN] for k in cut], [feats[k:k + MAX_LEN] for k in cut]

    def find_many(paragraphs: list[tuple[list[dict], float, float]]) -> list[list[tuple[int, int]]]:
        """いくつもの段落を、長さの近い並びどうしで組にして、まとめて計算する
        （組の中は一番長い並びに合わせて埋め草を足すので、長さがばらばらだと無駄な計算が増える。speedups.py）"""
        ids, feats, owner = [], [], []
        for p, (chars, width, height) in enumerate(paragraphs):
            if chars:
                i, f = pieces(chars, width, height)
                ids += i
                feats += f
                owner += [p] * len(i)
        order = sorted(range(len(ids)), key=lambda j: len(ids[j]))
        out = predict_tagger(model, std, Sequences([ids[j] for j in order], [feats[j] for j in order],
                                                   [np.zeros(len(ids[j])) for j in order]))
        probs: list[list[np.ndarray]] = [[] for _ in paragraphs]
        for j, o in sorted(zip(order, out), key=lambda t: t[0]):   # 元の順（段落の中の並びの順）に戻す
            probs[owner[j]].append(o)
        return [spans_from_probs(chars, np.concatenate(probs[p]), threshold) if chars else []
                for p, (chars, _, _) in enumerate(paragraphs)]

    def find(chars: list[dict], width: float, height: float) -> list[tuple[int, int]]:
        return find_many([(chars, width, height)])[0]

    return InlineMathExpert("inline_math_ai", find, find_many)


# ---- 見出しのレベルの専門家 ----


def level_emissions(probs: np.ndarray, fixed: np.ndarray) -> np.ndarray:
    """見出しのレベルの放出の点数（見出しの数 × 3）。番号のある見出し（fixed がその深さ）はそのレベルだけ 0、ほかは
    レベルの専門家の自信を足して 1 にしてからの log"""
    from hybrid_extractor.crf import NEG

    p = np.clip(probs, 1e-6, 1)
    emit = np.log(p / p.sum(axis=1, keepdims=True))
    for k, f in enumerate(fixed):
        if f:
            emit[k] = NEG
            emit[k, f - 1] = 0.0
    return emit


def heading_levels_ai(pages: list, labeled: list[list[tuple[Block, str]]], directory: Path) -> list[int | None]:
    """見出しのレベル（ラベルの並び flat と同じ順）。番号（1.2.3）があればその深さ（必ず当たる）、
    無ければレベルの専門家（レベル1・2・3）の自信。学習（train.py levels）と同じ手がかりを使う。
    directory に transitions.json（train.py level-crf）があれば、文書の見出しの並び全体をビタビで決める
    （「レベル1 の次にレベル3 は来にくい」のような並びのくせも使う）。無ければ見出しごとに一番自信のあるレベル"""
    from hybrid_extractor.crf import viterbi
    from hybrid_extractor.features import SECTION_NUMBER, block_record, level_doc_info, level_features

    models = [load_expert_many(expert_path(directory / f"level{level}"))[0] for level in (1, 2, 3)]
    records = [{"page": p.page, "width": p.width, "height": p.height,
                "blocks": [block_record(b, p.width, p.height) for b in p.blocks]} for p in pages]
    info = level_doc_info(records)
    slots: list[int] = []        # 見出しのブロックの、levels の中の位置
    feats, fixed = [], []
    levels: list[int | None] = []
    for page, rec, items in zip(pages, records, labeled):
        index = {id(b): i for i, b in enumerate(page.blocks)}
        for b, label in items:
            levels.append(None)
            if label != "heading":
                continue
            m = SECTION_NUMBER.match((b.text or "").strip())
            slots.append(len(levels) - 1)
            feats.append(level_features(rec["blocks"], index[id(b)], rec, info))
            fixed.append(min(3, m.group(0).strip().rstrip(".").count(".") + 1) if m else 0)
    if not slots:
        return levels
    probs = np.stack([m(np.array(feats)) for m in models], axis=1)
    emit = level_emissions(probs, np.array(fixed))
    crf_path = directory / "transitions.json"
    if crf_path.exists():
        crf = json.loads(crf_path.read_text(encoding="utf-8"))
        lam = crf["lambda"]
        path = viterbi(emit, lam * np.array(crf["trans"]), lam * np.array(crf["start"]))
    else:
        path = emit.argmax(axis=1).tolist()
    for slot, state in zip(slots, path):
        levels[slot] = state + 1
    return levels
