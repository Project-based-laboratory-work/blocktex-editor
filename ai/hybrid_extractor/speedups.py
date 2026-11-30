"""文中の数式の専門家（小さい Transformer。AI モードの時間の半分近く）を、精度を落とさずに速くする手の比較（FINDINGS.md 4.12）。

  いつもの      1段落ずつ、32ビットの小数で計算する（今のオペレータと同じ）
  int8          動的量子化: 全結合の重みを 8ビットの整数にする（torch.ao.quantization.quantize_dynamic）
  門番          数式らしい文字（数式の書体・ギリシャ文字・演算子など）が1つも無い段落は、Transformer に通さない
  まとめて      文書の段落を 32 個ずつまとめて1回で計算する
  1スレッド     計算に使う CPU を1つにする（小さい計算では、スレッドを分ける手間のほうが大きいことがある）
精度は、文中の数式のまとまりの F1（train.span_scores。しきい値は保存したもの）。速さは1段落あたりのミリ秒。
テストは data/inline_test（文中の数式の評価用）。

    python -m hybrid_extractor.speedups
"""

import json
import re
import time

import numpy as np
import torch

from hybrid_extractor.ai_experts import CHECKPOINTS, INLINE_THRESHOLD, load_tagger_with_extra
from hybrid_extractor.features import block_char_size, char_features
from hybrid_extractor.nn import Sequences, predict_tagger
from hybrid_extractor.train import DATA, MAX_LEN, load_docs, span_scores

# 数式らしい文字: 演算子・関係・矢印・集合の記号、ギリシャ文字（数式の書体の文字は math_char で見る）
MATH_SYMBOL = re.compile(r"[=+<>^_±×÷≤≥≠≈∑∏∫√∞∂∇→←↔∈∉⊂⊃∪∩∀∃′|/Α-ω]")


def maybe_math(chars: list[dict]) -> bool:
    """門番: 数式が入っているかもしれない段落か（安い確かめだけ。見逃すと数式を見落とすので、広めに通す）"""
    return any(ch.get("math_char") or MATH_SYMBOL.match(ch["c"]) for ch in chars)


def block_seqs(b: dict, vocab: dict) -> Sequences:
    chars = b["chars"]
    f = np.array(char_features(chars, block_char_size(chars), b["page_width"], b["page_height"]), dtype=np.float32)
    ids = np.array([vocab.get(ch["c"], 1) for ch in chars])
    cut = range(0, len(chars), MAX_LEN)
    return Sequences([ids[k:k + MAX_LEN] for k in cut], [f[k:k + MAX_LEN] for k in cut],
                     [np.zeros(len(ids[k:k + MAX_LEN])) for k in cut])


def run_variant(model, std, vocab, docs, gate: bool, together: bool) -> tuple[list[np.ndarray], float, int]:
    """(段落ごとの確率, 秒, Transformer に通した段落の数)"""
    blocks = [b for d in docs for b in d["blocks"]]
    started = time.perf_counter()
    probs: list[np.ndarray | None] = [None] * len(blocks)
    todo = [k for k, b in enumerate(blocks) if b["chars"] and (not gate or maybe_math(b["chars"]))]
    if together:
        seqs = [block_seqs(blocks[k], vocab) for k in todo]
        ids = [i for s in seqs for i in s.ids]
        feats = [f for s in seqs for f in s.feats]
        # 長さの近い並びを同じ組にする（組の中は一番長い並びに合わせて埋め草を足すので、ばらばらだと無駄な計算が増える）
        order = sorted(range(len(ids)), key=lambda j: len(ids[j]))
        flat = Sequences([ids[j] for j in order], [feats[j] for j in order], [np.zeros(len(ids[j])) for j in order])
        sorted_out = predict_tagger(model, std, flat)
        out = [None] * len(ids)
        for j, o in zip(order, sorted_out):
            out[j] = o
        pos = 0
        for k, s in zip(todo, seqs):
            probs[k] = np.concatenate(out[pos:pos + len(s.ids)])
            pos += len(s.ids)
    else:
        for k in todo:
            probs[k] = np.concatenate(predict_tagger(model, std, block_seqs(blocks[k], vocab)))
    seconds = time.perf_counter() - started
    return [p if p is not None else np.zeros(len(b["chars"])) for p, b in zip(probs, blocks)], seconds, len(todo)


def main() -> None:
    docs = load_docs("inline_test")
    n_blocks = sum(len(d["blocks"]) for d in docs)
    model, std, extra = load_tagger_with_extra(CHECKPOINTS / "inline_math.pt")
    vocab, threshold = extra["vocab"], extra.get("threshold", INLINE_THRESHOLD)
    int8 = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    variants = [
        ("いつもの", model, False, False, None),
        ("int8", int8, False, False, None),
        ("門番", model, True, False, None),
        ("まとめて", model, False, True, None),
        ("1スレッド", model, False, False, 1),
        ("門番+まとめて", model, True, True, None),
        ("門番+まとめて+int8", int8, True, True, None),
    ]
    default_threads = torch.get_num_threads()
    results = {}
    print(f"文中の数式の専門家（inline_test の {n_blocks} 段落、しきい値 {threshold}）")
    for name, m, gate, together, threads in variants:
        torch.set_num_threads(threads or default_threads)
        # 量子化した全結合は、PyTorch の Transformer の近道（fastpath。重みを直接読む）と合わないので、そのときだけ切る
        torch.backends.mha.set_fastpath_enabled(m is not int8)
        run_variant(m, std, vocab, docs[:5], gate, together)   # 1回目の準備のぶんを除く
        times = []
        for _ in range(3):
            probs, seconds, used = run_variant(m, std, vocab, docs, gate, together)
            times.append(seconds)
        span = span_scores(docs, probs, threshold)
        ms = min(times) / n_blocks * 1000
        results[name] = {"span_f1": span["f1"], "ms_per_block": ms, "blocks_run": used}
        print(f"  {name:18} まとまり F1 {span['f1']:.4f}  1段落 {ms:.2f}ms  （Transformer に通した段落 {used}/{n_blocks}）",
              flush=True)
    torch.set_num_threads(default_threads)
    (DATA / "speedups_result.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
