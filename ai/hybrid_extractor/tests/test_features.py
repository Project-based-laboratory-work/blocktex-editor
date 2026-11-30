"""特徴（features.py）と AI の専門家の部品のテスト。torch が無い環境では、torch を使うテストだけ飛ばす"""
import numpy as np
import pytest

from hybrid_extractor.features import (
    BLOCK_FEATURE_NAMES,
    CHAR_FEATURE_NAMES,
    PAIR_FEATURE_NAMES,
    block_char_size,
    block_features,
    char_features,
    doc_info,
    pair_features,
)

CTX = {"width": 595.0, "height": 842.0, "body": 10.0, "two_column": False,
       "margins": {"0": 0.13}, "rights": {"0": 0.87}}


def row(x0, y0, x1, y1, text="本文の行", kind="text", size=10.0, font="Mincho", list_head=False):
    return {"bbox": [x0, y0, x1, y1], "text": text, "size": size, "font": font, "kind": kind,
            "list_head": list_head, "indented": False, "column": 0, "n_chars": len(text)}


def test_pair_features_length_and_meaning():
    first = row(0.13, 0.10, 0.87, 0.112)
    prev = row(0.13, 0.12, 0.87, 0.132, text="文の途中で折り返す")
    nxt = row(0.13, 0.14, 0.5, 0.152, text="続きの行。")
    f = pair_features(first, prev, nxt, CTX)
    assert len(f) == len(PAIR_FEATURE_NAMES)
    named = dict(zip(PAIR_FEATURE_NAMES, f))
    # すき間 = (0.14 - 0.132) × 842 ÷ 10 ≈ 0.67（本文の文字 0.67 個分）
    assert named["gap"] == pytest.approx(0.6736, abs=1e-3)
    assert named["prev_end_sentence"] == 0.0  # 前の行は「す」で終わる（文の途中）
    assert named["group_text"] == 1.0


def test_block_features_length_and_neighbors():
    blocks = [
        {"kind": "figure", "bbox": [0.3, 0.2, 0.7, 0.4]},
        {"kind": "text", "bbox": [0.4, 0.41, 0.6, 0.43], "text": "図1 枠線だけの図", "font_size": 9.0,
         "bold": False, "font": "Mincho", "mono_ratio": 0.0, "math_ratio": 0.0, "n_rows": 1, "first_indent": 0.0,
         "list_head": False},
    ]
    page = {"page": 1, "width": 595.0, "height": 842.0, "blocks": blocks}
    info = doc_info([page])
    f = block_features(blocks, 1, page, info)
    assert len(f) == len(BLOCK_FEATURE_NAMES)
    named = dict(zip(BLOCK_FEATURE_NAMES, f))
    assert named["caption_head"] == 1.0
    assert named["prev_is_figure"] == 1.0  # キャプションは図のすぐ隣にある


def test_char_features_length_and_script_shift():
    # x² の 2 は小さく、ベースラインが上にずれる（負）
    chars = [
        {"c": "x", "font": "CMMI10", "size": 10.0, "bbox": [0.10, 0.100, 0.11, 0.112], "baseline": 0.110, "flags": 2},
        {"c": "2", "font": "CMR7", "size": 7.0, "bbox": [0.11, 0.096, 0.115, 0.105], "baseline": 0.104, "flags": 0},
        {"c": " ", "font": "", "size": 0.0, "bbox": None, "baseline": None, "flags": 0},
    ]
    f = char_features(chars, block_char_size(chars), 595.0, 842.0)
    assert [len(v) for v in f] == [len(CHAR_FEATURE_NAMES)] * 3
    named = [dict(zip(CHAR_FEATURE_NAMES, v)) for v in f]
    assert named[0]["math_font"] == 1.0 and named[1]["small"] == 1.0
    assert named[1]["base_shift"] < 0
    assert named[2]["space"] == 1.0


def test_spans_from_probs():
    pytest.importorskip("torch")
    from hybrid_extractor.ai_experts import spans_from_probs

    chars = [{"c": c, "bbox": None if c in " \n" else (0, 0, 1, 1), "size": 10.0} for c in "a x = y\nz b"]
    probs = np.array([0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0], dtype=float)
    # 前後の空白を外し、改行で切る: "x = y" と "z"
    assert spans_from_probs(chars, probs) == [(2, 7), (8, 9)]
    # 数式の中の空白の確率が低くても、間が空白・演算子だけならつなぐ: "x = y" は1つ
    probs = np.array([0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0], dtype=float)
    assert spans_from_probs(chars, probs) == [(2, 7)]


def test_mlp_learns_a_simple_rule():
    pytest.importorskip("torch")
    from hybrid_extractor.nn import binary_scores, predict_binary, train_binary

    # 「1つ目の特徴が正なら はい」を学べること（学習のループが正しく動くかの確認）
    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, 3)).astype(np.float32)
    y = (x[:, 0] > 0).astype(np.float32)
    model, std, _ = train_binary(x[:400], y[:400], x[400:], y[400:], epochs=40, log=False)
    assert binary_scores(predict_binary(model, std, x[400:]), y[400:])["acc"] >= 0.95


def test_list_layout_counts_bold_start_rows():
    from hybrid_extractor.features import list_layout

    page = {"page": 1, "width": 595.0, "height": 842.0}
    # description の箇条書き: 3行とも太字の語で始まる。「太字の語で始まる段落」: 1行目だけ
    desc = {"kind": "text", "bbox": [0.15, 0.3, 0.8, 0.36], "rows": [[0.15, 1.0, 0.0], [0.15, 1.0, 0.0], [0.15, 1.0, 0.0]]}
    para = {"kind": "text", "bbox": [0.13, 0.4, 0.87, 0.46], "rows": [[0.15, 1.0, 0.0], [0.13, 0.0, 0.0], [0.13, 0.0, 0.0]]}
    body = {"kind": "text", "bbox": [0.13, 0.5, 0.87, 0.6], "rows": [[0.13, 0.0, 0.0]]}
    blocks = [desc, para, body]
    d = dict(zip(["bold_ratio", "hanging", "aligned", "indent", "bold_rows"], list_layout(desc, blocks, page, 10.0)))
    p = dict(zip(["bold_ratio", "hanging", "aligned", "indent", "bold_rows"], list_layout(para, blocks, page, 10.0)))
    assert d["bold_ratio"] == 1.0 and p["bold_ratio"] < 0.5
    assert d["bold_rows"] > p["bold_rows"]
    assert d["indent"] > 0   # 本文の左端（0.13）より右にある
    # 記号の箇条書き: 記号がそろった位置で3行
    marks = {"kind": "text", "bbox": [0.16, 0.6, 0.8, 0.66], "rows": [[0.16, 0.0, 1.0], [0.18, 0.0, 0.0], [0.16, 0.0, 1.0],
                                                                       [0.16, 0.0, 1.0]]}
    assert list_layout(marks, blocks + [marks], page, 10.0)[2] == pytest.approx(np.log1p(3))
    # 行の記録が無い古い記録は 0
    assert list_layout({"kind": "text", "bbox": [0.1, 0.1, 0.2, 0.2]}, blocks, page, 10.0) == [0.0] * 9
    # 行の頭だけ書体が違う行（4つ目の値）: 割合と数。値が3つの古い記録では数えない
    styled = {"kind": "text", "bbox": [0.13, 0.7, 0.8, 0.75], "rows": [[0.13, 0.0, 0.0, 1.0], [0.13, 0.0, 0.0, 1.0]]}
    assert list_layout(styled, blocks, page, 10.0)[5:7] == [1.0, pytest.approx(np.log1p(2))]
    assert list_layout(desc, blocks, page, 10.0)[5:] == [0.0] * 4
    # 頭の語の後に空きがある行（5つ目の値）
    gapped = {"kind": "text", "bbox": [0.13, 0.8, 0.8, 0.85], "rows": [[0.13, 0.0, 0.0, 0.0, 1.0], [0.13, 0.0, 0.0, 0.0, 0.0]]}
    assert list_layout(gapped, blocks, page, 10.0)[7:] == [0.5, pytest.approx(np.log1p(1))]


def test_gapped_start_needs_a_short_head_and_a_wide_gap():
    from hybrid_extractor.features import gapped_start

    def row(*words, gap=5.5, space=0.0, size=11.0):   # 1文字の幅 size。最初の語の後だけ gap、ほかの語の間は space
        chars, x = [], 0.0
        for k, word in enumerate(words):
            for c in word:
                chars.append({"c": c, "bbox": (x, 0.0, x + size, size), "size": size})
                x += size
            x += gap if k == 0 else space
        return chars

    assert gapped_start(row("補足", "費用と図書館を予測した。"))                     # 和文: 見出し語の後に半角の空き
    assert not gapped_start(row("補足", "費用と図書館を予測した。", gap=0.0))         # 空きが無い
    assert not gapped_start(row("表", "の結果から分かる。", gap=2.75))                # 1文字・英字の前後くらいの空き
    assert gapped_start(row("Note.", "The", "map", "reflects", gap=6.0, space=3.5))  # 欧文: 語の間より広い
    assert not gapped_start(row("The", "map", "reflects", "the", gap=3.5, space=3.5))  # 語の間と同じ
    assert not gapped_start(row("pected.", "The", "map", "reflects", gap=6.0, space=3.5))  # 小文字で始まる（文の続き）
    assert not gapped_start(row("費用と図書館を予測した", "。", gap=5.5))              # 頭が行のほとんど


def test_doc_heads_counts_other_blocks_starting_with_a_head():
    from hybrid_extractor.features import doc_heads, doc_info

    def blk(rows):
        return {"kind": "text", "bbox": [0.13, 0.1, 0.8, 0.2], "text": "x", "rows": rows}

    desc = blk([[0.13, 0.0, 0.0, 0.0, 1.0], [0.13, 0.0, 0.0, 0.0, 1.0]])   # 2行とも見出し語で始まる
    one = blk([[0.13, 1.0, 0.0, 0.0, 0.0], [0.13, 0.0, 0.0, 0.0, 0.0]])    # 1行目だけ（太字）
    plain = blk([[0.13, 0.0, 0.0, 0.0, 0.0]])
    marks = blk([[0.13, 0.0, 1.0, 0.0, 1.0], [0.13, 0.0, 1.0, 0.0, 1.0]])  # 記号で始まる行は数えない
    doc = doc_info([{"page": 1, "blocks": [desc, one, plain, marks]}])
    assert (doc["head_blocks"], doc["multi_head_blocks"]) == (2, 1)
    assert doc_heads(plain, doc) == [pytest.approx(np.log1p(2)), pytest.approx(np.log1p(1))]
    assert doc_heads(desc, doc) == [pytest.approx(np.log1p(1)), 0.0]          # 自分は数えない
    assert doc_heads({"kind": "table", "bbox": [0, 0, 1, 1]}, doc) == [pytest.approx(np.log1p(2)), pytest.approx(np.log1p(1))]


def test_styled_start_needs_a_short_head_in_another_font():
    from hybrid_extractor.features import styled_start

    def row(spec):   # [(文字列, 書体, 数式か)]
        return [{"c": c, "font": f, "math_char": m} for text, f, m in spec for c in text]

    assert styled_start(row([("Approach", "LMSans10-Regular", False), ("Themapreflects", "LMRoman10-Regular", False)]))
    assert not styled_start(row([("Themapreflectsthesong", "LMRoman10-Regular", False)]))      # 全部同じ書体
    assert not styled_start(row([("•", "Symbol", False), ("Themapreflects", "LMRoman10-Regular", False)]))   # 1文字（記号）
    assert not styled_start(row([("Approachtothe", "LMSans10-Regular", False), ("map", "LMRoman10-Regular", False)]))  # 行のほとんど
    assert not styled_start(row([("nx", "CMMI10", True), ("isthesizeofthe", "LMRoman10-Regular", False)]))   # 数式で始まる
    # 文中の装飾: 頭は普通の書体、途中から斜体が長い（頭の書体が後ろにも出てくる）
    assert not styled_start(row([("changes", "LMRoman10-Regular", False), ("theseasonas", "LMRoman10-Italic", False),
                                 ("x", "LMRoman10-Regular", False), ("expected", "LMRoman10-Italic", False)]))


def test_level_features_use_rank_in_document():
    from hybrid_extractor.features import LEVEL_FEATURE_NAMES, heading_sizes, level_doc_info, level_features

    def blk(y, size, text, bold=True, rows=1):
        return {"kind": "text", "bbox": [0.13, y, 0.6, y + 0.02], "text": text, "font_size": size, "bold": bold,
                "font": "Gothic" if bold else "Mincho", "n_rows": rows}

    # jsarticle の2段組のような文書: section 13.3pt、subsection は本文と同じ 11.1pt の太字
    body_text = "本文の段落です。" * 10
    blocks = [blk(0.1, 13.3, "課題"), blk(0.13, 11.1, body_text, bold=False, rows=4), blk(0.3, 11.1, "準備"),
              blk(0.33, 11.1, body_text, bold=False, rows=4)]
    page = {"page": 1, "width": 595.0, "height": 842.0, "blocks": blocks}
    info = level_doc_info([page])
    assert heading_sizes([page], info["body"]) == [13.3, 11.1]
    sec = dict(zip(LEVEL_FEATURE_NAMES, level_features(blocks, 0, page, info)))
    sub = dict(zip(LEVEL_FEATURE_NAMES, level_features(blocks, 2, page, info)))
    assert sec["rank_0"] == 1.0 and sub["rank_1"] == 1.0   # 本文の何倍かでは 1.2 と 1.0 だが、順位では1番目と2番目
    assert sub["is_body_size"] == 1.0 and sec["is_body_size"] == 0.0
