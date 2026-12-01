"""見た目の制限（doc_gen.Variant）と中身の材料のパック（content.py）のテスト。コンパイルはしない"""
import argparse
import random
import re

import pytest

from hybrid_extractor.content import ALT, DEFAULT, aozora_sentences, build_formulas, gutenberg_sentences
from hybrid_extractor.doc_gen import Variant, add_variant_args, pick, random_document, use_variant, variant_from_args


def test_default_variant_keeps_the_same_documents():
    # 何も指定しなければ、今までと同じ文書（Variant() を渡しても渡さなくても同じ）
    for seed in range(5):
        a = random_document(random.Random(seed), "ja")[0]
        b = random_document(random.Random(seed), "ja", Variant())[0]
        assert a == b


def test_only_and_exclude_restrict_the_style():
    times = ["times", "newtxtext", "mathptmx"]
    for seed in range(20):
        _, _, only = random_document(random.Random(seed), "en", Variant(only={"text_font": times}))
        _, _, excluded = random_document(random.Random(seed), "en", Variant(exclude={"text_font": times}))
        assert only.text_font in times
        assert excluded.text_font not in times


def test_pick_raises_when_nothing_left():
    with use_variant(Variant(only={"cls": ["nothing"]})):
        with pytest.raises(ValueError):
            pick(random.Random(0), "cls", ["jsarticle"])


def test_variant_from_args():
    parser = argparse.ArgumentParser()
    add_variant_args(parser)
    args = parser.parse_args(["--only", "cls=bxjsarticle", "--exclude", "text_font=times,mathptmx", "--content", "alt"])
    v = variant_from_args(args)
    assert v.only == {"cls": ["bxjsarticle"]}
    assert v.exclude == {"text_font": ["times", "mathptmx"]}
    assert v.content == "alt"
    with pytest.raises(SystemExit):
        variant_from_args(parser.parse_args(["--only", "size=10pt"]))


def test_alt_content_uses_other_words():
    tex = "".join(random_document(random.Random(s), "ja", Variant(content="alt"))[0] for s in range(10))
    assert any(h in tex for h in ALT.words["ja"]["headings"])
    assert not any(h in tex for h in DEFAULT.words["ja"]["headings"] if h not in ALT.words["ja"]["headings"]
                   and len(h) >= 3)


def test_build_formulas_filters_and_splits():
    lines = [r"x _ { i } + y _ { i } .",                       # 短い → 文中（末尾の . は外す）
             r"\Gamma ( z + 1 ) = \int _ { 0 } ^ { \infty } d x \, e ^ { - x } x ^ { z } = z \Gamma ( z ) + c",
             r"\mbox { if } x > 0",                               # 対応していない命令 → 使わない
             r"a & = b"]                                          # & は使わない
    inline, display = build_formulas(lines)
    assert inline == ["x _ { i } + y _ { i }"]
    assert len(display) == 1 and display[0].startswith(r"\Gamma")


def test_aozora_and_gutenberg_sentences():
    page = ('<div class="main_text">寺田<ruby><rb>寅彦</rb><rp>（</rp><rt>とらひこ</rt><rp>）</rp></ruby>は'
            '物理学者であり随筆家でもあった人である。短い。<br />［＃改ページ］</div>'
            '<div class="bibliographical_information"></div>').encode("cp932")
    assert aozora_sentences(page) == ["寺田寅彦は物理学者であり随筆家でもあった人である。"]
    text = ("header\n*** START OF THE BOOK ***\nThe flame of a candle is a beautiful thing to study closely. "
            "It burns.\n*** END OF THE BOOK ***")
    assert gutenberg_sentences(text) == ["The flame of a candle is a beautiful thing to study closely."]


def test_wide_adds_words_that_alt_never_uses():
    # 学習用の wide に足した語は、評価用の alt と1語も重ならない（重なると、見たことのない中身の評価にならない）
    from hybrid_extractor.content import WIDE_EXTRA_WORDS
    for lang, extra in WIDE_EXTRA_WORDS.items():
        for key, words in extra.items():
            assert not set(words) & set(ALT.words[lang][key]), (lang, key)


def test_wide_templates_fill_every_slot():
    from hybrid_extractor.content import WIDE
    from hybrid_extractor.doc_gen import fill_template
    rng = random.Random(0)
    for lang, templates in WIDE.templates.items():
        for t in templates:
            text = fill_template(rng, t, WIDE.words[lang], lang)
            assert "{" not in text and "}" not in text
    assert fill_template(random.Random(0), "{N} {v} {n}{e}", WIDE.words["en"], "en")[0].isupper()


def test_text_packs_keep_default_math():
    from hybrid_extractor.content import get_content
    alt_text = get_content("alt_text")
    assert alt_text.math_parts == DEFAULT.math_parts and alt_text.inline_parts == DEFAULT.inline_parts
    assert alt_text.words == ALT.words


def test_without_math_drops_gt_math_and_overlapping_preds():
    from common.ir import Element, IRDocument, Page
    from hybrid_extractor.generalization import without_math

    def doc(elements):
        return IRDocument("x.pdf", "t", [Page(1, 595, 842, "pt", elements)])

    gt = doc([Element("text", (0.1, 0.1, 0.9, 0.2), text="段落", label="paragraph"),
              Element("text", (0.3, 0.3, 0.7, 0.35), text="x=1", label="math")])
    pred = doc([Element("text", (0.1, 0.1, 0.9, 0.2), text="段落", label="math"),      # 段落を数式と答えた → 残す
                Element("text", (0.31, 0.3, 0.69, 0.35), text="x=1", label="paragraph")])  # 正解の数式に重なる → 外す
    p, g = without_math(pred, gt)
    assert [e.label for e in g.pages[0].elements] == ["paragraph"]
    assert [e.label for e in p.pages[0].elements] == ["math"]


def test_tree_outline_goes_deeper_one_level_at_a_time(monkeypatch):
    # 目次の木（outline="tree"）: 崩れた文書を作らなければ、レベル1 から始まり、深くなるときは1段ずつ
    from hybrid_extractor import doc_gen

    monkeypatch.setattr(doc_gen, "IRREGULAR", 0.0)
    rng = random.Random(0)
    for _ in range(300):
        levels = doc_gen.outline_levels(rng)
        assert levels[0] == 1
        assert all(b <= a + 1 for a, b in zip(levels, levels[1:]))


def test_tree_outline_sometimes_irregular():
    # 約1割は崩れた文書（1段飛ばす・1段深い・くじ引き）
    from hybrid_extractor.doc_gen import outline_levels

    rng = random.Random(1)
    odd = sum(1 for _ in range(2000)
              if (lv := outline_levels(rng))[0] != 1 or any(b > a + 1 for a, b in zip(lv, lv[1:])))
    assert 0.03 < odd / 2000 < 0.15


def test_outline_arg_and_random_mode():
    parser = argparse.ArgumentParser()
    add_variant_args(parser)
    assert variant_from_args(parser.parse_args([])).outline == "tree"
    assert variant_from_args(parser.parse_args(["--outline", "random"])).outline == "random"
    # random（前の作り方）と tree では、同じ種でも違う文書になる
    a = random_document(random.Random(3), "en", Variant(outline="random"))[0]
    b = random_document(random.Random(3), "en", Variant(outline="tree"))[0]
    assert a != b


def _kinds(blocks):
    """キャプションを除いたブロックの種類の並び（表・図は kind、それ以外は label）"""
    return [b.kind if b.kind != "text" else b.label for b in blocks if b.label != "caption"]


def test_natural_body_looks_like_a_report():
    # 本文の作り方 natural: 同じ種類の段落でないブロックは続かない・見出しは文書の中で重ならない・
    # 段落でないブロックの前は、たいてい段落
    before_para = total = 0
    for seed in range(60):
        _, blocks, _ = random_document(random.Random(seed), "ja")
        kinds = _kinds(blocks)
        for a, b in zip(kinds, kinds[1:]):
            assert not (a == b and a in ("list", "math", "code", "table", "figure"))
            if b in ("list", "math", "code", "table", "figure"):
                total += 1
                before_para += a == "paragraph"
        titles = [re.sub(r"\\mk\{[^}]*\}", "", b.tex).split("{", 1)[-1] for b in blocks if b.label == "heading"]
        assert len(titles) == len(set(titles))
    assert before_para / total > 0.6


def test_body_arg():
    parser = argparse.ArgumentParser()
    add_variant_args(parser)
    assert variant_from_args(parser.parse_args([])).body == "natural"
    assert variant_from_args(parser.parse_args(["--body", "random"])).body == "random"


def test_mix_body_uses_both_kinds():
    # body="mix": 文書ごとに自然な本文と前の作り方の本文が混ざる（同じ種なら同じ文書）
    from hybrid_extractor import doc_gen

    texts = [random_document(random.Random(s), "en", Variant(body="mix"))[0] for s in range(40)]
    natural = sum(any(intro in t for intro in doc_gen.INTRO["en"]) for t in texts)
    assert 5 < natural < 35
    assert texts[0] == random_document(random.Random(0), "en", Variant(body="mix"))[0]


def test_hard_examples():
    # hard=0 は今までと同じ文書（乱数も使わない）。hard=1 は全部が難しい文書: 字下げなし・長い description・長いキャプション
    parser = argparse.ArgumentParser()
    add_variant_args(parser)
    assert variant_from_args(parser.parse_args([])).hard == 0.0
    assert variant_from_args(parser.parse_args(["--hard", "0.3"])).hard == 0.3
    for s in range(5):
        assert random_document(random.Random(s), "ja", Variant(body="mix"))[0] == \
            random_document(random.Random(s), "ja", Variant(body="mix", hard=0.0))[0]
    hard = [random_document(random.Random(s), lang, Variant(hard=1.0)) for s in range(30) for lang in ("ja", "en")]
    assert sum(r"\setlength{\parindent}{0pt}" in tex for tex, _, _ in hard) >= 15
    assert sum(r"\begin{description}" in tex for tex, _, _ in hard) >= 15
    easy = [random_document(random.Random(s), lang)[0] for s in range(30) for lang in ("ja", "en")]
    assert not any(r"\parindent" in tex for tex in easy)
    # 半分くらいの文書だけが難しい
    texts = [random_document(random.Random(s), "en", Variant(hard=0.5))[0] for s in range(40)]
    assert 8 <= sum(r"\parindent" in t for t in texts) <= 20


def test_long_code():
    # long_code=0 は今までと同じ文書（乱数も使わない）。long_code=1 はコードを本物のレポートのような形にする:
    # 長い・折り返す（breaklines）・行番号は途中の番号からのこともある
    parser = argparse.ArgumentParser()
    add_variant_args(parser)
    assert variant_from_args(parser.parse_args([])).long_code == 0.0
    assert variant_from_args(parser.parse_args(["--long-code", "0.5"])).long_code == 0.5
    for s in range(5):
        for lang in ("ja", "en"):
            assert random_document(random.Random(s), lang, Variant(body="mix", hard=0.3))[0] == \
                random_document(random.Random(s), lang, Variant(body="mix", hard=0.3, long_code=0.0))[0]
    docs = [random_document(random.Random(s), lang, Variant(long_code=1.0)) for s in range(30) for lang in ("ja", "en")]
    codes = [b for _, blocks, _ in docs for b in blocks if b.label == "code"]
    assert codes and all("breaklines=true" in b.tex for b in codes)
    assert all(len(b.text.splitlines()) >= 8 for b in codes)
    assert any(len(line) >= 80 for b in codes for line in b.text.splitlines())
    # 英語の文書のコメントは ASCII だけ（pdflatex でも通る）
    en = [b for _, blocks, _ in docs[1::2] for b in blocks if b.label == "code"]
    assert all(b.text.isascii() for b in en)
    assert not any("breaklines" in random_document(random.Random(s), "ja")[0] for s in range(30))


def test_report_lists():
    # report_lists=0 は今までと同じ文書（乱数も使わない）。report_lists=1 は箇条書きを本物のレポートのような形にする:
    # 太字の題名だけの行（\textbf{…}\\）の後に説明、「入力:」の description、コードの文字（\texttt）が入った項目
    parser = argparse.ArgumentParser()
    add_variant_args(parser)
    assert variant_from_args(parser.parse_args([])).report_lists == 0.0
    assert variant_from_args(parser.parse_args(["--report-lists", "0.5"])).report_lists == 0.5
    for s in range(5):
        for lang in ("ja", "en"):
            v = Variant(body="mix", hard=0.3, long_code=0.5)
            assert random_document(random.Random(s), lang, v)[0] == \
                random_document(random.Random(s), lang, Variant(body="mix", hard=0.3, long_code=0.5, report_lists=0.0))[0]
    docs = [random_document(random.Random(s), lang, Variant(report_lists=1.0)) for s in range(40) for lang in ("ja", "en")]
    lists = [b.tex for _, blocks, _ in docs for b in blocks if b.label == "list"]
    assert any(re.search(r"\\textbf\{[^}]*\}\\\\", t) for t in lists)
    assert any(r"\item[入力:]" in t or r"\item[Input:]" in t for t in lists)
    assert sum(r"\texttt" in t for t in lists) >= len(lists) // 3
