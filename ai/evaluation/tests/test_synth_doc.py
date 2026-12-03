import random

import pytest

from evaluation.synth_doc import (
    ENGLISH_ONLY, FEATURES, HEADING_COMMANDS, TEXT_FONTS, Fonts, Layout, Styles, code_block, figure_blocks, heading, list_block,
    preamble, quote_blocks, random_document, random_fonts, random_layout, random_styles, run_in_paragraph, table_blocks,
    title_blocks, toc_block,
)


def test_every_block_has_start_and_end_marks():
    tex, blocks = random_document(random.Random(0), "ja")
    for block in blocks:
        assert tex.count(rf"\mk{{b{block.id}s}}") == 1  # 始まりの目印がちょうど1つ
        assert tex.count(rf"\mk{{b{block.id}e}}") == 1  # 終わりの目印がちょうど1つ


def test_heading_command_matches_level():
    _, blocks = random_document(random.Random(0), "ja")
    headings = [b for b in blocks if b.label == "heading"]
    assert headings  # 見出しが1つ以上ある
    for block in headings:
        assert block.tex.startswith("\\" + HEADING_COMMANDS[block.level - 1] + "{")  # レベル2なら \subsection{


def test_english_document_is_ascii_only():
    for seed in range(5):
        tex, _ = random_document(random.Random(seed), "en")
        assert tex.isascii()  # 「英語の文書」に日本語が混ざっていない


def test_same_seed_gives_same_document():
    assert random_document(random.Random(42), "ja")[0] == random_document(random.Random(42), "ja")[0]


def test_decorations_have_marks_and_fit_the_language():
    for lang, allowed in [("ja", {"bold", "underline"}), ("en", {"bold", "italic", "underline"})]:
        decorations = []
        for seed in range(10):
            tex, blocks = random_document(random.Random(seed), lang)
            for block in blocks:
                for name, kind in block.decorations:
                    assert tex.count(rf"\mk{{{name}s}}") == 1 and tex.count(rf"\mk{{{name}e}}") == 1
                    decorations.append(kind)
        assert decorations                  # 10文書あれば、装飾は1つ以上ある
        assert set(decorations) <= allowed  # 日本語に斜体は付けない（jsarticle では見た目が変わらない）


def test_title_blocks():
    blocks = title_blocks(random.Random(0), "ja", 0)
    assert [b.label for b in blocks] == ["title", "author", "date"]
    assert r"\maketitle" in blocks[0].tex and blocks[1].tex == blocks[2].tex == ""  # TeXはタイトルがまとめて持つ


def test_features_put_each_block_into_the_document():
    tex, blocks = random_document(random.Random(0), "ja", {"table", "figure", "math", "code"})
    labels = [b.label for b in blocks]
    for label in ("table", "figure", "math", "code", "caption"):
        assert label in labels
    assert "title" not in labels  # 選ばなかったものは入らない
    assert any(b.files for b in blocks)  or "\\fbox" in tex  # 図は画像か、枠線だけの図


def test_unknown_feature_is_an_error():
    with pytest.raises(ValueError):
        random_document(random.Random(0), "ja", {"tabel"})


def test_table_ground_truth_matches_its_shape():
    table, caption = table_blocks(random.Random(3), "en", 5)
    rows, cols = len(table.cells), len(table.cells[0])
    assert len(table.aligns) == cols
    assert len(table.col_rules) == cols + 1 and len(table.row_rules) == rows + 1  # 境目の数は列数（行数）+1
    assert caption.label == "caption" and caption.id == 6


def test_preamble_options():
    assert ",twocolumn" in preamble(two_column=True)
    assert r"\pagestyle{empty}" in preamble()
    assert r"\mk{pn\thepage s}" in preamble(page_number=True)  # ページ番号の前後に目印
    assert set(FEATURES) >= {"table", "figure", "math", "code", "two_column", "page_number"}


def test_wrapped_column_has_width():
    tables = [table_blocks(random.Random(seed), "ja", 0)[0] for seed in range(30)]
    wrapped = [t for t in tables if t.col_widths is not None]
    assert wrapped  # 30個あれば、折り返す列のある表は1つ以上ある
    for t in wrapped:
        widths = [w for w in t.col_widths if w is not None]
        # (5cm ＋ 左右の余白 6pt×2) ÷ A4の幅（595.28pt）。10pt の文書なので拡大は無し
        assert len(t.col_widths) == len(t.cells[0]) and widths == [0.2582]
        assert r"p{5.0cm}" in t.tex


def test_wide_floats_only_in_two_column():
    wide = [b for seed in range(30) for b in table_blocks(random.Random(seed), "en", 0, two_column=True) + figure_blocks(random.Random(seed), "en", 2, two_column=True)]
    assert any(b.full_width for b in wide) and any(r"\begin{table*}" in b.tex or r"\begin{figure*}" in b.tex for b in wide)
    assert not any(b.full_width for seed in range(30) for b in table_blocks(random.Random(seed), "en", 0))  # 1段組では使わない


def test_header_in_preamble():
    head = preamble(header="Evaluation document")
    assert r"\mk{hd\thepage s}Evaluation document\mk{hd\thepage e}" in head
    assert r"\pagestyle{empty}" not in head


def test_fonts_in_preamble():
    head = preamble(fonts=Fonts(ja="ipaex", text="times", mono="courier", t1=True))
    assert r"\usepackage[T1]{fontenc}" in head and r"\usepackage{times}" in head and r"\usepackage{courier}" in head
    assert r"\special{pdf:mapfile uptex-ipaex.map}" in head
    assert head.index(r"\usepackage{times}") < head.index(r"\begin{document}")
    assert preamble(fonts=Fonts()) == preamble()  # 既定の書体なら何も足さない
    assert Fonts(text="lmodern", t1=True).tags() == {"font_ja": "default", "font_en": "lmodern", "font_tt": "default", "fontenc": "T1"}


def test_random_fonts_only_uses_t1_with_type1_fonts():
    fonts = [random_fonts(random.Random(seed)) for seed in range(200)]
    assert {f.text for f in fonts} == set(TEXT_FONTS) and any(f.t1 for f in fonts) and any(f.ja != "default" for f in fonts)
    for f in fonts:
        if f.t1:
            # cm-super が無いと、CM を T1 で組んだ文字は名前の無いビットマップ書体になるので組み合わせない
            assert TEXT_FONTS[f.text][1] and (f.mono == "courier" or f.text == "lmodern")


def test_fonts_do_not_change_the_content():
    a = random_document(random.Random(5), "en", {"table", "fonts"})
    b = random_document(random.Random(5), "en", {"table", "fonts"}, Fonts(text="times"))
    assert a[0].split(r"\begin{document}")[1] == b[0].split(r"\begin{document}")[1]
    assert r"\usepackage{times}" in b[0] and r"\usepackage{times}" not in a[0]


def test_layout_preamble_depends_on_engine():
    dvi = preamble(layout=Layout(cls="jsarticle", engine="platex", paper="a5", size="14pt", margin="15mm"))
    assert dvi.startswith(r"\documentclass[dvipdfmx,14pt]{jsarticle}")
    assert r"\usepackage[a5paper,margin=15mm,dvipdfm,truedimen]{geometry}" in dvi  # \mag で用紙まで拡大されないように
    assert r"\usepackage[dvipdfmx]{graphicx}" in dvi and r"\special{pdf:dest (#1)" in dvi
    lua = preamble(two_column=True, layout=Layout(cls="jlreq", engine="lualatex", landscape=True, size="9pt"))
    assert lua.startswith(r"\documentclass[fontsize=9pt,twocolumn]{jlreq}") and r"\pdfextension dest name{#1} xyz" in lua
    assert r"\usepackage{graphicx}" in lua and "landscape" in lua
    pdf = preamble(layout=Layout(cls="article", engine="pdflatex"))
    assert r"\pdfdest name{#1} xyz" in pdf and r"\mk{tcs}" in pdf and r"\mk{ems}" in pdf  # \tabcolsep と 1em を測る目印
    assert pdf.index(r"\mk{tcs}") < pdf.index(r"\begin{document}")  # 本文には置かない（ページの左上に重ねる）
    assert r"\let\ps@plain\ps@empty" in pdf  # タイトルのページにも番号を出さない
    # bxjsarticle は用紙と向きをクラスのオプションで渡す（\geometry で後から向きを変えると本文がはみ出す）
    bxjs = preamble(layout=Layout(cls="bxjsarticle", engine="uplatex", paper="b5", landscape=True, margin="30mm"))
    assert "b5paper,landscape]{bxjsarticle}" in bxjs and r"\geometry{margin=30mm}" in bxjs


def test_random_layout_respects_language_and_fit():
    for seed in range(100):
        ja = random_layout(random.Random(seed), "ja", two_column=True)
        assert not {ja.cls, ja.engine} & ENGLISH_ONLY  # article と pdflatex は日本語を組めない
        assert ja.fits(two_column=True)
    assert not Layout(paper="a5", size="14pt", margin="30mm").fits(two_column=True)  # 小さい用紙の2段組に大きい文字
    assert Layout().fits(two_column=True)


def test_layout_measures_wrapped_column():
    for seed in range(50):
        table, _ = table_blocks(random.Random(seed), "en", 3, measure=True)
        if table.measured_wrap_col is not None:
            break
    k = table.measured_wrap_col
    assert rf"p{{0.4\linewidth}}" in table.tex and r"\mk{cw3s}" in table.tex and r"\mk{cw3e}" in table.tex
    assert table.col_widths == [None] * len(table.cells[0])  # 値はコンパイルしたPDFで測って入れる
    assert table.aligns[k] == "l"


def test_styles_preamble():
    head = preamble(styles=Styles(heading="titlesec", lists="enumitem", links=True))
    assert r"\usepackage{titlesec}" in head and r"\usepackage{enumitem}" in head
    assert r"\titleformat{\subsubsection}" in head  # jlreq では、書式を決めていない見出しで titlesec が止まる
    # hyperref は最後に。setpagesize=false でないと、jsarticle の \mag の分だけ用紙が縮む
    assert r"\usepackage[dvipdfmx,colorlinks,setpagesize=false]{hyperref}" in head
    assert head.index("hyperref") > head.index("titlesec")
    lua = preamble(layout=Layout(cls="article", engine="lualatex"), styles=Styles(heading="sectsty", links=True))
    assert r"\allsectionsfont" in lua and r"\usepackage[colorlinks,setpagesize=false]{hyperref}" in lua
    assert preamble(styles=Styles()) == preamble()  # 何も変えなければ同じ


def test_random_styles_respects_class():
    styles = [random_styles(random.Random(seed), "jsarticle") for seed in range(100)]
    assert "sectsty" not in {s.heading for s in styles}  # sectsty は jsarticle 系では使えない
    assert {s.lists for s in styles} == {"itemize", "enumerate", "enumitem", "description"}
    assert "sectsty" in {random_styles(random.Random(seed), "article").heading for seed in range(100)}


def test_description_term_is_bold_and_inside_the_block():
    block = list_block(random.Random(1), "ja", 4, style="description")
    assert block.label == "list" and r"\begin{description}" in block.tex
    first_item = block.tex.splitlines()[1]
    assert first_item.index(r"\mk{b4s}") < first_item.index(r"\mk{b4d0s}")  # 見出し語の前から始める
    assert all(decoration == "bold" for _, decoration in block.decorations)


def test_quote_paragraphs_are_paragraphs():
    blocks = quote_blocks(random.Random(2), "en", 7, links=True)
    assert all(b.label == "paragraph" for b in blocks) and [b.id for b in blocks] == list(range(7, 7 + len(blocks)))
    tex = "\n\n".join(b.tex for b in blocks)
    assert tex.startswith((r"\begin{quote}", r"\begin{quotation}")) and tex.rstrip().endswith(("{quote}", "{quotation}"))


def test_styles_change_headings_and_lists():
    tex, blocks = random_document(random.Random(0), "en", {"styles"}, None, None, Styles(heading="starred", lists="enumerate"))
    assert all("*{" in b.tex for b in blocks if b.label == "heading")
    assert r"\begin{itemize}" not in tex and r"\begin{enumerate}" in tex


def test_tabularx_table():
    table, _ = table_blocks(random.Random(4), "en", 2, tabularx=True)
    assert r"\begin{tabularx}{\linewidth}" in table.tex and r"\end{tabularx}" in table.tex and "X" in table.tex
    assert table.col_widths is None and table.measured_wrap_col is None  # X の列は列幅を持たない
    assert "l" in table.aligns


def test_code_styles_keep_source_lines():
    for style, env in (("fancyvrb", "Verbatim"), ("listings", "lstlisting")):
        block = code_block(random.Random(1), "en", 3, style)
        assert rf"\begin{{{env}}}" in block.tex and block.label == "code"
        assert block.text.splitlines() == [line for line in block.tex.splitlines()[2:-2]]  # 行番号は入れない（ソースの行のまま）


def test_run_in_paragraph_starts_with_bold_term():
    block = run_in_paragraph(random.Random(5), "ja", 6)
    assert block.label == "paragraph" and block.tex.startswith(r"\paragraph[")
    assert block.tex.index(r"\mk{b6s}") < block.tex.index(r"\mk{b6d0s}") and block.tex.count(r"\mk{b6s}") == 1
    assert block.decorations[0] == ("b6d0", "bold")


def test_toc_keeps_marks_out_of_the_contents():
    toc = toc_block(3).tex
    assert toc_block(3).label == "other" and r"\tableofcontents" in toc
    assert toc.index(r"\mk{b3s}") < toc.index(r"\tableofcontents") and r"\renewcommand{\contentsname}{\mk{b3s}" in toc  # 見出しの中から
    with_toc = heading(random.Random(0), "en", 4, toc=True).tex
    assert with_toc.startswith("\\") and "][" not in with_toc and with_toc.count("[") == 1  # \section[題名]{目印付きの題名}
    assert "[" not in heading(random.Random(0), "en", 4, starred=True, toc=True).tex  # \section* は目次に出ない


def test_fancyhdr_page_style():
    head = preamble(page_number=True, header="Doc", styles=Styles(fancyhdr=True))
    assert r"\usepackage{fancyhdr}" in head and r"\fancyfoot[C]{\mk{pn\thepage s}" in head and r"\fancyhead[R]{\mk{hd\thepage s}Doc" in head
    assert r"\let\ps@plain\ps@evalpage" in head  # タイトルのページも同じ書式
    assert "fancyhdr" not in preamble(styles=Styles(fancyhdr=True))  # ページ番号もヘッダーも無ければ使わない


def test_titlesec_defines_paragraph():
    assert r"\titleformat{\paragraph}[runin]" in preamble(styles=Styles(heading="titlesec"))
