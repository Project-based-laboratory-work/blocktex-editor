"""rule_based_classifier のページ番号・ヘッダー・目次（"other"）の判定。PDF は使わず、ブロックを手で並べて確かめる。"""

from rule_based.pdf_extract import PageBlocks, TableBlock, TextBlock
from rule_based.rule_based_classifier import classify_page

WIDTH, HEIGHT = 595.0, 842.0


def block(text: str, y0: float, y1: float, x0: float = 80.0, x1: float = 515.0, size: float = 10.0) -> TextBlock:
    return TextBlock(page=1, text=text, bbox=(x0, y0, x1, y1), font_size=size, font_name="Mincho", bold=False)


def kinds(*blocks: TextBlock, tables: list[TableBlock] | None = None) -> dict[str, str]:
    page = PageBlocks(page=1, width=WIDTH, height=HEIGHT, text_blocks=list(blocks), table_blocks=tables or [])
    return {b.text: b.kind for b in classify_page(page) if b.text}


BODY = "本文の段落です。" * 8 + "\n" + "二行目も本文です。" * 4


def test_page_number_and_header_are_other():
    result = kinds(
        block("評価用の文書", 40, 50, x0=440),  # ページの上の右寄せの1行
        block(BODY, 90, 120),
        block("3", 790, 800, x0=290, x1=300),  # ページの下の数字だけ
    )
    assert result == {"評価用の文書": "other", BODY: "paragraph", "3": "other"}


def test_page_number_forms():
    for number in ("- 3 -", "iv", "3 / 10"):
        assert kinds(block(BODY, 90, 120), block(number, 790, 800, x0=280, x1=320))[number] == "other"


def test_not_other_when_not_outermost_or_not_number():
    # 数字だけでも、本文より上にあれば（表の数値などが段落になったもの）ページ番号にしない
    result = kinds(block(BODY, 90, 120), block("42", 700, 710), block("最後の段落の一行。", 760, 770))
    assert result["42"] == "paragraph"
    # 一番下でも数字でなければページ番号にしない
    assert kinds(block(BODY, 90, 120), block("おわり", 790, 800))["おわり"] == "paragraph"


def test_header_needs_gap_and_short_line():
    # 前のページから続く段落の最後の1行（すぐ下に次の段落が続く）はヘッダーにしない
    assert kinds(block("続きの一行。", 60, 70), block(BODY, 72, 100))["続きの一行。"] == "paragraph"
    # 2段組の段の一番上のキャプション・箇条書きはヘッダーにしない
    table = TableBlock(page=1, bbox=(80.0, 80.0, 280.0, 160.0))
    assert kinds(block("表1 結果", 50, 60, x1=280), block(BODY, 200, 230), tables=[table])["表1 結果"] == "caption"
    assert kinds(block("• 項目です", 50, 60), block(BODY, 90, 120))["• 項目です"] == "list"


def test_table_of_contents_is_other():
    toc = "Contents\n1 Introduction . . . . . . . . 1\n2 Method . . . . . . . . . . 2"
    result = kinds(block("目次", 100, 115, size=14), block(toc, 130, 170), block(BODY, 200, 230))
    assert result["目次"] == "other" and result[toc] == "other" and result[BODY] == "paragraph"


def mincho_body() -> TextBlock:
    """ページの上にある本文（見出しの候補がページの一番上のヘッダーにならないように）"""
    return TextBlock(page=1, text=BODY * 3, bbox=(80.0, 60.0, 515.0, 160.0), font_size=10.0, font_name="Ryumin-Light", bold=False)


def test_numbered_line_is_heading_even_when_not_large():
    result = kinds(mincho_body(), block("2.0.1 Method", 300, 310), block("1.1 考察", 330, 340))
    assert result["2.0.1 Method"] == "heading" and result["1.1 考察"] == "heading"
    # 番号付きの箇条書き（「1. 」）と、番号で始まる文は見出しにしない
    result = kinds(mincho_body(), block("1. 項目です", 300, 310), block("3 件の文書を評価した。", 330, 340))
    assert result["1. 項目です"] == "list" and result["3 件の文書を評価した。"] == "paragraph"


def test_sans_line_in_serif_body_is_heading():
    sans = TextBlock(page=1, text="関連研究", bbox=(80.0, 300.0, 150.0, 310.0), font_size=10.0, font_name="GothicBBB-Medium", bold=False)
    assert kinds(sans, mincho_body())["関連研究"] == "heading"  # 番号なし（\section*）でも、本文と違う書体なら見出し
    # 本文がサンセリフの文書では、書体の違いを手がかりにしない
    sans_body = TextBlock(page=1, text=BODY * 3, bbox=(80.0, 60.0, 515.0, 160.0), font_size=10.0, font_name="NimbusSanL-Regu", bold=False)
    assert kinds(sans, sans_body)["関連研究"] == "paragraph"


def test_numbered_heading_at_top_is_not_header():
    assert kinds(block("1.1 考察", 40, 50), block(BODY, 90, 120))["1.1 考察"] == "heading"


def test_list_markers():
    for text in ("• 一つ目の項目。\n• 二つ目の項目。", "•詰めて取り出された項目。", "1. First item.\n2. Second item.", "(a) 項目です。", "– dash item"):
        assert kinds(mincho_body(), block(text, 300, 320))[text] == "list"
    # 数（「1.5」「-3」）で始まる文は箇条書きにしない
    for text in ("1.5 倍に増えた。", "-3 度まで下がった。"):
        assert kinds(mincho_body(), block(text, 300, 320))[text] == "paragraph"


def test_description_list():
    from common.ir import Run

    text = "Time The document compares each block.\nCount The method improves the result."
    runs = [Run("Time", bold=True), Run(" The document compares each block.\n"), Run("Count", bold=True), Run(" The method improves the result.")]
    description = TextBlock(page=1, text=text, bbox=(80.0, 300.0, 515.0, 320.0), font_size=10.0, font_name="CMR10", bold=False, runs=runs)
    assert kinds(mincho_body(), description)[text] == "list"
    # 太字で始まる行が1つだけの段落は箇条書きにしない
    one = TextBlock(page=1, text="Note that this holds.", bbox=(80.0, 300.0, 515.0, 310.0), font_size=10.0, font_name="CMR10", bold=False,
                    runs=[Run("Note", bold=True), Run(" that this holds.")])
    assert kinds(mincho_body(), one)["Note that this holds."] == "paragraph"


def ratio_block(text: str, y0: float, y1: float, x0: float = 120.0, x1: float = 400.0, mono: float = 0.0, math: float = 0.0, size: float = 10.0) -> TextBlock:
    return TextBlock(page=1, text=text, bbox=(x0, y0, x1, y1), font_size=size, font_name="CMR10", bold=False, mono_ratio=mono, math_ratio=math)


def test_code_lines_and_line_numbers_become_one_code_block():
    page = PageBlocks(page=1, width=WIDTH, height=HEIGHT, text_blocks=[
        mincho_body(),
        ratio_block("def area(w, h):", 300, 310, mono=1.0),
        ratio_block("return w * h", 313, 323, mono=1.0),
        ratio_block("1\n2", 300, 323, x0=100, x1=106, size=5.0),  # 左の行番号（等幅でない小さな数字）
    ])
    code = [b for b in classify_page(page) if b.kind == "code"]
    assert len(code) == 1 and code[0].bbox == (100, 300, 400, 323)
    assert code[0].text.startswith("1\n2") or "def area" in code[0].text


def test_math_fragments_become_one_math_block():
    page = PageBlocks(page=1, width=WIDTH, height=HEIGHT, text_blocks=[
        mincho_body(),
        ratio_block("F(x) = √y −", 300, 312, math=0.6),
        ratio_block("1", 293, 299, x0=200, x1=204, size=6.0),  # 分子などの小さな断片（数式の書体でない数字）
        ratio_block("g(t) dt −λk", 300, 312, x0=405, x1=480, math=0.7),
    ])
    kinds_ = [b.kind for b in classify_page(page)]
    assert kinds_.count("math") == 1 and "paragraph" in kinds_  # 本文は段落のまま


def test_inline_math_paragraph_stays_paragraph():
    assert kinds(mincho_body(), ratio_block("長い段落の中に $x$ が少しある。" * 4, 300, 330, math=0.05))["長い段落の中に $x$ が少しある。" * 4] == "paragraph"
