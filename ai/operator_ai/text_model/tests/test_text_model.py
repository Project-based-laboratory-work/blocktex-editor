import cv2
import numpy as np

from operator_ai.text_model import Line, TextBlock, read_text
from operator_ai.text_model.code import restore_indent
from operator_ai.text_model.label import label_block

W, H = 800, 700
FONT = cv2.FONT_HERSHEY_SIMPLEX


class Page:
    """cv2.putText で描いたページと、OCR が返したような行の箱（0〜1）"""

    def __init__(self):
        self.img = np.full((H, W), 255, np.uint8)
        self.blocks: list[TextBlock] = []

    def block(self, rows: list[tuple[int, str]], scale=0.7, thickness=1, x=20, code=False, font=FONT) -> TextBlock:
        lines = []
        for y, text in rows:
            indent = len(text) - len(text.lstrip())
            body = text.strip()
            (tw, _), _ = cv2.getTextSize(body, font, scale, thickness)
            x0 = x + round(indent * tw / len(body))  # 等幅の書体のつもりで、1 文字の幅 ＝ 行の幅 ÷ 文字の数
            cv2.putText(self.img, body, (x0, y), font, scale, 0, thickness, cv2.LINE_AA)
            (w, h), base = cv2.getTextSize(body, font, scale, thickness)
            lines.append(Line(body, (x0 / W, (y - h - 2) / H, (x0 + w) / W, (y + base) / H)))
        box = (min(l.bbox[0] for l in lines), lines[0].bbox[1], max(l.bbox[2] for l in lines), lines[-1].bbox[3])
        block = TextBlock(box, lines, code)
        self.blocks.append(block)
        return block


def sample_page() -> Page:
    p = Page()
    p.block([(40, "Overview")], thickness=3)  # 太字の見出し（番号なし）
    p.block([(80, "Body text with some words here,"), (105, "and another line of the body.")])
    p.block([(150, "3.2 Results")])  # 番号付きの見出し（太字でない）
    p.block([(190, "More body text in this paragraph"), (215, "which continues on a second line"), (240, "and ends.")])
    p.block([(300, "Large title")], scale=1.4)  # 大きいだけの見出し
    p.block([(350, "Figure 1 A sample figure")])  # キャプション
    p.block([(400, "def main():"), (425, "    return 1")], scale=0.6, code=True, font=cv2.FONT_HERSHEY_PLAIN)
    p.block([(470, "Final body paragraph has words"), (495, "on two lines of text.")])
    return p


def test_read_text_labels_each_block():
    p = sample_page()
    results = read_text(p.img, p.blocks)
    assert len(results) == len(p.blocks)
    assert [r.label for r in results] == [
        "heading", "paragraph", "heading", "paragraph", "heading", "caption", "code", "paragraph"
    ]
    assert results[2].level == 2  # 「3.2」→ 2
    assert results[0].level is None  # 番号が無い見出しはレベルを決めない


def test_read_text_returns_bold_from_bold_detector():
    p = sample_page()
    results = read_text(p.img, p.blocks)
    assert results[0].bold.bold is True  # 太く描いた見出し
    assert results[1].bold.bold is False
    assert results[6].bold is None  # コードのブロックには太字を返さない


def test_lines_keep_their_number_and_order():
    p = sample_page()
    for block, result in zip(p.blocks, read_text(p.img, p.blocks)):
        assert len(result.lines) == len(block.lines)


def test_code_indent_is_restored():
    p = sample_page()
    code = read_text(p.img, p.blocks)[6]
    assert code.lines == ["def main():", "    return 1"]


def test_without_enough_body_bold_is_none():
    p = Page()
    p.block([(40, "Overview")], thickness=3)
    p.block([(80, "Only one body line")])
    results = read_text(p.img, p.blocks)
    assert all(r.bold is None for r in results)
    assert [r.label for r in results] == ["paragraph", "paragraph"]  # 太字が分からなければ大きさと番号だけで決める


def test_label_block_rules():
    box = 20.0  # 文字の大きさ（本文と同じ）
    assert label_block(["Table 2 Scores"], box, 20.0) == ("caption", None)
    assert label_block(["1 はじめに"], box, 20.0) == ("heading", 1)
    assert label_block(["1. これは番号付きの文です。"], box, 20.0) == ("paragraph", None)  # 文の終わり方
    assert label_block(["   "], box, 20.0) == (None, None)


def test_list_with_markers_and_ocr_misread_markers():
    from operator_ai.text_model.label import is_list

    assert label_block(["・りんご", "・みかん"], 20.0, 20.0) == ("list", None)
    assert label_block(["(1) 表", "(2) システムの学習"], 20.0, 20.0) == ("list", None)
    # OCR が「–」を「ー」、「•」を「e」に読み違えても、1 行目が記号の印なら箇条書き（2 行目以降の印は落ちやすい）
    assert is_list(["ー次に、図と文書を比較する。", "抽出"])
    assert is_list(["eさらに、PDF と出力を評価した。"])
    # 番号の印の 1 行は番号付きの見出しのまま。小数・節の番号は印にしない（表の中の数字の行）
    assert label_block(["1. はじめに"], 20.0, 20.0) == ("heading", 1)
    assert not is_list(["10.4 | 83.1", "31.2 73.7"])
    assert not is_list(["本研究では、手法を提案する。", "その結果、精度が上がった。"])


def test_list_markers_are_normalized_for_the_editor():
    from operator_ai.text_model.label import normalize_list_lines

    lines = ["ー次に、図を比較する。", "eさらに、評価した。", "・正しい印", "折り返しの行", "- 正しいダッシュ"]
    assert normalize_list_lines(lines) == ["– 次に、図を比較する。", "• さらに、評価した。", "・正しい印", "折り返しの行", "- 正しいダッシュ"]


def test_page_number_is_other():
    from operator_ai.text_model.label import is_page_number

    assert is_page_number("2", (0.49, 0.90, 0.51, 0.92))
    assert is_page_number("- 12 -", (0.45, 0.02, 0.55, 0.05))
    assert not is_page_number("2", (0.49, 0.50, 0.51, 0.52))  # ページの真ん中
    assert not is_page_number("2", (0.05, 0.90, 0.07, 0.92))  # 端に寄っている
    assert not is_page_number("参考文献", (0.45, 0.90, 0.55, 0.92))  # 日本語


def test_read_text_labels_list_and_page_number():
    p = sample_page()
    p.block([(560, "- first item of the list"), (585, "- second item")])
    p.block([(680, "3")], x=396)
    results = read_text(p.img, p.blocks)
    assert [r.label for r in results[-2:]] == ["list", "other"]


def test_restore_indent_from_box_positions():
    lines = ["if x:", "y = 1", "z = 2"]
    boxes = [(0.10, 0, 0.15, 1), (0.14, 0, 0.19, 1), (0.10, 0, 0.15, 1)]  # 1 文字 0.01、2 行目は 4 文字ぶん右
    assert restore_indent(lines, boxes) == ["if x:", "    y = 1", "z = 2"]
    assert restore_indent(["", "a"], [(0, 0, 0, 1), (0.1, 0, 0.11, 1)]) == ["", "a"]


def test_bold_alone_makes_a_heading_only_when_it_looks_like_one():
    from operator_ai.text_model.label import looks_like_heading

    assert looks_like_heading("Overview") and looks_like_heading("目次")
    for text in ("JSONとして述べる。", "y = np.zeros(10)", "2", "3今後の課題\nその結果、", "、本研究では、"):
        assert not looks_like_heading(text), text


def test_capital_heading_is_large_by_baseline_height():
    # 大文字だけの見出しは OCR の箱だと本文（g・y の下に出る部分を含む）と同じくらいの高さになるが、
    # 上端からベースラインまでで測れば本文より大きい
    p = Page()
    p.block([(50, "CHAPTER II")], scale=0.95)
    for k in range(3):
        y = 100 + 80 * k
        p.block([(y, "the body text has a few words"), (y + 32, "and a second line of plain text")])
    assert read_text(p.img, p.blocks)[0].label == "heading"


def test_title_author_date_at_top_center():
    from operator_ai.text_model.label import title_labels

    def centered(y, w=0.4, h=0.03):
        return (0.5 - w / 2, y, 0.5 + w / 2, y + h)

    boxes = [centered(0.05, h=0.05), centered(0.12), centered(0.17), (0.1, 0.25, 0.9, 0.3)]
    texts = ["Transformerを用いた検討", "山田太郎", "2026年12月3日", "本文です。本文です。"]
    heights = [40.0, 20.0, 20.0, 20.0]
    assert title_labels(boxes, texts, heights, 20.0) == {0: "title", 1: "author", 2: "date"}
    # 中央に置かれた大きい 1 行の下が本文なら、題名にしない（章の見出し CHAPTER II など）
    assert title_labels([boxes[0], boxes[3]], ["CHAPTER II", texts[3]], [40.0, 20.0], 20.0) == {}
    # 本文と同じ大きさなら題名にしない
    assert title_labels(boxes, texts, [20.0, 20.0, 20.0, 20.0], 20.0) == {}
