from dataclasses import dataclass

from PIL import Image

from common.ir import Element, validate
from operator_ai.assemble import Models, bold_lines, bold_runs, build_ir
from operator_ai.pipeline import Block, Line, Plan, TextResult


@dataclass
class LineResult:  # 太字のモデルの返り値と同じ形（chihiro の BoxResult.lines）
    bbox: tuple
    bold: bool | None
    ratio: float = 1.0


@dataclass
class BoxResult:
    bbox: tuple
    lines: list
    bold: bool | None


def lines(texts, y0=0.1, h=0.02):
    return [Line(t, (0.1, y0 + i * h * 1.5, 0.9, y0 + i * h * 1.5 + h)) for i, t in enumerate(texts)]


def text_block(texts, route="text", y0=0.1):
    ls = lines(texts, y0)
    return Block(bbox=(0.1, ls[0].bbox[1], 0.9, ls[-1].bbox[3]), kind="text", route=route, lines=ls)


def plan(blocks, path="page.png"):
    return Plan(image_path=path, width=200, height=300, ocr="tesseract:up2", blocks=blocks)


def test_without_models_writes_fallbacks_in_reading_order():
    blocks = [text_block(["はじめに"]), text_block(["int x;", "return x;"], "code", 0.2),
              Block(bbox=(0.1, 0.3, 0.9, 0.4), kind="table", route="table"),
              Block(bbox=(0.3, 0.45, 0.7, 0.5), kind="text", route="math", lines=[]),
              Block(bbox=(0.1, 0.55, 0.9, 0.8), kind="figure", route="figure")]
    doc = build_ir(plan(blocks))
    els = doc.pages[0].elements
    assert [(e.kind, e.label) for e in els] == [("text", None), ("text", "code"), ("table", "table"),
                                                ("text", "math"), ("figure", "figure")]
    assert els[1].text == "int x;\nreturn x;"
    assert els[3].text == "" and els[3].tex is None
    assert doc.extractor == "operator" and doc.params == {"ocr": "tesseract:up2"}
    assert validate(doc) == []


def test_bold_runs_follow_design_example():
    assert bold_runs(["1 はじめに", "これは本文です。"], [True, False]) == [
        _run("1 はじめに", True), _run("\nこれは本文です。", None)]
    assert bold_runs(["a", "b"], [False, False]) is None
    # 改行は太字の run に入れないので、太字の行が続いても改行のところで分かれる
    assert bold_runs(["a", "b", "c"], [True, True, False]) == [
        _run("a", True), _run("\n", None), _run("b", True), _run("\nc", None)]


def _run(text, bold):
    from common.ir import Run
    return Run(text=text, bold=bold)


def test_text_model_result_is_written_with_bold_runs():
    block = text_block(["1 はじめに", "これは本文です。"])
    measured = [LineResult(ln.bbox, b) for ln, b in zip(block.lines, (True, False))]

    def read_text(image_path, asked):
        assert [a.code for a in asked] == [False]
        return [TextResult(lines=["1 はじめに", "これは本文です。"], label="paragraph",
                           bold=BoxResult(block.bbox, measured, False))]

    el = build_ir(plan([block]), Models(read_text=read_text)).pages[0].elements[0]
    assert el.label == "paragraph" and el.bold is False and el.level is None
    assert "".join(r.text for r in el.runs) == el.text
    assert el.runs[0].bold is True and el.runs[1].bold is None


def test_unmatched_bold_line_writes_only_element_bold():
    block = text_block(["見出し", "本文"])
    box = BoxResult(block.bbox, [LineResult(block.lines[0].bbox, True)], True)  # 2行目に対応する行がない
    assert bold_lines(block.lines, box) is None

    def read_text(image_path, asked):
        return [TextResult(lines=["見出し", "本文"], label="heading", level=1, bold=box)]

    el = build_ir(plan([block]), Models(read_text=read_text)).pages[0].elements[0]
    assert el.bold is True and el.runs is None and el.level == 1


def test_code_block_keeps_code_label_and_skips_bold():
    block = text_block(["if (x) {", "y();"], "code")

    def read_text(image_path, asked):
        assert asked[0].code is True
        return [TextResult(lines=["if (x) {", "    y();"], label="code",
                           bold=BoxResult(block.bbox, [LineResult(ln.bbox, True) for ln in block.lines], True))]

    el = build_ir(plan([block]), Models(read_text=read_text)).pages[0].elements[0]
    assert el.label == "code" and el.text == "if (x) {\n    y();" and el.bold is None and el.runs is None


def test_model_errors_are_kept_and_page_continues(tmp_path):
    path = tmp_path / "page.png"
    Image.new("RGB", (200, 300), "white").save(path)
    blocks = [text_block(["本文"]), Block(bbox=(0.1, 0.3, 0.9, 0.4), kind="table", route="table"),
              Block(bbox=(0.3, 0.45, 0.7, 0.5), kind="text", route="math", lines=[])]

    def broken(*_):
        raise RuntimeError("こわれた")

    doc = build_ir(plan(blocks, str(path)), Models(read_text=broken, read_table=broken, read_math=broken))
    assert len(doc.params["errors"]) == 3
    assert [e.label for e in doc.pages[0].elements] == [None, "table", "math"]
    assert validate(doc) == []


def test_table_and_math_models_get_crops(tmp_path):
    path = tmp_path / "page.png"
    Image.new("RGB", (200, 300), "white").save(path)
    sizes = []

    def read_table(crop, bbox):
        sizes.append(crop.size)
        return Element(kind="table", bbox=(0, 0, 1, 1), cells=[["a", "b"]])

    def read_math(crop):
        sizes.append(crop.size)
        return " x^2 "

    blocks = [Block(bbox=(0.1, 0.3, 0.9, 0.4), kind="table", route="table"),
              Block(bbox=(0.3, 0.5, 0.7, 0.6), kind="text", route="math", lines=lines(["x2"], 0.5))]
    table, math = build_ir(plan(blocks, str(path)), Models(read_table=read_table, read_math=read_math)).pages[0].elements
    assert sizes == [(160, 30), (80, 30)]
    assert table.bbox == (0.1, 0.3, 0.9, 0.4) and table.cells == [["a", "b"]] and table.label == "table"
    assert math.tex == "x^2" and math.text == "x2"
