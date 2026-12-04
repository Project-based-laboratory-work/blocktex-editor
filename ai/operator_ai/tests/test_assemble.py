from dataclasses import dataclass

import pytest
from PIL import Image

from common.ir import Element, validate
from operator_ai import assemble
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


# ---------------------------------------------------------------------------
# 入口（predict）とモデルの読み込み
# ---------------------------------------------------------------------------


@pytest.fixture
def fresh_models(monkeypatch):
    """読み込み済みのモデルを空にし、文字・表・数式のモデルを偽物に差し替える"""
    monkeypatch.setattr(assemble, "_loaded", {})
    calls = []

    def fake_loader():
        calls.append(1)
        return lambda image, bbox: Element(kind="table", bbox=bbox, label="table", cells=[["a", "b"]])

    def broken_loader():
        raise ImportError("paddleocr が入っていない")

    def fake_text_loader():
        calls.append("text")
        return lambda image_path, blocks: [TextResult(lines=[ln.text for ln in b.lines], label="caption") for b in blocks]

    monkeypatch.setattr(assemble, "TABLE_MODELS", {"paddle": fake_loader, "broken": broken_loader, "none": None})
    monkeypatch.setattr(assemble, "TEXT_MODELS", {"chihiro": fake_text_loader, "broken": broken_loader, "none": None})

    def fake_math_loader():
        calls.append("math")
        return lambda crop: " \\frac{1}{2} "

    monkeypatch.setattr(assemble, "MATH_MODELS", {"paddle": fake_math_loader, "broken": broken_loader, "none": None})
    return calls


def test_models_are_loaded_once(fresh_models):
    first, errors = assemble.load_models("paddle")
    second, _ = assemble.load_models("paddle")
    assert errors == [] and first.read_table is second.read_table and first.read_text is second.read_text
    assert first.read_math is second.read_math
    assert fresh_models == ["text", 1, "math"]


def test_none_calls_no_model(fresh_models):
    models, errors = assemble.load_models("none", text="none", math="none")
    assert models.read_table is None and models.read_text is None and models.read_math is None
    assert errors == [] and fresh_models == []


def test_unknown_table_model_is_rejected(fresh_models):
    with pytest.raises(ValueError):
        assemble.load_models("tatami")
    with pytest.raises(ValueError):
        assemble.load_models("paddle", text="tatami")
    with pytest.raises(ValueError):
        assemble.load_models("paddle", math="tatami")


def table_plan(tmp_path):
    path = tmp_path / "page.png"
    Image.new("RGB", (200, 300), "white").save(path)
    return plan([text_block(["表1 結果"]), Block(bbox=(0.1, 0.3, 0.9, 0.4), kind="table", route="table"),
                 Block(bbox=(0.3, 0.5, 0.7, 0.6), kind="text", route="math", lines=lines(["1/2"], 0.5))], str(path))


def test_predict_writes_table_model_result(fresh_models, tmp_path, monkeypatch):
    monkeypatch.setattr(assemble, "plan_image", lambda image_path, setting=None: table_plan(tmp_path))
    doc = assemble.predict("page.png")
    table = doc.pages[0].elements[1]
    assert table.cells == [["a", "b"]] and table.bbox == (0.1, 0.3, 0.9, 0.4)
    assert doc.params["table"] == "paddle" and "errors" not in doc.params
    assert validate(doc) == []


def test_predict_writes_math_model_result(fresh_models, tmp_path, monkeypatch):
    monkeypatch.setattr(assemble, "plan_image", lambda image_path, setting=None: table_plan(tmp_path))
    doc = assemble.predict("page.png")
    math = doc.pages[0].elements[2]
    assert math.label == "math" and math.tex == "\\frac{1}{2}" and math.text == "1/2"
    assert doc.params["math"] == "paddle" and "errors" not in doc.params
    assert validate(doc) == []


def test_predict_without_math_model_keeps_page(fresh_models, tmp_path, monkeypatch):
    monkeypatch.setattr(assemble, "plan_image", lambda image_path, setting=None: table_plan(tmp_path))
    for name in ("broken", "none"):
        doc = assemble.predict("page.png", math=name)
        math = doc.pages[0].elements[2]
        assert math.label == "math" and math.tex is None and math.text == "1/2"  # 数式は tex なし・OCR の文字のまま
        assert doc.pages[0].elements[1].cells == [["a", "b"]]  # ほかのモデルはそのまま呼ぶ
    assert doc.params["math"] == "none" and "errors" not in doc.params


def test_predict_writes_text_model_label(fresh_models, tmp_path, monkeypatch):
    monkeypatch.setattr(assemble, "plan_image", lambda image_path, setting=None: table_plan(tmp_path))
    doc = assemble.predict("page.png")
    caption = doc.pages[0].elements[0]
    assert caption.label == "caption" and caption.text == "表1 結果"
    assert doc.params["text"] == "chihiro"


def test_predict_without_text_model_keeps_ocr_text(fresh_models, tmp_path, monkeypatch):
    monkeypatch.setattr(assemble, "plan_image", lambda image_path, setting=None: table_plan(tmp_path))
    doc = assemble.predict("page.png", text="broken")
    caption = doc.pages[0].elements[0]
    assert caption.label is None and caption.text == "表1 結果"
    assert doc.params["errors"] == ["text:broken: ImportError: paddleocr が入っていない"]
    assert doc.pages[0].elements[1].cells == [["a", "b"]]


def test_predict_without_table_model_keeps_page(fresh_models, tmp_path, monkeypatch):
    monkeypatch.setattr(assemble, "plan_image", lambda image_path, setting=None: table_plan(tmp_path))
    doc = assemble.predict("page.png", table="broken")
    table = doc.pages[0].elements[1]
    assert table.kind == "table" and table.cells is None
    assert doc.params["errors"] == ["table:broken: ImportError: paddleocr が入っていない"]


def test_table_text_joins_cells_like_truth():
    el = Element(kind="table", bbox=(0, 0, 1, 1), label="table", cells=[["誤差", "XY-cut"], ["84.5", ""]])
    assert assemble.table_text(el) == "誤差 XY-cut\n84.5 "


def test_plain_table_is_one_without_wrapped_cells():
    assert assemble.is_plain_table("出力 文書\n30.7 95.3\n67.3 65.8")
    assert not assemble.is_plain_table("出力 結果\n20.0 その結果、パラメータを\n入力の誤差を述べる。")


def test_report_all_shows_both_ways_and_model_counts():
    from operator_ai.assemble import ALL_KEYS, report_all

    summary = {k: 0.5 for k in ALL_KEYS}
    r = {"n": 2, "problems": 0, "model_errors": {"math": 1}, "seconds": 3.0, "math_pairs": 4, "math_tex": 3,
         "table_pairs": 1, "table_errors": 1, "table_chars": 10,
         "summary": {"off": {**summary, "math_ter": None}, "on": summary},
         "page_cer": {"off": 0.2, "on": 0.1},
         "labels": {"math": {"n_gt": 4, "n_pred": 4, "found_rate": 1.0, "recall": 0.75, "precision": 0.75, "f1": 0.75}}}
    text = report_all(r)
    assert "| モデルを呼ばない | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | — | 0.200 |" in text
    assert "tex が入った割合 0.750" in text
    assert "文字の CER 0.100" in text
    assert "1.500 秒" in text
    assert "math 1" in text
