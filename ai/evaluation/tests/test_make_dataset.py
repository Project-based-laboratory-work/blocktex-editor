import json
import random
import shutil

import pymupdf

from common.ir import load_ir, validate
from evaluation.ground_truth import build_ground_truth, compile_tex
from evaluation.synth_doc import Layout, document_files, random_document
import pytest

from evaluation.make_dataset import document_scale, main, make_case, measure_column_widths, parse_features


def test_make_case_writes_files(has_tex, tmp_path):
    case_dir = tmp_path / "0000"
    tags = make_case(random.Random(0), "en", case_dir)
    assert (case_dir / "input.pdf").exists()
    assert (case_dir / "source.tex").exists()
    assert (case_dir / "page-1.png").exists()  # サイトで枠を重ねる下絵
    load_ir(str(case_dir / "gt.labeled.json"), check=True)  # 形式チェックで問題があれば ValueError で止まる
    assert tags["lang"] == "en"
    assert tags["pages"] >= 1
    assert set(tags) == {"lang", "pages", "has_list", "has_title", "has_decoration"}


def test_main_writes_manifest(has_tex, tmp_path):
    out = tmp_path / "synth_test"
    main(["--out", str(out), "--docs", "3"])
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["name"] == "synth_test"
    assert [c["id"] for c in manifest["cases"]] == ["0000", "0001", "0002"]
    assert [c["tags"]["lang"] for c in manifest["cases"]] == ["ja", "en", "ja"]  # 交互に使う


def test_parse_features():
    assert parse_features(None) is None
    assert parse_features("table,math") == {"table", "math"}
    assert "two_column" in parse_features("all")
    with pytest.raises(SystemExit):
        parse_features("tabel")


def test_features_become_tags(has_tex, tmp_path):
    out = tmp_path / "synth_table"
    main(["--out", str(out), "--docs", "2", "--features", "table,two_column", "--rate", "1"])
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["generator"]["features"] == ["table", "two_column"]
    for case in manifest["cases"]:
        assert case["tags"]["has_table"] is True and case["tags"]["columns"] == 2
        gt = load_ir(str(out / "cases" / case["id"] / "gt.labeled.json"), check=True)
        assert any(el.label == "table" for page in gt.pages for el in page.elements)


def test_fonts_become_tags(has_tex, tmp_path):
    out = tmp_path / "synth_fonts"
    main(["--out", str(out), "--docs", "4", "--features", "fonts", "--rate", "1", "--seed", "3"])
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    for case in manifest["cases"]:
        tags = case["tags"]
        assert {"font_ja", "font_en", "font_tt", "fontenc"} <= set(tags)
        tex = (out / "cases" / case["id"] / "source.tex").read_text(encoding="utf-8")
        assert (r"\usepackage[T1]{fontenc}" in tex) == (tags["fontenc"] == "T1")


@pytest.mark.parametrize(
    "layout",
    [
        Layout(cls="jsarticle", engine="uplatex", paper="a5", size="11pt"),
        Layout(cls="jlreq", engine="uplatex", paper="letter", landscape=True, size="14pt", margin="15mm"),
        Layout(cls="article", engine="pdflatex", paper="b5", size="12pt"),
    ],
)
def test_layout_compiles_and_measures(has_tex, tmp_path, layout):
    if shutil.which(layout.engine) is None:
        pytest.skip(f"{layout.engine} が無い")
    for seed in range(100):  # 折り返す列のある表が出る文書を探す
        tex, blocks = random_document(random.Random(seed), "en", {"table"}, None, layout)
        if any(b.measured_wrap_col is not None for b in blocks):
            break
    pdf = compile_tex(tex, tmp_path, document_files(blocks), layout.engine)
    measure_column_widths(str(pdf), blocks)
    table = next(b for b in blocks if b.measured_wrap_col is not None)
    width = table.col_widths[table.measured_wrap_col]
    assert 0.05 < width < 0.6 and sum(w is not None for w in table.col_widths) == 1
    doc = build_ground_truth(str(pdf), blocks, source="input.pdf", scale=document_scale(str(pdf)))
    assert validate(doc) == []
    with pymupdf.open(pdf) as d:
        assert round(d[0].rect.width) in {420, 595, 499, 612, 708, 728, 792}  # 用紙の大きさが変わっている


def test_document_scale(has_tex, tmp_path):
    big = Layout(cls="jsarticle", engine="uplatex", size="14pt")  # \mag で 1.44 倍（本文は 14.4pt）
    tex, blocks = random_document(random.Random(0), "ja", set(), None, big)
    assert document_scale(str(compile_tex(tex, tmp_path, document_files(blocks)))) == pytest.approx(1.2, abs=0.01)  # 14.4pt ÷ 12pt
    plain, plain_blocks = random_document(random.Random(0), "ja")
    other = tmp_path / "plain"
    other.mkdir()
    assert document_scale(str(compile_tex(plain, other, document_files(plain_blocks)))) == 1.0  # 目印の無い文書


def test_layout_becomes_tags(has_tex, tmp_path):
    out = tmp_path / "synth_layout"
    main(["--out", str(out), "--docs", "2", "--features", "layout", "--rate", "1", "--langs", "en"])
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["cases"], "どの文書もコンパイルできなかった"
    for case in manifest["cases"]:
        assert {"cls", "engine", "paper", "orientation", "font_size", "margin"} <= set(case["tags"])


def test_styles_become_tags(has_tex, tmp_path):
    out = tmp_path / "synth_styles"
    main(["--out", str(out), "--docs", "2", "--features", "styles", "--rate", "1"])
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    for case in manifest["cases"]:
        assert {"heading_style", "list_style", "has_quote", "has_link", "has_tabularx", "code_style", "has_run_in", "has_fancyhdr", "has_toc"} <= set(case["tags"])
