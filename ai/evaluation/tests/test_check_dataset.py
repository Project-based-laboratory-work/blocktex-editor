import json
import shutil

from common.ir import load_ir, save_ir
from evaluation.check_dataset import check_case, main


def test_dataset_without_problems(small_dataset, tmp_path, capsys):
    assert main([str(small_dataset)]) == 0
    assert "入らない文字 0、重なる文字 0（文字の無いページ 0）" in capsys.readouterr().out


def test_finds_missing_and_overlapping_characters(small_dataset, tmp_path):
    case_dir = tmp_path / "0000"
    shutil.copytree(small_dataset / "cases" / "0000", case_dir)
    doc = load_ir(str(case_dir / "gt.labeled.json"))
    page = doc.pages[0]
    texts = [el for el in page.elements if el.kind == "text" and el.text]
    removed, doubled = texts[0], texts[-1]
    page.elements = [el for el in page.elements if el is not removed] + [doubled]  # 1つ消して、1つを2回入れる
    save_ir(doc, str(case_dir / "gt.labeled.json"))

    result = check_case(case_dir)
    assert len(result.missing) == len(removed.text.replace("\n", "").replace(" ", ""))
    assert result.overlapping and not result.ok


def test_images_are_written(small_dataset, tmp_path):
    dataset = tmp_path / "small"
    shutil.copytree(small_dataset, dataset)
    main([str(dataset), "--images"])
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    assert (dataset / "check" / f"{manifest['cases'][0]['id']}-p1.png").exists()
