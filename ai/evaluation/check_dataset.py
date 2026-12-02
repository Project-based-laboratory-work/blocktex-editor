"""
データセットの正解が正しく付いたかを確かめる。新しい書き方を足したときに、目印の付け忘れ・置き方のずれを見つけるため。

    python -m evaluation.check_dataset evaluation/data/fonts_dev            # 数だけ
    python -m evaluation.check_dataset evaluation/data/fonts_dev --images   # 正解の枠をページに重ねた PNG も作る

- 入らない文字: どの正解の枠にも入らない文字（空白を除く）。目印の付け忘れ。0 であるべき
- 重なる文字: 2つ以上の正解の枠に入る文字。目印の置き方のずれ。0 であるべき

文字は中心が枠の中にあれば「入る」とする。どちらかが 0 でなければ、終了コード 1 で終わる。
文字の無いページ（組版の崩れで白紙のページができたなど）も数えて出す。図だけのページもありうるので、終了コードには入れない。
--images の PNG は <データセット>/check/<ケース>-p<ページ>.png。正解の枠を青、入らない文字を赤、重なる文字を橙で囲む。
"""
import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw

from common.ir import denormalize_bbox, load_ir
from evaluation.ground_truth import Glyph, PtBox, read_glyphs
from evaluation.images import SITE_DPI


@dataclass
class CaseCheck:
    """1ケースを確かめた結果"""
    case_id: str
    missing: list[Glyph] = field(default_factory=list)      # どの正解にも入らない文字
    overlapping: list[Glyph] = field(default_factory=list)  # 2つ以上の正解に入る文字
    empty_pages: list[int] = field(default_factory=list)    # 文字が1つも無いページ（1始まり）

    @property
    def ok(self) -> bool:
        return not self.missing and not self.overlapping


def _center_in(g: Glyph, box: PtBox) -> bool:
    x = (g.bbox[0] + g.bbox[2]) / 2
    y = (g.bbox[1] + g.bbox[3]) / 2
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def gt_boxes(case_dir: Path) -> dict[int, list[PtBox]]:
    """正解の枠を、ページ（1始まり）ごとに pt で返す"""
    doc = load_ir(str(case_dir / "gt.labeled.json"))
    return {page.page: [denormalize_bbox(el.bbox, page.width, page.height) for el in page.elements] for page in doc.pages}


def check_case(case_dir: Path) -> CaseCheck:
    """1ケースの PDF の文字を、正解の枠に入る数で分ける"""
    boxes = gt_boxes(case_dir)
    result = CaseCheck(case_dir.name)
    glyphs = read_glyphs(str(case_dir / "input.pdf"))
    with pymupdf.open(str(case_dir / "input.pdf")) as doc:
        n_pages = len(doc)
    pages_with_text = {g.page for g in glyphs if g.c.strip()}
    result.empty_pages = [p for p in range(1, n_pages + 1) if p not in pages_with_text]
    for g in glyphs:
        if not g.c.strip():
            continue
        hits = sum(_center_in(g, box) for box in boxes.get(g.page, []))
        if hits == 0:
            result.missing.append(g)
        elif hits > 1:
            result.overlapping.append(g)
    return result


def draw_case(case_dir: Path, result: CaseCheck, out_dir: Path) -> list[Path]:
    """正解の枠と、入らない・重なる文字をページの画像に重ねて保存する"""
    out_dir.mkdir(parents=True, exist_ok=True)
    boxes = gt_boxes(case_dir)
    scale = SITE_DPI / 72
    paths = []
    with pymupdf.open(str(case_dir / "input.pdf")) as doc:
        for i, page in enumerate(doc):
            page_no = i + 1
            pix = page.get_pixmap(dpi=SITE_DPI)
            image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            draw = ImageDraw.Draw(image)
            marks = [(b, "#1f6feb") for b in boxes.get(page_no, [])]
            marks += [(g.bbox, "#e5534b") for g in result.missing if g.page == page_no]
            marks += [(g.bbox, "#d29922") for g in result.overlapping if g.page == page_no]
            for box, color in marks:
                draw.rectangle([v * scale for v in box], outline=color, width=2)
            path = out_dir / f"{result.case_id}-p{page_no}.png"
            image.save(path)
            paths.append(path)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="データセットの正解に、入らない文字・重なる文字が無いかを確かめる")
    parser.add_argument("dataset", help="データセットのフォルダ（例: evaluation/data/fonts_dev）")
    parser.add_argument("--images", action="store_true", help="正解の枠をページに重ねた PNG を <データセット>/check/ に作る")
    args = parser.parse_args(argv)

    dataset_dir = Path(args.dataset)
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    missing = overlapping = empty = 0
    for case in manifest["cases"]:
        case_dir = dataset_dir / "cases" / case["id"]
        result = check_case(case_dir)
        missing += len(result.missing)
        overlapping += len(result.overlapping)
        empty += len(result.empty_pages)
        if result.empty_pages:
            print(f"{case['id']}: 文字の無いページ {result.empty_pages}")
        if not result.ok:
            sample = "".join(g.c for g in (result.missing + result.overlapping)[:20])
            print(f"{case['id']}: 入らない {len(result.missing)} / 重なる {len(result.overlapping)}（例: {sample}）")
        if args.images:
            draw_case(case_dir, result, dataset_dir / "check")
    print(f"{len(manifest['cases'])}件: 入らない文字 {missing}、重なる文字 {overlapping}（文字の無いページ {empty}）")
    return 0 if missing == 0 and overlapping == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
