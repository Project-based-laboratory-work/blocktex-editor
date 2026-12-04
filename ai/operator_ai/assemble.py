"""
② オペレータの最後：振り分けたブロック（Plan）から、各モデルを呼んでラベル付きIRを書く（DESIGN.md「オペレータが返すもの」）。

    python -m operator_ai.assemble 画像 [--out 出力.ir.json] [--ocr tesseract:invert]   # 1枚をラベル付きIRにする
    python -m operator_ai.assemble --eval val    # 保存した OCR の結果で採点する（up2 のままと ① が選んだ OCR を比べる）
    python -m operator_ai.assemble --eval val --table paddle   # 表のモデルをつないで、表の中身を採点する
    python -m operator_ai.assemble --eval val --all            # 文字・表・数式のモデルを全部つないで採点する
    python -m operator_ai.assemble 画像 --math none             # 数式のモデルを呼ばない（数式は tex なし）

評価の登録簿（evaluation/models.json）・エディタからは predict(画像) を呼ぶ
（文字のモデルは既定で chihiro の text_model、表のモデルは既定で paddle_table、数式のモデルは既定で paddle_math）。

流れ：① オペレータ（train.py のモデル）で OCR の設定を選ぶ → up2 でレイアウト解析・振り分け
     → 文字だけ ① が選んだ OCR の行に入れ替える → 各モデルを呼んで IR を書く

モデルはまだ揃っていないので、Models に渡したものだけ呼ぶ。渡さなかった・失敗したモデルのブロックは、
DESIGN.md の表の「モデルを呼ばなかった・失敗したとき」のとおりに書く（OCR の文字のまま、表は箱だけ、数式は tex なし）。
"""

import argparse
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from common.ir import Bbox, Element, IRDocument, Page, Run, denormalize_bbox, to_dict, validate
from operator_ai.pipeline import LINE_MATCH_MIN_OVERLAP, Block, Line, Plan, TextBlock, TextResult

ReadText = Callable[[str, list[TextBlock]], list[TextResult]]
ReadTable = Callable[[Image.Image, Bbox], Element]  # 切り抜いた表 → kind="table" の Element
ReadMath = Callable[[Image.Image], "str | None"]  # 切り抜いた数式 → LaTeX（$ なし）か None


@dataclass
class Models:
    """オペレータが呼ぶモデル。None のモデルは呼ばない"""

    read_text: ReadText | None = None  # 文字のモデル（chihiro。中で太字のモデルも呼ぶ）
    read_table: ReadTable | None = None  # 表のモデル（image_table.predict.table_element などを包んだもの）
    read_math: ReadMath | None = None  # 数式のモデル（paddle_math）


# ---------------------------------------------------------------------------
# 太字の結果を runs にする（DESIGN.md「返ってきたものを IR に書く決めごと」）
# ---------------------------------------------------------------------------

def _overlap(a: Bbox, b: Bbox) -> float:
    """上下の重なりを、低いほうの行の高さで割ったもの"""
    shared = min(a[3], b[3]) - max(a[1], b[1])
    lower = min(a[3] - a[1], b[3] - b[1])
    return shared / lower if lower > 0 else 0.0


def bold_lines(ocr_lines: list[Line], box_result: Any) -> list[bool] | None:
    """OCR の行ごとに太字か。1行でも太字のモデルの行と対応しなければ None"""
    measured = list(getattr(box_result, "lines", None) or [])
    out = []
    for line in ocr_lines:
        best = max(measured, key=lambda m: _overlap(line.bbox, m.bbox), default=None)
        if best is None or _overlap(line.bbox, best.bbox) < LINE_MATCH_MIN_OVERLAP:
            return None
        out.append(best.bold is True)
    return out


def bold_runs(texts: list[str], bolds: list[bool]) -> list[Run] | None:
    """行の文字と行ごとの太字から runs を作る。太字の行が無ければ None。"\\n" は装飾なしの run に入れる"""
    if not any(bolds):
        return None
    pieces: list[tuple[str, bool]] = []
    for k, (text, bold) in enumerate(zip(texts, bolds)):
        if k > 0:
            pieces.append(("\n", False))
        if text:
            pieces.append((text, bold))
    runs: list[Run] = []
    for text, bold in pieces:
        if runs and (runs[-1].bold is True) == bold:
            runs[-1].text += text
        else:
            runs.append(Run(text=text, bold=True if bold else None))
    return runs


# ---------------------------------------------------------------------------
# ブロック → 要素
# ---------------------------------------------------------------------------

def text_element(block: Block, result: TextResult | None) -> Element:
    """text・code・math（文字のまま）のブロックを要素にする"""
    lines = block.lines or []
    texts = [ln.text for ln in lines]
    label = "code" if block.route == "code" else None
    if block.route == "math":
        label = "math"
    if result is None:
        return Element(kind="text", bbox=block.bbox, text="\n".join(texts), label=label)

    if len(result.lines) == len(texts):
        texts = result.lines
    if block.route == "text":
        label = result.label
    el = Element(kind="text", bbox=block.bbox, text="\n".join(texts), label=label,
                 level=result.level if label == "heading" else None)
    box = result.bold
    if box is not None and label != "code":
        el.bold = box.bold if isinstance(getattr(box, "bold", None), bool) else None
        bolds = bold_lines(lines, box)
        if bolds is not None:
            el.runs = bold_runs(texts, bolds)
    return el


def crop(image: Image.Image, bbox: Bbox) -> Image.Image:
    x0, y0, x1, y1 = denormalize_bbox(bbox, image.width, image.height)
    return image.crop((int(x0), int(y0), int(round(x1)), int(round(y1))))


def build_ir(plan: Plan, models: Models | None = None, image: Image.Image | None = None) -> IRDocument:
    """Plan からラベル付きIRを作る。モデルの中の例外は params["errors"] に残し、ページは止めない"""
    models = models or Models()
    errors: list[str] = []

    text_results: dict[int, TextResult] = {}
    text_ids = [i for i, b in enumerate(plan.blocks) if b.route in ("text", "code")]
    if models.read_text and text_ids:
        asked = [TextBlock(bbox=plan.blocks[i].bbox, lines=plan.blocks[i].lines or [], code=plan.blocks[i].route == "code")
                 for i in text_ids]
        try:
            got = models.read_text(plan.image_path, asked)
            if len(got) != len(asked):
                raise ValueError(f"{len(asked)} ブロック渡して {len(got)} 個返ってきた")
            text_results = dict(zip(text_ids, got))
        except Exception as e:  # noqa: BLE001  モデルの失敗でページを止めない
            errors.append(f"text: {type(e).__name__}: {e}")

    needs_image = (models.read_table and any(b.route == "table" for b in plan.blocks)) or \
                  (models.read_math and any(b.route == "math" for b in plan.blocks))
    if needs_image and image is None:
        image = Image.open(plan.image_path).convert("RGB")

    elements = []
    for i, block in enumerate(plan.blocks):
        if block.route == "figure":
            elements.append(Element(kind="figure", bbox=block.bbox, label="figure"))
        elif block.route == "table":
            el = Element(kind="table", bbox=block.bbox, label="table")
            if models.read_table:
                try:
                    el = replace(models.read_table(crop(image, block.bbox), block.bbox), bbox=block.bbox, label="table")
                except Exception as e:  # noqa: BLE001
                    errors.append(f"table {i}: {type(e).__name__}: {e}")
            elements.append(el)
        else:
            el = text_element(block, text_results.get(i))
            if block.route == "math" and models.read_math:
                try:
                    tex = models.read_math(crop(image, block.bbox))
                    el.tex = tex.strip() if isinstance(tex, str) and tex.strip() else None
                except Exception as e:  # noqa: BLE001
                    errors.append(f"math {i}: {type(e).__name__}: {e}")
            elements.append(el)

    params: dict[str, Any] = {"ocr": plan.ocr}
    if errors:
        params["errors"] = errors
    page = Page(page=1, width=plan.width, height=plan.height, unit="px", elements=elements)
    return IRDocument(source=Path(plan.image_path).name, extractor="operator", structurer="operator",
                      pages=[page], params=params)


def choose_setting(image_path: str) -> str:
    """① オペレータ：画像の特徴量から OCR の設定を選ぶ（train.py で保存したモデル）。モデルが無ければ up2"""
    from operator_ai import layout
    from operator_ai.features import measure
    from operator_ai.train import MODEL_PATH, choose

    if not MODEL_PATH.exists():
        return ":".join(layout.LAYOUT_OCR)
    return choose(measure(str(image_path)))


def plan_blocks(image, paragraphs: Page, layout_lines: Page, chosen_lines: Page | None) -> list[Block]:
    """レイアウト解析（up2）→ 振り分け → ① が選んだ OCR の行に入れ替える（up2 のときは入れ替えない）。
    振り分けは up2 の行で決める（しきい値を up2 で決めたため）。入れ替えるのは文字だけ"""
    from operator_ai import layout
    from operator_ai.route import assign_routes

    blocks = assign_routes(layout.analyze(image, paragraphs, layout_lines), image)
    if chosen_lines is not None:
        blocks = layout.attach_lines(blocks, layout.ocr_lines(chosen_lines))
    return blocks


def plan_image(image_path: str, setting: str | None = None) -> Plan:
    """画像1枚 → ① で OCR の設定を選ぶ → レイアウト解析・振り分け → Plan。setting を渡すと ① を飛ばす"""
    from operator_ai import layout
    from operator_ai.score_all import parse_setting, run_ocr, run_tesseract

    setting = setting or choose_setting(image_path)
    up2 = run_tesseract(layout.LAYOUT_OCR[1], str(image_path))
    chosen = None
    if setting != ":".join(layout.LAYOUT_OCR):
        chosen = run_ocr(*parse_setting(setting), str(image_path)).lines.pages[0]
    image = layout.load_rgb(image_path)
    blocks = plan_blocks(image, up2.paragraphs.pages[0], up2.lines.pages[0], chosen)
    return Plan(image_path=str(image_path), width=image.shape[1], height=image.shape[0], ocr=setting, blocks=blocks)


def run(image_path: str, models: Models | None = None, setting: str | None = None) -> IRDocument:
    """画像 → ラベル付きIR（呼ぶモデルを渡す）"""
    return build_ir(plan_image(image_path, setting), models)


# ---------------------------------------------------------------------------
# 入口（評価の登録簿 evaluation/models.json の entry から呼ぶ。エディタで画像を読み込んだときもここ）
# ---------------------------------------------------------------------------

def chihiro_text_reader() -> ReadText:
    """文字のモデル（chihiro の text_model。中で太字のモデルも呼ぶ）。
    PR #83 で operator_ai/text_model/ に移るので、そちらを先に探し、無ければ今の場所（ai/text_model/）を使う"""
    try:
        from operator_ai.text_model import read_text
    except ModuleNotFoundError as e:
        if e.name not in ("operator_ai.text_model",):
            raise
        from text_model import read_text
    return read_text


TEXT_MODELS: dict[str, Callable[[], ReadText] | None] = {"chihiro": chihiro_text_reader, "none": None}


def paddle_table_reader() -> ReadTable:
    """表のモデル（paddle_table）。読み込みが重いので、load_models から1回だけ呼ぶ"""
    from paddle_table.predict import PaddleTable

    table = PaddleTable()
    return lambda image, bbox: table.element(image, bbox=bbox)


TABLE_MODELS: dict[str, Callable[[], ReadTable] | None] = {"paddle": paddle_table_reader, "none": None}


def paddle_math_reader() -> ReadMath:
    """数式のモデル（paddle_math。PaddleOCR の数式の認識）。読み込みが重いので、load_models から1回だけ呼ぶ"""
    from paddle_math.predict import PaddleMath

    return PaddleMath().read


MATH_MODELS: dict[str, Callable[[], ReadMath] | None] = {"paddle": paddle_math_reader, "none": None}

_loaded: dict[str, Any] = {}  # 読み込んだモデル（名前 → モデル）。読み込めなかったときは理由の文字列


def _load(key: str, loader: Callable[[], Any]) -> Any:
    if key not in _loaded:
        try:
            _loaded[key] = loader()
        except Exception as e:  # noqa: BLE001  モデルが無くてもページは読む（そのモデルを呼ばないだけ）
            _loaded[key] = f"{key}: {type(e).__name__}: {e}"
    return _loaded[key]


def _pick(kind: str, name: str, choices: dict[str, Callable[[], Any] | None], errors: list[str]) -> Any:
    """名前のモデルを読み込む。"none" なら None。読み込めなければ None にして、理由を errors に足す"""
    if name not in choices:
        raise ValueError(f"{kind}={name!r} は無い（使えるのは {', '.join(choices)}）")
    loader = choices[name]
    if loader is None:
        return None
    got = _load(f"{kind}:{name}", loader)
    if isinstance(got, str):
        errors.append(got)
        return None
    return got


def load_models(table: str = "paddle", text: str = "chihiro", math: str = "paddle") -> tuple[Models, list[str]]:
    """名前からモデルを揃える（2回目からは読み込み済みを使う）。読み込めなかったモデルは呼ばず、理由を返す"""
    errors: list[str] = []
    read_text = _pick("text", text, TEXT_MODELS, errors)
    read_table = _pick("table", table, TABLE_MODELS, errors)
    read_math = _pick("math", math, MATH_MODELS, errors)
    return Models(read_text=read_text, read_table=read_table, read_math=read_math), errors


def predict(image_path: str, table: str = "paddle", ocr: str | None = None, text: str = "chihiro",
            math: str = "paddle") -> IRDocument:
    """画像1枚 → ラベル付きIR（1ページ）。text は文字のモデル（chihiro / none）、table は表のモデル（paddle / none）、
    math は数式のモデル（paddle / none）、ocr を渡すと ① を飛ばす"""
    models, errors = load_models(table, text, math)
    doc = run(image_path, models, setting=ocr)
    doc.params["text"] = text
    doc.params["table"] = table
    doc.params["math"] = math
    if errors:
        doc.params["errors"] = errors + doc.params.get("errors", [])
    return doc


# ---------------------------------------------------------------------------
# 採点（保存した OCR の結果を使う）
# ---------------------------------------------------------------------------

LABELS_TO_REPORT = ("code", "math", "table", "figure")
WAYS = {"up2": "OCR は up2 のまま", "chosen": "① が選んだ OCR の行に入れ替え"}


@dataclass
class SavedCase:
    """採点用の1枚分（OCR は score_all の保存から読む）"""

    case: str
    truth: IRDocument
    image_path: Path
    image: Any  # RGB の ndarray
    paragraphs: Page  # up2 の段落
    lines: Page  # up2 の行
    setting: str  # ① が選んだ設定
    chosen: Page | None  # ① が選んだ設定の行（up2 を選んだときは None）

    def plan(self, way: str = "chosen") -> Plan:
        """way="up2" は OCR を up2 のまま、"chosen" は ① が選んだ OCR の行に入れ替える"""
        from operator_ai import layout

        use = self.chosen if way == "chosen" else None
        gt = self.truth.pages[0]
        return Plan(image_path=str(self.image_path), width=int(gt.width), height=int(gt.height),
                    ocr=":".join(layout.LAYOUT_OCR) if use is None else self.setting,
                    blocks=plan_blocks(self.image, self.paragraphs, self.lines, use))


def saved_cases(dataset: str, limit: int | None = None):
    """データセットの画像を1枚ずつ、正解・保存した OCR・① が選んだ設定と一緒に返す"""
    import cv2

    from common.ir import load_ir
    from operator_ai import layout
    from operator_ai.evaluate import load_features
    from operator_ai.score_all import parse_setting
    from operator_ai.train import choose

    root = Path("image_dataset/data") / dataset
    ocr_root = Path("operator_ai/data") / dataset / "ocr"
    up2_dir = ocr_root.joinpath(*layout.LAYOUT_OCR)
    features = load_features(Path("operator_ai/results") / dataset / "features.csv")
    up2_name = ":".join(layout.LAYOUT_OCR)
    for path in sorted((root / "truth").glob("*.ir.json"))[:limit]:
        case = path.name.removesuffix(".ir.json")
        image_path = next(root.glob(f"images/{case}.*"))
        setting = choose(dict(features[case]))
        chosen = None
        if setting != up2_name:
            chosen = load_ir(str(ocr_root.joinpath(*parse_setting(setting)) / f"{case}.lines.ir.json")).pages[0]
        yield SavedCase(case=case, truth=load_ir(str(path)), image_path=image_path,
                        image=cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB),
                        paragraphs=load_ir(str(up2_dir / f"{case}.ir.json")).pages[0],
                        lines=load_ir(str(up2_dir / f"{case}.lines.ir.json")).pages[0],
                        setting=setting, chosen=chosen)


def evaluate(dataset: str, limit: int | None = None) -> dict:
    """モデルを呼ばない（全部「呼ばなかったとき」の書き方）ラベル付きIRを、正解と比べる。
    OCR を up2 のままにしたときと、① が選んだ設定の行に入れ替えたときを並べる。ページ全体の CER も測る"""
    from evaluation.metrics import Counts, count_document, label_scores, summarize
    from operator_ai.score_all import page_char_errors

    counts = {w: Counts() for w in WAYS}
    page = {w: [0, 0] for w in WAYS}  # [誤り, 文字数]
    picked: dict[str, int] = {}
    problems = 0
    n = 0
    for saved in saved_cases(dataset, limit):
        n += 1
        truth = saved.truth
        gt = truth.pages[0]
        picked[saved.setting] = picked.get(saved.setting, 0) + 1
        for way in WAYS:
            doc = build_ir(saved.plan(way))
            problems += len(validate(doc))
            count_document(doc, truth, counts[way])
            e = page_char_errors(doc.pages[0], gt)
            page[way][0] += e["errors"]
            page[way][1] += e["chars"]
    return {"n": n, "problems": problems, "picked": picked,
            "summary": {w: summarize(c) for w, c in counts.items()},
            "page_cer": {w: e / max(n, 1) for w, (e, n) in page.items()},
            "labels": {k: v for k, v in label_scores(counts["chosen"]).items() if k in LABELS_TO_REPORT}}


def report(result: dict) -> str:
    keys = ("precision", "recall", "f1", "miou", "order_acc", "cer", "label_acc")
    rows = ["| | " + " | ".join(keys) + " | ページ全体の CER |", "|---|" + "---|" * (len(keys) + 1)]
    for way, title in WAYS.items():
        s = result["summary"][way]
        rows.append(f"| {title} | " + " | ".join("—" if s[k] is None else f"{s[k]:.3f}" for k in keys)
                    + f" | {result['page_cer'][way]:.3f} |")
    picked = "、".join(f"{k} {v}" for k, v in sorted(result["picked"].items(), key=lambda t: -t[1]))
    rows += ["", f"① が選んだ設定（枚数）: {picked}", "", f"IR の決めごとに合わない要素: {result['problems']}", "",
             "ラベルごと（① が選んだ OCR の行に入れ替えたもの）", "",
             "| label | 正解の数 | 予測の数 | 見つけた割合 | recall | precision | f1 |", "|---|---|---|---|---|---|---|"]
    for label, v in result["labels"].items():
        cells = ["—" if v[k] is None else f"{v[k]:.2f}" for k in ("found_rate", "recall", "precision", "f1")]
        rows.append(f"| {label} | {v['n_gt']} | {v['n_pred']} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def table_text(el: Element) -> str:
    """表の要素の文字。正解（image_dataset）の表の text と同じく、セルを空白・行を改行でつなぐ"""
    return "\n".join(" ".join(row) for row in el.cells or [])


def is_plain_table(truth_text: str) -> bool:
    """正解の表の text で、どの行も同じ数の語に分かれる（セルの中で折り返していないとみなせる）か。
    正解の text は見た目の行で区切るので、折り返した表では行の数が表の行の数と合わない"""
    counts = {len(line.split()) for line in truth_text.split("\n")}
    return len(counts) == 1


def evaluate_tables(dataset: str, limit: int | None = None, table: str = "paddle") -> dict:
    """表のモデルをつないだときの表の中身を、正解と比べる（① が選んだ OCR の行に入れ替えたもの）。
    image_dataset の正解の表には cells が無く、text（セルを空白・行を改行でつないだもの）だけなので、
    表の文字の CER（空白・改行は無視）と、折り返しの無い表（is_plain_table）だけ行の数で比べる"""
    import time

    from evaluation.metrics import char_errors, match

    models, errors = load_models(table, text="none")  # 表の中身だけ採点する
    if errors:
        raise SystemExit(errors[0])
    r = {"n": 0, "gt": 0, "pred": 0, "pairs": 0, "filled": 0, "plain": 0, "rows_ok": 0, "errors": 0, "chars": 0,
         "model_errors": 0, "seconds": 0.0, "called": 0}
    for saved in saved_cases(dataset, limit):
        r["n"] += 1
        plan = saved.plan("chosen")
        n_tables = sum(b.route == "table" for b in plan.blocks)
        start = time.perf_counter()
        doc = build_ir(plan, models)
        if n_tables:
            r["seconds"] += time.perf_counter() - start
            r["called"] += n_tables
        r["model_errors"] += sum(e.startswith("table") for e in doc.params.get("errors", []))
        preds = [el for el in doc.pages[0].elements if el.kind == "table"]
        gts = [el for el in saved.truth.pages[0].elements if el.kind == "table" and el.text is not None]
        r["pred"] += len(preds)
        r["gt"] += len(gts)
        for i, j in match([p.bbox for p in preds], [g.bbox for g in gts]):
            p, g = preds[i], gts[j]
            r["pairs"] += 1
            r["filled"] += int(bool(p.cells))
            if is_plain_table(g.text):
                r["plain"] += 1
                r["rows_ok"] += int(bool(p.cells) and len(p.cells) == len(g.text.split("\n")))
            e, c = char_errors(table_text(p), g.text)
            r["errors"] += e
            r["chars"] += c
    return r


def report_tables(r: dict, table: str) -> str:
    def ratio(a, b):
        return f"{a / b:.3f}" if b else "—"

    return "\n".join([
        f"表のモデル: {table}",
        "",
        "| 正解の表 | 表と振り分けた数 | 対応した数 | 中身が入った割合 | 行の数が合う割合（折り返しの無い表） | 表の文字の CER | 1つあたりの時間 | モデルのエラー |",
        "|---|---|---|---|---|---|---|---|",
        f"| {r['gt']} | {r['pred']} | {r['pairs']} | {ratio(r['filled'], r['pairs'])} | {ratio(r['rows_ok'], r['plain'])}（{r['plain']}個） "
        f"| {ratio(r['errors'], r['chars'])} | {ratio(r['seconds'], r['called'])} 秒 | {r['model_errors']} |",
    ])  # fmt: skip


ALL_WAYS = {"off": "モデルを呼ばない", "on": "全部のモデルをつなぐ"}
ALL_KEYS = ("f1", "miou", "label_acc", "level_acc", "cer", "math_ter")
ALL_LABELS = ("paragraph", "heading", "list", "caption", "title", "author", "date", "other",
              "code", "math", "table", "figure")


def evaluate_all(dataset: str, limit: int | None = None) -> dict:
    """文字・表・数式のモデルを全部つないだ IR（predict と同じ）を、モデルを呼ばない IR と並べて正解と比べる。
    ① が選んだ OCR の行に入れ替えたもの。数式は tex のトークン誤り率（math_ter）と tex が入った割合、
    表は表の文字の CER（evaluate_tables と同じ数え方。image_dataset の正解の表は cells を持たないため）"""
    import time

    from evaluation.metrics import Counts, char_errors, count_document, label_scores, match, summarize
    from operator_ai.score_all import page_char_errors

    models, errors = load_models()
    if errors:
        raise SystemExit(errors[0])
    counts = {w: Counts() for w in ALL_WAYS}
    page = {w: [0, 0] for w in ALL_WAYS}
    r = {"n": 0, "problems": 0, "model_errors": {}, "seconds": 0.0,
         "math_pairs": 0, "math_tex": 0, "table_pairs": 0, "table_errors": 0, "table_chars": 0}
    for saved in saved_cases(dataset, limit):
        r["n"] += 1
        plan = saved.plan("chosen")
        gt = saved.truth.pages[0]
        start = time.perf_counter()
        docs = {"on": build_ir(plan, models)}
        r["seconds"] += time.perf_counter() - start
        docs["off"] = build_ir(plan)
        for way, doc in docs.items():
            r["problems"] += len(validate(doc))
            count_document(doc, saved.truth, counts[way])
            e = page_char_errors(doc.pages[0], gt)
            page[way][0] += e["errors"]
            page[way][1] += e["chars"]
        on = docs["on"].pages[0].elements
        for message in docs["on"].params.get("errors", []):
            kind = message.split(" ")[0].rstrip(":")
            r["model_errors"][kind] = r["model_errors"].get(kind, 0) + 1
        pairs = match([el.bbox for el in on], [el.bbox for el in gt.elements])
        for i, j in pairs:
            p, g = on[i], gt.elements[j]
            if g.tex is not None and p.label == "math":
                r["math_pairs"] += 1
                r["math_tex"] += int(p.tex is not None)
            if g.kind == "table" and p.kind == "table" and g.text is not None:
                r["table_pairs"] += 1
                e, c = char_errors(table_text(p), g.text)
                r["table_errors"] += e
                r["table_chars"] += c
    r["summary"] = {w: summarize(c) for w, c in counts.items()}
    r["page_cer"] = {w: e / max(n, 1) for w, (e, n) in page.items()}
    r["labels"] = {k: v for k, v in label_scores(counts["on"]).items() if k in ALL_LABELS}
    return r


def report_all(r: dict) -> str:
    def num(v):
        return "—" if v is None else f"{v:.3f}"

    def ratio(a, b):
        return f"{a / b:.3f}" if b else "—"

    rows = ["| | " + " | ".join(ALL_KEYS) + " | ページ全体の CER |", "|---|" + "---|" * (len(ALL_KEYS) + 1)]
    for way, title in ALL_WAYS.items():
        s = r["summary"][way]
        rows.append(f"| {title} | " + " | ".join(num(s[k]) for k in ALL_KEYS) + f" | {r['page_cer'][way]:.3f} |")
    errors = "、".join(f"{k} {v}" for k, v in sorted(r["model_errors"].items())) or "0"
    rows += ["",
             f"数式：正解の数式と対応して数式と振り分けたもの {r['math_pairs']} 個のうち、tex が入った割合 "
             f"{ratio(r['math_tex'], r['math_pairs'])}（math_ter は tex が入ったものだけで数える）",
             f"表：正解の表と対応した表 {r['table_pairs']} 個の文字の CER {ratio(r['table_errors'], r['table_chars'])}",
             f"1枚あたりの時間（モデルを呼ぶところ）：{ratio(r['seconds'], r['n'])} 秒",
             f"モデルのエラー：{errors}",
             f"IR の決めごとに合わない要素：{r['problems']}",
             "",
             "ラベルごと（全部のモデルをつないだもの）",
             "",
             "| label | 正解の数 | 予測の数 | 見つけた割合 | recall | precision | f1 |", "|---|---|---|---|---|---|---|"]
    for label, v in r["labels"].items():
        cells = [num(v[k]) for k in ("found_rate", "recall", "precision", "f1")]
        rows.append(f"| {label} | {v['n_gt']} | {v['n_pred']} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="② オペレータ：振り分けたブロックからラベル付きIRを書く")
    parser.add_argument("image", nargs="?", help="IR にする画像")
    parser.add_argument("--out", help="IR の保存先（省くと標準出力）")
    parser.add_argument("--ocr", help="OCR の設定（例 tesseract:invert）。省くと ① オペレータが選ぶ")
    parser.add_argument("--eval", help="採点するデータセット（例: val）")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--all", action="store_true",
                        help="--eval と一緒に使うと、文字・表・数式のモデルを全部つないで採点する")
    parser.add_argument("--table", choices=list(TABLE_MODELS), default=None,
                        help="表のモデル（省くと paddle）。--eval と一緒に使うと、表の中身を採点する")
    parser.add_argument("--text", choices=list(TEXT_MODELS), default="chihiro",
                        help="文字のモデル（省くと chihiro。none で呼ばない）")
    parser.add_argument("--math", choices=list(MATH_MODELS), default="paddle",
                        help="数式のモデル（省くと paddle。none で呼ばない）")
    args = parser.parse_args()
    if args.eval and args.all:
        result = evaluate_all(args.eval, args.limit)
        print(f"{args.eval}（{result['n']}枚）\n")
        print(report_all(result))
        return
    if args.eval and args.table:
        result = evaluate_tables(args.eval, args.limit, args.table)
        print(f"{args.eval}（{result['n']}枚）\n")
        print(report_tables(result, args.table))
        return
    if args.eval:
        result = evaluate(args.eval, args.limit)
        print(f"{args.eval}（{result['n']}枚）\n")
        print(report(result))
        return
    if not args.image:
        parser.error("画像か --eval を指定してください")
    text = json.dumps(to_dict(predict(args.image, table=args.table or "paddle", ocr=args.ocr, text=args.text, math=args.math)), ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
