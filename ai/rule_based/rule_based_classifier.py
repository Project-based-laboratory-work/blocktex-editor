"""
4-1-2: ルールベースでブロックを タイトル/著者/日付/見出し/段落/キャプション/表/図 に分類するベースライン実装。

ルール:
  1. 表として検出された領域と重なるテキストは "table" として扱う（テキスト自体は重複させない）
  2. 図として検出された領域と重なるテキストは "figure" として扱う
  3. 1ページ目の上の、中央に置かれた短い行の並び（\\maketitle）のうち、一番大きい文字を "title"、
     日付の形のものを "date"、それ以外を "author"（_title_blocks を参照）
  4. ページの一番下の数字だけのブロック（ページ番号）と、一番上の短い1行（ヘッダー）、目次を "other"（_page_furniture・_is_toc を参照）
  5. 残ったテキストのうち、「図1」「Table 2」などで始まるものを "caption"、等幅の書体の文字が多いものを "code"、
     数式の書体の文字がある程度あるものを "math"（上下に続くもの、行番号・分数の数字などの小さな断片もまとめる。_merge_kind を参照）、行頭の記号・番号（「• 」「1. 」「(a) 」）で始まるものと、
     2行以上が太字の見出し語で始まるもの（description）を "list"
  6. 本文フォントサイズより明らかに大きい／太字で、短いものを "heading"。
     番号（「1.1 」）で始まる短い1行と、本文と違う書体（明朝・セリフの本文の中のゴシック・サンセリフ）の短い1行も "heading"
  7. それ以外を "paragraph"

本文フォントサイズは、ページ内で最も多く使われているフォントサイズ（最頻値）を採用する。
分類後のブロックは、2段組みを考慮した読み順（段をまたぐブロックで区切り、左の段→右の段）に並べる。
Transformerによる分類（4-3）の精度比較用ベースラインとして使う。
"""

import sys
import re
from dataclasses import dataclass

from rule_based.pdf_extract import PageBlocks, TextBlock, extract

Bbox = tuple[float, float, float, float]

HEADING_SIZE_RATIO = 1.3  # 本文フォントサイズの何倍から見出しとみなすか
HEADING_MAX_CHARS = 50
# 見出しの番号（「1 」「1.1 」「2.0.1 」）。「1. 」（番号付きの箇条書き）は含めない
HEADING_NUMBER_PATTERN = re.compile(r"^\d+(\.\d+)*\s+\S")
# ゴシック体・サンセリフの書体の名前。jsarticle などは見出しを太字ではなくゴシック体（欧文はサンセリフ）で組む
SANS_FONT_PATTERN = re.compile(r"Gothic|Sans|CMSS|Helvetica|Arial|NimbusSan|Meiryo|Kaku", re.IGNORECASE)
# 文の終わり。見出しは文で終わらない
SENTENCE_END_PATTERN = re.compile(r"[。．.!?！？]$")
OVERLAP_RATIO_THRESHOLD = 0.5  # テキストbboxの何割が表/図と重なったら吸収するか
CAPTION_MAX_CHARS = 100
CAPTION_PATTERN = re.compile(r"(図|表|Figure|Fig\.|Table)\s*\d+([.\-]\d+)*")
COLUMN_GUTTER = 10.0
# タイトル部分の行とみなす条件。中央からのずれ（ページの幅に対する割合）と、幅の上限（同じ割合）
TITLE_CENTER_TOLERANCE = 0.05
TITLE_MAX_WIDTH_RATIO = 0.7
# タイトル部分の行どうしの間の上限（タイトルの文字サイズに対する比率）。離れた行（中央揃えの見出しなど）を含めないため
TITLE_MAX_GAP_RATIO = 2.0
# ページ番号・ヘッダー（"other"）とみなす条件。ページ番号はページの下からこの割合の帯、ヘッダーは上からこの割合の帯にあること
PAGE_NUMBER_BAND = 0.2
HEADER_BAND = 0.15
PAGE_NUMBER_PATTERN = re.compile(r"^[-–—]?\s*(\d+|[ivxlcdm]+)\s*[-–—]?$|^\d+\s*/\s*\d+$", re.IGNORECASE)
# ヘッダーは短い1行で、本文より大きくない文字。すぐ下のブロックとの間が、本文の文字サイズのこの倍率以上空いていること
# （ページの頭に来た、前のページから続く段落の最後の1行などと区別するため）
HEADER_MAX_CHARS = 60
HEADER_MAX_SIZE_RATIO = 1.15
HEADER_MIN_GAP_RATIO = 0.8
# 箇条書きの行頭の記号・番号。ヘッダーにもしない（2段組のページでは、段の一番上の箇条書きの1行も「ページの一番上の短い1行」になる）。
# \x88 は、書体によって TeX の \textbullet（•）が取り出される文字。記号は後ろの空白が無くてもよい（「•結果」と詰めて取り出されることがある）。
# 番号と「-」は、数（「1.5」「-3」）と区別するため後ろに空白が要る
LIST_MARKER_PATTERN = re.compile(
    r"^\s*([•・◦▪*–—\x88]\s*\S|(-|\(\d+\)|\(?[a-z]\)|\d+[.)]|[a-z][.)])\s)", re.IGNORECASE
)
# コード: 等幅の書体の文字がこの割合以上のブロック。数式: 数式の書体（CMMI など）の文字がこの割合以上のブロック
CODE_MIN_MONO_RATIO = 0.6
MATH_MIN_RATIO = 0.25
# コード・数式の上下に続くブロックをまとめるときの、縦と横の隙間の上限（本文の文字サイズに対する比率）。
# コードは左の行番号も取り込むので横を広く、数式は分数の分子・分母・積分の上下の数字などの小さな断片（MATH_FRAGMENT_MAX_CHARS 以下）を取り込む
CODE_MERGE_GAP = (1.0, 2.0)
MATH_MERGE_GAP = (0.8, 1.0)
MATH_FRAGMENT_MAX_CHARS = 12
# description（見出し語のある箇条書き）。この数以上の行が、太字の短い語（見出し語）で始まるブロック
DESCRIPTION_MIN_ITEMS = 2
DESCRIPTION_TERM_MAX_CHARS = 20
# 目次。見出し（「目次」「Contents」）か、点線（リーダー）で項目とページ番号をつないだ行の並び
TOC_TITLES = {"目次", "contents", "table of contents"}
TOC_LEADER_PATTERN = re.compile(r"(\.\s?){4,}|・{3,}|…{2,}")
DATE_PATTERN = re.compile(
    r"\d{4}\s*年|\d{4}[/.\-]\d{1,2}[/.\-]\d{1,2}|(令和|平成|昭和)\s*(\d+|元)\s*年"
    r"|(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d"
)


@dataclass
class ClassifiedBlock:
    page: int
    kind: str  # "title" | "author" | "date" | "heading" | "paragraph" | "list" | "code" | "math" | "table" | "figure" | "caption" | "other"
    bbox: Bbox
    text: str | None


def _area(bbox: Bbox) -> float:
    x0, y0, x1, y1 = bbox
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def _overlap_ratio(inner: Bbox, outer: Bbox) -> float:
    """innerの面積のうち、outerと重なっている割合（0〜1）。"""
    ix0, iy0, ix1, iy1 = inner
    ox0, oy0, ox1, oy1 = outer
    overlap = _area((max(ix0, ox0), max(iy0, oy0), min(ix1, ox1), min(iy1, oy1)))
    inner_area = _area(inner)
    return overlap / inner_area if inner_area > 0 else 0.0


def _body_font_size(text_blocks: list[TextBlock]) -> float:
    if not text_blocks:
        return 10.0
    counts: dict[float, int] = {}
    for block in text_blocks:
        counts[block.font_size] = counts.get(block.font_size, 0) + len(block.text)
    return max(counts, key=lambda size: counts[size])


def _body_font_name(text_blocks: list[TextBlock]) -> str:
    """ページの本文の書体（文字数で一番多い書体）"""
    counts: dict[str, int] = {}
    for block in text_blocks:
        counts[block.font_name] = counts.get(block.font_name, 0) + len(block.text)
    return max(counts, key=lambda name: counts[name]) if counts else ""


def _looks_like_heading_line(block: TextBlock, body_is_sans: bool) -> bool:
    """文字の大きさ・太字のほかに、見出しらしい短い1行か。番号で始まるか、本文と違う書体（ゴシック・サンセリフ）で組まれている"""
    text = block.text.strip()
    if "\n" in text or len(text) > HEADING_MAX_CHARS or SENTENCE_END_PATTERN.search(text):
        return False
    return bool(HEADING_NUMBER_PATTERN.match(text)) or (not body_is_sans and bool(SANS_FONT_PATTERN.search(block.font_name)))


def _is_description(block: TextBlock) -> bool:
    """description の箇条書きか。DESCRIPTION_MIN_ITEMS 以上の行が、太字の短い語（見出し語）で始まり、そのあとに太字でない文字が続く"""
    runs = block.runs or []
    items = 0
    for k, run in enumerate(runs):
        line_start = k == 0 or runs[k - 1].text.endswith("\n")
        if line_start and run.bold and len(run.text.strip()) <= DESCRIPTION_TERM_MAX_CHARS and k + 1 < len(runs) and not runs[k + 1].bold:
            items += 1
    return items >= DESCRIPTION_MIN_ITEMS


def _near(a: Bbox, b: Bbox, v_gap: float, h_gap: float) -> bool:
    """2つの枠の、縦と横の隙間がどちらも上限以下か（重なっていれば隙間は0以下）"""
    h = max(a[0], b[0]) - min(a[2], b[2])
    v = max(a[1], b[1]) - min(a[3], b[3])
    return h <= h_gap and v <= v_gap


def _combine(a: ClassifiedBlock, b: ClassifiedBlock, kind: str) -> ClassifiedBlock:
    """2つのブロックを1つにする。文字は上から（同じ高さなら左から）の順につなぐ"""
    first, second = sorted((a, b), key=lambda c: (round(c.bbox[1]), c.bbox[0]))
    text = "\n".join(t for t in (first.text, second.text) if t)
    bbox = (min(a.bbox[0], b.bbox[0]), min(a.bbox[1], b.bbox[1]), max(a.bbox[2], b.bbox[2]), max(a.bbox[3], b.bbox[3]))
    return ClassifiedBlock(a.page, kind, bbox, text)


def _merge_kind(results: list[ClassifiedBlock], kind: str, gaps: tuple[float, float], absorb) -> list[ClassifiedBlock]:
    """kind のブロックで上下・左右に近いものを1つにまとめ、近くにある absorb(ブロック) が真の段落も取り込む。
    抽出はコードを1行ずつ、数式を分数の分子・分母などの断片に分けて取り出すため"""
    v_gap, h_gap = gaps
    groups = [r for r in results if r.kind == kind]
    others = [r for r in results if r.kind != kind]
    changed = True
    while changed:
        changed = False
        for i in range(len(groups)):
            j = next((j for j in range(i + 1, len(groups)) if _near(groups[i].bbox, groups[j].bbox, v_gap, h_gap)), None)
            if j is not None:
                groups[i] = _combine(groups[i], groups.pop(j), kind)
                changed = True
                break
        if changed:
            continue
        for o in others:
            if o.kind != "paragraph" or not absorb(o):
                continue
            i = next((i for i, g in enumerate(groups) if _near(g.bbox, o.bbox, v_gap, h_gap)), None)
            if i is not None:
                groups[i] = _combine(groups[i], o, kind)
                others.remove(o)
                changed = True
                break
    return others + groups


def _column_of(bbox: Bbox, page_width: float) -> int:
    x0, _, x1, _ = bbox
    center = page_width / 2
    if x1 <= center + COLUMN_GUTTER:
        return 1
    if x0 >= center - COLUMN_GUTTER:
        return 2
    return 0


def _sort_reading_order(blocks: list[ClassifiedBlock], page_width: float) -> list[ClassifiedBlock]:
    columns = [_column_of(block.bbox, page_width) for block in blocks]
    spanner_tops = sorted(block.bbox[1] for block, col in zip(blocks, columns) if col == 0)

    def key(pair):
        block, col = pair
        top = block.bbox[1]
        section = sum(1 for spanner_top in spanner_tops if spanner_top <= top)
        return (section, col, top)

    return [block for block, _ in sorted(zip(blocks, columns), key=key)]


def _title_blocks(page: PageBlocks, text_blocks: list[TextBlock], body_size: float) -> dict[int, str]:
    """
    1ページ目のタイトル部分（\\maketitle のタイトル・著者・日付）を探し、{id(ブロック): ラベル} で返す。
    上から順に「中央に置かれた・幅の狭い・短い1行」が近い間隔で続く間を候補にし、
    その中に本文より明らかに大きい文字があればタイトル部分とみなす。無ければ空。
    """
    if page.page != 0:
        return {}
    candidates: list[TextBlock] = []
    for block in sorted(text_blocks, key=lambda b: b.bbox[1]):
        x0, _, x1, _ = block.bbox
        centered = abs((x0 + x1) / 2 - page.width / 2) <= page.width * TITLE_CENTER_TOLERANCE
        narrow = x1 - x0 <= page.width * TITLE_MAX_WIDTH_RATIO
        short = "\n" not in block.text and len(block.text) <= HEADING_MAX_CHARS
        if not (centered and narrow and short):
            if candidates:
                break
            continue  # タイトルより上のヘッダーなどは飛ばす
        if candidates:
            gap_limit = max(b.font_size for b in candidates) * TITLE_MAX_GAP_RATIO
            if block.bbox[1] - candidates[-1].bbox[3] > gap_limit:
                break
        candidates.append(block)

    title_size = max((b.font_size for b in candidates), default=0.0)
    if title_size < body_size * HEADING_SIZE_RATIO:
        return {}
    labels = {}
    # タイトルより上の候補（ページのヘッダーなど）はタイトル部分に入れない
    first = next(k for k, b in enumerate(candidates) if b.font_size == title_size)
    for block in candidates[first:]:
        if block.font_size == title_size:
            labels[id(block)] = "title"
        elif DATE_PATTERN.search(block.text):
            labels[id(block)] = "date"
        else:
            labels[id(block)] = "author"
    return labels


def _page_furniture(page: PageBlocks, text_blocks: list[TextBlock], body_size: float, skip: set[int]) -> set[int]:
    """
    ページ番号とヘッダー（本文の外に置かれるもの）のブロックの id を返す。skip（タイトルなど）は候補にしない。
    - ページ番号: ページの一番下のブロックで、数字だけ（「- 3 -」「3 / 10」「iii」も）。下の PAGE_NUMBER_BAND の帯にある
    - ヘッダー: ページの一番上のブロックで、短い1行・本文より大きくない文字。上の HEADER_BAND の帯にあり、すぐ下のブロックと間が空いている
    一番下・一番上は、表・図も含めたページの全部のブロックの中で見る
    """
    others = [t.bbox for t in page.table_blocks] + [f.bbox for f in page.figure_blocks]
    candidates = [b for b in text_blocks if id(b) not in skip]
    found: set[int] = set()
    if not candidates:
        return found

    bottom = max(candidates, key=lambda b: b.bbox[3])
    below_all = all(bottom.bbox[1] >= o[3] for o in others) and all(
        b is bottom or bottom.bbox[1] >= b.bbox[3] for b in text_blocks
    )
    if below_all and bottom.bbox[1] >= page.height * (1 - PAGE_NUMBER_BAND) and PAGE_NUMBER_PATTERN.match(bottom.text.strip()):
        found.add(id(bottom))

    top = min(candidates, key=lambda b: b.bbox[1])
    rest = [b.bbox for b in text_blocks if b is not top] + others
    above_all = all(top.bbox[3] <= r[1] for r in rest)
    gap = min((r[1] - top.bbox[3] for r in rest), default=page.height)
    is_header = (
        above_all
        and not CAPTION_PATTERN.match(top.text)
        and not LIST_MARKER_PATTERN.match(top.text)
        and not HEADING_NUMBER_PATTERN.match(top.text)  # ページの一番上に来た、番号付きの見出し
        and top.bbox[3] <= page.height * HEADER_BAND
        and "\n" not in top.text
        and len(top.text) <= HEADER_MAX_CHARS
        and top.font_size <= body_size * HEADER_MAX_SIZE_RATIO
        and gap >= body_size * HEADER_MIN_GAP_RATIO
    )
    if is_header and id(top) not in found:
        found.add(id(top))
    return found


def _is_toc(block: TextBlock) -> bool:
    """目次のブロックか。見出し（「目次」「Contents」）だけのものか、半分以上の行が点線（リーダー）を持つもの"""
    lines = [line.strip() for line in block.text.split("\n") if line.strip()]
    if not lines:
        return False
    if lines[0].lower() in TOC_TITLES:
        return True
    return sum(bool(TOC_LEADER_PATTERN.search(line)) for line in lines) * 2 >= len(lines)


def classify_page(page: PageBlocks) -> list[ClassifiedBlock]:
    absorbed_bboxes = [t.bbox for t in page.table_blocks] + [f.bbox for f in page.figure_blocks]
    body_size = _body_font_size(page.text_blocks)
    body_is_sans = bool(SANS_FONT_PATTERN.search(_body_font_name(page.text_blocks)))

    results = [ClassifiedBlock(page.page, "table", t.bbox, None) for t in page.table_blocks]
    results += [ClassifiedBlock(page.page, "figure", f.bbox, None) for f in page.figure_blocks]

    text_blocks = [
        block
        for block in page.text_blocks
        if not any(_overlap_ratio(block.bbox, absorbed) >= OVERLAP_RATIO_THRESHOLD for absorbed in absorbed_bboxes)
    ]
    title_labels = _title_blocks(page, text_blocks, body_size)
    furniture = _page_furniture(page, text_blocks, body_size, set(title_labels))

    for block in text_blocks:
        if id(block) in title_labels:
            results.append(ClassifiedBlock(page.page, title_labels[id(block)], block.bbox, block.text))
            continue
        if id(block) in furniture or _is_toc(block):
            results.append(ClassifiedBlock(page.page, "other", block.bbox, block.text))
            continue

        is_large = block.font_size >= body_size * HEADING_SIZE_RATIO
        is_short = len(block.text) <= HEADING_MAX_CHARS

        if CAPTION_PATTERN.match(block.text) and len(block.text) <= CAPTION_MAX_CHARS:
            kind = "caption"
        elif block.mono_ratio >= CODE_MIN_MONO_RATIO:
            kind = "code"
        elif block.math_ratio >= MATH_MIN_RATIO:
            kind = "math"
        elif LIST_MARKER_PATTERN.match(block.text) or _is_description(block):
            kind = "list"
        elif ((is_large or block.bold) and is_short) or _looks_like_heading_line(block, body_is_sans):
            kind = "heading"
        else:
            kind = "paragraph"
        
        results.append(ClassifiedBlock(page.page, kind, block.bbox, block.text))

    is_line_number = lambda b: b.text is not None and b.text.replace("\n", "").strip().isdigit()
    is_fragment = lambda b: b.text is not None and len("".join(b.text.split())) <= MATH_FRAGMENT_MAX_CHARS
    results = _merge_kind(results, "code", (body_size * CODE_MERGE_GAP[0], body_size * CODE_MERGE_GAP[1]), is_line_number)
    results = _merge_kind(results, "math", (body_size * MATH_MERGE_GAP[0], body_size * MATH_MERGE_GAP[1]), is_fragment)
    return _sort_reading_order(results, page.width)


def classify(pdf_path: str) -> list[ClassifiedBlock]:
    blocks = []
    for page in extract(pdf_path):
        blocks += classify_page(page)
    return blocks


def main() -> None:
    pdf_path = sys.argv[1] if len(sys.argv) > 1 else "rule_based/sample_data/sample.pdf"
    for block in classify(pdf_path):
        preview = f" text={block.text[:30]!r}" if block.text else ""
        print(f"[{block.kind}] page={block.page} bbox={block.bbox}{preview}")


if __name__ == "__main__":
    main()
