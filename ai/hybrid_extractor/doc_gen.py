"""学習データ用に、ランダムな文書（TeX）を作る。正解は目印（\\special{pdf:dest}）で作るので、色は使わない。

評価用の文書（evaluation/synth_doc.py）とは別の作り方にしている。同じ作り方の文書で学習すると、
評価で実力より高い点が出るため（block_classifier と同じ考え方）。言葉も作りも変え、
ルールが苦手になるように、見た目をわざとばらつかせている:

    - 文書クラス（jsarticle / bxjsarticle / article）、文字サイズ、2段組、本文の書体（明朝 / ゴシック、Times / Helvetica）
    - 見出し: 番号あり / 番号なし（\\section*）/ 本文と同じ大きさの太字の1行 / 中央寄せ
    - 段落: 字下げなし（\\noindent）、太字で始まる段落、文中の数式
    - 箇条書き: itemize / enumerate / description、記号の違う項目（★ や ― など）
    - 表: 罫線の種類、キャプションが表の上 / 下
    - 図: 画像 / 枠線だけ、キャプションが図の下 / 上
    - 数式: equation（式番号つき）/ align* / gather* / \\[ \\]
    - コード: verbatim / lstlisting（枠・行番号つき）

正解を目印から作る部分（evaluation/ground_truth.py の build_ground_truth）と、ブロックの入れ物（SourceBlock）・
ページ番号とヘッダーの目印（page_style）は、評価と同じ仕組みを使う（作り方の決まりなので、モデルが有利にはならない）。
"""

import io
import random
from contextlib import contextmanager
from dataclasses import dataclass, field, replace

from PIL import Image, ImageDraw

from evaluation.synth_doc import SourceBlock, mark, page_style
from hybrid_extractor.content import DEFAULT as DEFAULT_CONTENT
from hybrid_extractor.content import Content, get_content

# 中身の材料（単語・見出し・数式の部品・コード）は content.py のパック。下の名前は今までの名前（default のパック）
WORDS = DEFAULT_CONTENT.words
CELL_WORDS = DEFAULT_CONTENT.cell_words
MATH_PARTS = DEFAULT_CONTENT.math_parts
CODE_SNIPPETS = DEFAULT_CONTENT.code_snippets
LIST_LABELS = [r"\textbullet", "★", "―", "・", r"$\triangleright$", "(\\alph*)", "\\roman*."]


# 書体（PDF読み込みの許可リストの段階1。ai/CONSTRAINTS.md）。どれも、書体の名前に頼るルールが崩れないかを見るため。
# 数式の書体は CM 系（既定・lmodern・mathpazo・mathptmx）だけ（数式OCR の学習書体と同じ）。
# (プリアンブル, 選ぶ重み)。mathptmx・mathpazo は数式の文字も本文の斜体と同じ書体になる
TEXT_FONTS = {
    "default": ("", 3),
    "lmodern": (r"\usepackage{lmodern}", 2),
    "newtxtext": (r"\usepackage{newtxtext}", 1),
    "times": (r"\usepackage{times}", 1),
    "mathptmx": (r"\usepackage{mathptmx}", 1),
    "mathpazo": (r"\usepackage{mathpazo}", 1),
    "helvet": (r"\usepackage{helvet}\renewcommand{\familydefault}{\sfdefault}", 1),
    "cm_sans": (r"\renewcommand{\familydefault}{\sfdefault}", 1),
}
MONO_FONTS = {"default": "", "inconsolata": r"\usepackage{inconsolata}"}
JA_FONT_MAPS = {"default": None, "ipaex": "uptex-ipaex.map", "ipa": "uptex-ipa.map", "haranoaji": "uptex-haranoaji.map"}


@dataclass
class Variant:
    """作る文書の「見た目の制限」と「中身の材料」。何も指定しなければ今までと同じ文書（同じ種なら同じ文書）になる。

    見たことのない見た目・中身で AI を評価するため（AI.md の 7.7）:
      学習データ: exclude={"text_font": ["times", "newtxtext", "mathptmx"]}（Times の仲間を見せない）
      評価データ: only={"text_font": ["times", "newtxtext", "mathptmx"]}（Times の仲間だけ）、content="real"（本物の文と数式）
    制限できる属性は VARIANT_ATTRS"""
    only: dict[str, list[str]] = field(default_factory=dict)      # 属性 → 使ってよい値
    exclude: dict[str, list[str]] = field(default_factory=dict)   # 属性 → 使わない値
    content: str = "default"                                       # 中身の材料のパック（content.py）
    # 見出しの並びの作り方。tree: 目次の木を先に作る（深くなるときは1段ずつ。約1割は崩れた文書）。
    # random: 見出しごとにレベルをくじ引き（2026-11-29 より前の作り方。前のデータを作り直すとき）
    outline: str = "tree"
    # 本文の作り方。natural: 本物のレポートに近づける（数式・コード・箇条書きの前に紹介の段落、数式の後に「ここで」の段落、
    # 見出しは文書の中で重ならない・最初と最後の section は決まった言葉、短い項目の箇条書き、列ごとにそろった表）。
    # random: 2026-11-29 より前の作り方（outline="random" と合わせると、前と同じ文書になる）
    # mix: 文書ごとに natural か random を選ぶ（学習用。両方の形を見せる）
    body: str = "natural"
    # 難しい例にする文書の割合（2026-11-30。FINDINGS.md 4.23）。0 なら今までと同じ文書（乱数も使わない）。
    # 難しい文書: 半分は全部の段落を字下げなし（\parindent=0）、description の箇条書きを多く・項目を長く、キャプションを長く
    hard: float = 0.0
    # 本物のレポートのようなコードにするコードのブロックの割合（2026-12-01。FINDINGS.md 4.28）。0 なら今までと同じ文書。
    # 長い（12〜50行）・行番号（途中の番号から）・深い字下げ・折り返す長い行・コメント・ページをまたぐことがある
    long_code: float = 0.0
    # 本物のレポートのような箇条書きにする箇条書きのブロックの割合（2026-12-01。FINDINGS.md 4.29）。0 なら今までと同じ文書。
    # 太字の題名だけの1行の後に説明が続く項目（\textbf{題名}\\）、「入力:」「出力:」の短い description、コードの文字が入った項目
    report_lists: float = 0.0


VARIANT_ATTRS = ("cls", "text_font", "mono_font", "ja_font", "list_label")
OUTLINES = ("tree", "random")
BODIES = ("natural", "random", "mix")
MIX_NATURAL = 0.5   # body="mix" のとき、自然な本文にする文書の割合（残りは前の作り方の本文）
_ACTIVE: list = [Variant(), DEFAULT_CONTENT]
_NO_INDENT = [False]   # 今作っている文書が、全部の段落を字下げなしにする文書か（_random_document が決める）   # 今作っている文書の Variant と材料（use_variant の中で入れ替える）


@contextmanager
def use_variant(variant: Variant | None):
    """この中で作る文書に、variant の制限と材料を使う"""
    old = list(_ACTIVE)
    variant = variant or Variant()
    _ACTIVE[:] = [variant, get_content(variant.content)]
    try:
        yield
    finally:
        _ACTIVE[:] = old


def add_variant_args(parser) -> None:
    """データを作るコマンドに、Variant の指定（--only / --exclude / --content）を足す"""
    parser.add_argument("--only", action="append", default=[], metavar="属性=値,値",
                        help=f"その属性はこの値だけにする（例: text_font=times,newtxtext,mathptmx）。属性は {', '.join(VARIANT_ATTRS)}")
    parser.add_argument("--exclude", action="append", default=[], metavar="属性=値,値",
                        help="その属性はこの値を使わない（学習データから見た目を抜くとき）")
    parser.add_argument("--content", default="default", help="中身の材料のパック（default / alt / real。content.py）")
    parser.add_argument("--outline", default="tree", choices=OUTLINES,
                        help="見出しの並びの作り方（tree: 目次の木 / random: 前の作り方、見出しごとにくじ引き）")
    parser.add_argument("--body", default="natural", choices=BODIES,
                        help="本文の作り方（natural: 本物のレポートに近い並びと形 / random: 前の作り方 / mix: 文書ごとに半々）")
    parser.add_argument("--hard", type=float, default=0.0,
                        help="難しい例にする文書の割合（字下げの無い段落が続く・長い項目の description・長いキャプション）")
    parser.add_argument("--long-code", type=float, default=0.0,
                        help="本物のレポートのようなコード（長い・行番号・深い字下げ・折り返し）にするコードのブロックの割合")
    parser.add_argument("--report-lists", type=float, default=0.0,
                        help="本物のレポートのような箇条書き（太字の題名の行＋説明・入力/出力の description・コードの文字）にする割合")


def variant_from_args(args) -> Variant:
    def parse(items: list[str]) -> dict[str, list[str]]:
        out = {}
        for item in items:
            attr, _, values = item.partition("=")
            if attr not in VARIANT_ATTRS:
                raise SystemExit(f"制限できない属性: {attr}（{', '.join(VARIANT_ATTRS)}）")
            out[attr] = values.split(",")
        return out

    return Variant(only=parse(args.only), exclude=parse(args.exclude), content=args.content,
                   outline=getattr(args, "outline", "tree"), body=getattr(args, "body", "natural"),
                   hard=getattr(args, "hard", 0.0), long_code=getattr(args, "long_code", 0.0),
                   report_lists=getattr(args, "report_lists", 0.0))


def C() -> Content:
    """今使っている中身の材料"""
    return _ACTIVE[1]


def pick(rng: random.Random, attr: str, options: list, weights: list | None = None):
    """options から1つ選ぶ。Variant の only / exclude で、選べる値を絞る（絞らなければ rng.choice と同じ乱数の使い方）"""
    variant = _ACTIVE[0]
    keep = [k for k, o in enumerate(options)
            if (attr not in variant.only or o in variant.only[attr])
            and (attr not in variant.exclude or o not in variant.exclude[attr])]
    if not keep:
        raise ValueError(f"{attr} に選べる値が無い（only {variant.only.get(attr)} / exclude {variant.exclude.get(attr)}）")
    if len(keep) == len(options):
        return rng.choices(options, weights=weights)[0] if weights else rng.choice(options)
    filtered = [options[k] for k in keep]
    return rng.choices(filtered, weights=[weights[k] for k in keep])[0] if weights else rng.choice(filtered)


@dataclass
class Style:
    """1つの文書の見た目の設定"""
    lang: str
    cls: str           # 文書クラス
    size: str          # 文字サイズ
    two_column: bool
    gothic_body: bool  # 本文をゴシック体にする（日本語だけ）
    text_font: str     # 欧文の本文の書体（TEXT_FONTS のキー）。数式の書体も変わるものがある（mathptmx・mathpazo）
    t1: bool           # \usepackage[T1]{fontenc}（欧文の書体の名前が CMR → SFRM・CMTT → SFTT などに変わる）
    mono_font: str     # 等幅の書体（MONO_FONTS のキー）
    ja_font: str       # 和文の書体（JA_FONT_MAPS のキー。dvipdfmx のマップを \special{pdf:mapfile} で切り替える）
    numbered: bool     # 見出しに番号を付ける（False なら \section*）
    centered_headings: bool
    page_number: bool
    header: bool
    no_indent: bool = False   # 全部の段落を字下げなし（\parindent=0。難しい文書だけ）
    parskip: bool = False     # 段落の間を少し空ける（no_indent の文書の半分。実際のレポートに多い組み合わせ）


def random_style(rng: random.Random, lang: str) -> Style:
    cls = pick(rng, "cls", ["jsarticle", "jsarticle", "bxjsarticle"] + (["article", "article"] if lang == "en" else []))
    return Style(
        lang=lang,
        cls=cls,
        size=rng.choice(["10pt", "11pt", "12pt"]),
        two_column=rng.random() < 0.3,
        gothic_body=lang == "ja" and rng.random() < 0.2,
        text_font=pick(rng, "text_font", list(TEXT_FONTS), weights=[w for _, w in TEXT_FONTS.values()]),
        t1=rng.random() < 0.4,
        mono_font=pick(rng, "mono_font", list(MONO_FONTS)),
        ja_font=pick(rng, "ja_font", list(JA_FONT_MAPS)),
        numbered=rng.random() < 0.65,
        centered_headings=cls == "article" and rng.random() < 0.4,
        page_number=rng.random() < 0.6,
        header=rng.random() < 0.3,
    )


def preamble(style: Style) -> str:
    # dvipdfmx は文書クラスの全体の指定にする。graphicx だけに付けると、newtxtext を読み込んだ文書で画像の命令が
    # 別のドライバ用（em: graph）になり、dvipdfmx が画像を黙って捨てる（図が消えてキャプションだけ残る）
    options = ["dvipdfmx", "a4paper", style.size] + (["twocolumn"] if style.two_column else [])
    if style.cls in ("jsarticle", "bxjsarticle"):
        options.insert(0, "uplatex")
    lines = [
        rf"\documentclass[{','.join(options)}]{{{style.cls}}}",
        r"\usepackage{graphicx}",
        r"\usepackage{amsmath,amssymb}",
        r"\usepackage{booktabs}",
        r"\usepackage{listings}",
        r"\usepackage{enumitem}",
        r"\newcommand{\mk}[1]{\leavevmode\special{pdf:dest (#1) [@thispage /XYZ @xpos @ypos null]}}",
    ]
    if style.lang == "ja" and style.cls == "article":
        raise ValueError("article クラスは英語の文書だけ")
    if style.t1:
        lines.append(r"\usepackage[T1]{fontenc}")
    for package in (TEXT_FONTS[style.text_font][0], MONO_FONTS[style.mono_font]):
        if package:
            lines.append(package)
    if JA_FONT_MAPS[style.ja_font]:
        lines.append(rf"\AtBeginDvi{{\special{{pdf:mapfile {JA_FONT_MAPS[style.ja_font]}}}}}")
    if style.gothic_body:
        lines.append(r"\renewcommand{\kanjifamilydefault}{\gtdefault}")
    if style.no_indent:
        lines.append(r"\setlength{\parindent}{0pt}")
    if style.parskip:
        lines.append(r"\setlength{\parskip}{0.5\baselineskip}")
    if style.centered_headings:
        lines.append(r"\usepackage{sectsty}\allsectionsfont{\centering}")  # sectsty は jsarticle 系では使えない
    header = {"ja": "学習用の文書", "en": "Training document"}[style.lang] if style.header else None
    lines.append(page_style(style.page_number, header))
    lines.append(r"\begin{document}")
    return "\n".join(lines) + "\n"


# ---- 文と段落 ----


def sentence(rng: random.Random, lang: str, math: bool = False) -> str:
    w = C().words[lang]
    if C().sentences:
        text = rng.choice(C().sentences[lang])   # 本物の文（real のパック）
    elif C().templates:
        text = fill_template(rng, rng.choice(C().templates[lang]), w, lang)   # いくつかの文の形（wide のパック）
    elif lang == "ja":
        text = rng.choice(w["nouns"]) + "と" + rng.choice(w["nouns"]) + rng.choice(w["verbs"]) + rng.choice(w["ends"])
    else:
        text = f"{rng.choice(w['nouns'])} {rng.choice(w['verbs'])} {rng.choice(w['nouns'])}{rng.choice(w['ends'])}"
        text = text[0].upper() + text[1:]
    if math:
        part = f"${rng.choice(C().inline_formulas)}$" if C().inline_formulas else rng.choice(C().inline_parts)
        text = (f"{part}について、" if lang == "ja" else f"For {part}, ") + (text if lang == "ja" else text[0].lower() + text[1:])
    return text


def fill_template(rng: random.Random, template: str, w: dict, lang: str) -> str:
    """文の形の {n}（名詞）・{N}（文頭の名詞）・{v}（動詞）・{e}（文の終わり）を、前から順に埋める"""
    out = template
    for key, pool in (("{N}", "nouns"), ("{n}", "nouns"), ("{v}", "verbs"), ("{e}", "ends")):
        while key in out:
            word = rng.choice(w[pool])
            if key == "{N}":
                word = word[0].upper() + word[1:]
            out = out.replace(key, word, 1)
    return out


def sentences(rng: random.Random, lang: str, n: int, math_rate: float = 0.0) -> str:
    return C().words[lang]["sep"].join(sentence(rng, lang, rng.random() < math_rate) for _ in range(n))


def decorate(rng: random.Random, text: str, lang: str) -> str:
    """ときどき語を太字・下線・斜体にする（正解の runs は作らない。分類の学習には使わないため）"""
    if rng.random() > 0.3:
        return text
    command = rng.choice([r"\textbf", r"\underline"] + ([r"\textit"] if lang == "en" else []))
    word = rng.choice(C().words[lang]["nouns"])
    return text.replace(word, f"{command}{{{word}}}", 1) if word in text else text


def natural() -> bool:
    """本文を本物のレポートに近い作り方にするか（Variant.body）"""
    return _ACTIVE[0].body == "natural"


def hard() -> bool:
    """今作っている文書を難しい例にするか（random_document が文書ごとに Variant.hard を 1 / 0 に決める）"""
    return _ACTIVE[0].hard >= 1.0


# 数式・コード・箇条書き・表・図を紹介する文（段落の最後に足す）と、数式の後の段落の書き出し。どの材料のパックでも使う言い回し
INTRO = {"ja": ["次に示す。", "以下のようになる。", "結果は次のとおりである。", "手順は次のとおりである。", "これを以下に示す。"],
         "en": ["This is shown below.", "It is given as follows.", "The steps are listed below.",
                "We summarize them below.", "The result is as follows."]}
AFTER_MATH = {"ja": ["ここで、", "ただし、", "この式から、"], "en": ["Here, ", "where ", "From this, "]}


def paragraph(rng: random.Random, lang: str, i: int, intro: bool = False, lead: str = "") -> SourceBlock:
    """段落。intro: 最後に次のブロックを紹介する文を足す。lead: 書き出し（数式の後の「ここで、」など）"""
    text = decorate(rng, sentences(rng, lang, rng.randint(1, 6), math_rate=0.2), lang)
    if intro:
        text = text + C().words[lang]["sep"] + rng.choice(INTRO[lang])
    if lead:
        text = lead + (text if lang == "ja" else text[0].lower() + text[1:])
        return SourceBlock(i, "paragraph", None, f"{mark(f'b{i}s')}{text}{mark(f'b{i}e')}")
    prefix = ""
    r = rng.random()
    if r < 0.15:
        prefix = r"\noindent "  # 字下げの無い段落
    elif r < 0.3 and _NO_INDENT[0]:
        pass   # 字下げなしの文書で太字の語で始まる段落は、項目が1つの description と見た目が同じで答えだけ違う（FINDINGS.md 4.23）
    elif r < 0.3:
        lead = rng.choice(C().words[lang]["leads"])
        text = rf"\textbf{{{lead}}}{C().words[lang]['sep'] or '　'}{text}"  # 太字で始まる段落（見出しと間違えやすい）
    elif r < 0.42:
        # 表・図を参照する文で始まる段落（「表1 で始まればキャプション」という近道を覚えさせないため）
        text = reference_lead(rng, lang) + (C().words[lang]["sep"]) + text
    return SourceBlock(i, "paragraph", None, f"{prefix}{mark(f'b{i}s')}{text}{mark(f'b{i}e')}")


def reference_lead(rng: random.Random, lang: str) -> str:
    """表・図を参照する文（キャプションと同じく「表1」「Figure 2」で始まる）"""
    n = rng.randint(1, 5)
    if lang == "ja":
        return rng.choice([f"表{n}に示すように、{rng.choice(C().words[lang]['nouns'])}を比べた。",
                           f"図{n}は、{rng.choice(C().words[lang]['nouns'])}の様子である。",
                           f"表{n} の結果から、{rng.choice(C().words[lang]['nouns'])}が分かる。"])
    return rng.choice([f"Table {n} shows {rng.choice(C().words[lang]['nouns'])}.",
                       f"Figure {n} compares {rng.choice(C().words[lang]['nouns'])} and {rng.choice(C().words[lang]['nouns'])}.",
                       f"Fig. {n} illustrates {rng.choice(C().words[lang]['nouns'])}."])


def heading(rng: random.Random, style: Style, i: int, level: int | None = None, title: str | None = None) -> SourceBlock:
    """見出し。level を渡さなければ、くじ引きで決める（outline="random" の作り方）。title を渡さなければ見出しの言葉から選ぶ"""
    if level is None:
        level = rng.choice([1, 1, 2, 2, 3])
    if title is None:
        title = rng.choice(C().words[style.lang]["headings"])
    s, e = mark(f"b{i}s"), mark(f"b{i}e")
    if level == 3 and rng.random() < 0.4:
        # 本文と同じ大きさの、太字の1行だけの見出し（番号も無い）
        return SourceBlock(i, "heading", 3, rf"\par\medskip\noindent{s}\textbf{{{title}}}{e}\par")
    command = ["section", "subsection", "subsubsection"][level - 1] + ("" if style.numbered else "*")
    return SourceBlock(i, "heading", level, rf"\{command}{{{s}{title}{e}}}")


def short_item(rng: random.Random, lang: str) -> str:
    """箇条書きの短い項目（文ではない。句点も付けない）"""
    nouns = C().words[lang]["nouns"]
    if lang == "ja":
        return rng.choice([rng.choice(nouns), rng.choice(nouns) + "の" + rng.choice(nouns), rng.choice(nouns) + "と" + rng.choice(nouns)])
    word = rng.choice(nouns).removeprefix("the ")
    phrase = rng.choice([word, f"{word} and {rng.choice(nouns).removeprefix('the ')}", f"{word} of {rng.choice(nouns)}"])
    return phrase[0].upper() + phrase[1:]


IO_TERMS = {"ja": [["入力:", "出力:"], ["入力:", "出力:", "条件:"], ["引数:", "戻り値:"], ["目的:", "方法:", "結果:"]],
            "en": [["Input:", "Output:"], ["Input:", "Output:", "Note:"], ["Args:", "Returns:"], ["Goal:", "Method:", "Result:"]]}


def code_token(rng: random.Random) -> str:
    """文の中のコードの文字（\\texttt の中身。_ は \\_ にする）"""
    name, func = rng.choice(CODE_NAMES), rng.choice(CODE_FUNCS)
    tok = rng.choice([f"{name}.{func}({rng.choice(CODE_NAMES)})", f"{func}()", f"{name}[{rng.randint(0, 9)}]",
                      f"{name}={rng.randint(2, 512)}", f"{name}.{func}"])
    return tok.replace("_", r"\_")


def with_code(rng: random.Random, lang: str, text: str) -> str:
    """文の頭か途中に、コードの文字を入れる"""
    tok = rf"\texttt{{{code_token(rng)}}}"
    if rng.random() < 0.5:
        return tok + (" により" if lang == "ja" else " ") + text
    return text.rstrip("。.") + ("（" + tok + "）。" if lang == "ja" else f" ({tok}).")


def report_list_block(rng: random.Random, lang: str, i: int) -> SourceBlock:
    """本物のレポートのような箇条書き（Variant.report_lists）"""
    kind = rng.choice(["titled", "titled", "io", "code"])
    env, opts = rng.choice(["itemize", "itemize", "enumerate"]), ""
    if kind == "titled":   # \item \textbf{題名}\\ 説明（題名だけで1行、説明は次の行から何行か）
        items = []
        for _ in range(rng.randint(2, 5)):
            body = sentences(rng, lang, rng.randint(1, 3))
            if rng.random() < 0.6:
                body = with_code(rng, lang, body)
            items.append(rf"\textbf{{{short_item(rng, lang)}}}\\" + "\n      " + body)
        lines = [rf"\item {item}" for item in items]
    elif kind == "io":     # \item[入力:] 短い説明（アルゴリズムの説明の頭）
        env = "description"
        terms = rng.choice(IO_TERMS[lang])
        items = [short_item(rng, lang) + (rng.choice(["", "（" + rf"\texttt{{{code_token(rng)}}}" + "）"]) if lang == "ja"
                                          else rng.choice(["", rf" (\texttt{{{code_token(rng)}}})"]))
                 for _ in terms]
        lines = [rf"\item[{t}] {item}" for t, item in zip(terms, items)]
    else:                  # コードの文字が入った文の項目
        lines = [rf"\item {with_code(rng, lang, sentences(rng, lang, rng.randint(1, 2)))}" for _ in range(rng.randint(2, 5))]
    sep = "\n\n" if kind == "titled" and rng.random() < 0.5 else "\n"   # 項目の間の空行（本物のレポートにある）
    first = lines[0]
    head_end = first.index("]") + 1 if env == "description" else len(r"\item ")
    lines[0] = first[:head_end] + mark(f"b{i}s") + first[head_end:]
    lines[-1] += mark(f"b{i}e")
    body = sep.join("  " + line for line in lines)
    tex = "\n".join([rf"\begin{{{env}}}{opts}", body, rf"\end{{{env}}}"])
    return SourceBlock(i, "list", None, tex)


def list_block(rng: random.Random, lang: str, i: int) -> SourceBlock:
    report_lists = _ACTIVE[0].report_lists
    if report_lists > 0.0 and rng.random() < report_lists:   # 0 なら乱数を使わない（今までと同じ文書）
        return report_list_block(rng, lang, i)
    env = rng.choice(["itemize", "itemize", "enumerate", "description"])
    if hard() and rng.random() < 0.4:
        env = "description"   # 見出し語と説明の項目が続く形（項目の間で割れやすい・段落と取り違えやすい）
    if hard() and env == "description":
        items = [decorate(rng, sentences(rng, lang, rng.randint(2, 4)), lang) for _ in range(rng.randint(2, 5))]   # 何行にもなる項目
    elif natural() and rng.random() < 0.5:
        items = [short_item(rng, lang) for _ in range(rng.randint(2, 6))]   # 名詞だけの短い項目（本物の箇条書きに多い）
    else:
        items = [decorate(rng, sentences(rng, lang, rng.randint(1, 2)), lang) for _ in range(rng.randint(2, 5))]
    if env == "description":
        terms = rng.sample(C().words[lang]["leads"] + C().words[lang]["headings"], len(items))
        lines = [rf"\item[{t}] {item}" for t, item in zip(terms, items)]
        opts = ""
    else:
        lines = [rf"\item {item}" for item in items]
        label = pick(rng, "list_label", LIST_LABELS)
        if env == "itemize" and "*" not in label and rng.random() < 0.5:
            opts = f"[label={label}]"
        elif env == "enumerate" and "*" in label and rng.random() < 0.5:
            opts = f"[label={label}]"
        else:
            opts = ""
    # 目印は最初の項目の文字の前と、最後の項目の文字の後
    first = lines[0]
    head_end = first.index("]") + 1 if env == "description" else len(r"\item ")
    lines[0] = first[:head_end] + mark(f"b{i}s") + first[head_end:]
    lines[-1] += mark(f"b{i}e")
    tex = "\n".join([rf"\begin{{{env}}}{opts}", *("  " + line for line in lines), rf"\end{{{env}}}"])
    return SourceBlock(i, "list", None, tex)


def title_blocks(rng: random.Random, lang: str, i: int) -> list[SourceBlock]:
    """タイトル・著者・（ときどき）日付。日付を出さない文書もある（\\date{}）"""
    w = C().words[lang]
    title = (rng.choice(w["nouns"]) + "と" + rng.choice(w["nouns"]) + "の" + rng.choice(["調査", "記録", "検討"])) if lang == "ja" \
        else f"On {rng.choice(w['nouns'])} and {rng.choice(w['nouns'])}".title()
    with_date = rng.random() < 0.7
    month, day = rng.randint(1, 12), rng.randint(1, 28)
    date = f"2025年{month}月{day}日" if lang == "ja" else rng.choice([f"2025/{month}/{day}", f"{day} March 2025"])
    tex = [rf"\title{{{mark(f'b{i}s')}{title}{mark(f'b{i}e')}}}",
           rf"\author{{{mark(f'b{i + 1}s')}{rng.choice(w['authors'])}{mark(f'b{i + 1}e')}}}",
           rf"\date{{{mark(f'b{i + 2}s')}{date}{mark(f'b{i + 2}e')}}}" if with_date else r"\date{}",
           r"\maketitle"]
    blocks = [SourceBlock(i, "title", None, "\n".join(tex), full_width=True),
              SourceBlock(i + 1, "author", None, "", full_width=True)]
    if with_date:
        blocks.append(SourceBlock(i + 2, "date", None, "", full_width=True))
    return blocks


# ---- 表・図・数式・コード ----


def caption(rng: random.Random, lang: str, i: int) -> str:
    text = rng.choice(C().words[lang]["nouns"]) + rng.choice(C().words[lang]["captions"])
    if hard() and rng.random() < 0.5:
        # 文の続く長いキャプション（何行にもなり、段落と取り違えやすい）
        text = text + ("。" if lang == "ja" else ". ") + sentences(rng, lang, rng.randint(1, 3))
    return rf"\caption{{{mark(f'b{i}s')}{text[0].upper() + text[1:]}{mark(f'b{i}e')}}}"


def table_blocks(rng: random.Random, lang: str, i: int) -> list[SourceBlock]:
    """表とキャプション。キャプションは表の上か下。番号: 表 i、キャプション i+1"""
    cols, rows = rng.randint(2, 5), rng.randint(2, 6)
    style = rng.choice(["grid", "booktabs", "hline", "none"])
    header = rng.sample(C().cell_words[lang], cols)
    if natural():
        digits = [rng.choice([0, 1, 2]) for _ in range(cols)]          # 同じ列は同じ桁
        scale = [rng.choice([1, 10, 100, 1000]) for _ in range(cols)]   # 列ごとの大きさ
        labels = rng.random() < 0.6                                     # 1列目は項目名（行の名前）
        pool = C().cell_words[lang] + C().words[lang]["leads"]
        body = [[(rng.choice(pool) if labels and c == 0 else f"{rng.uniform(0, scale[c]):.{digits[c]}f}") for c in range(cols)]
                for _ in range(rows)]
    else:
        body = [[f"{rng.uniform(0, 500):.{rng.choice([0, 1, 2])}f}" for _ in range(cols)] for _ in range(rows)]
    rule = "|" if style == "grid" else ""
    spec = rule + rule.join(rng.choice("lcr") for _ in range(cols)) + rule
    top, mid, bottom = {"grid": (r"\hline",) * 3, "hline": (r"\hline",) * 3,
                        "booktabs": (r"\toprule", r"\midrule", r"\bottomrule"), "none": ("", "", "")}[style]
    lines = [top, " & ".join(header) + r" \\", mid]
    for k, row in enumerate(body):
        lines.append(" & ".join(row) + r" \\")
        if style == "grid" and k < rows - 1:
            lines.append(r"\hline")
    lines.append(bottom)
    table_tex = [f"  {mark(f'b{i}s')}\\par", rf"  \begin{{tabular}}{{{spec}}}", *(f"    {x}" for x in lines if x),
                 r"  \end{tabular}", f"  \\par{mark(f'b{i}e')}"]
    cap = f"  {caption(rng, lang, i + 1)}"
    above = rng.random() < 0.6
    body_tex = [cap, *table_tex] if above else [*table_tex, cap]
    tex = "\n".join([r"\begin{table}[htbp]", r"  \centering", *body_tex, r"\end{table}"])
    table = SourceBlock(i, "table", None, tex, kind="table", own_line_marks=True,
                        text="\n".join(" ".join(r) for r in [header, *body]))
    cap_block = SourceBlock(i + 1, "caption", None, "")
    return [cap_block, table] if above else [table, cap_block]


def figure_png(rng: random.Random) -> bytes:
    """図の画像（折れ線か円）"""
    w, h = 500, rng.randint(250, 400)
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    if rng.random() < 0.5:
        pts = [(30 + k * (w - 60) // 8, rng.randint(30, h - 30)) for k in range(9)]
        d.line(pts, fill=(30, 60, 160), width=4)
        d.line([(30, h - 20), (w - 20, h - 20)], fill="black", width=2)
    else:
        for _ in range(rng.randint(3, 6)):
            x, y, r = rng.randint(60, w - 60), rng.randint(60, h - 60), rng.randint(15, 50)
            d.ellipse([x - r, y - r, x + r, y + r], outline=(160, 40, 40), width=3)
    out = io.BytesIO()
    img.save(out, format="PNG")
    return out.getvalue()


def figure_blocks(rng: random.Random, lang: str, i: int) -> list[SourceBlock]:
    """図とキャプション。キャプションはたいてい図の下。番号: 図 i、キャプション i+1"""
    files = {}
    if rng.random() < 0.7:
        name = f"pic{i}.png"
        files[name] = figure_png(rng)
        body = rf"\includegraphics[width={rng.uniform(0.35, 0.75):.2f}\linewidth]{{{name}}}"
    else:
        body = rf"\fbox{{\rule{{0pt}}{{{rng.uniform(1.5, 3.5):.1f}cm}}\hspace{{{rng.uniform(0.3, 0.6):.2f}\linewidth}}}}"
    fig_tex = [f"  {mark(f'b{i}s')}\\par", f"  {body}", f"  \\par{mark(f'b{i}e')}"]
    cap = f"  {caption(rng, lang, i + 1)}"
    below = rng.random() < 0.8
    tex = "\n".join([r"\begin{figure}[htbp]", r"  \centering", *(fig_tex + [cap] if below else [cap] + fig_tex),
                     r"\end{figure}"])
    fig = SourceBlock(i, "figure", None, tex, kind="figure", own_line_marks=True, files=files)
    cap_block = SourceBlock(i + 1, "caption", None, "")
    return [fig, cap_block] if below else [cap_block, fig]


def math_block(rng: random.Random, i: int) -> SourceBlock:
    """別行立ての数式。式番号つき（equation）、複数行（align* / gather*）、\\[ \\]"""
    env = rng.choice(["equation", "align*", "gather*", "display"])
    n = 1 if env in ("equation", "display") else rng.randint(2, 3)
    exprs = []
    for _ in range(n):
        if C().display_formulas:
            exprs.append(rng.choice(C().display_formulas))   # 本物の数式（real のパック）。align* でも & は付けない
            continue
        parts = rng.sample(C().math_parts, rng.randint(1, 3))
        lhs = rng.choice(["E", "g(x)", "P", "L_{0}"])
        amp = "&" if env == "align*" else ""
        exprs.append(f"{lhs} {amp}= " + " + ".join(parts))
    exprs[0] = mark(f"b{i}s") + exprs[0]
    exprs[-1] += mark(f"b{i}e")
    body = " \\\\\n".join(exprs)
    tex = rf"\[{body}\]" if env == "display" else f"\\begin{{{env}}}\n{body}\n\\end{{{env}}}"
    return SourceBlock(i, "math", None, tex)


# 本物のレポートのようなコードの材料（report_code）。言語は C 風・Python 風・ML 風
CODE_NAMES = ["x", "n", "count", "buf", "node", "env", "nest", "result", "value", "idx", "label", "table", "key", "item",
              "left", "right", "cond_code", "frame", "prev", "total", "ast", "stack", "args", "path", "width"]
CODE_FUNCS = ["trans_stmt", "inc_label", "sprintf", "emit", "lookup", "insert", "push", "read_frame", "compute", "hash",
              "printf", "append", "get", "parse_expr", "check_type"]
CODE_COMMENTS = {"ja": ["ここで条件を調べる", "ラベルを1つ進める", "左が偽ならその場で飛ぶ", "表に登録する", "次のフレームを読む",
                        "本体を必ず1回実行してから条件を判定する", "結果をまとめて返す", "空なら何もしない"],
                 "en": ["check the condition here", "advance the label", "jump if the left side is false", "register in the table",
                        "read the next frame", "run the body once before testing the condition", "return the result",
                        "do nothing when empty"]}
CODE_SYNTAX = {  # 言語 → (コメントの書き方, ブロックを開く行の形, 閉じる行, listings の言語)
    "c": ("// {}", "{kw} ({a} < {b}) {{", "}}", "C"),
    "py": ("# {}", "{kw} {a} < {b}:", None, "Python"),
    "ml": ("(* {} *)", "| {F} ({a},{b}) ->", None, "Caml"),
}


def code_call(rng: random.Random) -> str:
    names = rng.sample(CODE_NAMES, rng.randint(1, 4))
    return f"{rng.choice(CODE_FUNCS)}({', '.join(names)})" if rng.random() < 0.6 else f"{rng.choice(CODE_FUNCS)} {' '.join(names)}"


def report_code(rng: random.Random, lang: str) -> tuple[list[str], str]:
    """本物のレポートのようなコードの行と、listings の言語の名前。長い行は 80〜130 文字（breaklines で折り返される）"""
    kind = rng.choice(list(CODE_SYNTAX))
    comment, opener, closer, language = CODE_SYNTAX[kind]
    unit = rng.choice([2, 4])
    depth, lines = 0, []
    for _ in range(rng.randint(12, 50)):
        r = rng.random()
        pad = " " * (unit * depth)
        if r < 0.07:
            lines.append("")
        elif r < 0.2:
            text = rng.choice(CODE_COMMENTS[lang])
            if rng.random() < 0.3:
                text += ("。" if lang == "ja" else ". ") + rng.choice(CODE_COMMENTS[lang])
            lines.append(pad + comment.format(text))
        elif r < 0.35 and depth < 6:
            lines.append(pad + opener.format(kw=rng.choice(["if", "while", "for"]), a=rng.choice(CODE_NAMES),
                                             b=rng.choice(CODE_NAMES), F=rng.choice(["If", "While", "Call", "Assign"])))
            depth += 1
        elif r < 0.47 and depth > 0:
            depth -= 1
            if closer:
                lines.append(" " * (unit * depth) + closer.format())
        elif r < 0.57:   # 前の行にそろえた深い字下げ（ML の ^ でつなぐ行など）
            lines.append(" " * rng.randint(16, 50) + rng.choice(["^ ", "+ ", "&& ", ""]) + code_call(rng))
        else:
            stmt = f"{rng.choice(CODE_NAMES)} = {code_call(rng)}"
            if rng.random() < 0.25:   # 折り返す長い行
                while len(pad + stmt) < rng.randint(80, 130):
                    stmt += rng.choice([" + ", " ^ ", ", "]) + code_call(rng)
            lines.append(pad + stmt + (";" if kind == "c" else ""))
    while lines and not lines[-1].strip():
        lines.pop()
    while lines and not lines[0].strip():
        lines.pop(0)
    return lines, language


def code_block(rng: random.Random, i: int, lang: str = "ja") -> SourceBlock:
    long_code = _ACTIVE[0].long_code
    if long_code > 0.0 and rng.random() < long_code:   # 0 なら乱数を使わない（今までと同じ文書）
        lines, language = report_code(rng, lang)
        opts = [r"basicstyle=\ttfamily" + rng.choice([r"\small", r"\small", r"\footnotesize"]), "columns=fixed",
                "keepspaces=true", "showstringspaces=false", "breaklines=true"]
        if rng.random() < 0.85:
            opts.append(rf"numbers=left,numberstyle=\tiny,firstnumber={rng.choice([1, 1, rng.randint(2, 400)])}")
        frame = rng.choice(["lines", "lines", "single", "none"])
        if frame != "none":
            opts.append(f"frame={frame}")
        if rng.random() < 0.5:
            opts.append(f"language={language}")
        begin, end = rf"\begin{{lstlisting}}[{','.join(opts)}]", r"\end{lstlisting}"
        tex = "\n".join([f"{mark(f'b{i}s')}\\par", begin, *lines, end, f"\\par{mark(f'b{i}e')}"])
        return SourceBlock(i, "code", None, tex, own_line_marks=True, text="\n".join(lines))
    lines = rng.choice(C().code_snippets)
    if rng.random() < 0.5:
        begin, end = r"\begin{verbatim}", r"\end{verbatim}"
    else:
        opts = [r"basicstyle=\ttfamily" + rng.choice(["", r"\small", r"\footnotesize"]), "columns=fixed"]
        if rng.random() < 0.3:
            opts.append("frame=single")
        if rng.random() < 0.3:
            opts.append(r"numbers=left,numberstyle=\tiny")
        begin, end = rf"\begin{{lstlisting}}[{','.join(opts)}]", r"\end{lstlisting}"
    tex = "\n".join([f"{mark(f'b{i}s')}\\par", begin, *lines, end, f"\\par{mark(f'b{i}e')}"])
    return SourceBlock(i, "code", None, tex, own_line_marks=True, text="\n".join(lines))


# ---- 文書 ----


def random_document(rng: random.Random, lang: str, variant: Variant | None = None) -> tuple[str, list[SourceBlock], Style]:
    """ランダムな文書の TeX、置いたブロックの一覧、見た目の設定を返す。variant で見た目を絞り、中身の材料を変えられる。
    variant.body が "mix" なら、文書ごとに MIX_NATURAL の割合で自然な本文、残りは前の作り方の本文にする
    （どちらかだけで学習すると、もう一方の形に弱くなった。FINDINGS.md 4.15）"""
    variant = variant or Variant()
    if variant.body == "mix":
        variant = replace(variant, body="natural" if rng.random() < MIX_NATURAL else "random")
    if 0.0 < variant.hard < 1.0:   # 0 なら乱数を使わない（今までと同じ文書）
        variant = replace(variant, hard=1.0 if rng.random() < variant.hard else 0.0)
    with use_variant(variant):
        return _random_document(rng, lang)


# 見出しの並び（outline="tree"）。本物のレポートの目次に近づける: section の下に subsection、その下に subsubsection。
# 深くなるときは1段ずつ、浅くなるときは何段でも。見出しのすぐ後に、下の見出しが続くこともある
SECTIONS = (2, 3)                    # section の数（この範囲から）
SUBSECTIONS = [0, 1, 1, 2]           # 1つの section の下の subsection の数（ここから選ぶ）
SUBSUBSECTIONS = [0, 0, 0, 1, 2]     # 1つの subsection の下の subsubsection の数
IRREGULAR = 0.1                      # 崩れた文書の割合（学生のレポートでは実際にある。全部きれいだと崩れた文書に弱くなる）
NO_BODY = 0.5                        # 次の見出しが深いとき、本文を挟まない割合（\section{実験} の直後に \subsection{方法}）


def outline_levels(rng: random.Random) -> list[int]:
    """見出しのレベルの並び（目次の木を上から読んだ順）。IRREGULAR の割合で崩す:
    shift: 全部1段深い（subsection から始まる短いレポート）/ skip: 1か所だけ1段飛ばす（1 → 3）/ random: 前の作り方（くじ引き）"""
    levels = []
    for _ in range(rng.randint(*SECTIONS)):
        levels.append(1)
        for _ in range(rng.choice(SUBSECTIONS)):
            levels.append(2)
            levels += [3] * rng.choice(SUBSUBSECTIONS)
    if rng.random() < IRREGULAR:
        kind = rng.choice(["shift", "skip", "random"])
        if kind == "shift":
            levels = [min(3, level + 1) for level in levels]
        elif kind == "skip":
            twos = [k for k in range(1, len(levels)) if levels[k] == 2 and levels[k - 1] == 1]
            if twos:
                k = rng.choice(twos)
                levels[k] = 3
                for j in range(k + 1, len(levels)):   # 下の subsubsection は、そのまま 3（飛ばした見出しの続き）
                    if levels[j] != 3:
                        break
        else:
            levels = [rng.choice([1, 1, 2, 2, 3]) for _ in levels]
    return levels


def body_blocks(rng: random.Random, lang: str, start: int) -> list[SourceBlock]:
    """見出しの後の本文のブロック1つ（段落・箇条書き・表・図・数式・コードのどれか）"""
    r = rng.random()
    if r < 0.5:
        return [paragraph(rng, lang, start)]
    if r < 0.65:
        return [list_block(rng, lang, start)]
    if r < 0.73:
        return table_blocks(rng, lang, start)
    if r < 0.8:
        return figure_blocks(rng, lang, start)
    if r < 0.9:
        return [math_block(rng, start)]
    return [code_block(rng, start, lang)]


def _random_document(rng: random.Random, lang: str) -> tuple[str, list[SourceBlock], Style]:
    style = random_style(rng, lang)
    if hard() and rng.random() < 0.5:
        style = replace(style, no_indent=True, parskip=rng.random() < 0.5)
    _NO_INDENT[0] = style.no_indent
    blocks: list[SourceBlock] = []
    if rng.random() < (0.8 if natural() else 0.6):   # レポートにはたいていタイトルがある
        blocks += title_blocks(rng, lang, 0)
    if natural():
        return _natural_document(rng, lang, style, blocks)
    if _ACTIVE[0].outline == "random":   # 前の作り方（同じ種なら前と同じ文書）
        for _ in range(rng.randint(2, 5)):
            blocks.append(heading(rng, style, len(blocks)))
            for _ in range(rng.randint(1, 4)):
                blocks += body_blocks(rng, lang, len(blocks))
    else:
        levels = outline_levels(rng)
        for k, level in enumerate(levels):
            blocks.append(heading(rng, style, len(blocks), level))
            deeper_next = k + 1 < len(levels) and levels[k + 1] > level
            n = 0 if deeper_next and rng.random() < NO_BODY else rng.randint(1, 3)
            for _ in range(n):
                blocks += body_blocks(rng, lang, len(blocks))
    body = "\n\n".join(b.tex for b in blocks if b.tex)
    return preamble(style) + body + "\n\\end{document}\n", blocks, style


def heading_titles(rng: random.Random, lang: str, levels: list[int]) -> list[str]:
    """見出しの言葉。文書の中で重ならない（足りなければ重なってよい）。最初と最後の section は、ふつう決まった言葉
    （「はじめに」「まとめ」など。材料のパックの opening・closing）"""
    w = C().words[lang]
    pool = list(w["headings"])
    rng.shuffle(pool)
    tops = [k for k, level in enumerate(levels) if level == 1]
    fixed = {}
    if tops and w.get("opening") and rng.random() < 0.7:
        fixed[tops[0]] = rng.choice(w["opening"])
    if len(tops) > 1 and w.get("closing") and rng.random() < 0.7:
        fixed[tops[-1]] = rng.choice(w["closing"])
    rest = [t for t in pool if t not in fixed.values()]
    titles = []
    for k in range(len(levels)):
        if k in fixed:
            titles.append(fixed[k])
        else:
            titles.append(rest.pop() if rest else rng.choice(w["headings"]))
    return titles


def section_body(rng: random.Random, lang: str, n: int, start: int) -> list[SourceBlock]:
    """1つの見出しの後の本文（ブロック n 個くらい）。本物のレポートの並び:
    - 段落でないブロック（数式・コード・箇条書き・表・図）の前には、たいてい紹介の段落（「次に示す。」）
    - 同じ種類の段落でないブロックは続けない（箇条書きが2つ並ぶ、など）
    - 数式の後は、ときどき「ここで、」で始まる段落"""
    out: list[SourceBlock] = []
    while len([b for b in out if b.label != "caption"]) < n:
        new = body_blocks(rng, lang, start + len(out))
        kind = new[0].kind if new[0].kind != "text" else new[0].label
        if new[0].label == "caption":
            kind = new[1].kind
        prev = None
        for b in reversed(out):
            if b.label != "caption":
                prev = b.kind if b.kind != "text" else b.label
                break
        if kind != "paragraph" and kind == prev:
            continue   # 同じ種類が続く → 引き直す
        if kind != "paragraph" and prev != "paragraph" and rng.random() < 0.7:
            out.append(paragraph(rng, lang, start + len(out), intro=True))
            new = body_blocks_again(rng, lang, start + len(out), kind)
        out += new
        if kind == "math" and rng.random() < 0.4:
            out.append(paragraph(rng, lang, start + len(out), lead=rng.choice(AFTER_MATH[lang])))
    return out


def body_blocks_again(rng: random.Random, lang: str, start: int, kind: str) -> list[SourceBlock]:
    """紹介の段落を前に入れたので、番号を付け直して同じ種類のブロックを作り直す"""
    return {"list": lambda: [list_block(rng, lang, start)], "table": lambda: table_blocks(rng, lang, start),
            "figure": lambda: figure_blocks(rng, lang, start), "math": lambda: [math_block(rng, start)],
            "code": lambda: [code_block(rng, start, lang)]}[kind]()


def _natural_document(rng: random.Random, lang: str, style: Style, blocks: list[SourceBlock]):
    levels = outline_levels(rng) if _ACTIVE[0].outline == "tree" else [rng.choice([1, 1, 2, 2, 3]) for _ in range(rng.randint(2, 5))]
    titles = heading_titles(rng, lang, levels)
    for k, level in enumerate(levels):
        blocks.append(heading(rng, style, len(blocks), level, titles[k]))
        deeper_next = k + 1 < len(levels) and levels[k + 1] > level
        n = 0 if deeper_next and rng.random() < NO_BODY else rng.randint(1, 3)
        if n:
            blocks += section_body(rng, lang, n, len(blocks))
    body = "\n\n".join(b.tex for b in blocks if b.tex)
    return preamble(style) + body + "\n\\end{document}\n", blocks, style


def document_files(blocks: list[SourceBlock]) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    for b in blocks:
        files.update(b.files)
    return files
