"""
評価用のランダムな文書（TeX）を作る。各ブロックの始まりと終わりに目印 \\mk{b{番号}s} / \\mk{b{番号}e} を埋め込む。
文中の装飾（太字・斜体・下線）も、装飾した語の前後に目印 \\mk{b{番号}d{何個目}s} / \\mk{b{番号}d{何個目}e} を置く。
ページ番号には \\mk{pn{ページ}s} / \\mk{pn{ページ}e}、ヘッダー（柱）には \\mk{hd{ページ}s} / \\mk{hd{ページ}e} を置く。

文書に入れるもの（FEATURES）を選べるので、表だけ・2段組だけ、のように機能ごとに評価できる。

block_classifier/doc_gen.py（学習データ用）とは別に作る。同じ作り方の文書で評価すると、
block_classifier だけが「学習で見たことのある文書」で評価されて、実力より高く出てしまうため。
"""
import io
import random
from dataclasses import dataclass, field

from PIL import Image, ImageDraw

# 文書に入れられるもの。見出し・段落・箇条書きはいつも入る
FEATURES = ["title", "decoration", "table", "figure", "math", "code", "two_column", "page_number", "header", "fonts", "layout", "styles"]

PREAMBLE = r"""%(documentclass)s
%(geometry)s\usepackage%(graphicx)s{graphicx}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{array}
\usepackage{listings}
%(fonts)s\newcommand{\mk}[1]{\leavevmode%(mark)s}
%(pagestyle)s
%(probe)s\begin{document}
"""

# ページ番号もヘッダーも出さない（ページをまたぐブロックの範囲に入らないように）
NO_PAGE_STYLE = r"\pagestyle{empty}"
# layout の文書では、\maketitle がタイトルのページに付ける plain なども空にする（article はタイトルのページに番号を出す）
NO_PAGE_STYLE_ALL = r"""\makeatletter
\let\ps@plain\ps@empty
\let\ps@plainfoot\ps@empty
\let\ps@plainhead\ps@empty
\makeatother
\pagestyle{empty}"""
# ページ番号・ヘッダーを出し、その前後に目印を置く。jsarticle の \maketitle は1ページ目を plainfoot / plainhead にするので、
# それも同じにする（1ページ目だけ目印が無い、とならないように）
PAGE_STYLE = r"""\makeatletter
\def\ps@evalpage{\let\@mkboth\@gobbletwo%%
  \def\@oddhead{%(head)s}\let\@evenhead\@oddhead%%
  \def\@oddfoot{%(foot)s}\let\@evenfoot\@oddfoot}
\let\ps@plain\ps@evalpage
\let\ps@plainfoot\ps@evalpage
\let\ps@plainhead\ps@evalpage
\makeatother
\pagestyle{evalpage}"""
PAGE_NUMBER_FOOT = r"\hfil\mk{pn\thepage s}\thepage\mk{pn\thepage e}\hfil"
# fancyhdr で出すとき。目印は今までと同じ名前。\maketitle のページ（plain など）も同じ書式にする
FANCY_PAGE_STYLE = r"""\usepackage{fancyhdr}
\fancypagestyle{evalpage}{\fancyhf{}%(head)s%(foot)s\renewcommand{\headrulewidth}{%(rule)s}}
\makeatletter
\let\ps@plain\ps@evalpage
\let\ps@plainfoot\ps@evalpage
\let\ps@plainhead\ps@evalpage
\makeatother
\pagestyle{evalpage}"""
HEADER_TEXT = {"ja": "評価用の文書", "en": "Evaluation document"}  # ヘッダー（柱）の文字。右寄せにする

# 書体（PDF読み込みの許可リストの段階1。ai/CONSTRAINTS.md）。書体の名前に頼るルールが崩れないかを見るため。
# 数式の書体は CM 系（既定・lmodern・mathpazo・mathptmx）だけ（数式OCR の学習書体と同じ）。ほかの本文の書体は数式を変えない。
# 学習データ（hybrid_extractor/doc_gen.py）と同じ書体もあるが、文書の作り方は別。
# 欧文の本文: (プリアンブル, T1 で組めるか)。T1 で組めないもの（CM のまま）は、cm-super が無い環境だと
# 名前の無いビットマップ書体（Type3）になり、合字などの文字が消えるので、T1 と組み合わせない
TEXT_FONTS = {
    "default": ("", False),
    "lmodern": (r"\usepackage{lmodern}", True),
    "times": (r"\usepackage{times}", True),
    "palatino": (r"\usepackage{palatino}", True),
    "helvet": (r"\usepackage{helvet}\renewcommand{\familydefault}{\sfdefault}", True),
    "bookman": (r"\usepackage{bookman}", True),
    "charter": (r"\usepackage{charter}", True),
    "newcent": (r"\usepackage{newcent}", True),
    "mathptmx": (r"\usepackage{mathptmx}", True),
    "mathpazo": (r"\usepackage{mathpazo}", True),
}
# 等幅（コード）。inconsolata は入っていない環境があるので使わない
MONO_FONTS = {"default": "", "courier": r"\usepackage{courier}"}
# 和文。dvipdfmx のマップを \special{pdf:mapfile} で切り替える（None は既定のマップ）
JA_FONT_MAPS = {"default": None, "ipaex": "uptex-ipaex.map", "ipa": "uptex-ipa.map", "haranoaji": "uptex-haranoaji.map"}
T1_RATE = 0.3  # \usepackage[T1]{fontenc} を付ける割合（T1 で組める書体のときだけ）


@dataclass
class Fonts:
    """文書の書体。キーは TEXT_FONTS / MONO_FONTS / JA_FONT_MAPS のもの"""
    ja: str = "default"
    text: str = "default"
    mono: str = "default"
    t1: bool = False

    def preamble(self, layout: "Layout | None" = None) -> str:
        """\\begin{document} の前に足す行（何も変えなければ空）。和文の書体の切り替え方はエンジンで変わる
        （dvipdfmx はマップ、LuaLaTeX は luatexja-preset。pdflatex は日本語を組まない）"""
        lines = [r"\usepackage[T1]{fontenc}"] if self.t1 else []
        lines += [tex for tex in (TEXT_FONTS[self.text][0], MONO_FONTS[self.mono]) if tex]
        engine = layout.engine if layout else "uplatex"
        if engine in DVI_ENGINES and JA_FONT_MAPS[self.ja]:
            lines.append(rf"\AtBeginDvi{{\special{{pdf:mapfile {JA_FONT_MAPS[self.ja]}}}}}")
        elif engine == "lualatex" and self.ja in LUATEXJA_PRESETS and layout.cls not in ENGLISH_ONLY:
            lines.append(rf"\usepackage[{LUATEXJA_PRESETS[self.ja]}]{{luatexja-preset}}")
        return "".join(line + "\n" for line in lines)

    def tags(self) -> dict[str, str]:
        """評価の切り口（どの書体で崩れたか）に使う tags"""
        return {"font_ja": self.ja, "font_en": self.text, "font_tt": self.mono, "fontenc": "T1" if self.t1 else "OT1"}


def random_fonts(rng: random.Random) -> Fonts:
    """書体をランダムに選ぶ。T1 は、本文の書体が T1 で組めて、等幅も T1 で組めるとき（courier か lmodern）だけ"""
    text = rng.choice(list(TEXT_FONTS))
    mono = rng.choice(list(MONO_FONTS))
    t1 = TEXT_FONTS[text][1] and rng.random() < T1_RATE
    if t1 and text != "lmodern":
        mono = "courier"  # CM の等幅は T1 で組めない（lmodern は等幅も T1 の Latin Modern になる）
    return Fonts(ja=rng.choice(list(JA_FONT_MAPS)), text=text, mono=mono, t1=t1)


# エンジン・文書クラス・組版（PDF読み込みの許可リストの段階2。ai/CONSTRAINTS.md）。
# 目印の命令はエンジンごとに違うが、名前（b{番号}s など）と読み方（marks.py の resolve_names）は同じ
MARK_COMMANDS = {
    "dvipdfmx": r"\special{pdf:dest (#1) [@thispage /XYZ @xpos @ypos null]}",  # uplatex / platex。dvipdfmx に -C 0x0010
    "lualatex": r"\pdfextension dest name{#1} xyz\relax",
    "pdflatex": r"\pdfdest name{#1} xyz\relax",
}
DVI_ENGINES = {"uplatex", "platex"}  # DVI を出して dvipdfmx で PDF にするエンジン
# 文書クラス → {エンジン: クラスのオプション}。article と pdflatex は日本語を組めないので英語の文書だけ
CLASS_ENGINES = {
    "jsarticle": {"uplatex": "uplatex,dvipdfmx", "platex": "dvipdfmx"},
    "bxjsarticle": {"uplatex": "uplatex,dvipdfmx,ja=standard", "lualatex": "lualatex,ja=standard"},
    "jlreq": {"uplatex": "uplatex,dvipdfmx", "lualatex": ""},
    "ltjsarticle": {"lualatex": ""},
    "article": {"pdflatex": "", "lualatex": ""},
}
ENGLISH_ONLY = {"article", "pdflatex"}
# 文字サイズ。article は 10〜12pt だけ。jsarticle 系は 9pt・14pt も（\mag で文書全体を拡大・縮小する）
CLASS_SIZES = {"article": ["10pt", "11pt", "12pt"]}
SIZES = ["9pt", "10pt", "11pt", "12pt", "14pt"]
PAPERS = ["a4", "a5", "b5", "letter"]
PAPER_SIZES_MM = {"a4": (210, 297), "a5": (148, 210), "b5": (176, 250), "letter": (216, 279)}  # 縦向きの (幅, 高さ)
# 組版が壊れない（表が段からはみ出したり、ページより長くなったりしない）組み合わせだけを選ぶための目安。
# 1行（2段組なら1段）に入る全角の文字数と、1ページの行数がこれより少ない組み合わせは選び直す。
# 日本語の2段組の論文は1段24字前後。A5 の2段組に 12pt（1段14字）で表が段からはみ出し、14pt・余白 30mm で表がページより長くなった
MIN_CHARS_PER_LINE = 20
MIN_LINES_PER_PAGE = 26
MARGINS = {"geometry": None, "15mm": "15mm", "30mm": "30mm"}  # "geometry" は余白を指定しない（geometry の既定）
GEOMETRY_TEXT_RATIO = 0.7  # geometry の既定の本文の幅・高さ（用紙に対する割合）
LUATEXJA_PRESETS = {"ipaex": "ipaex", "ipa": "ipa", "haranoaji": "haranoaji"}  # 和文の書体（LuaLaTeX のとき）

# 折り返す列（p{幅}）の幅を、行の幅（\linewidth）に対する割合で決める（1段組 / 2段組の段の中）。
# layout を使う文書は用紙・文字サイズで行の幅が大きく変わるので、cm ではなく割合にする
WRAP_WIDTH_RATIO = {False: 0.4, True: 0.45}
MAX_NARROW_WRAP_COLS = 3  # layout の文書で、2段組の段の中に置く「折り返す列のある表」の列数の上限
# \tabcolsep を測る目印。ページの頭に高さ0の箱で置くので、組版は変わらない
# 1em（本文の文字1つ分）も測る。正解の範囲を、文書の文字の大きさに合わせて広げるため（ground_truth.py の scale）。
# 本文には置かず、1ページ目を出力するときにページの左上に重ねる（本文に置くと、2段組の \maketitle が次のページから始まる）
TABCOLSEP_PROBE = r"""\usepackage{atbegshi}
\AtBeginShipoutNext{\AtBeginShipoutUpperLeft{%
  \put(0,0){\mk{tcs}\hspace*{\tabcolsep}\mk{tce}}\put(0,-20){\mk{ems}\hspace*{1em}\mk{eme}}}}
"""


@dataclass
class Layout:
    """文書クラス・エンジン・用紙・文字サイズ・余白。2段組は FEATURES の two_column で決める"""
    cls: str = "jsarticle"
    engine: str = "uplatex"
    paper: str = "a4"
    landscape: bool = False
    size: str = "10pt"
    margin: str = "geometry"

    @property
    def dvi(self) -> bool:
        return self.engine in DVI_ENGINES

    def paper_options(self) -> list[str]:
        return [f"{self.paper}paper", *(["landscape"] if self.landscape else [])]

    def documentclass(self, two_column: bool) -> str:
        size = f"fontsize={self.size}" if self.cls == "jlreq" else self.size
        options = [CLASS_ENGINES[self.cls][self.engine], size, "twocolumn" if two_column else ""]
        if self.cls == "bxjsarticle":
            options += self.paper_options()  # \geometry で後から向きを変えると、本文の高さが縦向きのままでページからはみ出す
        return rf"\documentclass[{','.join(o for o in options if o)}]{{{self.cls}}}"

    def geometry(self) -> str:
        """用紙・余白。jsarticle は \mag で拡大するので truedimen（用紙の大きさまで拡大されないように）。
        bxjsarticle は geometry をクラスが読み込むので、余白だけを \geometry で指定する（用紙・向きはクラスのオプション）"""
        options = self.paper_options()
        if MARGINS[self.margin]:
            options.append(f"margin={MARGINS[self.margin]}")
        if self.cls == "bxjsarticle":
            return rf"\geometry{{margin={MARGINS[self.margin]}}}" + "\n" if MARGINS[self.margin] else ""
        if self.dvi:
            options.append("dvipdfm")
        if self.cls == "jsarticle":
            options.append("truedimen")
        return rf"\usepackage[{','.join(options)}]{{geometry}}" + "\n"

    def fits(self, two_column: bool) -> bool:
        """1行の文字数と1ページの行数が足りるか（目安。文字の大きさは指定の pt、行の間はその1.7倍とみる）"""
        width, height = PAPER_SIZES_MM[self.paper]
        if self.landscape:
            width, height = height, width
        margin = MARGINS[self.margin]
        if margin is None:
            text_w, text_h = width * GEOMETRY_TEXT_RATIO, height * GEOMETRY_TEXT_RATIO
        else:
            text_w, text_h = width - 2 * int(margin[:-2]), height - 2 * int(margin[:-2])
        size_mm = float(self.size[:-2]) * 25.4 / 72
        chars = text_w / size_mm / (2 if two_column else 1)
        return chars >= MIN_CHARS_PER_LINE and text_h / (size_mm * 1.7) >= MIN_LINES_PER_PAGE

    def tags(self) -> dict[str, str]:
        return {
            "cls": self.cls, "engine": self.engine, "paper": self.paper,
            "orientation": "landscape" if self.landscape else "portrait", "font_size": self.size, "margin": self.margin,
        }


def random_layout(rng: random.Random, lang: str, two_column: bool = False) -> Layout:
    """文書クラスとエンジンを選び、用紙・向き・文字サイズ・余白をランダムに選ぶ。
    組版が壊れる組み合わせ（Layout.fits が False。小さい用紙の2段組に大きい文字など）は選び直す"""
    pairs = [
        (cls, engine) for cls, engines in CLASS_ENGINES.items() for engine in engines
        if lang == "en" or not {cls, engine} & ENGLISH_ONLY
    ]
    cls, engine = rng.choice(pairs)
    while True:
        layout = Layout(
            cls=cls, engine=engine, paper=rng.choice(PAPERS), landscape=rng.random() < 0.2,
            size=rng.choice(CLASS_SIZES.get(cls, SIZES)), margin=rng.choice(list(MARGINS)),
        )
        if layout.fits(two_column):
            return layout


# 見た目を変えるパッケージ・書き方（PDF読み込みの許可リストの段階3。ai/CONSTRAINTS.md）。
# 正解は、許可リストの「出力での扱い」のとおりに、エディタで表せる形に落とす
# 見出し: 普通・\section* などの番号なし・titlesec で書式を変える・sectsty で書式を変える。どれも heading（レベルは同じ）。
# sectsty は jsarticle 系・jlreq では使えない（パッケージがエラーで止める）ので article だけ
HEADING_STYLES = ["plain", "starred", "titlesec", "sectsty"]
HEADING_STYLE_CLASSES = {"sectsty": {"article"}}
# 使う見出しは全部書式を決める。jlreq は見出しを独自に定義するので、決めていない \subsubsection が
# titlesec の「No format for this command」で止まった。\paragraph も、決めないと jsarticle で「Entered in horizontal mode」で止まる
TITLESEC = r"""\usepackage{titlesec}
\titleformat{\section}{\Large\sffamily\bfseries}{\thesection}{1em}{}
\titleformat{\subsection}{\large\sffamily\bfseries}{\thesubsection}{1em}{}
\titleformat{\subsubsection}{\normalsize\sffamily\bfseries}{\thesubsubsection}{1em}{}
\titleformat{\paragraph}[runin]{\normalfont\bfseries}{}{0pt}{}
\titlespacing*{\paragraph}{0pt}{1ex plus .5ex}{1em}
"""
SECTSTY = r"""\usepackage{sectsty}
\allsectionsfont{\sffamily\centering}
"""
# 箇条書き: itemize・enumerate・enumitem で記号や間隔を変えたもの・description。どれも list。
# description の見出し語は、項目の頭の太字（文中の装飾 bold）にする
LIST_STYLES = ["itemize", "enumerate", "enumitem", "description"]
ENUMITEM_OPTIONS = [
    ("itemize", r"[label=\textendash, leftmargin=*, itemsep=0pt]"),
    ("enumerate", r"[label=(\arabic*), leftmargin=*, nosep]"),
    ("enumerate", r"[label=\alph*), itemsep=2pt]"),
]
# コードの書き方: 今まで（verbatim・lstlisting）・fancyvrb の Verbatim・枠と行番号と背景色を付けた lstlisting。どれも code。
# 正解の文字はソースの行（行番号は入れない）。minted は Pygments と -shell-escape が要るので使わない
CODE_STYLES = ["plain", "fancyvrb", "listings"]
# 行番号はコードの左の余白に組まれる。余白（xleftmargin）を取らないと、2段組の右の段で行番号が段の間に出て、
# どちらの段の正解にも入らなかった
FANCYVRB_OPTIONS = [
    r"[frame=single,numbers=left,xleftmargin=2em]", r"[frame=lines,fontsize=\small]",
    r"[numbers=left,numbersep=6pt,fontsize=\small,xleftmargin=2em]",
]
LISTINGS_STYLED = (
    r"[basicstyle=\ttfamily\small,columns=fixed,numbers=left,numberstyle=\tiny,frame=single,"
    r"backgroundcolor=\color{black!5},xleftmargin=2em,framexleftmargin=1.5em]"
)
RUN_IN_RATE = 0.2  # styles の文書で、段落の代わりに \paragraph{見出し語} から始まる段落を置く割合
QUOTE_RATE = 0.3  # styles の文書で、段落の代わりに quote / quotation を置く割合
LINK_RATE = 0.4   # styles の文書で、段落の最後に色・リンク・URL の文を足す割合
LINK_SENTENCES = {
    "ja": {
        "href": r"詳細は\href{https://example.com/docs}{資料}を参照する。",
        "url": r"データは\url{https://example.com/data_v2}にある。",
        "color": r"\textcolor{red}{重要な点}に注意する。",
    },
    "en": {
        "href": r"See \href{https://example.com/docs}{the documentation}.",
        "url": r"The data is at \url{https://example.com/data_v2}.",
        "color": r"Note the \textcolor{red}{important point}.",
    },
}


@dataclass
class Styles:
    """見た目を変えるパッケージ・書き方の選び方"""
    heading: str = "plain"
    lists: str = "itemize"
    quote: bool = False
    links: bool = False
    tabularx: bool = False   # 表を tabularx にする（折り返す列を X に）。正解は table、X の列は左寄せ、列幅は持たない
    code: str = "plain"      # CODE_STYLES のどれか
    run_in: bool = False     # \paragraph{見出し語} から始まる段落を置く。正解は後ろの文と合わせて paragraph（見出し語は太字）
    fancyhdr: bool = False   # ページ番号・ヘッダーを fancyhdr で出す。正解は今までどおり other
    toc: bool = False        # 先頭に \tableofcontents を置く。正解は other。目次の中身を出すため2回コンパイルする

    def preamble(self, layout: "Layout | None" = None) -> str:
        """\\begin{document} の前に足す行。hyperref はほかのパッケージの後に読み込む決まりなので最後に置く"""
        lines = {"titlesec": TITLESEC, "sectsty": SECTSTY}.get(self.heading, "")
        if self.lists == "enumitem":
            lines += r"\usepackage{enumitem}" + "\n"
        if self.tabularx:
            lines += r"\usepackage{tabularx}" + "\n"
        if self.code == "fancyvrb":
            lines += r"\usepackage{fancyvrb}" + "\n"
        if self.code == "listings" and not self.links:
            lines += r"\usepackage{xcolor}" + "\n"  # lstlisting の背景色（links なら下で読み込む）
        if self.links:
            dvi = layout is None or layout.dvi
            # setpagesize=false: hyperref が用紙の大きさを書き込むと、jsarticle の \mag（11pt・12pt）の分だけ用紙が縮み、本文がはみ出す
            options = f"{'dvipdfmx,' if dvi else ''}colorlinks,setpagesize=false"
            lines += r"\usepackage{xcolor}" + "\n" + rf"\usepackage[{options}]{{hyperref}}" + "\n"
        return lines

    def tags(self) -> dict[str, str | bool]:
        return {
            "heading_style": self.heading, "list_style": self.lists, "has_quote": self.quote, "has_link": self.links,
            "has_tabularx": self.tabularx, "code_style": self.code, "has_run_in": self.run_in, "has_fancyhdr": self.fancyhdr,
            "has_toc": self.toc,
        }


def random_styles(rng: random.Random, cls: str = "jsarticle") -> Styles:
    """見出し・箇条書きの書き方をランダムに選び、quote と色・リンクを入れるかを決める。文書クラスで使えないものは選ばない"""
    headings = [h for h in HEADING_STYLES if cls in HEADING_STYLE_CLASSES.get(h, {cls})]
    return Styles(
        heading=rng.choice(headings), lists=rng.choice(LIST_STYLES), quote=rng.random() < 0.5, links=rng.random() < 0.5,
        tabularx=rng.random() < 0.5, code=rng.choice(CODE_STYLES), run_in=rng.random() < 0.5, fancyhdr=rng.random() < 0.5,
        toc=rng.random() < 0.3,
    )


# 言語ごとの材料。英語の文書がASCIIだけになるように、英語側には日本語を入れない
WORDS = {
    "ja": {
        "nouns": ["数式", "文書", "画像", "モデル", "手法", "データ", "精度", "構造", "段落", "見出し", "評価", "結果", "座標", "変換"],
        "verbs": ["を検討する", "を提案する", "を比較した", "を評価した", "を示す", "を改善した", "を実装した", "を確認した"],
        "headings": ["はじめに", "関連研究", "提案手法", "実験", "結果", "考察", "まとめ", "今後の課題"],
        "authors": ["山田 太郎", "佐藤 花子", "情報 太郎"],
        "captions": ["の結果", "の比較", "の概要", "の例", "の構成"],
        "sep": "",    # 単語・文の区切り（日本語は詰める）
        "end": "。",
    },
    "en": {
        "nouns": ["the model", "the document", "the layout", "the method", "the dataset", "the accuracy", "the result", "each block"],
        "verbs": ["improves", "describes", "compares", "evaluates", "shows", "extracts", "detects", "predicts"],
        "headings": ["Introduction", "Related Work", "Method", "Experiments", "Results", "Discussion", "Conclusion"],
        "authors": ["Taro Yamada", "Hanako Sato", "Alice Smith"],
        "captions": [" results", " comparison", " overview", " example", " structure"],
        "sep": " ",
        "end": ".",
    },
}
# 表のセルに入れる短い語（2段組でもはみ出さないように短くする）
TABLE_WORDS = {
    "ja": ["精度", "時間", "手法", "条件", "件数", "誤差", "平均", "最大"],
    "en": ["Acc", "Time", "Method", "Case", "Count", "Error", "Mean", "Max"],
}
HEADING_COMMANDS = ["section", "subsection", "subsubsection"]  # 見出しレベル 1, 2, 3

# 文中の装飾。jsarticle の日本語は斜体の書体が無く、\textit を付けても見た目が変わらないので、日本語には付けない
DECORATIONS = {"ja": ["bold", "underline"], "en": ["bold", "italic", "underline"]}
DECORATION_TEX = {"bold": r"\textbf", "italic": r"\textit", "underline": r"\underline"}
DECORATION_RATE = 0.04  # 1文の中で、語を1つ装飾する割合（文書の半分くらいに装飾が入る）
TITLE_RATE = 0.6        # features を指定しないとき、文書の先頭にタイトル・著者・日付（\maketitle）を置く割合

# 表の罫線の種類。エディタ（web/src/tex.ts）で作れる形に合わせる
TABLE_RULE_STYLES = ["booktabs", "grid", "hline", "none"]

# 数式の部品（ASCIIだけ）。2〜4個を + - = でつなぐ
MATH_TERMS = [
    r"x^{2}", r"\frac{a}{b}", r"\sum_{i=1}^{n} x_{i}", r"\sqrt{y}", r"\alpha", r"\beta x", r"f(x)", r"e^{-t}",
    r"\int_{0}^{1} g(t) \, dt", r"\log n", r"2 \pi r", r"\lambda_{k}",
]  # fmt: skip

# コードの例（字下げを含む）。中身は verbatim / lstlisting なので TeX として解釈されない
CODE_SNIPPETS = [
    ["def area(w, h):", "    if w < 0:", "        return 0", "    return w * h"],
    ["for i in range(n):", "    total += a[i]", "print(total)"],
    ["int main(void) {", "    int x = 0;", "    while (x < 10) {", "        x++;", "    }", "    return x;", "}"],
    ["class Node:", "    def __init__(self, v):", "        self.value = v", "        self.next = None"],
    ["if (p != NULL) {", "    p = p->next;", "}"],
]


def page_style(page_number: bool, header: str | None, title_page_too: bool = False, fancy: bool = False) -> str:
    """ページ番号・ヘッダーの設定。どちらも無ければ何も出さない（title_page_too ならタイトルのページも）。
    fancy なら fancyhdr で出す（ヘッダーがあれば下に線も引く）"""
    if not page_number and header is None:
        return NO_PAGE_STYLE_ALL if title_page_too else NO_PAGE_STYLE
    if fancy:
        return FANCY_PAGE_STYLE % {
            "head": rf"\fancyhead[R]{{\mk{{hd\thepage s}}{header}\mk{{hd\thepage e}}}}" if header is not None else "",
            "foot": r"\fancyfoot[C]{\mk{pn\thepage s}\thepage\mk{pn\thepage e}}" if page_number else "",
            "rule": "0.4pt" if header is not None else "0pt",
        }
    head = rf"\hfil\mk{{hd\thepage s}}{header}\mk{{hd\thepage e}}" if header is not None else ""
    return PAGE_STYLE % {"head": head, "foot": PAGE_NUMBER_FOOT if page_number else ""}


def preamble(
    size: str = "11pt",
    two_column: bool = False,
    page_number: bool = False,
    header: str | None = None,
    fonts: Fonts | None = None,
    layout: Layout | None = None,
    styles: Styles | None = None,
) -> str:
    """文書の頭（\\begin{document} とその直後の \\tabcolsep を測る目印まで）。header はヘッダー（柱）に出す文字。
    fonts を渡さなければ既定の書体。layout を渡さなければ jsarticle・uplatex・A4（size の文字サイズ）"""
    if layout is None:
        documentclass = rf"\documentclass[uplatex,a4paper,{size}{',twocolumn' if two_column else ''}]{{jsarticle}}"
        geometry, dvi, probe = "", True, ""
    else:
        documentclass, geometry, dvi, probe = layout.documentclass(two_column), layout.geometry(), layout.dvi, TABCOLSEP_PROBE
    return PREAMBLE % {
        "documentclass": documentclass,
        "geometry": geometry,
        "graphicx": "[dvipdfmx]" if dvi else "",
        "mark": MARK_COMMANDS["dvipdfmx" if dvi else layout.engine],
        "pagestyle": page_style(page_number, header, title_page_too=layout is not None, fancy=styles is not None and styles.fancyhdr),
        "fonts": (fonts.preamble(layout) if fonts else "") + (styles.preamble(layout) if styles else ""),
        "probe": probe,
    }


@dataclass
class SourceBlock:
    """文書に置いたブロック1つ。正解IRの label / level / runs などはここから取る"""
    id: int             # 目印の名前 b{id}s / b{id}e に使う
    label: str          # common/ir.py の Label のどれか
    level: int | None   # 見出しのときだけ 1〜3
    tex: str            # 空のブロック（author / date / caption）は、TeXを同じ環境のブロックがまとめて持つ
    # 文中の装飾。(目印の名前の頭, 装飾)。目印は <頭>s と <頭>e で、その間の文字に装飾が付いている
    decorations: list[tuple[str, str]] = field(default_factory=list)
    kind: str = "text"            # 正解IRの kind（"text" / "table" / "figure"）
    full_width: bool = False      # 2段組でも段をまたいで1つ（\maketitle のタイトルなど）
    own_line_marks: bool = False  # 目印をブロックの上と下の別の行に置いた（表・図・コード）。範囲を広げない
    text: str | None = None       # 正解の文字列を、PDFからではなくここから取る（コードの字下げを残すため）
    tex_value: str | None = None  # 数式の正解のLaTeX
    cells: list[list[str]] | None = None  # 表の正解（行 × 列）
    aligns: list[str] | None = None
    col_rules: list[bool] | None = None
    row_rules: list[bool] | None = None
    col_widths: list[float | None] | None = None
    # 列幅をPDFで測る、折り返す列の番号。その列の見出しのセルの両端に目印 cw{id}s / cw{id}e がある（make_dataset が col_widths を入れる）
    measured_wrap_col: int | None = None
    files: dict[str, bytes] = field(default_factory=dict)  # コンパイルに要るファイル（図の画像）


def mark(name: str) -> str:
    return rf"\mk{{{name}}}"


def sentence(rng: random.Random, lang: str, block: SourceBlock | None = None) -> str:
    """文を1つ。block を渡すと、ときどき目的語を装飾して、その目印を block.decorations に記録する"""
    words = WORDS[lang]
    parts = [rng.choice(words["nouns"]), rng.choice(words["verbs"]), rng.choice(words["nouns"])]
    if block is not None and rng.random() < DECORATION_RATE:
        decoration = rng.choice(DECORATIONS[lang])
        name = f"b{block.id}d{len(block.decorations)}"
        block.decorations.append((name, decoration))
        # 目印は装飾の命令の外に置く（命令の中だと、下線などの描画に目印が混ざらないように）
        parts[2] = f"{mark(name + 's')}{DECORATION_TEX[decoration]}{{{parts[2]}}}{mark(name + 'e')}"
    text = words["sep"].join(parts) + words["end"]
    return text[0].upper() + text[1:]  # 英語は文頭を大文字に（日本語は変わらない）


def heading(rng: random.Random, lang: str, i: int, starred: bool = False, toc: bool = False) -> SourceBlock:
    """見出し。starred なら \\section* などの番号なしにする（正解は同じ heading・同じレベル）。
    toc（目次がある）なら、目次に出す題名を [] で別に渡す（{} の中の目印が目次にも出て、同じ名前の目印が2つになるため）"""
    level = rng.choice([1, 2, 3])
    command = HEADING_COMMANDS[level - 1] + ("*" if starred else "")
    title = rng.choice(WORDS[lang]["headings"])
    short = f"[{title}]" if toc and not starred else ""
    return SourceBlock(i, "heading", level, rf"\{command}{short}{{{mark(f'b{i}s')}{title}{mark(f'b{i}e')}}}")


def paragraph(rng: random.Random, lang: str, i: int, decorate: bool = True, links: bool = False) -> SourceBlock:
    """段落。links なら、ときどき最後に色・リンク・URL の文を足す（正解は段落の中の文字で、色とリンクは捨てる）"""
    block = SourceBlock(i, "paragraph", None, "")
    text = WORDS[lang]["sep"].join(sentence(rng, lang, block if decorate else None) for _ in range(rng.randint(2, 6)))
    if links and rng.random() < LINK_RATE:
        text += WORDS[lang]["sep"] + LINK_SENTENCES[lang][rng.choice(list(LINK_SENTENCES[lang]))]
    start, end = mark(f"b{i}s"), mark(f"b{i}e")
    block.tex = f"{start}{text}{end}"
    return block


def list_block(rng: random.Random, lang: str, i: int, decorate: bool = True, style: str = "itemize") -> SourceBlock:
    """箇条書き。style は LIST_STYLES のどれか。description の見出し語は、項目の頭の太字（装飾 bold）として正解に入れる"""
    block = SourceBlock(i, "list", None, "")
    items = [sentence(rng, lang, block if decorate else None) for _ in range(rng.randint(2, 4))]
    if style == "description":
        # 見出し語は項目の左にはみ出して組まれるので、始まりの目印は見出し語の前（\item[] の中）に置く
        terms = rng.sample(TABLE_WORDS[lang], len(items))
        lines = [r"\begin{description}"]
        for k, (term, item) in enumerate(zip(terms, items)):
            name = f"b{i}d{len(block.decorations)}"
            block.decorations.append((name, "bold"))
            start = mark(f"b{i}s") if k == 0 else ""
            end = mark(f"b{i}e") if k == len(items) - 1 else ""
            lines.append(rf"  \item[{{{start}{mark(name + 's')}{term}{mark(name + 'e')}}}] {item}{end}")
        block.tex = "\n".join([*lines, r"\end{description}"])
        return block
    items[0] = mark(f"b{i}s") + items[0]
    items[-1] += mark(f"b{i}e")
    env, options = "itemize", ""
    if style == "enumerate":
        env = "enumerate"
    elif style == "enumitem":
        env, options = rng.choice(ENUMITEM_OPTIONS)
    lines = [rf"\begin{{{env}}}{options}", *(rf"  \item {item}" for item in items), rf"\end{{{env}}}"]
    block.tex = "\n".join(lines)
    return block


def run_in_paragraph(rng: random.Random, lang: str, i: int, decorate: bool = True, links: bool = False) -> SourceBlock:
    """\\paragraph{見出し語} から始まる段落。\\paragraph は後ろの文と同じ行に組まれるので、正解は合わせて1つの paragraph。
    見出し語は段落の頭の太字（装飾 bold）。目印は見出し語の前（\\paragraph の {} の中）から"""
    block = paragraph(rng, lang, i, decorate, links)
    title = rng.choice(WORDS[lang]["headings"])
    name = f"b{i}d{len(block.decorations)}"
    block.decorations.append((name, "bold"))
    body = block.tex[len(mark(f"b{i}s")):]  # paragraph() が付けた始まりの目印を、見出し語の前に移す
    block.tex = rf"\paragraph[{title}]{{{mark(f'b{i}s')}{mark(name + 's')}{title}{mark(name + 'e')}}}" + body
    return block


def toc_block(i: int) -> SourceBlock:
    """目次（\\tableofcontents）。正解は other。始まりの目印は目次の見出し（\\contentsname）の中、終わりの目印は目次の下の別の行に置く。
    始まりの目印を目次の上の行に置くと、目次を新しいページから始めるクラス（jlreq の2段組）で、目印だけのページができた"""
    tex = "\n".join([
        rf"\let\evalcontentsname\contentsname\renewcommand{{\contentsname}}{{{mark(f'b{i}s')}\evalcontentsname}}",
        r"\tableofcontents",
        f"\\par{mark(f'b{i}e')}",
    ])
    # 始まりの目印は見出しと同じ行にあるので、範囲は普通のブロックと同じく上下に少し広げる（own_line_marks にしない）。
    # 広げないと、目印と見出しの文字のベースラインの小さなずれで、見出しが正解から漏れた
    return SourceBlock(i, "other", None, tex)


def quote_blocks(rng: random.Random, lang: str, i: int, decorate: bool = True, links: bool = False) -> list[SourceBlock]:
    """quote / quotation の中の段落（1〜2個、番号は i から）。正解は段落ごとの paragraph（引用の字下げは捨てる）"""
    env = rng.choice(["quote", "quotation"])
    blocks = [paragraph(rng, lang, i + k, decorate, links) for k in range(rng.randint(1, 2))]
    blocks[0].tex = rf"\begin{{{env}}}" + "\n" + blocks[0].tex
    blocks[-1].tex += "\n" + rf"\end{{{env}}}"
    return blocks


def title_blocks(rng: random.Random, lang: str, i: int) -> list[SourceBlock]:
    """タイトル・著者・日付の3ブロック（番号は i, i+1, i+2）。\\maketitle で1か所に出るので、TeXはタイトルにまとめる"""
    title, author, date = i, i + 1, i + 2
    words = WORDS[lang]
    title_text = words["sep"].join([rng.choice(words["nouns"]), rng.choice(words["verbs"]), rng.choice(words["nouns"])])
    title_text = title_text[0].upper() + title_text[1:]
    month, day = rng.randint(1, 12), rng.randint(1, 28)
    date_text = f"2026年{month}月{day}日" if lang == "ja" else f"2026-{month:02d}-{day:02d}"
    tex = "\n".join([
        rf"\title{{{mark(f'b{title}s')}{title_text}{mark(f'b{title}e')}}}",
        rf"\author{{{mark(f'b{author}s')}{rng.choice(words['authors'])}{mark(f'b{author}e')}}}",
        rf"\date{{{mark(f'b{date}s')}{date_text}{mark(f'b{date}e')}}}",
        r"\maketitle",
    ])
    return [
        SourceBlock(title, "title", None, tex, full_width=True),
        SourceBlock(author, "author", None, "", full_width=True),
        SourceBlock(date, "date", None, "", full_width=True),
    ]


def caption_tex(rng: random.Random, lang: str, i: int) -> str:
    """キャプション。「表1:」「図1:」の番号は目印の外に出るが、同じ行なので正解の文字に入る"""
    words = WORDS[lang]
    text = rng.choice(words["nouns"]) + rng.choice(words["captions"])
    return rf"\caption{{{mark(f'b{i}s')}{text[0].upper() + text[1:]}{mark(f'b{i}e')}}}"


# 折り返す列（p{幅}）の幅。IR の col_widths は、エディタ（web/src/tex.ts）と同じく列の左右の余白（\tabcolsep）を含めた
# 列の幅を、ページの幅（A4 = 595.28pt）で割った値
WRAP_WIDTH_CM = {False: 5.0, True: 3.0}  # 1段組 / 2段組の段の中
CM = 72 / 2.54                            # 1cm を PDF の pt（1/72インチ）にした値
TABCOLSEP = 6 * 72 / 72.27                # jsarticle の \tabcolsep（6pt）を PDF の pt にした値
A4_WIDTH_PT = 595.28
# jsarticle は 11pt・12pt のとき文書全体を拡大する（\mag）。cm や pt で書いた長さも、PDFの上ではこの倍率になる
MAGNIFICATION = {"10pt": 1.0, "11pt": 1.095, "12pt": 1.2}


def wrap_column_width(two_column: bool, size: str) -> float:
    """折り返す列の、IR の col_widths の値"""
    width_pt = (WRAP_WIDTH_CM[two_column] * CM + 2 * TABCOLSEP) * MAGNIFICATION[size]
    return round(width_pt / A4_WIDTH_PT, 4)


def table_blocks(
    rng: random.Random,
    lang: str,
    i: int,
    two_column: bool = False,
    size: str = "10pt",
    measure: bool = False,
    tabularx: bool = False,
    narrow_cap: bool = False,
) -> list[SourceBlock]:
    """表（番号 i）とキャプション（番号 i+1）。列の揃え・罫線の種類をランダムに変え、正解の cells・揃え・罫線・列幅も持つ。
    ときどき1列を幅指定（p{幅}）にして、セルの中で折り返させる。2段組では、ときどき段をまたぐ表（table*）にする。
    measure なら、折り返す列の幅を行の幅に対する割合で決め、正解の列幅はコンパイルしたPDFで測る（measured_wrap_col）。
    tabularx なら、行の幅いっぱいの tabularx にして、折り返す列（必ず1つ）を X にする。正解の列幅は持たない（許可リストの決まり）。
    narrow_cap なら（measure・tabularx でも）、2段組の段の中の折り返す列のある表を MAX_NARROW_WRAP_COLS 列までにする"""
    wide = two_column and rng.random() < 0.4
    cols = rng.randint(2, 4)
    n_body = rng.randint(2, 4)
    style = rng.choice(TABLE_RULE_STYLES)
    aligns = [rng.choice("lcr") for _ in range(cols)]
    wrap_col = rng.randrange(cols) if rng.random() < 0.3 else None
    if tabularx and wrap_col is None:
        wrap_col = rng.randrange(cols)  # X の列が無いと tabularx にする意味が無い
    measure = measure and not tabularx
    narrow = two_column and not wide  # 2段組の段の中に置く表
    if (measure or tabularx or narrow_cap) and narrow and wrap_col is not None and cols > MAX_NARROW_WRAP_COLS:
        # 狭い段に、折り返す列と数値の列を4つ並べると段からはみ出す（B5・10pt・余白15mm の2段組で、右の段に重なった）
        cols = MAX_NARROW_WRAP_COLS
        aligns = aligns[:cols]
        wrap_col = min(wrap_col, cols - 1)
    wrap_cm = WRAP_WIDTH_CM[narrow]
    header = rng.sample(TABLE_WORDS[lang], cols)
    body = [
        [
            WORDS[lang]["sep"].join(sentence(rng, lang) for _ in range(2)) if c == wrap_col else f"{rng.uniform(0, 100):.1f}"
            for c in range(cols)
        ]
        for _ in range(n_body)
    ]
    cells = [header, *body]
    if wrap_col is not None:
        aligns[wrap_col] = "l"  # 折り返す列は左寄せ（エディタの p{} 列と同じ）

    wrap_width = rf"{WRAP_WIDTH_RATIO[narrow]}\linewidth" if measure else f"{wrap_cm}cm"
    wrap_spec = r">{\raggedright\arraybackslash}X" if tabularx else rf">{{\raggedright\arraybackslash}}p{{{wrap_width}}}"
    specs = [wrap_spec if c == wrap_col else a for c, a in enumerate(aligns)]
    # 測るときは、折り返す列の見出しのセルの左端と右端に目印を置く（\hfill でセルの右端まで押す）
    header_tex = [
        rf"{mark(f'cw{i}s')}{word}\hfill{mark(f'cw{i}e')}" if measure and c == wrap_col else word for c, word in enumerate(header)
    ]
    rule = "|" if style == "grid" else ""
    spec = rule + rule.join(specs) + rule
    top, middle, bottom = {
        "booktabs": (r"\toprule", r"\midrule", r"\bottomrule"),
        "grid": (r"\hline", r"\hline", r"\hline"),
        "hline": (r"\hline", r"\hline", r"\hline"),
        "none": (None, None, None),
    }[style]
    lines = [*([top] if top else []), " & ".join(header_tex) + r" \\", *([middle] if middle else [])]
    for k, row in enumerate(body):
        lines.append(" & ".join(row) + r" \\")
        if style == "grid" and k < n_body - 1:
            lines.append(r"\hline")  # grid は行の間にもすべて線を引く
    lines += [bottom] if bottom else []

    # 横線: 上端・見出しの下・行の間・下端（行数+1個）。縦線: 左端・列の間・右端（列数+1個）
    has_rules = style != "none"
    row_rules = [has_rules, has_rules, *([style == "grid"] * (n_body - 1)), has_rules]
    col_rules = [style == "grid"] * (cols + 1)
    # 列幅は、折り返す列だけページの幅で割った値を入れ、ほかは None（IR の決まり）
    # 測るときは、折り返す列の値もいったん None にして、コンパイルしたPDFで測って入れる
    col_widths = None
    if wrap_col is not None and not tabularx:
        col_widths = [wrap_column_width(narrow, size) if c == wrap_col and not measure else None for c in range(cols)]

    env = "table*" if wide else "table"
    tex = "\n".join([
        rf"\begin{{{env}}}[htbp]",
        r"  \centering",
        f"  {caption_tex(rng, lang, i + 1)}",
        # 目印は表の上と下の別の行に置く。表と同じ行に置くと、目印が表の縦の真ん中の高さに記録されてしまう
        f"  {mark(f'b{i}s')}\\par",
        rf"  \begin{{tabularx}}{{\linewidth}}{{{spec}}}" if tabularx else rf"  \begin{{tabular}}{{{spec}}}",
        *(f"    {line}" for line in lines),
        r"  \end{tabularx}" if tabularx else r"  \end{tabular}",
        f"  \\par{mark(f'b{i}e')}",
        rf"\end{{{env}}}",
    ])
    table = SourceBlock(
        i, "table", None, tex, kind="table", own_line_marks=True, full_width=wide,
        text="\n".join(" ".join(row) for row in cells), cells=cells, aligns=aligns, col_rules=col_rules, row_rules=row_rules,
        col_widths=col_widths, measured_wrap_col=wrap_col if measure else None,
    )
    return [table, SourceBlock(i + 1, "caption", None, "", full_width=wide)]


def figure_image(rng: random.Random) -> bytes:
    """図の画像（棒グラフ風のPNG）"""
    width, height = 600, rng.randint(280, 420)
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    bars = rng.randint(3, 7)
    for k in range(bars):
        x0 = 40 + k * (width - 80) // bars
        bar_height = rng.randint(height // 5, height - 60)
        color = tuple(rng.randint(40, 200) for _ in range(3))
        draw.rectangle([x0 + 8, height - 30 - bar_height, x0 + (width - 80) // bars - 8, height - 30], fill=color)
    draw.line([30, height - 30, width - 30, height - 30], fill="black", width=3)
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def figure_blocks(rng: random.Random, lang: str, i: int, two_column: bool = False) -> list[SourceBlock]:
    """図（番号 i）とキャプション（番号 i+1）。たいていは画像、ときどき枠線だけの図（ベクターの描画）。
    2段組では、ときどき段をまたぐ図（figure*）にする"""
    wide = two_column and rng.random() < 0.4
    env = "figure*" if wide else "figure"
    files = {}
    if rng.random() < 0.7:
        name = f"fig{i}.png"
        files[name] = figure_image(rng)
        body = rf"\includegraphics[width={rng.uniform(0.4, 0.8):.2f}\linewidth]{{{name}}}"
    else:
        body = rf"\fbox{{\rule{{0pt}}{{{rng.uniform(2, 4):.1f}cm}}\hspace{{{rng.uniform(0.3, 0.7):.2f}\linewidth}}}}"
    tex = "\n".join([
        rf"\begin{{{env}}}[htbp]",
        r"  \centering",
        f"  {mark(f'b{i}s')}\\par",
        f"  {body}",
        f"  \\par{mark(f'b{i}e')}",
        f"  {caption_tex(rng, lang, i + 1)}",
        rf"\end{{{env}}}",
    ])
    figure = SourceBlock(i, "figure", None, tex, kind="figure", own_line_marks=True, full_width=wide, files=files)
    return [figure, SourceBlock(i + 1, "caption", None, "", full_width=wide)]


def math_block(rng: random.Random, lang: str, i: int) -> SourceBlock:
    """別行立ての数式（align*）。1〜3行"""
    lines = []
    for _ in range(rng.choice([1, 1, 2, 3])):
        terms = rng.sample(MATH_TERMS, rng.randint(2, 4))
        expr = terms[0]
        for term in terms[1:]:
            expr += f" {rng.choice(['+', '-'])} {term}"
        lines.append(f"{rng.choice(['y', 'z', 'F(x)', 'S'])} &= {expr}")
    marked = list(lines)
    marked[0] = mark(f"b{i}s") + marked[0]
    marked[-1] = marked[-1] + mark(f"b{i}e")
    tex = "\\begin{align*}\n" + " \\\\\n".join(marked) + "\n\\end{align*}"
    return SourceBlock(i, "math", None, tex, tex_value=" \\\\\n".join(lines))


def code_block(rng: random.Random, lang: str, i: int, style: str = "plain") -> SourceBlock:
    """プログラムのコード（字下げあり）。中身はTeXとして解釈されないので、目印はコードの上と下の別の行に置く。
    正解の文字はPDFからではなくソースから取る（行頭の空白＝字下げを正しく持つため。行番号も入れない）。
    style は CODE_STYLES のどれか"""
    lines = rng.choice(CODE_SNIPPETS)
    if style == "fancyvrb":
        begin, end = rf"\begin{{Verbatim}}{rng.choice(FANCYVRB_OPTIONS)}", r"\end{Verbatim}"
    elif style == "listings":
        begin, end = rf"\begin{{lstlisting}}{LISTINGS_STYLED}", r"\end{lstlisting}"
    elif rng.random() < 0.5:
        begin, end = r"\begin{verbatim}", r"\end{verbatim}"
    else:
        frame = ",frame=single" if rng.random() < 0.4 else ""
        begin, end = rf"\begin{{lstlisting}}[basicstyle=\ttfamily\small,columns=fixed{frame}]", r"\end{lstlisting}"
    tex = "\n".join([f"{mark(f'b{i}s')}\\par", begin, *lines, end, f"\\par{mark(f'b{i}e')}"])
    return SourceBlock(i, "code", None, tex, own_line_marks=True, text="\n".join(lines))


def random_document(
    rng: random.Random,
    lang: str,
    features: set[str] | None = None,
    fonts: Fonts | None = None,
    layout: Layout | None = None,
    styles: Styles | None = None,
) -> tuple[str, list[SourceBlock]]:
    """ランダムな文書のTeXと、置いたブロックの一覧を返す。

    features（FEATURES のうち入れるもの）を渡すと、そのとおりに入れる（表なら1つ以上の節に表を置く）。
    渡さないときは、ときどきタイトル・著者・日付を置き、文中の装飾を混ぜる（表・図などは入れない）。
    書体は fonts、文書クラス・エンジン・用紙・文字サイズは layout、見出し・箇条書きの書き方や quote・リンクは styles で決める
    （features の "fonts" / "layout" / "styles" は、呼ぶ側が random_fonts / random_layout / random_styles で選んで渡すための印）。
    """
    if features is None:
        features = {"decoration"} | ({"title"} if rng.random() < TITLE_RATE else set())
    unknown = features - set(FEATURES)
    if unknown:
        raise ValueError(f"不明な features {sorted(unknown)}（使えるのは {FEATURES}）")
    decorate = "decoration" in features

    size = layout.size if layout else rng.choice(["10pt", "11pt", "12pt"])  # 表の列幅の正解が文字サイズで変わるので、先に決める
    blocks: list[SourceBlock] = []
    if "title" in features:
        blocks += title_blocks(rng, lang, 0)
    toc = styles is not None and styles.toc
    if toc:
        blocks.append(toc_block(len(blocks)))

    # 表・図・数式・コードは、どれかの節の最後に1つずつ置く（入れると決めたものは必ず入る）
    extras = [name for name in ("table", "figure", "math", "code") if name in features]
    n_sections = max(rng.randint(2, 4), len(extras))
    placed = dict(zip(rng.sample(range(n_sections), len(extras)), extras))
    for section in range(n_sections):
        # 番号は「今までに置いたブロックの数」= 0, 1, 2, ...
        blocks.append(heading(rng, lang, len(blocks), styles.heading == "starred", toc) if styles else heading(rng, lang, len(blocks)))
        for _ in range(rng.randint(1, 3)):
            if styles is None:
                builder = rng.choice([paragraph, paragraph, list_block])  # 段落を出やすく
                blocks.append(builder(rng, lang, len(blocks), decorate))
            elif styles.quote and rng.random() < QUOTE_RATE:
                blocks += quote_blocks(rng, lang, len(blocks), decorate, styles.links)
            elif styles.run_in and rng.random() < RUN_IN_RATE:
                blocks.append(run_in_paragraph(rng, lang, len(blocks), decorate, styles.links))
            elif rng.random() < 2 / 3:
                blocks.append(paragraph(rng, lang, len(blocks), decorate, styles.links))
            else:
                blocks.append(list_block(rng, lang, len(blocks), decorate, styles.lists))
        extra = placed.get(section)
        if extra == "table":
            tabularx = styles is not None and styles.tabularx
            blocks += table_blocks(
                rng, lang, len(blocks), "two_column" in features, size,
                measure=layout is not None, tabularx=tabularx, narrow_cap=styles is not None,
            )
        elif extra == "figure":
            blocks += figure_blocks(rng, lang, len(blocks), "two_column" in features)
        elif extra == "math":
            blocks.append(math_block(rng, lang, len(blocks)))
        elif extra == "code":
            blocks.append(code_block(rng, lang, len(blocks), styles.code if styles else "plain"))

    head = preamble(
        size,
        "two_column" in features,
        "page_number" in features,
        HEADER_TEXT[lang] if "header" in features else None,
        fonts,
        layout,
        styles,
    )
    body = "\n\n".join(b.tex for b in blocks if b.tex)
    return head + body + "\n\\end{document}\n", blocks


def document_files(blocks: list[SourceBlock]) -> dict[str, bytes]:
    """コンパイルに要るファイル（図の画像）をまとめる"""
    files: dict[str, bytes] = {}
    for block in blocks:
        files.update(block.files)
    return files
