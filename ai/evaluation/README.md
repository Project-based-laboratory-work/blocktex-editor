# evaluation — モデルの評価（正解付きデータセットで採点し、サイトで見る）

PDF・画像を読み込むモデル（抽出器 + 構造化器）を、**正解が分かっている文書**で採点する。
どのモデルの出力も同じ形（[common/ir.py](../common/ir.py) のラベル付きIR）なので、同じ物差しで比べられる。
結果は評価サイト（[web/eval.html](../../web/eval.html)）で、一覧・モデル詳細・ケース詳細として見られる。

```
make_dataset.py                       run.py                                     web/eval.html
──────────────                        ──────                                     ─────────────
ランダムな文書(TeX)                    models.json に登録したモデルを              結果一覧（モデル × 指標）
  → PDF（input.pdf）          ──▶     全ケースで動かし、正解と比べて採点   ──▶   モデル詳細（強み・弱み、切り口ごと、混同行列）
  → 正解IR（gt.labeled.json）          → data/results/<run_id>/report.json          ケース詳細（ページに正解と予測の枠を重ねる）
  → ページ画像（page-<n>.png）          → data/results/<run_id>/preds/
```

## 使い方

`ai/` で実行する。データセットを作るには uplatex と dvipdfmx（TeX Live）が要る。

```bash
python -m evaluation.make_dataset --out evaluation/data/synth_all --docs 40 --features all   # 全部入りのデータセット（約1分半）
python -m evaluation.run --model rule_based --dataset evaluation/data/synth_all              # 採点する（成績と強み・弱みが出る）
python -m pytest evaluation                                                                  # テスト
```

### 機能ごとに評価する

`--features` で文書に入れるものを選び、`--rate` でそれぞれを入れる文書の割合を決める（既定 0.5）。

| feature | 入るもの | 正解に入るもの | tags |
|---|---|---|---|
| `title` | `\maketitle` のタイトル・著者・日付 | `title` / `author` / `date` | `has_title` |
| `decoration` | 段落・箇条書きの中の太字・斜体（英語だけ）・下線 | 要素の `runs` | `has_decoration` |
| `table` | 表（列の揃え・罫線の種類がランダム、ときどきセルの中で折り返す幅指定の列）とキャプション。2段組では、ときどき段をまたぐ表（`table*`） | `kind="table"`、`cells` / `aligns` / `col_rules` / `row_rules` / `col_widths`、`caption` | `has_table` |
| `figure` | 図（画像のPNG、ときどき枠線だけの図）とキャプション。2段組では、ときどき段をまたぐ図（`figure*`） | `kind="figure"`、`caption` | `has_figure` |
| `math` | 別行立ての数式（`align*`、1〜3行） | `label="math"`、正解のLaTeX `tex` | `has_math` |
| `code` | コード（`verbatim` / `lstlisting`、字下げあり） | `label="code"`、字下げを保った `text` | `has_code` |
| `two_column` | 2段組 | 段ごとに分けた要素 | `columns` |
| `page_number` | ページ番号 | `label="other"`（各ページの最後） | `has_page_number` |
| `header` | ヘッダー（柱。ページの上の右寄せの文字） | `label="other"`（各ページの先頭） | `has_header` |
| `fonts` | 書体（下の「書体を混ぜる」）。正解は変わらない | — | `font_ja` / `font_en` / `font_tt` / `fontenc` |
| `layout` | 文書クラス・エンジン・用紙・向き・文字サイズ・余白（下の「組版を変える」） | — | `cls` / `engine` / `paper` / `orientation` / `font_size` / `margin` |
| `styles` | 見出し・箇条書き・コード・表・ページの書式の書き方、quote、色・リンク、目次（下の「書き方を変える」） | 下の表のとおりに落とす | `heading_style` / `list_style` / `has_quote` / `has_link` / `has_tabularx` / `code_style` / `has_run_in` / `has_fancyhdr` / `has_toc` |

```bash
# 1つの機能だけを、全文書に入れたデータセット（10件で約15秒）
python -m evaluation.make_dataset --out evaluation/data/synth_table --docs 10 --features table --rate 1
# 全部入り。各機能は半分くらいの文書に入るので、「表がある文書 / 無い文書」などで比べられる
python -m evaluation.make_dataset --out evaluation/data/synth_all --docs 40 --features all
```

`--features` を指定しなければ、以前と同じ文書（ときどきタイトル、文中の装飾あり、表などは無し）になる。

### 書体を混ぜる（PDF読み込みの許可リストの段階1）

PDF の文字には書体の名前が入っているので、作り方を固定すると「書体が CMTT ならコード」のようなルールでも当たってしまう。
`fonts` を入れた文書は、次から書体をランダムに選ぶ（[ai/CONSTRAINTS.md](../CONSTRAINTS.md) の許可リスト）。選んだものは tags に残るので、
評価サイトの切り口（`font_en=times` など）で、どの書体で崩れたかが見られる。`fonts` を入れなかった文書の tags は `default` / `OT1`。

| tags | 選ぶもの |
|---|---|
| `font_ja` | 和文: `default`・`ipaex`・`ipa`・`haranoaji`（dvipdfmx のマップを `\special{pdf:mapfile}` で切り替える） |
| `font_en` | 欧文の本文: `default`・`lmodern`・`times`・`palatino`・`helvet`（本文をサンセリフに）・`bookman`・`charter`・`newcent`・`mathptmx`・`mathpazo` |
| `font_tt` | 等幅: `default`・`courier` |
| `fontenc` | `\usepackage[T1]{fontenc}` を付けたか（`T1` / `OT1`） |

- 数式の書体が変わるのは `lmodern`・`mathptmx`・`mathpazo` だけ（数式OCR の学習書体と同じ CM 系）。ほかの本文の書体は数式を変えない
- `newtxtext`・`inconsolata` は入っていない TeX Live があるので使わない（代わりに psnfss の `bookman`・`charter`・`newcent`・`courier`）
- T1 は、本文の書体が T1 の Type1 書体を持つときだけ付ける（等幅は `courier` か `lmodern`）。cm-super が無い環境で CM を T1 で組むと、
  名前の無いビットマップ書体（Type3）になり、合字などの文字が PDF から消えるため

点数を出す用（test）と、ルールを直すときに見る用（dev）は seed を分ける。dev を見ながら直したルールを、dev で採点しないため。

```bash
python -m evaluation.make_dataset --out evaluation/data/fonts_dev  --docs 60 --features all --seed 1
python -m evaluation.make_dataset --out evaluation/data/fonts_test --docs 60 --features all --seed 2
```

### 組版を変える（PDF読み込みの許可リストの段階2）

`layout` を入れた文書は、文書クラスとエンジンの組み合わせを選び、用紙・向き・文字サイズ・余白をランダムに選ぶ。
2段組は今までどおり `two_column` で決める。`layout` を入れなかった文書の tags は `jsarticle` / `uplatex` / `a4`（文字サイズ・余白は `-`）。

| 文書クラス | エンジン |
|---|---|
| `jsarticle` | `uplatex`・`platex` |
| `bxjsarticle` | `uplatex`・`lualatex` |
| `jlreq` | `uplatex`・`lualatex` |
| `ltjsarticle` | `lualatex` |
| `article`（英語の文書だけ） | `pdflatex`（英語の文書だけ）・`lualatex` |

- 用紙は A4・A5・B5・レター、2割を横向き。文字サイズは 9〜14pt（article は 10〜12pt）。余白は geometry の既定・15mm・30mm
- 1行（2段組なら1段）の文字数が20字、1ページの行数が26行に届かない組み合わせは選び直す（表が段からはみ出す・ページより長くなるなど、組版が壊れるため）
- 目印の命令はエンジンで変える（dvipdfmx の `\special{pdf:dest}`、LuaLaTeX の `\pdfextension dest`、pdfLaTeX の `\pdfdest`）。名前と読み方は同じ
- コンパイルは `compile_tex(..., engine=...)`。uplatex / platex は dvipdfmx（`-C 0x0010`）でPDFにする
- 和文の書体（`fonts`）は、dvipdfmx ならマップ、LuaLaTeX なら `luatexja-preset` で切り替える
- 文書クラスごとの癖への対応:
  - jsarticle は文字サイズで文書全体を拡大する（`\mag`。9pt で 0.913 倍、14pt で 1.44 倍）ので、geometry に `truedimen` を付ける（付けないと用紙まで拡大される）
  - bxjsarticle は geometry をクラスが読み込むので、用紙・向きはクラスのオプション、余白は `\geometry` で渡す（`\geometry` で後から向きを変えると本文がページからはみ出す）
  - article は `\maketitle` のページに番号を出すので、`layout` の文書では `plain` なども空にする
- 折り返す列（`p{}`）は、行の幅に対する割合（`0.4\linewidth`、2段組の段の中は `0.45\linewidth`）。正解の列幅は計算せず、**コンパイルしたPDFで測る**。
  見出しのセルの両端に目印 `cw{番号}s` / `cw{番号}e` を置き、その間に左右の `\tabcolsep` を足してページの幅で割る。`\mag` や用紙の違いもそのまま入る
- `\tabcolsep` と 1em は、1ページ目を出力するときにページの左上に重ねた目印（`tcs` / `tce`、`ems` / `eme`）で測る（`atbegshi`）。本文に置くと、2段組の `\maketitle` が次のページから始まってしまう
- 本文の文字が 12pt より大きい文書は、正解の範囲（ベースラインからの幅）をその比率で広げる（`build_ground_truth` の `scale`）。14pt の jsarticle では、数式の積分記号が18ptの範囲から漏れたため
- LuaLaTeX の日本語（ltjsarticle、bxjsarticle・jlreq の lualatex）には `texlive-luatex`（`luatexbase.sty`）が要る。無い環境ではコンパイルに失敗して飛ばされる

```bash
python -m evaluation.make_dataset --out evaluation/data/layout_dev  --docs 80 --features all --seed 1
python -m evaluation.make_dataset --out evaluation/data/layout_test --docs 80 --features all --seed 2
```

### 書き方を変える（PDF読み込みの許可リストの段階3）

`styles` を入れた文書は、見出し・箇条書き・コードの書き方を選び、ほかの書き方を入れるかをそれぞれ決める。
正解は、許可リストの「出力での扱い」のとおりに、エディタで表せる形に落とす。

| tags | 選ぶもの | 正解 |
|---|---|---|
| `heading_style` | `plain`・`starred`（`\section*` など）・`titlesec`・`sectsty`（article だけ） | `heading`（レベルは同じ） |
| `list_style` | `itemize`・`enumerate`・`enumitem`（記号・番号・間隔を変える）・`description` | `list`。description の見出し語は項目の頭の太字（`runs` の bold） |
| `has_quote` | 段落の代わりに quote / quotation を置く | 中の段落ごとに `paragraph` |
| `has_link` | 段落の最後に `\textcolor`・`\href`・`\url` の文を足す | 段落の中の文字（色・リンクは捨てる） |
| `has_tabularx` | 表を `tabularx`（行の幅いっぱい）にし、折り返す列を X にする | `table`。X の列は左寄せ、`col_widths` は持たない |
| `code_style` | `plain`（今までの verbatim・lstlisting）・`fancyvrb`（Verbatim、枠・行番号）・`listings`（枠・行番号・背景色付きの lstlisting） | `code`。`text` はソースの行（行番号は入れない） |
| `has_run_in` | 段落の代わりに `\paragraph{見出し語}` から始まる段落を置く | 後ろの文と合わせて `paragraph`（見出し語は太字） |
| `has_fancyhdr` | ページ番号・ヘッダーを fancyhdr で出す（`page_number` / `header` のある文書だけ） | `other`（今までと同じ目印） |
| `has_toc` | 先頭に `\tableofcontents` を置く（2回コンパイルする） | `other` |

- sectsty は jsarticle 系・jlreq ではパッケージがエラーで止めるので、article の文書だけで選ぶ
- description の見出し語は項目の左にはみ出して組まれるので、始まりの目印は見出し語の前（`\item[]` の中）に置く
- hyperref には `setpagesize=false` を付ける。付けないと、geometry を使わない jsarticle の 11pt・12pt で、`\mag` の分だけ用紙が縮み（A4 が 496×702pt）、本文がページからはみ出した
- `\paragraph` の見出し語は後ろの文と同じ行に組まれるので、始まりの目印は見出し語の前（`\paragraph` の `{}` の中）に置く。jsarticle は見出し語の前に「■」を付ける（正解の文字にも入る）
- titlesec を使うときは `\paragraph` の書式も決める。決めないと、jsarticle の `\paragraph` が titlesec の「Entered in horizontal mode」で止まった
- 目次があるときは、見出しを `\section[題名]{目印付きの題名}` にする（`{}` の中の目印が目次にも出て、同じ名前の目印が2つになるため）。`\section*` は目次に出ないのでそのまま
- minted は Pygments と `-shell-escape` が要るので使わない（コードの見た目は fancyvrb と lstlisting で変える）

### 正解を確かめる（check_dataset.py）

新しい書き方を足したら、正解が正しく付いたかを確かめる。どちらも 0 であるべきで、0 でなければ終了コード 1 になる。

```bash
python -m evaluation.check_dataset evaluation/data/fonts_dev            # 数だけ
python -m evaluation.check_dataset evaluation/data/fonts_dev --images   # 正解の枠をページに重ねた PNG も（<データセット>/check/）
```

- **入らない文字**: どの正解の枠にも入らない文字（空白を除く）。目印の付け忘れ
- **重なる文字**: 2つ以上の正解の枠に入る文字。目印の置き方のずれ
- PNG は、正解の枠を青、入らない文字を赤、重なる文字を橙で囲む
- 文字の無いページ（白紙のページができたなど）の数も出す。図だけのページもありうるので、終了コードには入れない

サイトで見る・サイトから評価を実行するときは、サーバーを `npm run dev` で起動してから `web/eval.html` を開く
（Dockerのサーバーにはイメージの中に `ai/` が入っていないので、評価の窓口は使えない）。

```bash
npm run build              # リポジトリ直下。web/src/eval.ts → web/js/eval.js
cd server && npm run dev   # listening on :8080 と出たら web/eval.html をブラウザで開く
```

`evaluation/data/`（データセットと結果）は `.gitignore` の `ai/*/data/` で git の管理外。コマンドで作り直せる。

## データセット（make_dataset.py）

```
<out>/manifest.json               全ケースの一覧と tags（lang / pages / has_list / has_title / has_decoration、--features で選んだものの tags）
<out>/cases/<id>/input.pdf        モデルに渡すPDF
<out>/cases/<id>/gt.labeled.json  正解（ラベル付きIR、label_source: "auto"）
<out>/cases/<id>/page-<n>.png     ページの画像（サイトの下絵。100dpi）
<out>/cases/<id>/source.tex       元のTeX（確認用）
```

- 文書は [synth_doc.py](synth_doc.py) がランダムに作る（日本語 / 英語を交互）。見出し・段落・箇条書きはいつも入り、ほかは `--features` で選ぶ
- **正解は目印で作る**（色は使わない、チームの方針）。各ブロックの始まりと終わりに `\special{pdf:dest}` の目印を置き（[marks.py](marks.py)）、目印の間にある文字の位置を包む枠を正解の bbox にする（[ground_truth.py](ground_truth.py)）。ラベル・見出しレベルは文書を作ったときに分かっている。文中の装飾も、装飾した語の前後の目印から `runs` にする
  - 表・図・コードは、目印をブロックの上と下の別の行に置き、その間だけを集める。表・図は範囲の中の罫線・画像も枠に含める
  - 表の `cells`・揃え・罫線、数式の `tex`、コードの文字（字下げごと）は、PDFからではなく文書を作ったときの値を使う
  - 数式は分数の分子・分母などがベースラインからずれるので、範囲を上下に 18pt 広げる（14pt では `\int_{0}^{1}` の大きな積分記号が漏れ、24pt では隣の段落の文字が入った）
  - 2段組では、範囲を段ごとに分けてその段の文字だけを集める。段・ページをまたぐブロックは、段・ページごとの要素になる
  - ページ番号・ヘッダーは、フッター・ヘッダーに置いた目印（`pn<ページ>s` / `pn<ページ>e`、`hd<ページ>s` / `hd<ページ>e`）から `label="other"` にし、その文字はほかのブロックに入れない
  - 段をまたぐもの（タイトル、`table*` / `figure*`）は段で分けず、その文字もほかのブロックに入れない
  - 表の列幅は、幅指定の列（`p{5cm}`、2段組の段の中では `p{3cm}`）だけに入れ、ほかの列は `null`。値はエディタ（web/src/tex.ts）と同じく、列の左右の余白（`\tabcolsep` = 6pt）を含めた幅をA4の幅（595.28pt）で割ったもの。jsarticle は 11pt・12pt で文書全体を 1.095・1.2 倍にする（`\mag`）ので、その倍率も掛ける（grid の表の縦線の間隔と 0.001 以内で一致することを確かめた）
- フォントや PyMuPDF のブロックの区切り方に頼らないので、特定の抽出器だけが有利になることがない
- [block_classifier/doc_gen.py](../block_classifier/doc_gen.py) とは別に作っている。学習データと同じ作り方の文書で評価すると、block_classifier の点数が実力より高く出るため
- 古いデータセットにページの画像を足すだけなら `python -m evaluation.images evaluation/data/synth_v1`

## モデルの登録簿（models.json）

サイトで選べるのはここに登録したモデルだけ（任意のPythonファイルは実行しない）。各モデルのコードは書き換えず、呼ぶ関数を書く。

| キー | 意味 |
|---|---|
| `id` / `name` | 識別子 / サイトに出す名前 |
| `entry` | `モジュール:関数`。ラベル付きIR（またはIR）を返す関数 |
| `input` | `"pdf"`：PDFのパスを渡す。`"image"`：各ページを画像（既定 200dpi、`params.dpi` で変更）にして1枚ずつ渡し、ページをまとめる |
| `outputs` | 出すもの（`bbox` / `text` / `label` / `runs`）。無いものの指標は 0点ではなく「対象外」になる |
| `params` | 関数に渡す引数（`dpi` だけは画像にする解像度に使う） |
| `note` | サイトに出す補足（動かすのに必要なものなど） |

画像のモデル（Tesseract・EasyOCR + [image_rule_based](../image_rule_based/README.md)）は [adapters.py](adapters.py) で「画像1枚 → そのページのIR」の形にしている。
OCRのライブラリが入っていない環境では、そのモデルの評価は全ケース失敗（エラーとして記録され、全部「見逃し」で採点）になる。

## 指標（metrics.py）

予測と正解の枠を IoU ≥ 0.5 で1対1に対応させ（大きい順に貪欲に）、対応した組・余った予測（誤検出）・余った正解（見逃し）から計算する。
どの指標も「数を足してから割る」ので、全体・切り口ごと・ケースごとが同じ仕組みで出せる。

| 指標 | 内容 |
|---|---|
| `precision` / `recall` / `f1` | ブロックの検出。誤検出が多いと precision、見逃しが多いと recall が下がる |
| `miou` | 対応した組の IoU の平均（枠の位置の正確さ） |
| `order_acc` | 読み順。対応した組を2つずつ比べ、予測の並び順が正解と同じだった割合（要素は読み順に並べる決まりなので、並び順で比べる） |
| `label_acc` | 対応した組のうちラベルが一致した割合。混同行列も出す |
| `level_acc` | 見出し同士の組のうち見出しレベルが一致した割合 |
| `cer` / `cer_ja` / `cer_en` | 文字の誤り率（編集距離 ÷ 正解の文字数、空白・改行は数えない）。言語別は文字の読み取りだけを見て、並び順の違いは数えない |
| `deco_precision` / `deco_recall` / `deco_f1` | 段落・箇条書き・キャプションの太字・斜体・下線が、正しい文字に付いたか（見出しは書体ごと太字なので採点しない） |
| `table_shape_acc` | 当たった表のうち、行数・列数が一致した割合 |
| `table_cell_acc` / `table_align_acc` / `table_rule_acc` | 同じ位置どうしで比べた、セルの文字・列の揃え・罫線の有無の正解率（表の文字は CER では数えない） |
| `table_width_acc` | 幅を指定した列の幅（`col_widths`）が、ページの幅の3%以内で合っていた割合。どちらも幅を指定しない列は数えない。列幅を出すモデルだけ |
| `math_ter` | 数式の LaTeX のトークン誤り率（`&` は数えない）。`tex` を出すモデルだけ |
| `code_indent_acc` | コードの各行の字下げ（行頭の空白の数）が一致した割合 |
| `sec_per_page` | 1ページにかかった秒数 |

`None`（サイトでは「—」）は対象外。比べるものが無かったか、モデルがそれを出さない。

**ブロックの種類ごとの成績**（`report.json` の `by_label`）も出す。正解のラベルごとに、

| 項目 | 内容 |
|---|---|
| `found_rate` | その種類の正解のうち、ラベルを問わず枠が対応した割合（見つけられたか） |
| `recall` / `precision` / `f1` | ラベルまで合っていたものだけで数えた分類の成績。precision の分母は、その種類と予測したブロック全部 |

## 強み・弱み（run.py）

`report.json` の `findings` に、次の2種類を文章で出す。

- **切り口ごと**：tags（`lang=en`、`has_table=True` など）ごとの成績を全体と比べ、**5件以上**の切り口で**0.05以上**の差があるものを、差の大きい順に12個まで
- **ブロックの種類ごと**：正解が5個以上ある種類で、分類の F1（ラベルを出さないモデルは見つけた割合）が 0.85 以上なら強み、0.5 以下なら弱み

サイトでは、同じデータセットで評価した各モデルの最新の実行の中での順位も出す。

## 本物のPDFで評価する（import_dataset.py）

合成した文書だけでなく、論文や資料のPDFでも評価できる。正解（ラベル付きIR）は人が付ける。

```bash
# PDFの隣に <名前>.labeled.json（正解）を置いて取り込む
python -m evaluation.import_dataset --out evaluation/data/real_v1 papers/a.pdf papers/b.pdf
# 正解が無いPDFは、モデルの出力を下書きにする（label_source: "prelabel"）。人が直してから使う
python -m evaluation.import_dataset --out evaluation/data/real_v1 --draft rule_based papers/*.pdf
```

- 下書きはそのモデル自身の答えなので、直さずにそのモデルを評価すると満点に近くなる。直した要素は `label_source` を `"manual"` にする
- tags の `label_source`（ケースの要素で一番多いもの）で、「正解が下書きのままの文書」を分けて見られる
- tags の `lang` は正解の文字から推定する（ASCII以外が3割以上なら `ja`）。`has_table` などは正解のラベルから付ける

## 未対応

- セルを結合した表（`\multicolumn` / `\multirow`）。IR（`common/ir.py`）の `cells` に結合を表す方法が無いため、IR を広げてから
- 数式の正解の `text`（PDFの文字を並べたもので、分数などは行が分かれる）。数式は `tex` の TER で見る
- 正解を人が直すための画面（今は `gt.labeled.json` を直接直す）
