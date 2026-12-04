# paddle_math — 数式の画像 → LaTeX（PaddleOCR）

オペレータ（[operator_ai](../operator_ai/DESIGN.md)）が「数式」と振り分けて切り抜いた画像を、LaTeX の文字列（`$` なし）にする。
返す形は DESIGN.md の「数式のモデル」のとおり `read_math(crop) -> str | None`（operator_ai.table_math の `read_math` と同じ形）。

```
数式の画像 → 白地に黒い文字にして白い余白 4 画素を足す → PaddleOCR の数式の認識（PP-FormulaNet_plus）
          → 書き方を整える（tidy）→ LaTeX。複数行なら行ごとに「最初の関係記号の前に &」を置いて \\ でつなぐ
```

## 担当と経緯

- 担当：natsuko（[PR #71](https://github.com/Project-based-laboratory-work/blocktex-editor/pull/71) のコメントで、表のあとにできたら数式も PaddleOCR で、と決めた）
- math_ocr（ikumi）には手を入れない。同じ画像・同じ物差しで比べる

## しくみ

PaddleOCR の答えは、見た目は合っていても書き方に癖があり、チームの物差し（トークン誤り率）で損をする。見た目を変えずに整える（[predict.py](predict.py) の `tidy`）。

| PaddleOCR の答えの癖 | 直し方 |
|---|---|
| `\operatorname{l o g}n` | 決まった関数名なら `\log n`、それ以外は `\operatorname{rank}` のように空白を詰める |
| `\begin{aligned}{z}&{{}=…}\\ … \end{aligned}`（複数行） | 外側の環境と、引数でない `{}` を外し、行ごとに最初の関係記号の前に `&` を置いて `\\` でつなぐ（image_ai と同じ書き方）。行列（`array`・`matrix`）は外さない |
| `\mathop{}\mathopen{}d t`、`{\mathop{}{d}}t` | `\mathop`・`\mathopen`・`\mathclose` を外す |
| `x^2` | `x^{2}`（チームの正解の書き方） |
| `\text{ if }` | 中の空白を残す（字句に分けない） |
| `\mathrm{I m}` | 中の空白を詰めて `\mathrm{Im}`（`\mathrm` の中の空白は見た目に出ない） |
| `\begin{array}{r}{…}\end{array}`（1行の数式も array で包む） | `&` も入れ子の環境も無い（列が1つ）なら外す |
| `{\cal L}=…`、`\hat{\bf P}` | `\mathcal{L}`・`\mathbf{P}` にする。かっこを外すと後ろの字まで筆記体・太字になるので、外す前に直す |

最後に、数式の終わりの句読点を切り抜きの画像に合わせる（`fix_tail`）。PaddleOCR は、画像に無い `.`・`,` を数式の終わりに足したり、ある `.` を落としたりする。

- 答えが `.`・`,` で終わるのに、画像の右端の部品がふつうの字の大きさ（墨の境目 200 と 128 の両方で）なら、句読点を消す
- 答えに句読点が無く、画像の右端に小さく詰まった点（上下に何も無く、左の字の真ん中より下）があれば、`.`（縦長なら `,`）を足す
- `\ldots`・`\dots`・`\cdots` のあとは触らない
- `--no-fix-tail`（evaluate）で切れる。閾値は pdf・im2latex の外れを見て決めたので、その2つの点数は少し甘い。synth_all は見ていないデータとして確かめた（下）

## 使い方

`ai/` で実行する。PaddleOCR は `ai/requirements.txt` には入れていない（[requirements.txt](requirements.txt)）。

```bash
pip install -r paddle_math/requirements.txt   # 初めて動かすとき、学習済みの重みを ~/.paddlex にダウンロードする
python -m paddle_math.predict <数式の画像...> [--model PP-FormulaNet_plus-L] [--raw]
python -m paddle_math.evaluate synth --models PP-FormulaNet_plus-S PP-FormulaNet_plus-M PP-FormulaNet_plus-L
python -m paddle_math.evaluate cmp paddle_math/data/pix2tex_cmp     # ikumi の compare_pix2tex の試験データ（下）
python -m pytest paddle_math/tests
```

比べる相手の math_ocr v4 の重みは、リリース [math-ocr-v4](https://github.com/Project-based-laboratory-work/blocktex-editor/releases/tag/math-ocr-v4) の
`math_ocr_v4.pt` を `math_ocr/checkpoints/v4_im2latex/best.pt` に置く（無ければ PaddleOCR だけ採点する）。
PaddleOCR の答え（整える前、JSON の文字列）は `paddle_math/data/` に tsv で残し、次からは読み直さない。`data/` は git の管理外。
試験データ `pix2tex_cmp/` はリリース [math-pix2tex-cmp](https://github.com/Project-based-laboratory-work/blocktex-editor/releases/tag/math-pix2tex-cmp) から `paddle_math/data/pix2tex_cmp/` に置く（pdf・im2latex。real は入っていない）。

コードから呼ぶとき：

```python
from paddle_math.predict import read_math   # モデルは最初に呼んだときに1回だけ読み込む
latex = read_math(crop)                       # -> str | None
```

## 結果

### synth_all（evaluation/data/synth_all、40文書の正解の数式 22 個）

正解の bbox ちょうどで切り抜いて読む（オペレータと同じ）。どれも別行立てで、半分は複数行。数が少ないので目安。

| | トークン誤り率 | 文字列の一致 | 見た目の一致 | 秒/個（CPU） |
|---|---|---|---|---|
| math_ocr v4（operator_ai.table_math の read_math） | **0.014** | **95.5%** | **95.5%** | 0.30 |
| PP-FormulaNet_plus-S | 0.032 | 77.3% | 77.3% | 0.37 |
| PP-FormulaNet_plus-M（既定） | 0.018 | 86.4% | 86.4% | 1.6 |
| PP-FormulaNet_plus-L | 0.015 | **95.5%** | **95.5%** | 8.3 |

- 物差しは [evaluate.py](evaluate.py) の先頭に書いた3つ（トークン誤り率はチームの evaluation/metrics.py と同じ）
- 句読点の直し（`fix_tail`）で S は 72.7% → 77.3%。M・L は変わらず、悪くなったものは無い
- 残りの外れは `\beta x` → `\beta x_{i}` のような読み足し
- synth_all の数式は自動で作った形（`\log n`・`\frac{a}{b}` などの組み合わせ）で、math_ocr の学習データに近い。人が書いた数式では差が変わるはず

### math_ocr の比較の試験データ（pdf・im2latex）

ikumi の `math_ocr.compare_pix2tex prepare` で作った `pix2tex_cmp/`（リリース math-pix2tex-cmp）で測った。v4 と pix2tex の行も同じ物差しでこちらで測り直したもの。

| | pdf 577 個：誤り率 | 文字列 | 見た目 | 秒/個 | im2latex 2,396 個：誤り率 | 文字列 | 見た目 | 秒/個 |
|---|---|---|---|---|---|---|---|---|
| math_ocr v4 | 0.026 | 77.5% | 80.6% | 0.05〜0.10 | 0.101 | 45.7% | 48.3% | 0.05〜0.09 |
| pix2tex | 0.242 | 44.5% | 48.2% | 0.88 | 0.104 | 77.5% | 82.1% | 0.70 |
| PP-FormulaNet_plus-M（既定） | 0.022 | 92.9% | 97.1% | 0.66 | **0.052** | **88.7%** | **92.5%** | 1.65 |
| PP-FormulaNet_plus-L | **0.021** | **94.6%** | **97.9%** | 7.3 | 0.054 | 82.5% | 87.9% | 5.3 |

- 秒数は CPU（Mac、PaddlePaddle の GPU は CUDA だけ）。ほかの計算と並べて走らせたので目安
- 句読点の直しで、M は pdf の見た目 +3 個、im2latex の見た目 +32 個（文字列 2,096 → 2,125）。悪くなったものは無い。ただし閾値をこの2つで決めたので甘め

M の見た目の外れの内訳（句読点の直しの前に数えた）：

| pdf（20 個） | 個数 | im2latex（211 個） | 個数 |
|---|---|---|---|
| 無い線・点を足す／ある線・点を落とす（`\overline`・`\dot`） | 6 | 字の読み違い・正解の側が崩れている | 107 |
| 終わりに `.`・`,` を足す | 5 | `\left`・`\right` の有無だけ（正解の書き方の揺れ） | 41 |
| 字の読み違い | 4 | 終わりに句読点を足す | 31 |
| かっこの大きさ・`\dots` の書き方 | 3 | 正解が空 | 22 |
| 添字の位置 | 1 | 終わりの句読点を落とす | 9 |
| 正解が空 | 1 | | |

句読点は直しを入れた。残りは本当の読み違いか正解の側の揺れで、見た目を変えずに直せるものは見つからなかった。

### 本物のスクショ（数式のページ 25 枚）

教科書の数式のページのスクショ 25 枚（正解の LaTeX は無い。画像はリポジトリに入れていない）を、オペレータの振り分け（`operator_ai.route.route_image`）で
数式のブロックに切り抜き（130 個）、M と math_ocr v4 で読んで、切り抜きと答えを1つずつ目で見比べた。

- 130 個のうち 33 個は数えなかった。オペレータの切り抜きが数式のかけら（上の行の Σ の添字だけ・分母の切れ端など）か、数式の途中で切れているもの、文の行・ページ番号だったもの
- 残り 97 個で、正しかったのは **M 80 個（82%）**、v4 13 個（13%）。v4 は人が組んだ教科書の数式ではほとんど崩れる
- M の正しい 80 個のうち 9 個は、切り抜きに一緒に入った日本語の文（数式の続きの「〜とおくと」など）が化けている。数式の部分は正しい（日本語が数式のブロックに入るのはオペレータの切り抜きの問題）

M の外れ（17 個）：

| 外れ方 | 個数 |
|---|---|
| 教科書の `≠`・`≒` の字形を `\div`・`\approx` などと読む | 4 |
| 画像に無い句点を最後に足す（切り抜きが最後の字の端を削っていて、`fix_tail` が字のかけらを点と見分けられない） | 7 |
| `\mathrm{Sin}^{-1}`（大文字の Sin）を `\sin^{-1}` と読む | 2 |
| そのほか（置換積分の表 `x \mid -\infty \to \infty` を分数に、右端で切れた数字、1つだけの数字を上つきに、積分の読み違い） | 4 |

あとで、オペレータの数式の切り抜きを墨に合わせ直した（`operator_ai.route.fit_math_to_ink`。別のブランチ）。その切り抜き 129 個では、数式のモデルに渡せない切り抜きが 5 個に減り、残り 124 個で M が正しかったのは **100 個（81%）**（うち 10 個は一緒に入った日本語が化けている）。外れは、上の `≠`・`Sin` の字形、無い句点を足す、置換積分の表など、切り抜きでは直らないもの。

本物のスクショで見つかって直したもの（どれも試験データの点数は変わらない）：

- `aligned` の中に連立の `\left\{\begin{array}{l}…\end{array}\right.` があると、`\begin{array}{l}` のかっこを消して組めない形にしていた（130 個中 10 個）。中に環境があるときは外さない
- `\left\{ … \right.` の最後の `.`（見えないかっこ）を `fix_tail` が句点として消し、組めなくなっていた。`\right`・`\bigr` などの後ろの `.` は消さない
- `{}_nC_k` を `\sum_{k=0}^{n}_{n}\mathrm{C}_{k}` と読むと二重の下つきで組めない。同じ字に2回目の `_`・`^` が付くときは前に `{}` を入れる

試したが入れなかったもの：句点の見分けで細かい字のかけら（墨の境目 128 で小さい部品）を雑音として無視すると、本物のスクショの句点の外れは直るが、
im2latex の本物の小さい句点まで消して文字列の一致が 2,125 → 2,120 個に下がったので入れない。

### 試したが入れなかったもの

- **前処理**（余白の幅・拡大・二値化）：点数はほぼ変わらなかった
- **M の答えに `\overline`・`\dot`・`\ddot` があるときだけ L で読み直す**：pdf では M の「無い線・点を足す」が多く、3% を読み直すだけで文字列 536 → 542 個になった。
  でもこの決まりは pdf を見て作ったもので、im2latex の該当 79 個では文字列 64 → 63・見た目 67 → 65 と少し悪くなった（L は画像がふつうのかっこでも `\left( … \right)` と書きがち）。入れない
- **L を既定にする**：pdf と synth_all では M より良いが、im2latex では M より悪い（見た目 87.9% と 92.5%）。文字列で M だけ当たったのが 228 個、L だけが 79 個で、M だけ当たった 228 個のうち 135 個は L が `\left`・`\right` を足しただけ（画像はふつうのかっこ）。そのうえ 1個 5〜7 秒（M の約 3〜11 倍）なので、既定は M のまま。L は `--model PP-FormulaNet_plus-L` で選べる
- 精度をもっと上げるには、自分たちのデータで微調整（fine-tuning）することになる。そのときは CUDA の GPU が要る。試験データ（pix2tex_cmp・synth_all）は学習に使わない

## 変更の記録

- 答えを tsv に残すとき JSON の文字列にした。前は `\neq` の `\n` が改行として読み戻され、`eq` になっていた
- `tidy` に、1列の array を外す・`{\cal L}` を `\mathcal{L}` にする・`\mathrm` の中の空白を詰める、を足した
- 終わりの句読点を画像に合わせる `fix_tail` を足した（`read_math` も通す。evaluate は `--no-fix-tail` で切れる）
- 本物のスクショで、入れ子の環境を壊す・`\right.` の `.` を消す・二重の下つきで組めない、の3つを直した（上の「本物のスクショ」）
- 本物のスクショの M の正しい数を 83 → 80 個に直した（ページに無い句点を足した 3 個を正しいと数えていた）。オペレータの切り抜きを直した後の数（124 個中 100 個）を足した

## ファイル

| ファイル | 内容 |
|---|---|
| [predict.py](predict.py) | 数式の画像 → LaTeX（`PaddleMath`・`read_math`・`tidy`） |
| [evaluate.py](evaluate.py) | synth_all と、compare_pix2tex の試験データで採点する |
| [requirements.txt](requirements.txt) | PaddleOCR（このフォルダだけで使う） |
| [tests/test_paddle_math.py](tests/test_paddle_math.py) | PaddleOCR を動かさずに試せる部分（`tidy` など）のテスト |
