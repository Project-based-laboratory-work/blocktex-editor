# オペレータが返すもの・モデルとの受け渡し（設計）

**状態：この設計のとおりに作り、全部のモデルをつないで val・test で測った（2026-12-04、natsuko。結果は [README](README.md) の「全部のモデルをつないだ結果」）。2026-12-02 に案として書いた。太字は chihiro の「太字のモデル（bold_detector）の設計」に合わせた。表・数式のモデルは natsuko が PaddleOCR で作った（下の表）。**
**文字のモデルと太字のモデルの呼ぶ順（文字のモデルの中で太字のモデルを呼ぶ）と、`TextResult.bold` は chihiro の提案（2026-12-02「文字のモデルと太字のモデルの呼ぶ順（提案）」）で natsuko・chihiro が合意。**
型は [pipeline.py](pipeline.py)。関数の名前・置き場所は各モデルの担当が決めてよい。**渡すもの・返すもの・決めごと**が合っていれば、オペレータ側で合わせる。

## 全体

```
画像
 → ① オペレータ（ページ単位。画像全体を見て OCR と設定を選ぶ。学習版 train.py）
 → ① が選んだ OCR で読む ＋ レイアウト解析（tesseract:up2 で固定。ブロック・行・座標）
 → ② オペレータ（ブロック単位。ルール。ブロックごとに回す先 route を決める）
      │   text / code / table / math / figure を見分けるのはここ（route.py。枠付きのコードは layout.py）
      ├ text・code → 文字のモデル（chihiro）。text と code のブロックを全部まとめて1回呼ぶ
      │     ├ text（code=False）→ 太字のモデル bold_detector を呼んで太字を測り、ラベル（見出し・段落など）を付ける
      │     └ code（code=True） → コードかどうかは判定し直さない。字下げの空白を戻して label="code" で返すだけ
      │                           （太字のモデルには回さない）
      ├ table  → 表のモデル（natsuko の paddle_table）
      ├ math   → 数式のモデル（natsuko の paddle_math。PaddleOCR）
      └ figure → モデルは呼ばない（IR に bbox だけ書く。切り抜きは後ろの common/figures.py）
 → オペレータが各モデルの結果を IR に書く
 → ラベル付きIR
```

| 担当 | 作るもの |
|---|---|
| natsuko | ① オペレータ、レイアウト解析、② オペレータ（振り分け・各モデルを呼ぶ・IR に書く）、表のモデル（paddle_table、PaddleOCR）、数式のモデル（paddle_math、PaddleOCR） |
| chihiro | 文字のモデル（コードを含む）、太字のモデル |

表のモデルは 2026-12-02 に natsuko・chihiro が決めた（PR #71 のコメント）。数式のモデルは 2026-12-03 に natsuko が決めた（ikumi の math_ocr の重みはもらわない）。

## 全部のモデルに共通の決めごと

- **座標はどれも 0〜1 の `bbox` `(x0, y0, x1, y1)`、左上原点**（IR と同じ。px に戻すときは `common.ir.denormalize_bbox`）
- **画像は元の大きさのまま渡す。** モデルが自分で切り抜く（太字・文字）か、オペレータが切り抜いて渡す（表・数式）。どちらかはモデルごとに下に書く
- **返り値は、渡したものと同じ数・同じ順。** モデルはブロックをまとめたり、分けたり、並べ替えたりしない（ブロックの切り方と読み順はレイアウト解析と ② オペレータが決める）
- **推測で埋めない。** 分からないところは `None` を返す。オペレータは `None` の項目を IR に書かない
- **IR に書くのはオペレータ。** モデルは IR を作らない・ファイルを書かない（表のモデルは今 `Element` を返すので、それはそのまま使う）
- **モデルの中でエラーが起きても、ページ全体は止めない。** オペレータが例外を受け止め、そのブロックは「モデルを呼ばなかったとき」と同じものを書き、IR の `params["errors"]` に残す

## オペレータが返すもの

**ラベル付きIR（[common/ir.py](../common/ir.py) の `IRDocument`）だけ。** 新しい形は作らない。

- 1画像 ＝ 1ページ。`extractor="operator"`・`structurer="operator"`、`params` に ① が選んだ設定（`"ocr": "tesseract:invert"` など）を残す
- `elements` は読み順
- 後ろはこれまでと同じ：`common/blocks.py` でエディタ用JSONにし、`common/figures.py` で図を切り抜く
- 書くのは [assemble.py](assemble.py) の `build_ir(plan, Models(...))`。`Models` に渡したモデルだけ呼び、渡さなかったモデルのブロックは下の表の右の列のとおりに書く（モデルが揃う前でも IR は作れる）。表のモデルは `read_table(切り抜き, bbox) -> Element` の形に包んで渡す（モデルは包む側で1回だけ読み込む）。エディタ・評価の登録簿からは `predict(画像)` を呼び、使うモデルは `load_models` が名前から揃える（今つないでいるのは文字のモデル `text="chihiro"`、表のモデル `table="paddle"`、数式のモデル `math="paddle"`）

| route | IR に書くもの | モデルを呼ばなかった・失敗したとき |
|---|---|---|
| text | `kind="text"`・`text`（行は `"\n"`）・`label`・`level`（見出し）・`bold`・`runs` | OCR の文字のまま、`label` なし |
| code | `kind="text"`・`label="code"`・`text`（行頭の空白を保つ） | OCR の文字のまま、`label="code"` |
| table | 表のモデルが返した `Element`（`kind="table"`・`label="table"`・`cells`・`aligns`・`col_rules`・`row_rules`） | `kind="table"`・`label="table"`・`bbox` だけ |
| math | `kind="text"`・`label="math"`・`text`（OCR の文字）・`tex` | `tex` なし |
| figure | `kind="figure"`・`label="figure"`・`bbox` | （モデルを呼ばない） |

## 呼ぶ順

1ページの中で、次の順に呼ぶ。

1. **文字のモデル**（text・code のブロックを全部まとめて1回。**太字のモデルは文字のモデルの中で呼ぶ**。太字の結果も `TextResult.bold` で一緒に返ってくる）
2. **表のモデル**（表のブロックごと）
3. **数式のモデル**（数式のブロックごと）

オペレータは太字のモデル（`judge`）を直接呼ばない。文字のモデルが、ラベルを決める前に太字を測り、見出しを決める手がかりに使う（画像から測った文字の大きさでは、見出しと本文の差がほとんど出ないため。image_dataset で見出しと本文の大きさの比の中央値は 1.02）。
太字の結果を `runs` にするときは、文字のモデルが返した**行**を使う（下の「太字のモデル」）。そのため文字のモデルは行の数を変えない。

## レイアウト解析が作るもの（natsuko、[layout.py](layout.py)）

`analyze_image(image_path) -> list[Block]`（読み順）。中身は [README の「レイアウト解析」](README.md#レイアウト解析2段のオペレータ2026-12-02)。

| 項目 | レイアウト解析が入れるもの |
|---|---|
| `bbox`・`kind` | up2 の段落（text）と、罫線から見つけた表（table）・図（figure）・枠付きのコード（text） |
| `route` | 仮の値：text / table / figure / code（枠付きのコードだけ）。math と枠の無い code は ② オペレータが決める |
| `lines` | up2 の行。① が別の OCR を選んだときは `attach_lines` で ① の行に入れ替える。図は `None` |
| `label` | 入れない（文字のモデルの結果を ② オペレータが入れる） |

そのあと ② オペレータの振り分け（[route.py](route.py) の `assign_routes(blocks, image)`、画像1枚なら `route_image(image_path)`）が、`route` を text / code / math / table / figure に決め直す。

- 数式・コードの切れ端は1つのブロックにまとめる。`lines` は中の行を上から順に並べたもの
- **OCR が何も読まなかった数式は、`lines=[]`（文字なし）の math のブロックになる。** 数式のモデルは画像を切り抜いて読むので困らない。IR の `text` は空文字にする
- 数字の並ぶ罫線の無い表は `kind="table"`・`route="table"` になる

## ② オペレータの中の振り分け（`Plan`・`Block`）

② オペレータは、まずブロックごとに回す先を決めた一覧（`Plan`）を作り、それを見て各モデルを呼ぶ。
`Plan` は外に返すものではないが、デバッグ・テストで見られるようにしておく。

| 項目 | 内容 |
|---|---|
| `bbox` | 0〜1（IR と同じ） |
| `kind` | IR の kind（text / table / figure） |
| `route` | 回す先（text / code / table / math / figure） |
| `label` | 文字のモデルが返したラベル。呼ぶ前は `None` |
| `lines` | text・code のとき、① の OCR の行（文字と行の箱）。上から順 |

## 文字のモデル（chihiro）

text・code のブロックに、**ラベル（見出し・段落など）を付け、文字を整える**。中で太字のモデルも呼び、その結果を一緒に返す。
文字を読むのは ① が選んだ OCR で済んでいるので、文字のモデルは OCR をしない。

中でやること（順に）：

1. **本文の箱を仮に選ぶ**（ラベルは使わない）。下の「太字のモデル」
2. **太字のモデル**（`judge`）を呼び、行ごとの太字を得る
3. **ラベルを決める**。文字の大きさ・番号・形に加えて、太字も手がかりにして `label` と `level` を決める
[image_rule_based](../image_rule_based/README.md) の分類のルール（文字の大きさ・番号付き見出しなど）を中で使ってよい。

### 呼び方（案）

```python
results = read_text(
    image_path,           # 画像（元の大きさ）。文字の太さ・字下げを画像から測りたいとき用
    blocks=[TextBlock(...), ...],   # ページの text・code のブロック全部（読み順）
)  # -> list[TextResult]（blocks と同じ順）

@dataclass
class TextBlock:
    bbox: Bbox             # ブロックの箱（0〜1）
    lines: list[Line]      # OCR の行（文字と行の箱。上から順）。pipeline.py の Line
    code: bool             # ② オペレータがコードと決めたブロックか

@dataclass
class TextResult:
    lines: list[str]       # 整えた後の行の文字。必ず渡した lines と同じ数・同じ順
    label: Label | None    # heading / paragraph / list / caption / title / author / date / other / code
    level: int | None      # label="heading" のときの見出しレベル（1〜3）。分からなければ None
    bold: BoxResult | None # 太字のモデル（judge）の結果（行ごとの太字を含む）。呼ばなかった・コードのブロックは None
```

### 決めごと

- **ページ全体を1回で渡す。** 見出しかどうかは本文の文字の大きさと比べて決めるため（`image_rule_based` と同じ）
- **行の数を変えない。** 行をつなげたり分けたりしない。太字の行と対応させるのに使う。1行が空になってもよい（`""`）
- `code=True` のブロックは、`label="code"` にして、**行頭の空白（字下げ）を戻す**。OCR は行頭の空白を落とすので、行の箱の左端の位置と文字の幅から空白の数を決める
- `code=False` のブロックに `label="code"` を付けてもよい（コードだと気づいたとき）。そのときも字下げを戻す。太字は測ったあとでも、そのブロックの `bold` は `None` で返す
- `label="math"`・`"table"`・`"figure"` は付けない（それは ② オペレータが route で決める）
- 文字の直し（よくある OCR の誤りを直す、など）はしてよい。ただし行の数は変えない

## 太字のモデル（bold_detector、chihiro）

chihiro の設計（`ai/operator_ai/bold_detector/`、ブランチ `feature/bold-detector`）。**オペレータは直接呼ばず、文字のモデルが中で呼ぶ。** `judge` の呼び方と `BoxResult` の形は変えない（太字だけ試したいときは、今までどおり `judge` を直接呼べる）。

```python
from operator_ai.bold_detector import judge
results = judge(image_path, candidates=[...], body=[...])  # -> list[BoxResult]（candidates と同じ順）
```

### 文字のモデルが渡すもの（文字のモデルの中で決める）

- `candidates`：`code=False` のブロック（`route == "text"`）の `bbox` 全部（段落の箱のまま）
- `body`：本文の箱の `bbox`。**ラベルは使わずに**仮に選ぶ。次の全部を満たすもの
  - 行の高さ（`lines` の箱の高さの中央値）が、ページの文字のブロック全体の行の高さの中央値から ±15% の中
  - 2 行以上ある（見出しはふつう 1 行なので、本文の箱に見出しが混じりにくくなる）
- 本文の箱は線の太さの基準（中央値）にするだけなので、仮に選んだものに見出しが少し混じっても基準はほとんど動かない
- **本文の箱が 3 つ未満のページでは `judge` を呼ばない。** `TextResult.bold` は全部 `None` で返す。オペレータは `bold`・`runs` を書かない
- 数字（±15%・2 行・3 つ）は文字のモデルの中の定数で、本物のスクショで確かめて決める（chihiro）

### 返ってきたものを IR に書く決めごと

オペレータは `TextResult.bold`（`BoxResult`）を受け取って、次のとおり IR に書く。`TextResult.bold` が `None` なら `bold`・`runs` は書かない。

**要素の `bold`**：`BoxResult.bold` をそのまま書く（`True` / `False`）。`None` なら書かない。

**`runs`**：行ごとの結果（`BoxResult.lines`）を、OCR の行（`Block.lines` の箱）と**上下の重なり**で対応させる。行の数や順番では合わせない。

- 太字のモデルは墨の量で行を切り、IR の文字は OCR が切った行なので、行の数がずれることがある（数式・小さい字・ルビなど）
- OCR の行ごとに、上下の重なりが一番大きい `LineResult` を選ぶ。重なりが低いほうの行の高さの 50% 未満（`LINE_MATCH_MIN_OVERLAP`）なら「対応なし」
- **OCR の行が全部対応し、太字の行が1つ以上あるときだけ `runs` を書く。** 1行でも対応しなければ `runs` は書かず、要素の `bold` だけ書く
- run の文字は、文字のモデルが返した行（`TextResult.lines`）。太字の行は `{"text": ..., "bold": true}`、それ以外の行は装飾なしの run にする。続けて同じ装飾の行は1つの run にまとめる
- **`bold: false` は書かない。** IR の決めごと（[common/README.md](../common/README.md)：「装飾の付いていない項目は書かない」）に合わせ、`False`・`None` の行はどちらも装飾なしの run にする
- 改行 `"\n"` は太字の run に入れず、装飾なしの run に入れる（run の `text` をつなげると要素の `text` と一致させる）

例：見出しと本文がくっついた箱で、1行目だけ太字のとき

```json
{"kind": "text", "text": "1 はじめに\nこれは本文です。", "bold": false,
 "runs": [{"text": "1 はじめに", "bold": true}, {"text": "\nこれは本文です。"}]}
```

## 表のモデル（natsuko の paddle_table）

[paddle_table](../paddle_table/README.md) の `PaddleTable` を呼ぶ。返す形は ikumi の image_table の `table_element` と同じ。

```python
from paddle_table.predict import PaddleTable
table = PaddleTable()                            # 最初に1回だけ（重い。初回は学習済みの重み約 1.5GB をダウンロードする）
element = table.element(crop, bbox=block.bbox)   # -> Element（kind="table"、label="table"、cells・aligns・row_rules・col_rules）
```

- `crop`：オペレータが表の `bbox` で切り抜いた画像（PIL）
- 返ってきた `Element` をそのまま IR に書く（`bbox` は渡したもの）
- [assemble.py](assemble.py) の `paddle_table_reader` が包み、`load_models(table="paddle")` が1回だけ読み込む。`predict(画像, table="none")` にすると表のモデルを呼ばない
- PaddleOCR が入っていない・読み込めないときは、表のモデルを呼ばずにページを読み、理由を IR の `params["errors"]` に残す
- 試験用の表 500 個で image_table（表AI ＋ EasyOCR）と比べ、形は同じ（0.990）、セルの文字 0.797 → 0.991、揃え 0.898 → 0.911 だったので paddle_table にした（[paddle_table の README](../paddle_table/README.md)）
- オペレータにつないだとき（2026-12-04）、正解の表と対応した表の文字の CER は val・test とも 0.082

## 数式のモデル（natsuko、PaddleOCR）

[paddle_math](../paddle_math/README.md) の `PaddleMath` を呼ぶ（PaddleOCR の数式の認識）。次の形の関数にする。

```python
latex = read_math(crop)  # -> str | None
```

- `crop`：オペレータが数式の `bbox` で切り抜いた画像（PIL）。ブロック1つが数式1つ（ディスプレイ数式）
- 返すもの：LaTeX の文字列（`$` は含めない）。読めなかったら `None`
- モデルは最初に1回だけ読み込む（表のモデルと同じく `load_models` から）
- [assemble.py](assemble.py) の `paddle_math_reader` が包み、`load_models(math="paddle")` が1回だけ読み込む。`predict(画像, math="none")` にすると数式のモデルを呼ばない（数式は `tex` なし）
- PaddleOCR が入っていない・読み込めないときは、数式のモデルを呼ばずにページを読み、理由を IR の `params["errors"]` に残す
- 文中の数式（文字のブロックの中の数式、IR の `Run.tex`）はこの設計では扱わない
- オペレータにつないだとき（2026-12-04）、数式と振り分けて正解と対応したものには全部 tex が入り、トークン誤り率は val 0.076・test 0.095

## 表・数式のモデルの呼び方（ikumi、[table_math.py](table_math.py)、2026-12-03）

> 2026-12-03（natsuko）：表・数式は PaddleOCR 版（上の2つの節）を使うことにしたので、オペレータからはこの節の `table_math` は呼ばない。この節とファイルをどうするかは ikumi と相談する。

上の2つは、`operator_ai.table_math` の `read_table`・`read_math` として `Models` にそのまま渡せる。

```python
from operator_ai.assemble import Models, build_ir
from operator_ai.table_math import read_math, read_table
doc = build_ir(plan, Models(read_text=..., read_table=read_table, read_math=read_math))
```

- 中身は image_ai と同じ（表AI＋EasyOCR、数式AI。複数行の数式は1行ずつに切って `\\` でつなぎ、align* の `&` を付ける）
- 重みは最初に呼んだときに1回だけ読み込む（`image_table/checkpoints/split/best.pt`・`math_ocr/checkpoints/v4_im2latex/`）。
  git には入れていないので、リリース [image-table-split](https://github.com/Project-based-laboratory-work/blocktex-editor/releases/tag/image-table-split)・[math-ocr-v4](https://github.com/Project-based-laboratory-work/blocktex-editor/releases/tag/math-ocr-v4) から取ってきてその場所に置く。表は EasyOCR も要る
- 切り抜きは灰色にし、ダークモードなら白黒を反転してから読む。数式だけ白い余白（4画素）を足す（表は足すと行・列の数を外す）
- evaluation/data/synth_all（40文書）の正解の表・数式の bbox で Plan を作り、`build_ir` で読んだ結果（23ページ、CPU で約1.1秒/ページ）：
  表の形 1.000・セルの文字 0.874・揃え 0.939・罫線 1.000、数式のトークン誤り率 0.034。ページを白黒反転（ダークモード）しても同じ。
  bbox はレイアウト解析ではなく正解なので、オペレータ全体の点数ではない（表・数式のモデルだけの点数）

## 図

モデルは呼ばない。IR に `kind="figure"`・`label="figure"`・`bbox` を書くだけで、画像の切り抜きは今ある [common/figures.py](../common/figures.py) の `crop_figures` が後ろで行う。
図の説明文（キャプション）は、文字のモデルが `label="caption"` を付ければ、`common/blocks.py` が図とつなげる。

## まだ決めていないこと

- ① が EasyOCR を選んだときの行の箱（`attach_lines` は、EasyOCR の検出の箱を1行とみなして入れる。val ではつないで f1・CER とも良くなった。本物のスクショで確かめる）
- ② オペレータが code・math・table を見分けるルール（route.py・layout.py）は、val で決め、本物のスクショ 99枚で直し（2026-12-04）、test で1回だけ測った（README の「全部のモデルをつないだ結果」）。これで natsuko の分は終わり
- 本文の箱の選び方の数字（±15%・2 行以上・3 つ以上）は、本物のスクショで確かめて決める（chihiro。文字のモデルの中）
- 文字のモデルが list・other のラベルを返さない（test で一度も付かない）。返すようにするか（chihiro と相談する）
