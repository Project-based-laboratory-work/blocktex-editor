# オペレータが返すもの・係との受け渡し（設計・案）

**状態：案（2026-12-02、natsuko）。chihiro の [太字のモデル（bold_detector）の設計](#太字のモデルbold_detector) に合わせた。chihiro・ikumi とはまだ合意していない。**
型は [pipeline.py](pipeline.py)。

## 全体

```
画像
 → ① オペレータ（ページ単位。画像全体を見て OCR と設定を選ぶ。学習版 train.py）
 → ① が選んだ OCR で読む ＋ レイアウト解析（tesseract:up2 で固定。段落・座標）
 → ② オペレータ（ブロック単位。ルール）
      ├ 文字（text）   → 文字の係（chihiro）＋ 太字のモデル（bold_detector、chihiro）
      ├ コード（code） → 文字の係（字下げの空白を残す）
      ├ 表（table）    → ikumi の表のモデル
      ├ 数式（math）   → ikumi の数式のモデル
      └ 図（figure）   → 切り抜く
 → オペレータが各係の結果を IR に書く
 → ラベル付きIR
```

## オペレータが返すもの

**ラベル付きIR（[common/ir.py](../common/ir.py) の `IRDocument`）だけ。** 新しい形は作らない。

- 1画像 ＝ 1ページ。`extractor="operator"`、`params` に ① が選んだ設定（`"ocr": "tesseract:invert"` など）を残す
- `elements` は読み順。`bbox` はどれも 0〜1 の `(x0, y0, x1, y1)`、左上原点
- 係の結果を IR に書くのはオペレータ（bold_detector の設計の「IR の bold・runs に書くのはオペレータ側」に合わせる）

| 係 | IR に書くもの |
|---|---|
| 文字 | `kind="text"`・`text`（行は `"\n"`）・`label`・`level`（見出し）・`bold`・`runs` |
| コード | `kind="text"`・`label="code"`・`text`（行頭の空白を保つ） |
| 表 | `kind="table"`・`label="table"`・`cells`・`aligns`・`col_rules`・`row_rules`（表のモデルが返す `Element` をそのまま使う） |
| 数式 | `kind="text"`・`label="math"`・`text`・`tex`（読めなかったら書かない） |
| 図 | `kind="figure"`・`label="figure"`・`bbox` だけ |

## ② オペレータの中の振り分け（`Plan`・`Block`）

② オペレータは、まずブロックごとに回す先を決めた一覧（`Plan`）を作り、それを見て各係を呼ぶ。
`Plan` は外に返すものではないが、デバッグ・テストで見られるようにしておく。

| 項目 | 内容 |
|---|---|
| `bbox` | 0〜1（IR と同じ） |
| `kind` | IR の kind（text / table / figure） |
| `route` | 回す先（text / code / table / math / figure） |
| `label` | heading / paragraph / code / math など。決められなければ `None` |
| `lines` | 文字・コードのとき、① の OCR の行（文字と行の箱）。上から順 |
| `is_body` | 太字のモデルの基準（`body`）に渡す本文の箱か |

## 太字のモデル（bold_detector）

chihiro の設計（`ai/bold_detector/`、ブランチ `feature/bold-detector`）の呼び方のまま使う。

```python
from bold_detector import judge
results = judge(image_path, candidates=[...], body=[...])  # -> list[BoxResult]（candidates と同じ順）
```

### オペレータが渡すもの

- `candidates`：`route == "text"` のブロックの `bbox` 全部（段落の箱のまま。コード・表・数式・図は渡さない）
- `body`：`is_body` のブロックの `bbox`。本文の箱は次の全部を満たすもの
  - `route == "text"` で、`label` が `paragraph` か `None`
  - 行の高さ（`lines` の箱の高さの中央値）が、ページの文字のブロック全体の行の高さの中央値から ±15% の中（`BODY_HEIGHT_TOLERANCE`）
- **本文の箱が 3 つ未満のページでは `judge` を呼ばない。** `bold`・`runs` は書かない（`MIN_BODY_BOXES`）

### 返ってきたものを IR に書く決めごと

**要素の `bold`**：`BoxResult.bold` をそのまま書く（`True` / `False`）。`None` なら書かない。

**`runs`**：行ごとの結果（`BoxResult.lines`）を、OCR の行（`Block.lines`）と**上下の重なり**で対応させる。行の数や順番では合わせない。

- 太字のモデルは墨の量で行を切り、IR の文字は OCR が切った行なので、行の数がずれることがある（数式・小さい字・ルビなど）
- OCR の行ごとに、上下の重なりが一番大きい `LineResult` を選ぶ。重なりが低いほうの行の高さの 50% 未満（`LINE_MATCH_MIN_OVERLAP`）なら「対応なし」
- **OCR の行が全部対応し、太字の行が1つ以上あるときだけ `runs` を書く。** 1行でも対応しなければ `runs` は書かず、要素の `bold` だけ書く
- 太字の行は `{"text": ..., "bold": true}`、それ以外の行は装飾なしの run にする。続けて同じ装飾の行は1つの run にまとめる
- **`bold: false` は書かない。** IR の決めごと（[common/README.md](../common/README.md)：「装飾の付いていない項目は書かない」）に合わせ、`False`・`None` の行はどちらも装飾なしの run にする
- 改行 `"\n"` は太字の run に入れず、装飾なしの run に入れる（run の `text` をつなげると要素の `text` と一致させる）

例：見出しと本文がくっついた箱で、1行目だけ太字のとき

```json
{"kind": "text", "text": "1 はじめに\nこれは本文です。", "bold": false,
 "runs": [{"text": "1 はじめに", "bold": true}, {"text": "\nこれは本文です。"}]}
```

## ほかの係（呼び方は相談して決める）

| 係 | 担当 | 渡すもの | 返ってくるもの | 状態 |
|---|---|---|---|---|
| 表 | ikumi | 表の部分を切り抜いた画像、`bbox` | `Element`（`image_table.predict.table_element(image, model, bbox, reader)`） | 関数はある。学習済みの重みを ikumi からもらう |
| 数式 | ikumi | 数式の部分を切り抜いた画像 | LaTeX の文字列（読めなければ `None`） | `math_ocr` に呼べる関数がまだ無い（`predict.py` は `main` だけ）。ikumi と相談。重みももらう |
| 文字・コード | chihiro | `Block`（`lines` に ① の OCR の行） | 文字（コードは行頭の空白を残す）・`label`・`level` | これから相談 |
| 図 | chihiro | `bbox` | 切り抜いた画像（IR には `bbox` だけ） | これから相談 |

他の人のフォルダのコードは書き換えず、オペレータから呼ぶだけにする。

## まだ決めていないこと

- レイアウト解析（natsuko）が `Block.lines` に入れる行の箱を、① が選んだ OCR から取る方法（EasyOCR は検出の箱を行とみなす案）
- 本文の箱の選び方の数字（±15%）は、本物のスクショで確かめて決める
- 文字・コード・図の係の呼び方（上の表）
