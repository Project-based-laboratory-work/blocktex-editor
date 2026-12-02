# text_model — 文字のモデル（学習しない）

② オペレータから text・code のブロックを受け取り、**ラベル・見出しレベル・太字**を付けて返す。
中で太字のモデル（[bold_detector](../bold_detector/README.md)）を呼ぶ。コードのブロックは行頭の空白（字下げ）を戻す。
OCR はしない（文字は ① オペレータが選んだ OCR で読んである）。

渡すもの・返すものは operator_ai の DESIGN.md「文字のモデル」（natsuko・chihiro が合意）に合わせている。

## 使い方

```python
from text_model import read_text

results = read_text(image_path, blocks)  # blocks: ページの text・code のブロック全部（読み順）
results[0].label   # heading / paragraph / caption / code、文字が無ければ None
results[0].level   # 見出しレベル（番号の深さ 1〜3）。番号が無い見出しは None
results[0].bold    # bold_detector の BoxResult。呼ばなかった・コードのブロックは None
results[0].lines   # 整えた後の行。渡した行と同じ数・同じ順
```

- `blocks` の各要素は `bbox`（0〜1）・`lines`（`text` と `bbox` を持つ OCR の行）・`code` を持つもの。
  operator_ai/pipeline.py の `TextBlock` をそのまま渡せる。単体で試すときは `text_model.TextBlock`・`text_model.Line` を使う。
- 返り値は `blocks` と同じ数・同じ順。返す型は pipeline.py の `TextResult` と同じ項目を持つ。

## 中でやること

1. **本文の箱を選ぶ**：`code=False` のブロックから、bold_detector の `select_body` で選ぶ（ラベルは使わない）。
2. **太字のモデルを呼ぶ**：`code=False` のブロック全部を候補にして `judge` を呼ぶ。本文が選べなければ呼ばず、`bold` は全部 `None`。
3. **ラベルを決める**（[label.py](label.py)）：image_rule_based（chihiro）の分類のルールを import して使う。
   文字の大きさは OCR の行の箱の高さ（中央値）を、本文に選んだ箱の行の高さ（中央値）と比べる。
   - caption：「図1」「表2」「Figure 3」などで始まり、100 文字以内
   - heading：（文字の大きさが本文の 1.3 倍以上 または 太字）かつ 50 文字以内。または番号で始まる 1 行（「3 実験」「4.1 評価」）
   - paragraph：それ以外
   - **太字だけを理由に見出しにするのは**、1 行・文の終わり方（。、. など）をしていない・数字以外の文字が 2 つ以上・コードの記号（`= ; { } < >`）が無いときだけ。
4. **見出しレベル**：番号の深さ（「3」→1、「3.2」→2、「3.2.1」→3）。番号が無ければ `None`（common/blocks.py が大きさの順で付ける）。
5. **コードの字下げを戻す**（[code.py](code.py)）：`code=True` のブロックは `label="code"`。1 文字の幅 ＝ 行の箱の幅 ÷ 文字の数（行ごとの中央値）として、
   行の左端がブロックの一番左から何文字ぶん右にあるかを空白の数にする。

## val で確かめたこと（2026-12-02）

`image_rule_based/data/val`（image_dataset `--seed 1`、83 枚）。natsuko さんのブランチ（feature/operator-ai-score）の
`plan_image`（tesseract:up2、① は飛ばす）と `build_ir` に `read_text` を差し込んで、evaluation の採点で比べた。

| | 見出しの数（予測） | 見出しの recall | 見出しの precision | 見出しの f1 | level_acc |
| --- | --- | --- | --- | --- | --- |
| 太字を使わない | 145 | 0.73 | 0.76 | 0.74 | 0.97 |
| 太字を使う（形の決めごとなし） | 162 | 0.73 | 0.68 | 0.70 | 0.97 |
| 太字を使う（形の決めごとあり、今の版） | 150 | 0.73 | 0.73 | 0.73 | 0.97 |

- 正解と対応が取れた見出し（found_rate 0.74）は、太字なしでもほぼ全部当たっている。見出しを逃しているのは、ブロックの切り方（レイアウト解析）のため。
- 太字で増えた見出しは、正解と対応しない切れ端・コードに振り分けられなかったコードの行・文・見出しと本文がくっついた箱だった。そのため、太字だけで見出しにするときの形の決めごとを足した。
- この val の正解には太字（`runs` の bold）が入っていないので、太字が合っているかはこの val では測れない。
- **太字は見出しの手がかりに使う**（2026-12-03 に決定）。val は image_dataset の文書で見出しにほぼ番号が付いており、太字の効き目が出にくい。
  本物のスクショでは、番号の無い太字の見出しが多いため。

## テスト

```bash
cd ai
.venv/bin/python -m pytest text_model -q
```

`tests/test_text_model.py`：`cv2.putText` で描いたページで、太字の見出し・番号付きの見出し・大きい見出し・キャプション・本文・コードを見分けること、
行の数を変えないこと、コードの字下げ、本文が足りないときに太字を `None` にすること。
