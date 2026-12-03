# paddle_table — 表の画像 → 表の中身（PaddleOCR）

オペレータ（[operator_ai](../operator_ai/DESIGN.md)）が「表」と振り分けて切り抜いた画像を、
チーム共通のIRの表の要素（`cells`・`aligns`・`row_rules`・`col_rules`）にする。
返す形は [image_table](../image_table/README.md)（ikumi）の `table_element` と同じなので、オペレータからはどちらでも呼べる。

```
表の画像 ─ PaddleOCR の表認識（TableRecognitionPipelineV2）─┬ 表の HTML（行・列の形。セルの検出の箱から作る）とセルの箱
                                                            └ 文字の行ごとの箱と文字（PP-OCRv6 の認識）
        → 行・列の範囲を作る → 文字の行を範囲に入れ直す → 折り返した行をつなぎ直す → cells
        → 列の揃えは image_table と同じやり方（image_table.predict.element_from_spans を呼ぶ）、罫線は少し変えたやり方（detect_rules）
```

## 担当と経緯

- 担当：natsuko（2026-12-02、[PR #71](https://github.com/Project-based-laboratory-work/blocktex-editor/pull/71) のコメントで chihiro と決めた）。できたら数式も PaddleOCR で試す
- image_table・math_ocr には手を入れない。比べて良いほうを使う

## しくみ

PaddleOCR の表の HTML の文字をそのまま使うと、次のように崩れる。そこで PaddleOCR からは**行・列の形と箱だけ**をもらい、文字は自分で入れ直す。

| 崩れ方 | 直し方（[predict.py](predict.py)） |
|---|---|
| 表の形を構造のモデル（SLANeXt）で作ると、セルの中で折り返した2行目を別の行にする（折り返しのある表 171 個で形 0.690） | セルの検出（RT-DETR）の箱から HTML を作るオプション（`use_wired_table_cells_trans_to_html`・`use_wireless_table_cells_trans_to_html`）を既定にする（同じ 171 個で形 0.971）。`use_e2e_*` は悪かった |
| 表の既定の文字の認識（PP-OCRv4_server_rec_doc）は中国語向けで、かなを読み違える（「モデル」→「そデル」） | 認識を PP-OCRv6_medium_rec にする（検出は PP-OCRv5_server_det） |
| それでもセルの中で折り返した2行目を、別の行にする | `merge_wrapped_rows`：間に横線が無く、空のセルがあり、文字のあるセルが全部上の行の文字のある列なら、上の行の続きとしてつなぐ |
| 折り返した2行目の文字を落とす・隣のセルに入れる | `assign_lines`：文字の行を、横の重なりが一番大きい列・縦の重なりが一番大きい行に入れる。どの行にも重ならなければ上の行（セルは上揃え） |
| セルの箱が罫線まで含む（image_table の罫線・揃えの求め方がそのまま使えない） | `spans_from_boxes`：長い線を消した墨で、セルの箱を文字まで縮めてから範囲を作る |
| 罫線の無い表で、セルの箱を文字のあるセルの分しか返さない・文字の行の箱をそのまま返す | `match_boxes`（文字のあるセルだけで箱と合わせる）、それでも合わなければ `spans_from_lines`（文字の行の箱を縦・横に投げて範囲を作る）。列の数が HTML と合わなければ（文字の検出が隣のセルを1行にまとめたとき）HTML の文字のまま |
| 表の端に空の行・列を足す | 全部が空の行・列を除く |
| 文字の範囲が罫線のすぐそばの1画素まで含み、行の間の空白から線が外れて見落とす | `detect_rules`：範囲を 3 画素ずつ縮めてから調べる。縮めると文字の一番下の行（セリフで墨が詰まる）が入るので、墨の量ではなく途切れずに続く長さ（表の幅の半分以上）で線と決める |
| 範囲が文字ぴったりだと、端の薄い画素が外に出て、どのセルも「列の幅いっぱい」に見え、揃えが決まらない | 揃えを測るときだけ列の範囲を 3 画素ずつ広げる |

IR には結合セルが無いので、`colspan`・`rowspan` のセルは左上のマスに文字を入れ、残りは空文字にする。

## 使い方

`ai/` で実行する。PaddleOCR は `ai/requirements.txt` には入れていない（[requirements.txt](requirements.txt)）。

```bash
pip install -r paddle_table/requirements.txt   # 初めて動かすとき、学習済みの重み（約 1.5GB）を ~/.paddlex にダウンロードする
python -m paddle_table.predict <表の画像>                       # 1つの表をIRの表の要素（JSON）にする
python -m image_table.team_tables --out paddle_table/data/team --tables 500   # 試験用の表（image_table と同じ作り方・同じ seed）
python -m paddle_table.evaluate paddle_table/data/team           # 採点（CPU で表1つ約 2 秒、500 個で約 15 分）
python -m pytest paddle_table/tests
```

`evaluate` は `--limit`（先頭から何個）、`--wrap-only`（折り返しのある表だけ）、`--rec`・`--det`（文字のモデル）、
`--option 名前` / `--option 名前=false`（PaddleOCR の表認識のオプション）、`--easyocr`（セルの中身を EasyOCR でも読む）で試せる。
外れた表は `paddle_table/data/team.errors.jsonl` に書く。`data/` は git の管理外。

コードから呼ぶとき（モデルの読み込みは重いので、最初に1回だけ作る）：

```python
from paddle_table.predict import PaddleTable
table = PaddleTable()
element = table.element(crop, bbox=block.bbox)  # -> Element（kind="table"、label="table"）
```

## 結果

試験用の表 500 個（`image_table.team_tables`、seed 7。image_table の README の表と同じもの）を、
チームの物差し（[evaluation/metrics.py](../evaluation/metrics.py) の `table_counts`）で採点した。

| | 形 | 揃え | 罫線 | セルの文字 | 時間/表 |
|---|---|---|---|---|---|
| image_table（表AI ＋ EasyOCR、image_table の README の値） | **0.990** | 0.898 | **0.999** | 0.797 | 200 ms ＋ EasyOCR（CPU） |
| PaddleOCR、HTML の文字のまま（最初の版） | 0.880 | 0.836 | 0.972 | 0.884 | 3.0 s（CPU） |
| PaddleOCR、表の形をセルの検出から作る | 0.990 | 0.872 | 0.992 | 0.991 | 1.7 s（CPU） |
| **PaddleOCR、今の版（罫線・揃えを直した）** | **0.990** | **0.911** | 0.997 | **0.991** | 1.9 s（CPU） |

- 形は image_table と同じ。セルの文字は 0.797 → 0.991 で、EasyOCR の読み間違いがほぼ無くなる。揃えも image_table より良い
- 一番効いたのは、表の形をセルの検出の箱から作るオプション（上の「しくみ」）
- 形が外れた 5 個は、どれもセルの中で折り返す表で、PaddleOCR が表全体を1〜2行として読んだもの。
  罫線の外れは全部この 5 個の中（形が合った表では罫線は全部合う）
- 揃え：外れは「見出しが漢字2文字・中身が "47.4" のような数字」の列が多い。見出しと数字の幅の差が数画素しかなく、
  左・真ん中・右の境目ぎりぎりになる。全部のセルが同じ幅の列は見た目では決まらず、左と答える。
  決め方の境目を変えても（表 200 個・601 列で試した）image_table のやり方より良くならなかったので、そのまま使っている
- 時間は CPU（Mac）で測った。ほかの処理で混んでいると 3 秒くらいになる
- 注意：試験用の表は TeX で組んだもの。本物のスクショの表ではまだ確かめていない

## ファイル

| ファイル | 内容 |
|---|---|
| [predict.py](predict.py) | 表の画像 → IRの表の要素（`PaddleTable`） |
| [evaluate.py](evaluate.py) | 試験用の表で採点する |
| [requirements.txt](requirements.txt) | PaddleOCR（このフォルダだけで使う） |
| [tests/test_paddle_table.py](tests/test_paddle_table.py) | PaddleOCR を動かさずに試せる部分のテスト |
