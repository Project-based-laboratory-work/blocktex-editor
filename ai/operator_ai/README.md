# operator_ai — 画像ごとにOCRの設定を選ぶオペレータAI

**状態：進め方1〜3（採点表 `score_all.py`、分析 `analyze.py`）まで。val 全部（850枚）で採点・分析済み。学習版（進め方5、`train.py`）の1つ目ができた。** この README は、何を作るか・どう進めるか・誰が何を担当するかの共有用。

> **2段のオペレータ（案、2026-12-02）**：このページ単位の設定選び（①）の後ろに、ブロックごとにモデル（文字・表・数式・図。太字は文字のモデルの中で呼ぶ）を決めて呼ぶ ② オペレータを足す。オペレータが返すのはラベル付きIRで、モデルの結果を IR に書くのはオペレータ。渡すもの・返すものは [DESIGN.md](DESIGN.md)、型は [pipeline.py](pipeline.py)。文字のモデルと太字のモデルの呼ぶ順は chihiro と合意した。ほかは chihiro・ikumi とはまだ合意していない。

画像（スクリーンショット）を1枚受け取り、その画像に一番合う OCR の設定を1つ選ぶ。
選ぶ候補は、Tesseract の psm・前処理（[tesseract_ocr/presets.py](../tesseract_ocr/presets.py)）と EasyOCR（[easyocr_ocr/presets.py](../easyocr_ocr/presets.py)）。
文字を読むのは今ある Tesseract・EasyOCR で、ブロックの種類（見出し・段落など）を決めるのは構造化器（[image_rule_based](../image_rule_based/README.md)）。
オペレータAIは、その手前で「どの設定で読むか」だけを決める。

| | 内容 |
|---|---|
| 入力 | 画像1枚（スクリーンショットを想定）。1枚＝1ページ |
| 出力 | 選んだ設定の名前（例 `tesseract:invert`）と、その設定で読んだ IR（[common/README.md](../common/README.md) の①）。選んだ理由は IR の `params` に残す |
| 学習データ | [image_dataset](../image_dataset/README.md) の画像と正解。全部の設定で読ませて採点した表を作り、それを材料にする |

## 全体の流れ

```
準備（前もって1回）
  image_dataset の画像 ─▶ 全部の設定で読む ─▶ 採点表（画像 × 設定 → CER・f1）─▶ 分析 ─▶ 振り分けのルール / モデル
                                                                                                   │
本番（画像が来るたび）                                                                              ▼
  スクショ画像 ─▶ 特徴量を測る（明るさ・文字の高さなど）─▶ オペレータAI ─▶ 選んだ設定で OCR ─▶ 構造化器 ─▶ ラベル付きIR
```

## 採点表を作る（進め方1）

`ai/` で実行する。Tesseract 本体（言語データ jpn・eng）と easyocr が要る。

```bash
python -m image_dataset.build --out image_dataset/data/val --docs 300 --seed 1   # 画像と正解（無ければ）
python -m operator_ai.score_all image_dataset/data/val --limit 5                  # まず5枚で試す
python -m operator_ai.score_all image_dataset/data/val                            # 全部（CPU だと1枚 × 10設定で約20秒。計算機サーバで）
python -m operator_ai.score_all image_dataset/data/val --settings tesseract:base easyocr:up2   # 設定を選ぶ
python -m pytest operator_ai
```

| 出力（`operator_ai/data/<データセット名>/`、git管理外。`--out` で変えられる） | 内容 |
|---|---|
| `scores.csv` | 採点表。1行 = 画像1枚 × 設定1つ。画像を1枚読み終えるたびに書き直すので、途中で止めても使える |
| `ocr/<engine>/<preset>/<case>.ir.json` | 段落単位のOCRの結果（チームの評価と同じ形） |
| `ocr/<engine>/<preset>/<case>.lines.ir.json` | 行単位のOCRの結果（ページ全体のCERに使う） |

OCRの結果は保存して使い回す（読み直すときは `--force`）。設定を足したときは、足した設定だけ読む。
OCR がプロセスごと落ちた（Segmentation fault など）ときは、もう一度同じコマンドを実行すれば続きから読む。落ちた画像 × 設定は `error` 列に `OcrCrashed` と書いて飛ばす（読んでいる間だけ `<case>.running` という目印を置いて見分ける）。
既定の設定は `score_all.py` の `DEFAULT_SETTINGS`（Tesseract・EasyOCR それぞれ base・invert・up2 など5つずつ）。

### 大きいデータを採点する（train。Tesseract は手元、EasyOCR は IS計算サーバの GPU）

val で測った時間（854枚）は、Tesseract の5設定で約0.8時間、EasyOCR の5設定で約6.4時間。EasyOCR は GPU で約5倍速くなる。
IS計算サーバでは「GPU が主に使われないジョブは止められることがある」（利用ガイド 2.3）ので、CPU だけで動く Tesseract は手元で読む。

```bash
# 手元（Mac）: Tesseract の5設定を6つに分けて同時に読む（10コアで約3.5時間。OMP_THREAD_LIMIT=1 で1つが1コア）
for i in 0 1 2 3 4 5; do OMP_THREAD_LIMIT=1 python -m operator_ai.score_all image_dataset/data/train --shard $i/6 \
  --settings tesseract:base tesseract:invert tesseract:up2 tesseract:psm6 tesseract:psm11 > operator_ai/data/train/tess_shard$i.log 2>&1 & done

# 計算機サーバ: コードと画像を送り（rsync）、ログインノードで1回だけ環境を作り、ジョブを投げる
bash operator_ai/server/setup.sh                       # ai/.venv-server（torch の CUDA 版・easyocr）と EasyOCR のモデル
mkdir -p operator_ai/data/server-logs
sbatch -J opai_easy -p a100_1g --gres=gpu:1g.10gb:1 --qos=low --array=0-5 operator_ai/server/score_easyocr.sbatch image_dataset/data/train 6

# 終わったら、サーバの operator_ai/data/train/ocr/easyocr/ を手元の同じ場所に持ってきて（「読んでいる途中」の目印は除く）、
# --shard なしでまとめる（OCR は読み直さず採点だけ。5613枚で約23分）
rsync -a --exclude '*.running' <サーバ>:blocktex-editor/ai/operator_ai/data/train/ocr/easyocr/ operator_ai/data/train/ocr/easyocr/
python -m operator_ai.score_all image_dataset/data/train
```

- `--shard I/N`：画像を N 個に分けた I 番目だけ読む。表は `scores.shard<I>of<N>.csv`。OCR の結果は同じフォルダに保存するので、最後に `--shard` なしで実行すると、読み直さずに `scores.csv` にまとめる
- `--gpu`：EasyOCR を GPU で動かす（`easyocr_ocr` は `gpu=False` 固定なので、`image_classifier/run_ocr.py` と同じく差し替える。`easyocr_ocr` のコードは変えない）
- `--retry-crashed`：「読んでいる途中」の目印があっても読み直す。サーバの low のジョブは中断されると最初からやり直すため。`score_easyocr.sbatch` は、EasyOCR が Segmentation fault で落ちたらその画像を飛ばして続ける
- サーバが混んでいるときは、空いているパーティションを `sinfo`・`squeue` で見て選ぶ（2026-11-30 は a100・pro_6000 が埋まっていて、a100_1g の MIG で動かした）
- 2026-11-30 に train（seed 0、5613枚・2000文書）を全部採点した。Tesseract は手元で約3.5時間、EasyOCR はサーバで6つに分けて約3時間（同時に動いたのは2つ）。エラー 0 行。正解が空の28枚は `analyze.py` と同じく外れるので、学習に使うのは5585枚
- 2026-12-01 に train2（seed 3、2000文書・5556枚）を足した。作り方は `python -m image_dataset.build --out image_dataset/data/train2 --docs 2000 --seed 3`（約6分）、採点は train と同じ（`train` を `train2` に替える）。val は seed 1、test は seed 2 なので重ならない。エラー 0 行
- 2026-12-02 に train3（seed 4、4000文書・11287枚）を足した。作り方は `python -m image_dataset.build --out image_dataset/data/train3 --docs 4000 --seed 4`、採点は train と同じ（Tesseract は手元で8つに分けて約3時間、EasyOCR はサーバで8つに分けた）。最後に `--shard` なしでまとめる作業は1つの処理で順に採点し直すので、11287枚で約2時間45分かかった。エラー 0 行。正解が空の画像を外すと、学習に使うのは train ＋ train2 ＋ train3 で22353枚・8000文書
- VPN がつながらないときに EasyOCR を手元の CPU で読むと、1時間に約140枚（M4、2つに分けて同時に）。train3 全部だと約3日半かかるので、サーバの GPU を使う
- train の EasyOCR は GPU、val・test は CPU で読んだ。同じ easyocr 1.7.2 だが、torch の版（2.15 と 2.14）と GPU / CPU の違いで、結果がわずかに変わることがある

### 採点表の列

列の名前は、チームの評価（[evaluation/run.py](../evaluation/run.py) の `report.json` と [metrics.py](../evaluation/metrics.py) の `summarize`）に揃えている。

| 列 | 内容 |
|---|---|
| `case` | 画像の名前（`doc_000003_p1_v0`）。report.json の `cases[].id` に当たる |
| `setting` / `engine` / `preset` | `tesseract:invert` / `tesseract` / `invert`。`setting` がオペレータの選ぶ名前 |
| `cer_page` / `cer_page_ja` / `cer_page_en` | **ページ全体の文字の誤り率。設定を比べるときはこれを使う**（下の「ページ全体のCER」） |
| `errors` / `chars` / `ja_*` / `en_*` | `cer_page` の分子と分母。全体の値は「足してから割る」（画像ごとの CER の平均にしない） |
| `extra_chars` | どの正解のブロックにも入らなかった文字の数（ビューアの文字・ゴミなど）。`errors` に含まれる |
| `precision` / `recall` / `f1` / `miou` / `order_acc` | チームの評価と同じ値（段落の切り方・枠の位置・読み順）。EasyOCR は `easyocr_image_rule_based` と同じく段落にまとめてから比べる |
| `cer` | チームの評価と同じ値（対応が取れた箱の中だけの CER）。参考。取りこぼしても下がらないので、設定の比較には使わない |
| `sec_per_page` | 1枚を読むのにかかった秒数（OCRの結果を保存したときの値）。評価項目ではなく、記録として残している |
| `n_pairs` `n_preds` `n_gts` `iou_sum` `order_concordant` `order_discordant` `text_errors` `text_chars` | チームの評価の値の分子と分母（[metrics.py](../evaluation/metrics.py) の `Counts`）。何枚かをまとめた値を、チームと同じく「足してから割る」で出すために使う |
| `style` `dpi` `scale` `jpeg_quality` `dark_mode` `crop` `viewer` `background` | 正解IRの `params` から。崩し方が入っていれば True |
| `lang` | 正解の文字から推定（ASCII以外が3割以上なら `ja`。`evaluation.import_dataset.guess_lang`） |
| `columns` | 元のTeX（`<dataset>/tex/`）が twocolumn なら 2 |
| `error` | OCRが失敗したときのエラー。空でなければ点数は空欄 |

`style` から `columns` までは**分析専用**（下の「決めごと」）。オペレータの振り分けには、画像から測った特徴量だけを使う。

### ページ全体のCER

チームの `cer` は、正解の箱と対応が取れた要素だけで数える。これだと、文字を見落とした設定ほど CER が良く見えてしまう。
そこで `cer_page` は、取りこぼしも余計な文字も誤りに数える。

1. OCRの結果を行単位にする（Tesseract は内部の行の位置、EasyOCR は返した行をそのまま使う）
2. 行の中心を含む正解のブロックに、その行を割り当てる（いくつも含むときは小さいほう）
3. 正解の**表・図・数式**の中にある行は捨てる。正解のこの3つも数えない（表はセルの読み方が違い、数式の正解の text はPDFの文字を並べただけのため）
4. ブロックごとに、割り当てた行を上から・左から並べてつなぎ、正解の文字と比べる（`metrics.char_errors`。空白・改行は無視）
5. どのブロックにも入らなかった行は、全部の文字を誤りに数える（`extra_chars`）

ブロック単位で比べるので、ブロックの読む順や段落の区切り方の違いは誤りにならない。文字そのものの読み取りの良さだけを比べられる。

## 分析する（進め方2・3）

```bash
python -m operator_ai.analyze operator_ai/data/val/scores.csv
```

`scores.csv` と同じ場所の `analysis/` に書く（git管理外）。

| 出力 | 内容 |
|---|---|
| `report.md` | まとめ（共有用）。下の表を全部まとめたもの |
| `settings.csv` | 進め方2。設定ごとの `cer_page`・画像ごとの CER の真ん中（`median`）・大きく崩れた画像の割合（`broken`、CER > 0.5）・チームの評価と同じ値（`precision`・`recall`・`f1`・`miou`・`order_acc`・`cer`、足してから割る）・一番になった画像の数（`wins`、同点なら f1 が高いほう） |
| `pairs.csv` | 2つの設定のどちらかを画像ごとに選べるときの上限。ルール版で「A か B か」を決めるときの目安 |
| `conditions.csv` | 進め方3。条件（params の値。dpi・縮小率・JPEG品質は区間にまとめる）ごとに、その条件での単独ベスト・オラクル・各設定の CER |
| `worst.csv` | 単独ベストで CER が悪い画像の上位30（正解が50字未満のページは除く）。`memo` 列に原因を書く。作り直しても `memo` は消えない |

CER が悪い画像を目で確かめるページも作れる（[review.py](review.py)）。画像に正解とOCRの枠を重ね、原因の下書き（自動の判定）を付ける。memo はページの上で直して `worst.csv` に書き出せる。

```bash
python -m operator_ai.review image_dataset/data/val operator_ai/results/val/analysis/worst.csv   # → operator_ai/data/val/review.html
```

- CER はすべて「誤りを足してから文字数の合計で割る」
- どれかの設定でエラーになった画像は、比べる条件を揃えるため集計から外す（`report.md` に一覧が出る）
- 「一番良い設定」が CER で同点なら、f1 が高いほうを選ぶ
- `effective_dpi` は dpi × 縮小率（画面上の文字の細かさ）。params には無い、分析用に足した切り口

### val 全部での結果（850枚、CPU で約5.5時間、2026-11-21）

全854枚のうち、EasyOCR が落ちた1枚と、正解の文字が無い3枚を除いた850枚。

| 方法 | cer_page | 差の埋まり具合 |
|---|---|---|
| 単独ベスト（`tesseract:up2`） | 0.119 | 0% |
| 2つから選ぶときの上限（`tesseract:up2` / `easyocr:up2_lowtext`） | 0.093 | 70% |
| オラクル（上限） | 0.081 | 100% |

- 振り分けで誤りを約3分の1減らせる余地がある。2つの設定から選ぶだけで、その7割が埋まる（200枚のときとほぼ同じ）
- `tesseract:psm6` は全体では最下位（0.349）だが、画像ごとの真ん中は 0.060 と2番目に良く、250枚で一番になる。崩れる画像（22%）を見分けられれば強い
- 文字が細かい画像（`effective_dpi` < 70、71枚）は、どの設定でも悪い（オラクルでも 0.31）
- `effective_dpi` が 140 以上の画像では、拡大しない `tesseract:invert`（≒ `base`）のほうが `up2` より良い（0.064 と 0.074）
- ダークモード（0.181）・2段組（0.185）・ビューアあり（0.157）は単独ベストで悪く、振り分けの余地も大きい
- CER が悪い画像の上位は、Tesseract がほとんど何も読めず（CER ≒ 1）、EasyOCR では読めているものが多い。例：`doc_000040_p2_v0`（ビューアの暗い帯があり、縮小率 0.556）
- 確認が要る画像：
  - `doc_000092_p3_v0`：全部の設定で正解のブロックの外に約320字読んでいる。正解の箱がずれている（`image_dataset` の不具合）かもしれない
  - `doc_000130_p1_v0`：`tesseract:up2` だけ CER 1.0。コードの行と隣の図を1行にまとめて読み、行の中心がコードのブロックから外れたため、行ごと誤りに数えている（`cer_page` の数え方の弱いところ）
- 英語の画像は73枚

## ルール版を作る（進め方4）— chihiro へ

OCR を回し直さなくても始められるように、val（854枚）の採点表と特徴量を `operator_ai/results/val/` に入れてある（git で入る）。

| ファイル | 内容 |
|---|---|
| `results/val/scores.csv` | 採点表（854枚 × 10設定）。列は上の「採点表の列」 |
| `results/val/features.csv` | 画像から測った特徴量（1行 = 画像1枚）。列は下の「特徴量」 |
| `results/val/analysis/report.md` | 分析のまとめ（進め方2・3）。ルールの根拠はここから探す |

**手順**

1. `results/val/analysis/report.md` を読む。どの条件でどの設定が勝つか、2つの設定から選ぶだけでどこまで届くか
2. [rule_example.py](rule_example.py) を写して `rules.py` を作り、`choose(f)` を書く。`f` は特徴量の dict、返すのは設定の名前
3. 評価する。採点表から点数を引くだけなので1秒で終わる。2〜3 を繰り返す

```bash
python -m operator_ai.evaluate operator_ai.rules:choose                                  # ai/ で
python -m operator_ai.evaluate operator_ai.rules:choose operator_ai.rule_example:choose   # 並べて比べる
python -m operator_ai.evaluate operator_ai.rules:choose --weights 1.0 0.9 0.75 0.5       # CER と f1 の重みをいくつか試す
```

出力は、単独ベスト・自分のルール・オラクルの評価項目（`cer_page`・`f1`）と「差の埋まり具合」、参考の値（チームの評価と同じ `precision`・`recall`・`miou`・`order_acc`・`cer`）、条件ごとの `cer_page`、オラクルとの差が大きい画像の一覧。

`--weights` を付けると「重みごとの比較」の表も出る。点 ＝ 画像ごとの w × CER ＋（1 − w）×（1 − f1）の平均（小さいほど良い。w が CER の重み）。重みごとに単独ベストとオラクルを選び直して、ルールと並べる。重みはまだ決めていない（下の「未決事項」）ので、いくつかの重みで試して比べるための機能。

val での例（2026-11-22、`rule_example`）：CER だけ（w = 1.0）だとオラクルの f1 は 0.46 で、単独ベスト（0.57）より下がる。w = 0.9 にすると、オラクルの CER は 0.081 → 0.088 とほぼ変わらず、f1 は 0.62 に上がる。w = 0.5 より f1 寄りにすると、単独ベストが `easyocr:up2_lowtext` に変わる。

**守ること**

- ルールに使えるのは `f`（画像から測った値）だけ。正解の params（`dark_mode`・`dpi` など）は本物のスクショに無いので使えない。
  条件ごとの表で params を見るのは、ルールの手がかりを探すため
- 欲しい特徴量が足りなければ、`features.py` に足す（natsuko に相談）
- val で閾値を合わせると、val の点数は実力より良く出る。ルール版ができたら、最終テスト用の画像（test）で確かめる（下の「最終テスト（test）」）

### 最終テスト（test）

> [!CAUTION]
> **`results/test/` は見ちゃだめ！** ルール版（`rules.py`）ができて、val での調整が終わるまで、`results/test/scores.csv` を開かない・集計しない・`evaluate` や `analyze` に渡さない。
> test の点数を見ながらルールを直すと、test にも合わせ込んでしまい、「初めて見る画像での成績」が測れなくなる。うっかり見てしまったら、チームに言う。

**ルール版のコードができたときの確認用。** ルールを作る途中では使わない（test の点数を見ながら直すと、test にも合わせ込んでしまい、実力より良く出るため）。

| | 内容 |
|---|---|
| 画像 | `image_dataset/data/test/`（seed 2、300文書から827枚。val・学習用とは別の文書）。git 管理外なので、無ければ下のコマンドで作る |
| 採点表・特徴量 | `results/test/scores.csv`（827枚 × 10設定、エラー 0 行）と `results/test/features.csv`。CPU で採点済み（約6時間半）なので、採点し直さなくてよい。**開くのはルールができてから** |
| 使う時期 | `rules.py` ができて、val での調整が終わったとき。原則1回 |

ルールができたら、これだけ実行する（ai/ で）:

```bash
python -m operator_ai.evaluate operator_ai.rules:choose --scores operator_ai/results/test/scores.csv --features operator_ai/results/test/features.csv
```

採点表を作り直すとき（画像を変えたときなど）だけ:

```bash
python -m image_dataset.build --out image_dataset/data/test --docs 300 --seed 2   # 画像（無ければ。約101MB）
python -m operator_ai.score_all image_dataset/data/test                           # 採点表（CPU で約6時間半）
python -m operator_ai.features image_dataset/data/test                            # 特徴量
cp operator_ai/data/test/scores.csv operator_ai/data/test/features.csv operator_ai/results/test/
```

**いまの手がかり**（val、`report.md` から）

- 単独ベストは `tesseract:up2`（0.119）、オラクルは 0.081。`tesseract:up2` と `easyocr:up2_lowtext` の2択で 0.093（差の70%）まで届く
- 見本の `rule_example.py`（文字が大きければ `invert`）は、単独ベストと同じ 0.119 で、まだ上回らない。文字の高さだけでは足りない
- `tesseract:psm6` は250枚で一番だが、22% の画像では大きく崩れる。崩れる画像を見分けられれば大きい
- 単独ベストで悪いのは、ダークモード・2段組・ビューアあり・文字がとても細かい画像

### 特徴量

[features.py](features.py) の `measure(画像のパス)` で測る。854枚で約10秒。

| 列 | 内容 | val での当たり具合 |
|---|---|---|
| `width` / `height` | 画像の大きさ（px） | |
| `is_jpeg` | 拡張子が .jpg / .jpeg | JPEG の劣化ありと 854枚すべて一致 |
| `brightness` | 画像全体の明るさ（0〜1） | |
| `page_dark` / `page_bg` | ページの地が暗いか / 地の明るさ（画像の真ん中の明るさの中央値） | ダークモードと 854枚すべて一致 |
| `band_ratio` | ビューアの帯・背景（ページと違う色で一様な行・列）の面積の割合 | ビューアありの中央値 0.22、なし 0 |
| `ink_ratio` | ページの中で文字（インク）の画素の割合 | |
| `char_height` / `char_height_rel` | 文字の高さ（px、連結成分の高さの中央値）/ 画像の高さに対する割合 | dpi × 縮小率との相関 0.85 |
| `n_chars` | 文字くらいの大きさの連結成分の数 | |
| `center_gap` | ページの真ん中に、左右に文字があってすき間が縦に通っている行の割合（2段組の手がかり） | **弱い**。0.5 で分けると段組みとの一致は約7割 |
| `contrast` | 文字と地の明るさの差（0〜1）。2026-11-30 に追加（以下同じ。実験2） | |
| `bg_noise` | 地の明るさのばらつき（JPEG の劣化・模様） | |
| `band_brightness` | ビューアの帯の明るさ（帯が無ければ地と同じ） | |
| `sharpness` | 文字のまわりのラプラシアンの絶対値の平均 ÷ コントラスト（文字のくっきりさ。縮小でぼけると変わる） | 学習版で一番よく使われる（重要度 0.23） |
| `stroke_width` | 線の太さ（文字の画素の数 ÷ 縁の画素の数 × 2） | ほぼ 2 のまま。あまり分かれない |
| `char_height_iqr` | 文字の高さのばらつき（四分位範囲、px） | |
| `line_gap_rel` | 文字の行のすき間の中央値 ÷ 文字の高さ | |
| `saturation` | 色の鮮やかさの平均（セピアなどの背景） | |

各ファイルを作り直すとき（natsuko）:

```bash
python -m operator_ai.score_all image_dataset/data/val
python -m operator_ai.features image_dataset/data/val
cp operator_ai/data/val/scores.csv operator_ai/data/val/features.csv operator_ai/results/val/
python -m operator_ai.analyze operator_ai/results/val/scores.csv
```

## 学習版を作る（進め方5）

[train.py](train.py)。特徴量（`features.py`）から設定ごとの点を予想するモデル（scikit-learn の ExtraTrees・決定木）を学習し、予想が一番小さい設定を選ぶ。正確には、点そのものではなく「単独ベスト（`tesseract:up2`）との点の差」を予想させる（下の「精度を上げる実験」の実験1）。scikit-learn が要る（`pip install scikit-learn`。`ai/requirements.txt` にはまだ入れていない）。

```bash
# 本命（実験6）: train ＋ train2（約1万1千枚）で学習してモデルを保存し、学習に使っていない val で測る（合わせて1分くらい）
python -m operator_ai.train --scores operator_ai/data/train/scores.csv operator_ai/data/train2/scores.csv \
                            --features operator_ai/data/train/features.csv operator_ai/data/train2/features.csv
python -m operator_ai.evaluate operator_ai.train:choose      # → results/val/analysis/train_holdout.md

python -m operator_ai.train                    # ai/ で。val で交差検証して点数を出し、val 全部で学習したモデルを operator_ai/data/models/train.joblib に保存（数秒）
python -m operator_ai.train --model tree       # 決定木（深さ4）。木を書き出すので、ルール版の参考にもなる
python -m operator_ai.train --weight 0.9       # CER の重みを変える（既定は仮の 0.94。下の「CER と f1 の重み（仮）」）
python -m operator_ai.train --sweep            # 重みをいくつか試して、仮の決め方で1つ選ぶ（学習・保存はしない。約30秒）
```

- 学習で予想する点 ＝ w × CER ＋（1 − w）×（1 − f1）（`evaluate --weights` と同じ）。w は CER の重み
- val の点数は**交差検証**で出す。文書（`doc_XXXXXX`）ごとに5つに分け、1つを抜いて残りで学習し、抜いた文書で選ぶ。同じ文書のページ・別バージョンは似ているので、学習と評価に分けない
- モデルは ExtraTrees（ランダムフォレストの仲間。分かれ目の値もランダムに決める。木300本、葉5枚以上。実験5・6）。`--model forest` の名前はそのまま
- `--scores`・`--features` はいくつか並べられる（同じ順で）。どのデータも文書の名前が `doc_000000` から始まるので、2つ目からは名前の前にフォルダ名を付けて分ける（`train2_doc_000000_p1_v0`）
- 保存したモデルは約150MB（`operator_ai/data/models/`、git 管理外）
- 保存したモデルは `operator_ai.train:choose`（特徴量の dict → 設定の名前）で使える。**val で学習したモデルは val で `evaluate` にかけない**（実力より良く出る）。train で学習したモデルなら val にかけてよい。test にかけるのは、学習版の調整が終わってから1回だけ

### CER と f1 の重み（仮）

**2026-11-30、natsuko の案。chihiro とはまだ相談していない（決定ではない）。**

**決め方**：**f1 を単独ベストより下げない。その中で CER（`cer_page`）をできるだけ良くする**。

- 理由：オペレータは「設定を選び分けないとき（いつも単独ベストで読む）」より良くするためのもの。使う人から見ると、段落の切り方が今より悪くなると、ブロックをつないだり分けたりする手間が増える。だから f1 は「今より悪くしない」を最低ラインにして、その上で文字の読み取りを良くする
- 比べる相手の f1 は、**同じ画像で測った単独ベストの f1**（val なら 0.565。test では値が変わる）
- **評価で使う（ルール版・学習版の両方）**：まず f1 が単独ベスト以上かを見て、満たすものどうしを `cer_page` で比べる。重み w は使わない
- **学習版の学習で使う**：学習には数字の重みが要るので、`train --sweep` で選ぶ。重みを 1.0〜0.7 で試し、どの乱数（3通り）でも交差検証の f1 が単独ベスト以上になる重みのうち、`cer_page` の平均が一番良いものを選ぶ。最初の train.py では val で **w = 0.92**（`results/val/analysis/train_sweep.md`）。0.90〜0.94 は `cer_page` がほぼ同じ（0.1161〜0.1162）で、どれを選んでも結果はほとんど変わらない
- 実験4のあと：train の中の交差検証で同じ決め方をして w = 0.9（val は見ていない）
- 実験6のあと（今の train.py）：train ＋ train2 の中の交差検証で **w = 0.94**（val は見ていない）。これを `train.py` の既定にした
- f1 が単独ベストより少しでも下がったら「×」にしている。乱数で f1 が 0.002 くらいぶれるので、少しの低下は許すかどうかも相談したい

### val での結果（最初の train.py。交差検証、850枚・300文書、2026-11-30）

**下の「精度を上げる実験」の前の結果**。今の train.py の結果は、その実験6。

`results/val/analysis/train.md`（ランダムフォレスト、w = 0.92）、`train_tree.md`（決定木、w = 0.92）、`train_sweep.md`（重みを選んだ表）。

| 方法 | w | cer_page | f1 | f1 ≥ 単独ベスト | 差の埋まり具合（CER） |
|---|---|---|---|---|---|
| 単独ベスト（`tesseract:up2`） | | 0.119 | 0.565 | （基準） | 0% |
| ルール版（chihiro、PR #67。参考） | | **0.1125** | **0.579** | ○ | 18% |
| 学習版（ランダムフォレスト、乱数3通りの平均） | 0.92 | 0.116 | 0.572 | ○ | 8% |
| 学習版（ランダムフォレスト） | 1.0 | 0.109 | 0.450 | × | 26% |
| 学習版（決定木、深さ4） | 0.92 | 0.1215 | 0.566 | ○ | −6% |
| オラクル（上限、CER で選ぶ） | | 0.081 | 0.468 | × | 100% |

- いまの学習版（w = 0.92）は、条件は満たすが、**ルール版に CER・f1 の両方で負けている**
- CER だけ（w = 1.0）で学習すると CER は一番良いが、`psm6`・`psm11`（段落の切り方が悪い設定）を多く選び、f1 が 0.45 まで下がる
- 学習版の結果は乱数でぶれる（w = 0.92 で `cer_page` 0.1150〜0.1182）。比べるときは乱数何通りかの平均で見る
- 決定木（深さ4）では単独ベストを上回らない
- 重要度は `char_height`（0.58）が飛び抜けて大きく、次が `width`・`n_chars`（約0.11）

### 精度を上げる実験（2026-11-30）

[experiments.py](experiments.py)（`python -m operator_ai.experiments 1`〜`7`）。結果は `results/val/analysis/experiments/exp1.md`〜`exp7.md`。

ものさしは上の「CER と f1 の重み（仮）」：やり方ごとに重み w を試し、**f1 が単独ベスト以上**になる中で `cer_page` が一番良い w の結果で比べる。実験1〜3は val の交差検証（文書ごとに5分割、乱数3通りの平均）。実験4〜7は train で学習して val で測る（w も train の中だけで選ぶ）。

| 実験 | 試したこと | 一番良かったもの | cer_page | f1 | 差の埋まり具合 |
|---|---|---|---|---|---|
| （前） | 最初の train.py（点を予想・特徴量12個） | | 0.1161 | 0.572 | 8% |
| 1 | 何を予想させるか（点 / up2 との差）、どの設定から選ぶか（2・3・4・10設定） | **up2 との差を予想・10設定から** | 0.1114 | 0.567 | 20% |
| 2 | 特徴量を8個足す（コントラスト・背景のざらつき・**くっきり度 `sharpness`**・線の太さなど。12 → 20個） | 20個 | 0.1096 | 0.568 | 25% |
| 3 | ランダムフォレストの設定（葉の大きさ、見る特徴量の数）、慎重さ（margin） | 葉1（CER）、特徴量 sqrt（f1） | 0.1079 | 0.572 | 30% |
| 4 | 学習データを増やす：train（5585枚・2000文書）で学習、val で測る | 差を予想・20個・特徴量 sqrt（w = 0.9） | 0.1075 | **0.584** | 31% |
| 5 | モデルの種類（ExtraTrees・勾配ブースティング・木1000本） | **ExtraTrees**・全部の特徴量（w = 0.9） | 0.1055 | 0.583 | 36% |
| 6 | **学習データをさらに増やす**：train ＋ train2（11112枚・4000文書） | ExtraTrees・葉5（w = 0.94） | **0.1037** | 0.574 | **41%** |
| 7 | **学習データをもう一度増やす**：train ＋ train2 ＋ train3（22353枚・8000文書） | ExtraTrees・葉2（w = 0.94） | 0.1038 | 0.574 | 41%（葉5は39%） |
| 今 | 今の train.py（実験6のやり方を train ＋ train2 で学習。乱数1通り）を val で測る | | 0.1041 | 0.573 | 40% |
| 参考 | ルール版（chihiro、PR #67） | | 0.1125 | 0.579 | 18% |
| 参考 | 単独ベスト `tesseract:up2` / オラクル | | 0.1191 / 0.0813 | 0.565 / 0.468 | 0% / 100% |

わかったこと:
- **差を予想させるのが一番効いた**（8% → 20%）。点そのものを予想すると、「どの設定でも難しい画像」の点の大きさを覚えるのに力を使ってしまう。差なら、設定どうしの違いだけを覚えればよい
- 足した特徴量では **`sharpness`（文字のくっきり度）の重要度が一番**（0.225）。ほかの足した特徴量は小さいが、全部入れても悪くならなかった
- 実験3は val で何度も選び直したので、val に合わせすぎている心配があった。実験4は **重みも train の中だけで選び、val は測るのにしか使っていない**。それでも実験3と同じくらい（30〜31%）出たので、合わせすぎではなかった
- 実験4では、葉5（B+、0.1078）・葉1（0.1076）・特徴量 sqrt（0.1075）の CER はほぼ同じ。f1 が一番高い sqrt を `train.py` に入れた
- 最初の train.py のやり方（点を予想・12個）は、train で学習しても 9%。データを増やすだけでは足りず、やり方を変えたのが効いた
- 学習データの量（実験4、sqrt）：文書 300 → 600 → 1200 → 2000 個で、差の埋まり具合は 18% → 21% → 26% → 31%。まだ伸びていたので、train2 を作った
- 実験5：**ExtraTrees が一番**（31% → 36%）。勾配ブースティングは 18〜25% で、ランダムフォレストより悪い。木を1000本に増やしても変わらない
- 実験6（ExtraTrees、2つの train の文書を混ぜて切る）：文書 500 → 1000 → 2000 → 3000 → 4000 個で、24% → 28% → 35% → 38% → 42%。**4000個でもまだ伸びている**。葉の大きさ（2・5・10）の違いは 0.0005 くらいで、ぶれの中
- 実験7（ExtraTrees・葉5、3つの train の文書を混ぜて切る）：文書 1000 → 2000 → 4000 → 6000 → 8000 個で、27% → 36% → 35% → 39% → 39%。**4000個を超えるとほとんど伸びない**。8000個で学習しても、train ＋ train2（4000個）の 40〜41% と同じくらい。実験6の「4000個でまだ伸びている」は、文書の選び方によるぶれ（同じ4000個でも 35〜42%）の中だった。これ以上はデータの量ではなく、特徴量（画像のどこを見るか）を良くしないと伸びなさそう
- データが増えるほど train の中で選ぶ w が大きく（CER 寄りに）なり、f1 は単独ベストとの差が小さくなる（0.584 → 0.574。単独ベストは 0.565）
- 今の train.py（train ＋ train2 で学習）を val で測ると `cer_page` 0.1041、f1 0.573（`results/val/analysis/train_holdout.md`）。暗いページ（208枚）で 0.181 → 0.134、英語（73枚）で 0.173 → 0.145 と、単独ベストより良くなる
- **ルール版より CER・f1 の両方で良い**（val）。ただし重みの決め方は仮で、chihiro と相談していない。test では、まだ測っていない
- test で測る前に、test の特徴量を測り直す（20個に増えたため。`results/test/features.csv` はまだ12個）

## レイアウト解析（2段のオペレータ、2026-12-02）

[layout.py](layout.py)。`tesseract:up2` の段落・行と、画像の罫線から、ブロック（[pipeline.py](pipeline.py) の `Block`）を読み順で作る。ルールだけで、学習はしない。
受け渡しの全体は [DESIGN.md](DESIGN.md)。

```bash
python -m operator_ai.layout 画像.png --draw out.png   # 1枚を解析して、ブロックを画像に描く
python -m operator_ai.layout --eval val                 # val を採点（up2 の結果は score_all の保存を使うので、数十秒）
python -m pytest operator_ai/tests/test_layout.py
```

- up2 の段落はそのまま文字のブロックにする。罫線から表・図・枠付きのコードの範囲を見つけ、その中の行を吸い込む
  - 枠＋中に線＋中に文字 → 表、中に何も無い枠 → 図、枠＋中に文字（線なし）→ コード、左右の端がそろった横線2本以上＋間に文字 → 表
- 線の長さの下限は、ページの大きさと文字の行の高さの両方から決める（小さい画像で漢字の画を線と間違えないように）
- 二値化はまわりの明るさと比べる（ビューアの暗い背景があると、ページ全体のしきい値では薄い罫線が消えるため）
- `route` はここでは仮（text / table / figure / code）。数式と枠の無いコードを見分けるのは ② オペレータ（これから）

val（854枚）での結果（[results/val/analysis/layout.md](results/val/analysis/layout.md)）：

| | f1 | miou | order_acc | 表（種類まで当たった割合 / 適合率） | 図（同じ） |
|---|---|---|---|---|---|
| up2 の段落そのまま | 0.565 | 0.815 | 0.987 | — | 0% |
| レイアウト解析 | **0.641** | 0.832 | 0.975 | **83% / 0.92** | **96% / 1.00** |

- 罫線の無い表（`lcc` で `\hline` なし）は見つけられない。表のうち見つけられないものの多くはこれ
- 枠付きのコードは見つかるが（適合率 0.94）、コード全体の 15% だけ。枠の無いコード・数式・箇条書きの切り方は up2 のまま
- ルールは val を見ながら決めた。test ではまだ測っていない（ルール版ができるまで見ない決めごと）

### ② オペレータの振り分け（[route.py](route.py)）

レイアウト解析の `route="text"` のブロックを、text / code / math / table に分け直し、up2 が細かく割ったコード・数式をまとめる。

```bash
python -m operator_ai.route 画像.png --draw out.png   # 1枚をレイアウト解析して振り分け、ブロックを画像に描く
python -m operator_ai.route --eval val                 # レイアウト解析だけと比べる
python -m pytest operator_ai/tests/test_route.py
```

- **数式**：段の左端から字下げされ、同じ高さにほかのブロックが無い（別行立て）＋ 日本語が少なく記号が多いか、OCR の自信度が低い。キャプション（「表1」）と数字だけのものは除く。別行立てに見えなくても、日本語が少なく、記号が3割以上で自信度が低いもの（数式を読み違えた文字の並び）は数式にする（コードらしい行は先にコードにする）
- **段落に混ざった数式**：up2 が段落の中に読んだ行のうち、段落の左右の端から離れていて数式らしい行を切り出し、段落を「上・数式・下」に分ける
- **コード**：別行立てでなく、日本語が少なく、行の半分以上がコードらしい書き方（`return`・`if`・`;`・`{` など）。記号の多い行は OCR の自信度が 0.3 くらいになるので、自信度は見ない
- **罫線の無い表（数字）**：空白で区切られた数字が2つ以上並ぶ行が2行以上で、行の半分以上（「X={72,0}」のような数式の中の数字は数えない）
- **罫線の無い表（キャプションの下）**：「表N」のキャプションのすぐ下の墨の行を、1行目（見出し）の左右の端からはみ出さず、行の間が詰まっている間だけ取り、2列以上に分かれる行が2行以上あれば表にする。セルに文章が入った表・段落に混ざった表を拾う。中の行はまわりのブロックから抜き出す。罫線から見つけた表が見出しの行だけ（3行分以下）なら、墨で見つけた行まで広げる
- **まとめる**：近くにある code 同士・math 同士を1つにする（数式は横に並んだ切れ端も）。まとめた範囲の中の文字のブロック（OCR が読み違えたコードの行など）も吸い込む
- **OCR が読まなかった数式**：どのブロックにも入っていない墨のかたまりで、別行立てのものを、文字の無い数式のブロックにする。数式の箱も、まわりの読まれなかった墨まで広げる（2行目・分数の上下など）。小さなかたまり（ページ番号など）は拾わない。墨を探す前に長い直線（ページの幅・高さの2割以上）を消す（ページの縁とつながって大きなかたまりになるのを防ぐ）

val（854枚）での結果（[results/val/analysis/route.md](results/val/analysis/route.md)）：

| | f1 | 数式（再現率 / 適合率） | コード | 表 | 図 |
|---|---|---|---|---|---|
| up2 の段落そのまま | 0.565 | — | — | — | — |
| レイアウト解析だけ | 0.641 | 0 / — | 0.15 / 0.94 | 0.83 / 0.92 | 0.96 / 1.00 |
| 振り分け・まとめた後（最初） | 0.719 | 0.65 / 0.81 | 0.82 / 0.81 | 0.90 / 0.87 | 0.96 / 1.00 |
| 振り分け・まとめた後（数式を足したもの） | 0.722 | 0.72 / 0.77 | 0.82 / 0.80 | 0.90 / 0.87 | 0.96 / 1.00 |
| 振り分け・まとめた後（表を足したもの） | **0.724** | **0.73 / 0.77** | 0.82 / 0.81 | **0.92 / 0.92** | 0.96 / 1.00 |

（再現率・適合率は、正解の箱と対応し（IoU 0.5 以上）、route がラベルと同じものの割合）

- ページ番号は読まない（up2 も読まず、ここでも拾わない）。エディタには要らないので、このままにする
- 罫線の無い表の取りこぼしの残り（236 個のうち約 20 個）は、キャプションを OCR が読めなかったもの（暗い画面・2段組）と、2つの表が入り組んだものが多い。キャプションの無い罫線の無い表は、数字の表のほかは拾えない
- キャプションから探すのは「表がキャプションの下にある」ことを前提にしている（val では 236 個のうち 227 個がそう）。本物のレポートで確かめる
- 数式の取りこぼしの残り（val で 694 個のうち約 200 個）：OCR が数式の一部だけを読んで箱が小さい・大きい、段落と同じ行に読まれた、OCR が何も読まず、文字のブロックが少ないページで段の幅を狭く見積もって別行立てと判定できない、など
- OCR が読まなかった墨のかたまりを、別行立ての判定をゆるめて数式にすると、拾う数式はほとんど増えず（＋14個）、OCR が読み落とした見出し・箇条書き・本文（約 250 個）を数式にしてしまう。なので、ゆるめていない。読み落とした文字は ① が選んだ OCR の行で拾う（`assemble.py`）

### ラベル付きIRを書く（[assemble.py](assemble.py)）

振り分けたブロック（`Plan`）から、各モデルを呼んでラベル付きIRを書く。書き方は [DESIGN.md](DESIGN.md) の「オペレータが返すもの」「返ってきたものを IR に書く決めごと」のとおり。

```bash
python -m operator_ai.assemble 画像.png --out 画像.ir.json   # 1枚をラベル付きIRにする（OCR の設定は ① が選ぶ。--ocr tesseract:invert で決め打ちもできる）
python -m operator_ai.assemble --eval val                     # 保存した OCR の結果で採点する（up2 のままと ① が選んだ OCR を比べる）
python -m operator_ai.assemble --eval val --table paddle      # 表のモデルをつないで、表の中身を採点する（CPU で約10分）
python -m pytest operator_ai/tests/test_assemble.py
```

**入口は `predict(画像のパス, table="paddle", ocr=None, text="chihiro") -> IRDocument`**（評価の登録簿 `evaluation/models.json` の `entry` に書く形。`image_ai.pipeline:predict` と同じ）。
重いモデルは最初の1回だけ読み込み、2回目からは使い回す（`load_models`）。文字のモデルは既定で chihiro の text_model（`operator_ai/text_model/`。PR #83 で移る前の `ai/text_model/` でも読む。`text="none"` で呼ばない）。表のモデルは既定で [paddle_table](../paddle_table/README.md)（`pip install -r paddle_table/requirements.txt` が要る）。
PaddleOCR が入っていないときも止まらず、表は箱だけ書き、理由を `params["errors"]` に残す。`table="none"` で表のモデルを呼ばない。

- 流れ：① オペレータ（`train.py` の保存したモデル）で OCR の設定を選ぶ → up2 でレイアウト解析・振り分け → **文字だけ ① が選んだ OCR の行に入れ替える**（`layout.attach_lines`）→ 各モデルを呼んで IR を書く。振り分けを up2 の行で決めるのは、しきい値を up2 で決めたため
- ① の OCR の行は、行の真ん中が入るブロックに入れる。どのブロックにも入らない行（up2 が読まなかった文字）は、近いものどうし段落にまとめ、真上のブロックの後に入れる
- モデルは `Models(read_text=…, read_table=…, read_math=…)` で渡す。渡さなかったモデルのブロックは「モデルを呼ばなかったとき」の書き方（OCR の文字のまま・表は箱だけ・数式は `tex` なし）にするので、モデルが揃う前でも IR は作れる
- モデルの中の例外はページを止めず、`params["errors"]` に残す
- 太字の結果（`TextResult.bold`）は、OCR の行と上下の重なりで対応させて `bold`・`runs` にする

モデルを呼ばない今の状態の val（854枚）での結果（[results/val/analysis/assemble.md](results/val/analysis/assemble.md)。① のモデルは train ＋ train2 で学習したもので、val は学習に使っていない）：

| | f1 | ページ全体の CER |
|---|---|---|
| OCR は up2 のまま | 0.724 | 0.153 |
| ① が選んだ OCR の行に入れ替え | **0.729** | **0.147** |

- ① は 854 枚のうち 289 枚で up2 以外を選んだ（EasyOCR up2_lowtext 141 枚など）。IR の決めごとに合わない要素は 0
- ラベルで見ると、code f1 0.82・math 0.75・table 0.92・figure 0.98。見出し・段落などのラベルは、文字のモデル（chihiro）が入ると付く（2026-12-03 に `predict` につないだ。下）

文字のモデルをつないだ `predict` を、1枚ずつ動かして時間を測った（2026-12-03、Mac の CPU。PR #83 の text_model で）。val の採点はまだしていない：

| 画像 | ① が選んだ OCR | 時間 | 出てきたラベル |
|---|---|---|---|
| 本物のスクショ（ocr/sample の eng 2枚） | `tesseract:up2` | 約13秒 | PREFACE・LETTER FROM WENDELL PHILLIPS, ESQ. を heading、ほかは paragraph |
| val `doc_000000_p1_v0`（表1つ） | `easyocr:up2_lowtext` | 約180秒（2回目からは約80〜90秒） | paragraph 10・math 2・table 1 |

- 時間の内訳（val の1枚）：① 0.1秒、up2 3〜4秒、**EasyOCR（CPU）60〜90秒**、文字のモデル 0.1秒、表のモデル 8秒（1つ）。モデルの読み込みは最初の1回だけ約20秒
- 遅いのは ① が EasyOCR を選んだページ（val では 854枚のうち 141枚）だけ。Tesseract を選んだページは十数秒で終わる
- （数式を足す前に測ったもの）どのブロックにも入らない行を1行ずつのブロックにしたときは、ページ全体の CER 0.145 だが f1 0.711（細切れの箱が増える）。段落にまとめると f1 は 0.724 に上がるが、CER は 0.149 になる。ページ全体の CER は、ブロックの中の行の位置を高さで等分して決める（`score_all.split_lines`）ので、大きさの違う行（見出しと本文）が1つのブロックに入ると、行を別の正解のブロックに数えてしまうことがある

表のモデル（paddle_table）をつないだときの、val の表の中身（`--eval val --table paddle`、2026-12-03、[results/val/analysis/assemble_table.md](results/val/analysis/assemble_table.md)）：

| 正解の表 | 表と振り分けた数 | 対応した数 | 中身が入った割合 | 行の数が合う割合（折り返しの無い表） | 表の文字の CER | 1つあたりの時間 | モデルのエラー |
|---|---|---|---|---|---|---|---|
| 236 | 237 | 217 | 1.000 | 0.916（179個） | 0.122 | 1.8 秒（CPU） | 1 |

- 対応した表は全部に中身（`cells`）が入った。モデルの中で例外が出たのは1つで、そのページも止まらずに読めた（表は箱だけ）

- image_dataset の正解の表には `cells` が無く、`text`（セルを空白・行を改行でつないだもの）だけなので、表の文字の CER（空白・改行は無視）で比べる
- 行の数は、折り返しの無い表（正解の text のどの行も同じ数の語に分かれる表）だけで比べる。正解の text は見た目の行で区切るため、セルの中で折り返した表では、正しく1行にまとめても合わない
- 本物の表の画像（10枚、`~/Documents/project experiment/sample/jptable`。他人の資料なのでリポジトリには入れない）でも動かした。表の行が多く罫線のはっきりした表（18〜28行）は行・列とも読めた。一方、**行の間に横線が無い表で、全部の行が1つのセルにまとまってしまうもの**（10枚中2〜3枚）と、**1つの表がレイアウト解析で縦に分かれて、1列の表がいくつもできるもの**（2枚）があった。本物のスクショでの調整（土曜）で直す

## 進め方

いきなり学習させず、次の順に進める。各段階で動くものができるので、途中で止まっても結果を出せる。

| # | やること | できあがるもの |
|---|---|---|
| 1 | `image_dataset` の画像を、全部の設定で読んで採点する。OCRの結果は保存して使い回す | 採点表（CSV。1行 = 画像1枚 × 設定1つ。画像名・設定名・CER・f1・秒数） |
| 2 | 基準の2つの数字を出す | **単独ベスト**（全画像を同じ設定で読んだときの一番良い設定）と、**オラクル**（画像ごとに一番良い設定を選べたときの点数＝上限） |
| 3 | 採点表に画像の `params`（ダークモード・dpi・縮小・JPEG品質・切り出し・言語・段組み）を付けて、条件ごとにどの設定が勝つかを調べる | 勝ち負けの表、CER が悪い画像の一覧と原因のメモ |
| 4 | 3 の結果を if 文にする（例：画面が暗い → invert、文字が小さい → up2、それ以外 → 単独ベスト） | ルール版オペレータ |
| 5 | 画像の特徴量から、各設定の CER を予想するモデルを学習し、予想が一番小さい設定を選ぶ。最初は決定木・ランダムフォレスト（scikit-learn） | 学習版オペレータ |
| 6 | 学習に使っていない画像で、単独ベスト・ルール版・学習版・オラクルを比べる | 評価の表 |

2 で単独ベストとオラクルの差が小さければ、振り分けで伸ばせる余地は小さい。その場合は先に候補の設定を増やす（`invert` ＋ `up2` のような組み合わせ）。

## 担当

| 担当 | 範囲 | 状態 |
|---|---|---|
| natsuko | オペレータAI全体のまとめ役。`image_dataset`（学習データ）、採点表・分析（進め方 1〜3）、学習版（5）、評価（6） | `image_dataset`・採点表（1）・分析と原因のメモ（2〜3）・特徴量・評価ツールは済み。最終テスト用の画像（test、seed 2）の作成と採点も済み（`results/test/`、ルールができるまで見ない）。学習版（5）は1つ目ができた（`train.py`、上の「学習版を作る」） |
| chihiro | ルールベース。構造化器 `image_rule_based`（済み）と、ルール版オペレータ（進め方 4） | 4 はこれから。始め方は上の「ルール版を作る」 |

- 進め方 3 の分析結果は、4（ルール版）の根拠にも、5（学習版）の材料にもなる。3 を先に共有すれば、ルール版と学習版の作業がかぶらない
- 他の人のフォルダ（`tesseract_ocr/`・`easyocr_ocr/`・`image_rule_based/`・`evaluation/`）のコードは書き換えない。このフォルダから呼ぶだけにする

## フォルダ構成

[ai/README.md](../README.md) の「新しいモデルを作るときの構成」に合わせる。

```
ai/operator_ai/
  README.md      # これ
  __init__.py
  score_all.py   # 進め方 1：全部の設定で読んで採点表を作る（済み）
  features.py    # 画像の特徴量を測る（済み）
  evaluate.py    # オペレータを採点表だけで評価する（済み。進め方 4〜6 で使う）
  rule_example.py  # ルール版の見本（済み）
  review.py      # CER が悪い画像を目で確かめるページ（済み）
  analyze.py     # 進め方 2・3：単独ベスト・オラクル、条件ごとの勝ち負けの表（済み）
  rules.py       # 進め方 4：ルール版
  train.py       # 進め方 5：学習版（1つ目。ランダムフォレスト・決定木）
  experiments.py # 進め方 5：学習版の精度を上げる実験（実験1〜4。結果は results/val/analysis/experiments/）
  server/        # IS計算サーバで EasyOCR を GPU で読む（setup.sh・score_easyocr.sbatch）
  predict.py     # 推論の入口。画像 → 設定を選ぶ → OCR → IR
  pipeline.py    # 2段のオペレータの入出力の形（Plan・Block。案）
  layout.py      # レイアウト解析（ルール。up2 の段落・行 ＋ 罫線 → ブロック）
  route.py       # ② オペレータの振り分け（ルール。text / code / math / table に分け、切れ端をまとめる）
  assemble.py    # ② オペレータの最後。振り分けたブロックから各モデルを呼んでラベル付きIRを書く
  DESIGN.md      # オペレータが返すもの・モデルとの受け渡し（案）
  table_math.py  # 表のモデル・数式のモデル（ikumi）を Models に渡せる形にしたもの
  bold_detector/ # 太字のモデル（chihiro。学習しない。文字のモデルの中で呼ぶ）
  data/          # 採点表・OCRの結果・学習済みモデル（.gitignore）
  results/       # チームで共有する採点表・特徴量・分析（git に入れる）。test/ はルールができるまで見ない
  tests/
```

## 決めごと

- **params は分析だけに使う。** `image_dataset` の正解には崩し方（ダークモードか、など）が書いてあるが、本物のスクショには無い。振り分けには、画像から計算した特徴量だけを使う（そうしないと点数が実力より高く出る）
- **学習用と評価用は文書ごとに分ける。** `image_dataset.build` の `--seed` を変えて別々に作る（例：学習 seed 0、検証 seed 1、最終テスト seed 2）。同じ文書の別ページ・別の崩し方が両方に入らないようにする
- **「一番の設定」を当てる問題にしない。** 上位の設定がほぼ同点の画像が多いので、各設定の CER を予想して一番小さいものを選ぶ
- **本物のスクショでも確かめる。** 最終テストに `ocr/sample/` の正解付き画像を入れる。本物で負けたら、その特徴を `image_dataset` の崩し方に足す
- **振り分けの単位はページごとから始める。** 表の部分だけ別の設定、のような領域ごとの振り分けは、ページごとで結果が出てから

## 評価

学習に使っていない画像で、次の表を埋める。

| 方法 | CER（小さいほど良い） | f1（大きいほど良い） | 差の埋まり具合 |
|---|---|---|---|
| 単独ベスト | | | 0% |
| ルール版 | | | |
| 学習版 | | | |
| オラクル（上限） | | | 100% |

差の埋まり具合 ＝（単独ベストの CER − オペレータの CER）÷（単独ベストの CER − オラクルの CER）

**評価項目は CER と f1 の2つ**（2026-11-21、natsuko と chihiro で決定）。どの方法も2つを並べて出す。速さは評価項目に入れない。

| 項目 | 列 | 見るもの |
|---|---|---|
| CER | `cer_page` | 文字の読み取りの良さ（取りこぼし・余計な文字も誤り）。小さいほど良い |
| f1 | `f1` | 段落の切り方（ブロックの検出。チームの評価と同じ値）。大きいほど良い。後ろの構造化器はブロックを分け直さないので、OCR の設定で決まる |

- 単独ベスト・オラクル・差の埋まり具合は CER で決める。CER で同点なら f1 が高いほうを選ぶ。f1 はそのとき一緒に出す
- 2つは食い違うことがある。val では、EasyOCR（`up2_lowtext`）は CER で負けるが f1 は高い（0.59 と 0.57）
- CER だけで選ぶと f1 が下がる。val のオラクル（CER が一番の設定を選ぶ）は、CER 0.081 と単独ベストの 0.119 より良いが、f1 は 0.47 と単独ベストの 0.57 より悪い。CER で勝ちやすい `psm6`・`psm11` は段落をうまく切れない（f1 0.16・0.15）ため
- 読み順（`order_acc`）は、Tesseract が 0.96〜1.00、EasyOCR が約 0.95。`psm6` は段落をほとんど切らない（recall 0.11）ので、読み順はほぼ崩れない（0.999）
- 値は「足してから割る」で、チームの評価と同じ計算（画像ごとの値の平均ではない）
- ダークモード／通常、日本語／英語、文字の大小、のような切り口ごとにも出す
- 採点は [evaluation/metrics.py](../evaluation/metrics.py) と同じ物差しを使う。評価項目の2つのほかに、参考として PDF 側と同じ `precision`・`recall`・`miou`・`order_acc`（読み順）・`cer` も並べて出す（何枚かをまとめるときは、チームと同じく `Counts` を足してから `summarize` で割る）
- PDF 側の指標のうち、`label_acc`・`level_acc`・`deco_f1`・表・数式・コードの指標は出さない。ラベルや装飾は OCR の後ろの構造化器が付けるので、OCR の設定を選ぶオペレータでは変わらないため

## 未決事項

- CER と f1 の重み：CER が良くなる代わりに、f1 がどこまで悪くなってよいか（例：f1 は単独ベストより下げない）
  - natsuko の仮の案（2026-11-30）：「f1 を単独ベストより下げない中で CER を良くする」。学習版の重みは w = 0.94（train ＋ train2 で選んだ。最初は val で 0.92）。上の「CER と f1 の重み（仮）」。chihiro と相談して決める
  - 決め方の案（検討中）：val でいろいろな重みを試して（`evaluate --weights`）、test を開く前にメインの重みを1つ決めて書いておく。最終報告ではほかの重みの結果も並べる
  - 決めた重みは、ルール版・学習版の両方の評価に同じものを使う（案）
- 目標の数字（例：ルール版で単独ベストを上回る、学習版で差の半分以上を埋める）

## 変更の記録

README・評価の決めごとを変えたら、ここに足す（新しいものが上）。

| 日付 | 変更 | 決めた人 |
|---|---|---|
| 2026-12-04 | `route.py` で、すぐ下の行で直していなかった数式のページの表・コードを直した。① 罫線の無い表の行は、数字の半分以上が2桁以上か小数・% のものだけにする（「01」「0001」のような0で始まる整数は、行列の 0・1 を OCR がつなげて読んだものとみなし2桁と数えない）、② 逆に、数字が2つ以上並ぶ行が2行以上あり、その数字の半分より多くが1桁の整数で、日本語の少ないブロックは数式にする（行列の成分・分数の並び）、③ 中身の短い {…}（集合の {x_k} など。シェルの ${…} は除く）はコードの { } として数えない。val（854枚）は表・図・コード・数式の recall / precision が小数2桁まで変わらない。本物のスクショ 99 枚（jpvertical を除く）は、表 26 → 24、コード 81 → 79、数式 149 → 150、図 14 のままで、数式のページの表・コードは 0 になった。変わったのは 3 枚で、どれも直したい方向 | natsuko |
| 2026-12-04 | `route.py`（② 振り分け）を本物のスクショで見つけた間違いに合わせて直した。① 罫線の無い表の行は、数字のうち1つは2桁以上か小数・% のものだけ数える（1桁の整数だけの行「1 2 3」「2 2 2」は、分数の分子・分母や積分の上下の端を OCR が1行に読んだものとみなす）、② 問題の番号（「(1)」「(6)」）で始まる行はコードらしい行に数えない（OCR が「=」を「==」「!=」と読み違えてコードになっていた）、③ OCR が読まなかった墨のかたまりが図に重なるか図から1行分以内にあるときは数式にしない（グラフの目盛りの数字）。val（854枚）は表・図・コード・数式の recall / precision が小数2桁まで変わらない（表 0.92 / 0.92、図 0.96 / 1.00、コード 0.82 / 0.81、数式 0.73 / 0.77）。本物のスクショ 99 枚（jpvertical を除く）は、表 32 → 26（数式のページの表 8 → 2）、コード 83 → 81、数式 153 → 149（図のまわり 4 → 0）、図 14 のまま。変わったのは 4 枚で、どれも直したい方向。数式のページの残りのコード 2 個（集合の { } を読んだ行）と、数式のページに残った表 2 個（行列・2桁の分母が並ぶ分数の数列）は今回は直していない | natsuko |
| 2026-12-04 | `layout.py`（レイアウト解析）を本物のスクショで見つけた間違いに合わせて直した。① 左右の端がそろった分数の線どうしを横線だけの表にしない（線の端のすぐ外まで文字が続くなら切る）、② 上下の罫線で挟んだコード（frame=lines。行番号付き・いくつも並ぶもの）を表ではなくコードにする（罫線の中だけ、OCaml・Java の書き方も見る）、③ 白い地に貼った黒い四角（ターミナルの画像）を図にする、④ 灰色の地・色の付いたグラフを図にする、⑤ 1〜2行ぶんの高さで中身が数式の小さな格子を表にしない。本物のスクショ 99枚（縦書き 20枚を除く。コード 38・英語 20・数式 25・日本語の横書き 6・表 10）で、表 90 → 32（表の画像 10枚の 18個はそのまま）、図 1 → 14、コード 52 → 83。val（854枚）では表・図・コード・数式の当たり具合は直す前と同じ（表 0.92 / 0.92、図 0.96 / 1.00）。変わったのは2ページだけで、1つは下線をつないだ偽物の表が消えたもの、1つは隣の段の本文と重なった表を落としたもの。test はまだ見ていない。直す前と後の数は、レイアウト解析と振り分けの後（モデルは呼ばない）のブロックの数 | natsuko（Claude が夜に実施。朝に確認） |
| 2026-12-03 | DESIGN.md の全体の図を書き直した（中身は変えていない）。text・code・table・math・figure を見分けるのは ② オペレータで、文字のモデルは code かどうかを判定し直さず、`code=True` のブロックは字下げを戻すだけ、太字のモデルは `code=False` のブロックにだけ文字のモデルの中で呼ぶ、と分かるようにした | natsuko |
| 2026-12-03 | `assemble.py` の入口 `predict` に文字のモデル（chihiro の text_model）をつないだ（`text="chihiro"` が既定、`--text none` で呼ばない）。`operator_ai.text_model`（PR #83 の場所）を先に探し、無ければ `text_model` を読む。読み込めないときは呼ばず、理由を `params["errors"]` に残す（ページは止めない）。表の中身の採点（`--eval --table`）では文字のモデルを呼ばない。本物のスクショで見出しが付くこと、1枚の時間（Tesseract のページ約13秒、EasyOCR のページ約80〜180秒）を確かめた。val の採点はまだ | natsuko |
| 2026-12-03 | `assemble.py` に表のモデル（paddle_table）をつなぎ、入口 `predict(画像, table="paddle", ocr=None)` を足した（評価の登録簿・エディタから呼ぶ形）。モデルは `load_models` が1回だけ読み込み、読み込めないときは呼ばずに理由を `params["errors"]` に残す。表の中身の採点 `--eval val --table paddle` を足した。val で表の文字の CER 0.122、折り返しの無い表の行の数 0.916。DESIGN.md の表・数式のモデルを natsuko の PaddleOCR 版に書き換えた（数式は作っている途中）。ikumi の `table_math.py`（#77）はオペレータからは呼ばないと DESIGN.md に書いた（どうするかは ikumi と相談する）。`evaluation/models.json` への登録はまだ（natsuko のファイルではないので頼む） | natsuko |
| 2026-12-02 | `route.py` で罫線の無い表を足した。「表N」のキャプションのすぐ下の墨の行から、2列以上に分かれる行が続くところを表にする（セルに文章が入った表・段落に混ざった表）。罫線から見つけた表が見出しの行だけなら、墨で見つけた行まで広げる。数字の表は空白で区切られた数字だけ数える（数式を表にしない）。val で表の再現率 / 適合率 0.90 / 0.87 → 0.92 / 0.92、f1 0.727 → 0.729（① の OCR の行に入れ替えたもの）。test はまだ見ていない | natsuko |
| 2026-12-02 | `route.py` で取りこぼしていた数式を足した。別行立てでなくても読み違えた文字の並び（日本語が少なく記号が3割以上・自信度が低い）は数式にする。段落に混ざった数式の行を切り出す。読まなかった墨を探す前に長い直線（ページの縁）を消す。val で数式の再現率 / 適合率 0.65 / 0.81 → 0.72 / 0.77、f1 0.724 → 0.727（① の OCR の行に入れ替えたもの）。test はまだ見ていない | natsuko |
| 2026-12-02 | `assemble.py` に ① オペレータをつないだ。OCR の設定は ① が選び、レイアウト解析・振り分けは up2 のまま、文字だけ ① が選んだ OCR の行に入れ替える。どのブロックにも入らない行は段落にまとめて読み順に入れる（`attach_lines` を変えた。墨から見つけた数式のブロックを消してしまう誤りも直した）。val で f1 0.719 → 0.724、ページ全体の CER 0.154 → 0.149。test はまだ見ていない | natsuko |
| 2026-12-02 | ラベル付きIRを書く `assemble.py` を追加（DESIGN.md の書き方をコードにした）。渡したモデルだけ呼び、無いモデルのブロックは「呼ばなかったとき」の書き方にする。IR に `structurer="operator"` も付ける。表のモデルは `read_table(切り抜き, bbox) -> Element` の形に包んで渡す（案。ikumi とは未合意）。文字のモデルの `TextBlock`・`TextResult` を pipeline.py に置いた（DESIGN.md の案のまま） | natsuko |
| 2026-12-02 | 文字のモデルと太字のモデルの呼ぶ順を変えた（chihiro の提案）。太字のモデル（`judge`）はオペレータではなく**文字のモデルの中で先に呼び**、見出しの判定に太字を使う。結果は `TextResult.bold`（`BoxResult | None`）で返し、オペレータはそれで `bold`・`runs` を書く（書き方は変えない）。本文の箱はラベルを使わず「行の高さが ±15%・2 行以上」で文字のモデルが選ぶ。`Block.is_body`・`MIN_BODY_BOXES`・`BODY_HEIGHT_TOLERANCE` は pipeline.py から消した。数字（±15%・2 行・3 つ）は本物のスクショで確かめて決める | natsuko・chihiro |
| 2026-12-02 | ② オペレータの振り分け（ルール）`route.py` を追加。数式・コード・数字の並ぶ表を見分け、切れ端をまとめ、OCR が読まなかった数式を墨から足す。val で f1 0.641 → 0.719、数式 65%・コード 82%・表 90% を route まで当てる。test はまだ見ていない | natsuko |
| 2026-12-02 | レイアウト解析（ルール）`layout.py` を追加。up2 の段落に、罫線から見つけた表・図・枠付きコードを足す。val で f1 0.565 → 0.641、表は 83%・図は 96% を種類まで当てる。test はまだ見ていない | natsuko |
| 2026-12-02 | DESIGN.md・pipeline.py・README で使っていた「係」を「モデル」に揃えた（chihiro の資料の「太字のモデル」に合わせる） | natsuko |
| 2026-12-02 | [DESIGN.md](DESIGN.md) に、太字のほかのモデル（文字・表・数式・図）への渡すもの・返すもの、全部のモデルに共通の決めごと、呼ぶ順、失敗したときに IR に書くものを足した。文字のモデル・数式のモデルの呼び方は叩き台。図はモデルを呼ばず、今ある `common/figures.py` で切り抜く。**chihiro・ikumi とはまだ合意していない** | natsuko（案） |
| 2026-12-02 | オペレータを2段（① ページ単位・② ブロック単位）にする案と、オペレータが返すもの（ラベル付きIR）・モデルとの受け渡しの案を [DESIGN.md](DESIGN.md)・[pipeline.py](pipeline.py) に書いた。太字のモデルとの受け渡しは chihiro の bold_detector の設計に合わせた（IR の `bold`・`runs` を書くのはオペレータ）。`runs` は行を上下の重なりで対応させる・`bold: false` は書かない・本文の箱が3つ未満なら呼ばない、は natsuko の案。**chihiro・ikumi とはまだ合意していない** | natsuko（案） |
| 2026-12-02 | 実験7。train3（seed 4、4000文書）を作って採点した。train ＋ train2 ＋ train3（8000文書）で学習しても、val の差の埋まり具合は 39〜41% で、train ＋ train2 と変わらなかった。`train.py` と保存したモデル（train ＋ train2 で学習）は変えていない。**重みの決め方は仮のまま（chihiro とはまだ相談していない）** | natsuko |
| 2026-12-01 | 実験5・6。train2（seed 3、2000文書）を作って採点した。`train.py` を ExtraTrees・w = 0.94 に変え、`--scores`・`--features` をいくつか並べられるようにした。train ＋ train2 で学習して val で `cer_page` 0.1041・f1 0.573（差の埋まり具合 40%）。**重みの決め方は仮のまま（chihiro とはまだ相談していない）** | natsuko |
| 2026-11-30 | 学習版の精度を上げる実験1〜4（`experiments.py`）。`train.py` を、up2 との差を予想・特徴量20個・`max_features="sqrt"`・w = 0.9 に変えた。train（5585枚）で学習するのを本命にした。val で `cer_page` 0.1078・f1 0.583（差の埋まり具合 30%）。**重みの決め方は仮のまま（chihiro とはまだ相談していない）** | natsuko |
| 2026-11-30 | 特徴量を8個足した（`features.py`、12 → 20個）。val・train は測り直した。test はまだ | natsuko |
| 2026-11-30 | train（seed 0）を全部採点した（Tesseract は手元、EasyOCR は IS計算サーバの GPU）。`score_all` に `--shard`・`--gpu`・`--retry-crashed`、`server/` を追加 | natsuko |
| 2026-11-30 | CER と f1 の重みの**仮の案**を書いた（「f1 を単独ベストより下げない中で CER を良くする」、学習版は w = 0.92）。`train --sweep` を追加。**chihiro とはまだ相談していない** | natsuko（案） |
| 2026-11-30 | 学習版（進め方5）の1つ目 `train.py` を追加（ランダムフォレスト・決定木、文書ごとの交差検証）。CER の重み w の既定 1.0 は仮で、重みはまだ決めていない | natsuko |
| 2026-11-22 | `evaluate.py` に `--weights`（CER と f1 の重みをいくつか試して比べる）を追加。重みはまだ決めていない | natsuko |
| 2026-11-22 | test（seed 2）の採点表・特徴量を `results/test/` に入れた。**ルール版ができるまで見ない**（注意書きを「最終テスト（test）」に追加） | natsuko |
| 2026-11-21 | 評価項目を **CER（`cer_page`）と f1 の2つ**に決定。速さ（`sec_per_page`）は評価項目から外す（採点表には記録として残す）。CER で同点のときは、速いほうではなく f1 が高いほうを選ぶ | natsuko・chihiro |
| 2026-11-21 | 進め方4（ルール版オペレータ）の担当を chihiro に決定 | natsuko・chihiro |
| 2026-11-21 | 採点表に読み順（`order_acc`）とチームの評価の分子・分母を追加。何枚かをまとめた値は、チームと同じく「足してから割る」で出す | natsuko |
| 2026-11-21 | 進め方1〜3（採点表・分析・原因のメモ）を val 全部（854枚）で完了。特徴量・評価ツール・ルールの見本を追加 | natsuko |

## 関連

| | |
|---|---|
| [image_dataset](../image_dataset/README.md) | 学習データ（画像＋正解のラベル付きIR）の自動生成 |
| [tesseract_ocr](../tesseract_ocr/README.md) / [easyocr_ocr](../easyocr_ocr/README.md) | 振り分け先の OCR とプリセット |
| [image_common/preprocess.py](../image_common/preprocess.py) | 前処理の部品（Tesseract と EasyOCR で共有） |
| [image_rule_based](../image_rule_based/README.md) | OCR の後ろにつながる構造化器 |
| [evaluation](../evaluation/README.md) | 採点の物差し（metrics.py） |
