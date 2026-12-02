# ラベル付きIRを書いた後（assemble.py、モデルは呼ばない）の val での結果（2026-12-02）

`python -m operator_ai.assemble --eval val` の出力。OCR は score_all の保存を使った。モデル（文字・表・数式）はまだ無いので、全部「モデルを呼ばなかったとき」の書き方（DESIGN.md の表）。
① オペレータは `operator_ai/data/models/train.joblib`（train ＋ train2 で学習。val は学習に使っていない）。レイアウト解析と振り分けは up2 で行い、文字だけ ① が選んだ OCR の行に入れ替える。

val（854枚）

| | precision | recall | f1 | miou | order_acc | cer | label_acc | ページ全体の CER |
|---|---|---|---|---|---|---|---|---|
| OCR は up2 のまま | 0.730 | 0.714 | 0.722 | 0.839 | 0.976 | 0.120 | 0.954 | 0.153 |
| ① が選んだ OCR の行に入れ替え | 0.724 | 0.730 | 0.727 | 0.835 | 0.973 | 0.126 | 0.955 | 0.147 |

① が選んだ設定（枚数）: tesseract:up2 565、easyocr:up2_lowtext 141、tesseract:invert 65、tesseract:psm6 40、tesseract:base 39、easyocr:up2 4

IR の決めごとに合わない要素: 0

ラベルごと（① が選んだ OCR の行に入れ替えたもの）

| label | 正解の数 | 予測の数 | 見つけた割合 | recall | precision | f1 |
|---|---|---|---|---|---|---|
| code | 519 | 528 | 0.85 | 0.82 | 0.81 | 0.82 |
| figure | 254 | 243 | 0.98 | 0.96 | 1.00 | 0.98 |
| math | 694 | 647 | 0.82 | 0.72 | 0.77 | 0.74 |
| table | 236 | 244 | 0.91 | 0.90 | 0.87 | 0.89 |
