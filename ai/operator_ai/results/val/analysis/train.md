# 学習版オペレータ（画像 850 枚・文書 300 個、`operator_ai/results/val/scores.csv`）

モデル: forest（深さ 制限なし）、CER の重み w = 0.92、文書ごとに 5 分割の交差検証。

| 方法 | cer_page | f1 | 差の埋まり具合 | 参考 precision | 参考 recall | 参考 miou | 参考 order_acc | 参考 cer | 選んだ設定 |
|---|---|---|---|---|---|---|---|---|---|
| 単独ベスト（tesseract:up2） | 0.1191 | 0.5652 | 0% | 0.5322 | 0.6025 | 0.8152 | 0.9872 | 0.1173 | tesseract:up2 850 |
| 学習版（forest、交差検証） | 0.1182 | 0.5716 | 2% | 0.5346 | 0.614 | 0.7955 | 0.9746 | 0.1285 | tesseract:up2 587、easyocr:up2_lowtext 126、tesseract:invert 81、tesseract:base 39、easyocr:up2 14、tesseract:psm11 2、tesseract:psm6 1 |
| オラクル（上限） | 0.0813 | 0.4679 | 100% | 0.4503 | 0.4871 | 0.7897 | 0.9789 | 0.1224 | tesseract:up2 367、tesseract:psm6 250、tesseract:base 91、tesseract:psm11 62、easyocr:up2_lowtext 32、easyocr:up2 15、tesseract:invert 14、easyocr:lowtext 13、easyocr:base 5、easyocr:invert 1 |

差の埋まり具合 ＝（単独ベスト − オペレータ）÷（単独ベスト − オラクル）。CER（cer_page）で測る。

## 点（w = 0.92）での比較

| CER の重み | 方法 | 点 | cer_page | f1 | 差の埋まり具合（点で） |
|---|---|---|---|---|---|
| 0.92 | 単独ベスト（tesseract:up2） | 0.1566 | 0.1191 | 0.5652 | 0% |
| 0.92 | 学習版（forest、交差検証） | 0.1525 | 0.1182 | 0.5716 | 8% |
| 0.92 | オラクル（上限） | 0.1077 | 0.0866 | 0.6108 | 100% |

## 特徴量の重要度（val 全部で学習したランダムフォレスト）

| 特徴量 | 重要度 |
|---|---|
| char_height | 0.577 |
| width | 0.114 |
| n_chars | 0.109 |
| center_gap | 0.074 |
| ink_ratio | 0.043 |
| height | 0.025 |
| band_ratio | 0.019 |
| brightness | 0.016 |
| char_height_rel | 0.011 |
| page_bg | 0.009 |
| is_jpeg | 0.003 |
| page_dark | 0.0 |

val 全部で学習したモデルを `operator_ai/data/models/train.joblib` に保存した。

エラーがあった 1 枚は外した（`analyze.py` と同じ）。
