# オペレータの評価（画像 850 枚、`operator_ai/results/val/scores.csv`）

| 方法 | cer_page | f1 | 差の埋まり具合 | 参考 precision | 参考 recall | 参考 miou | 参考 order_acc | 参考 cer | 選んだ設定 |
|---|---|---|---|---|---|---|---|---|---|
| 単独ベスト（tesseract:up2） | 0.1191 | 0.5652 | 0% | 0.5322 | 0.6025 | 0.8152 | 0.9872 | 0.1173 | tesseract:up2 850 |
| train:choose | 0.1041 | 0.573 | 40% | 0.5364 | 0.6149 | 0.7953 | 0.9791 | 0.1294 | tesseract:up2 564、easyocr:up2_lowtext 139、tesseract:invert 64、tesseract:psm6 40、tesseract:base 39、easyocr:up2 4 |
| オラクル（上限） | 0.0813 | 0.4679 | 100% | 0.4503 | 0.4871 | 0.7897 | 0.9789 | 0.1224 | tesseract:up2 367、tesseract:psm6 250、tesseract:base 91、tesseract:psm11 62、easyocr:up2_lowtext 32、easyocr:up2 15、tesseract:invert 14、easyocr:lowtext 13、easyocr:base 5、easyocr:invert 1 |

差の埋まり具合 ＝（単独ベスト − オペレータ）÷（単独ベスト − オラクル）。0% なら単独ベストと同じ、100% なら上限。

## 条件ごとの cer_page（分析用。条件は正解の params から）

| 条件 | 値 | 枚数 | 単独ベスト（tesseract:up2） | train:choose | オラクル（上限） |
|---|---|---|---|---|---|
| dark_mode | False | 642 | 0.1002 | 0.095 | 0.0743 |
| dark_mode | True | 208 | 0.1807 | 0.1336 | 0.1041 |
| viewer | False | 447 | 0.0872 | 0.086 | 0.0632 |
| viewer | True | 403 | 0.1566 | 0.1253 | 0.1025 |
| lang | en | 73 | 0.1726 | 0.1454 | 0.1136 |
| lang | ja | 777 | 0.1177 | 0.103 | 0.0805 |
| columns | 1 | 698 | 0.0972 | 0.0877 | 0.0688 |
| columns | 2 | 152 | 0.1845 | 0.1532 | 0.1187 |
| effective_dpi | 100-140 | 311 | 0.0891 | 0.0825 | 0.0527 |
| effective_dpi | 70-100 | 245 | 0.1125 | 0.097 | 0.0801 |
| effective_dpi | <70 | 71 | 0.3794 | 0.3231 | 0.3091 |
| effective_dpi | >=140 | 223 | 0.0737 | 0.0623 | 0.0399 |

## train:choose：オラクルとの差が大きい画像（上位 15、誤りの文字数の差の順）

| case | 選んだ設定 | cer_page | 一番良い設定 | その cer_page | page_dark | band_ratio | char_height | center_gap |
|---|---|---|---|---|---|---|---|---|
| doc_000130_p1_v0 | tesseract:up2 | 1.0 | tesseract:base | 0.0273 | False | 0.0 | 10.0 | 0.322 |
| doc_000057_p1_v0 | tesseract:up2 | 0.9373 | tesseract:psm11 | 0.0863 | False | 0.0 | 11.0 | 0.4957 |
| doc_000291_p1_v0 | tesseract:up2 | 0.5137 | tesseract:psm11 | 0.2342 | True | 0.0 | 14.0 | 0.586 |
| doc_000168_p1_v0 | tesseract:up2 | 0.372 | tesseract:psm11 | 0.0686 | False | 0.0 | 11.0 | 0.5134 |
| doc_000229_p1_v0 | easyocr:up2_lowtext | 0.5705 | tesseract:up2 | 0.3312 | False | 0.2558 | 6.0 | 0.9162 |
| doc_000171_p3_v0 | tesseract:up2 | 0.4669 | tesseract:psm11 | 0.0868 | False | 0.0 | 10.0 | 0.1038 |
| doc_000107_p4_v0 | tesseract:up2 | 0.1814 | tesseract:psm6 | 0.0458 | False | 0.2965 | 12.0 | 0.069 |
| doc_000217_p2_v0 | tesseract:up2 | 0.1758 | tesseract:psm11 | 0.0716 | False | 0.2234 | 11.0 | 0.4214 |
| doc_000069_p1_v0 | tesseract:up2 | 0.622 | tesseract:psm11 | 0.1707 | False | 0.2035 | 9.0 | 0.2665 |
| doc_000262_p4_v0 | tesseract:up2 | 0.5629 | tesseract:psm6 | 0.0795 | False | 0.2584 | 9.0 | 0.9315 |
| doc_000037_p2_v0 | tesseract:up2 | 0.2119 | tesseract:psm6 | 0.0517 | True | 0.0 | 13.0 | 0.7705 |
| doc_000138_p1_v0 | tesseract:up2 | 0.2662 | tesseract:psm6 | 0.0432 | False | 0.0 | 10.0 | 0.6317 |
| doc_000158_p2_v0 | easyocr:up2_lowtext | 0.4822 | tesseract:up2 | 0.379 | True | 0.193 | 8.0 | 0.9807 |
| doc_000273_p2_v0 | easyocr:up2_lowtext | 5.1154 | tesseract:up2 | 2.8462 | True | 0.0 | 14.0 | 0.9408 |
| doc_000281_p1_v0 | tesseract:up2 | 0.4481 | tesseract:psm11 | 0.2075 | True | 0.0 | 11.0 | 0.4863 |

エラーがあった 1 枚は外した（`analyze.py` と同じ）。
