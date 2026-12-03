# オペレータの評価（画像 821 枚、`operator_ai/results/test/scores.csv`）

| 方法 | cer_page | f1 | 差の埋まり具合 | 参考 precision | 参考 recall | 参考 miou | 参考 order_acc | 参考 cer | 選んだ設定 |
|---|---|---|---|---|---|---|---|---|---|
| 単独ベスト（tesseract:up2） | 0.1177 | 0.5811 | 0% | 0.5482 | 0.6181 | 0.8135 | 0.9886 | 0.1188 | tesseract:up2 821 |
| train:choose | 0.1084 | 0.5828 | 24% | 0.5424 | 0.6297 | 0.7934 | 0.9812 | 0.1259 | tesseract:up2 546、easyocr:up2_lowtext 106、tesseract:invert 73、tesseract:base 47、tesseract:psm6 43、easyocr:up2 4、tesseract:psm11 2 |
| rules:choose | 0.1099 | 0.5939 | 20% | 0.5544 | 0.6394 | 0.8035 | 0.9827 | 0.1301 | tesseract:up2 725、easyocr:up2_lowtext 96 |
| オラクル（上限） | 0.079 | 0.492 | 100% | 0.479 | 0.5058 | 0.789 | 0.9801 | 0.12 | tesseract:up2 368、tesseract:psm6 241、tesseract:base 91、tesseract:psm11 44、easyocr:up2_lowtext 39、easyocr:up2 20、easyocr:lowtext 8、tesseract:invert 7、easyocr:invert 2、easyocr:base 1 |

差の埋まり具合 ＝（単独ベスト − オペレータ）÷（単独ベスト − オラクル）。0% なら単独ベストと同じ、100% なら上限。

## 条件ごとの cer_page（分析用。条件は正解の params から）

| 条件 | 値 | 枚数 | 単独ベスト（tesseract:up2） | train:choose | rules:choose | オラクル（上限） |
|---|---|---|---|---|---|---|
| dark_mode | False | 638 | 0.0979 | 0.0997 | 0.0979 | 0.0722 |
| dark_mode | True | 183 | 0.1912 | 0.1407 | 0.1544 | 0.1044 |
| viewer | False | 434 | 0.0817 | 0.0831 | 0.0817 | 0.0602 |
| viewer | True | 387 | 0.1622 | 0.1396 | 0.1448 | 0.1023 |
| lang | en | 70 | 0.1175 | 0.1071 | 0.1256 | 0.0715 |
| lang | ja | 751 | 0.1177 | 0.1084 | 0.1095 | 0.0792 |
| columns | 1 | 682 | 0.1018 | 0.0906 | 0.0965 | 0.0716 |
| columns | 2 | 139 | 0.1681 | 0.1652 | 0.1526 | 0.1027 |
| effective_dpi | 100-140 | 310 | 0.0898 | 0.0893 | 0.0811 | 0.047 |
| effective_dpi | 70-100 | 233 | 0.14 | 0.1193 | 0.1247 | 0.0949 |
| effective_dpi | <70 | 73 | 0.3482 | 0.3194 | 0.3451 | 0.3099 |
| effective_dpi | >=140 | 205 | 0.064 | 0.06 | 0.0643 | 0.0386 |

## 重みごとの比較（CER の重み w、f1 の重み 1 − w）

点 ＝ 画像ごとの w × CER（1 で頭打ち）＋（1 − w）×（1 − f1）の平均。小さいほど良い。単独ベストとオラクルは、その重みの点で選び直している。cer_page と f1 は、選んだ設定でのふだんの値。

| CER の重み | 方法 | 点 | cer_page | f1 | 差の埋まり具合（点で） |
|---|---|---|---|---|---|
| 0.94 | 単独ベスト（tesseract:up2） | 0.1695 | 0.1177 | 0.5811 | 0% |
| 0.94 | train:choose | 0.1387 | 0.1084 | 0.5828 | 49% |
| 0.94 | rules:choose | 0.1591 | 0.1099 | 0.5939 | 17% |
| 0.94 | オラクル（上限） | 0.1071 | 0.0822 | 0.6092 | 100% |

## train:choose：オラクルとの差が大きい画像（上位 15、誤りの文字数の差の順）

| case | 選んだ設定 | cer_page | 一番良い設定 | その cer_page | page_dark | band_ratio | char_height | center_gap |
|---|---|---|---|---|---|---|---|---|
| doc_000067_p1_v0 | tesseract:invert | 1.1497 | easyocr:up2_lowtext | 0.1132 | False | 0.0 | 11.0 | 0.3676 |
| doc_000116_p3_v0 | tesseract:up2 | 0.7722 | tesseract:psm11 | 0.0792 | False | 0.0 | 11.0 | 0.3847 |
| doc_000297_p1_v0 | tesseract:up2 | 0.8224 | tesseract:base | 0.0399 | False | 0.0 | 10.0 | 0.5185 |
| doc_000009_p1_v0 | tesseract:up2 | 0.736 | tesseract:base | 0.0356 | True | 0.1793 | 11.0 | 0.4906 |
| doc_000297_p2_v0 | tesseract:base | 0.9377 | tesseract:up2 | 0.0519 | False | 0.0 | 13.0 | 0.5399 |
| doc_000266_p1_v0 | tesseract:up2 | 0.4262 | tesseract:base | 0.0627 | False | 0.0 | 10.0 | 0.4048 |
| doc_000122_p1_v0 | tesseract:up2 | 1.2531 | tesseract:psm11 | 0.0741 | False | 0.3173 | 11.0 | 0.4247 |
| doc_000066_p2_v0 | tesseract:up2 | 0.3355 | tesseract:base | 0.0532 | True | 0.0 | 11.0 | 0.1824 |
| doc_000092_p2_v0 | easyocr:up2_lowtext | 1.2292 | tesseract:base | 0.7143 | True | 0.1656 | 11.0 | 0.6117 |
| doc_000005_p2_v0 | tesseract:up2 | 0.2507 | tesseract:psm6 | 0.0899 | False | 0.1559 | 10.0 | 0.8095 |
| doc_000233_p2_v0 | easyocr:up2_lowtext | 36.1111 | tesseract:up2 | 24.8889 | False | 0.1346 | 8.0 | 0.9975 |
| doc_000096_p1_v0 | easyocr:up2_lowtext | 0.1895 | tesseract:psm6 | 0.0656 | True | 0.2095 | 10.0 | 0.2654 |
| doc_000202_p1_v0 | tesseract:up2 | 0.4753 | tesseract:psm11 | 0.1711 | False | 0.0 | 10.0 | 0.4891 |
| doc_000030_p1_v0 | easyocr:up2_lowtext | 0.4286 | tesseract:up2 | 0.1778 | True | 0.2009 | 8.0 | 0.43 |
| doc_000133_p1_v0 | easyocr:up2_lowtext | 0.1971 | tesseract:up2 | 0.0912 | False | 0.3616 | 10.0 | 0.9802 |

## rules:choose：オラクルとの差が大きい画像（上位 15、誤りの文字数の差の順）

| case | 選んだ設定 | cer_page | 一番良い設定 | その cer_page | page_dark | band_ratio | char_height | center_gap |
|---|---|---|---|---|---|---|---|---|
| doc_000116_p3_v0 | tesseract:up2 | 0.7722 | tesseract:psm11 | 0.0792 | False | 0.0 | 11.0 | 0.3847 |
| doc_000297_p1_v0 | tesseract:up2 | 0.8224 | tesseract:base | 0.0399 | False | 0.0 | 10.0 | 0.5185 |
| doc_000266_p1_v0 | tesseract:up2 | 0.4262 | tesseract:base | 0.0627 | False | 0.0 | 10.0 | 0.4048 |
| doc_000122_p1_v0 | tesseract:up2 | 1.2531 | tesseract:psm11 | 0.0741 | False | 0.3173 | 11.0 | 0.4247 |
| doc_000084_p2_v0 | easyocr:up2_lowtext | 0.725 | tesseract:up2 | 0.3333 | True | 0.3623 | 6.0 | 0.9842 |
| doc_000066_p2_v0 | tesseract:up2 | 0.3355 | tesseract:base | 0.0532 | True | 0.0 | 11.0 | 0.1824 |
| doc_000050_p1_v0 | easyocr:up2_lowtext | 0.3061 | tesseract:up2 | 0.0627 | True | 0.1622 | 9.0 | 0.8059 |
| doc_000092_p2_v0 | easyocr:up2_lowtext | 1.2292 | tesseract:base | 0.7143 | True | 0.1656 | 11.0 | 0.6117 |
| doc_000162_p3_v0 | easyocr:up2_lowtext | 0.6234 | tesseract:up2 | 0.1677 | True | 0.2479 | 7.0 | 0.2741 |
| doc_000118_p1_v0 | tesseract:up2 | 0.9318 | easyocr:up2_lowtext | 0.6094 | False | 0.289 | 6.0 | 0.0973 |
| doc_000014_p1_v0 | tesseract:up2 | 0.6532 | tesseract:base | 0.0721 | False | 0.1088 | 14.0 | 0.7071 |
| doc_000005_p2_v0 | tesseract:up2 | 0.2507 | tesseract:psm6 | 0.0899 | False | 0.1559 | 10.0 | 0.8095 |
| doc_000295_p1_v0 | tesseract:up2 | 0.1791 | tesseract:base | 0.0388 | False | 0.0 | 14.0 | 0.1141 |
| doc_000096_p1_v0 | easyocr:up2_lowtext | 0.1895 | tesseract:psm6 | 0.0656 | True | 0.2095 | 10.0 | 0.2654 |
| doc_000202_p1_v0 | tesseract:up2 | 0.4753 | tesseract:psm11 | 0.1711 | False | 0.0 | 10.0 | 0.4891 |
