"""
ルール版オペレータ（進め方4）。画像から測った特徴量だけで、OCR の設定を選ぶ。

    python -m operator_ai.evaluate operator_ai.rules:choose

考え方（根拠は results/val/analysis/report.md と、val での試行）
  - どの条件（ダークモード・2段組・解像度など）で絞っても、その中の単独ベストは tesseract:up2 のまま。
    条件ごとに設定を切り替えても伸びない
  - 伸ばせるのは「Tesseract がほとんど読めない（CER ≒ 1）が、EasyOCR なら読める」画像。
    tesseract:up2 と easyocr:up2_lowtext の2択だけで、伸ばせる余地の70%に届く
  - そこで普段は tesseract:up2 にし、崩れやすい画像だけ easyocr:up2_lowtext にする
  - tesseract:psm6・psm11 は CER では多くの画像で一番になるが、段落をほとんど切らない（f1 が 0.16 前後）ので選ばない

崩れやすい画像 = ビューアの帯がある、かつ、ページの地が真っ白でない（灰色・暗い）。
  val（850枚）で、余地の約18%を埋め、f1 も上がる（0.565 → 0.579）。
  文書の番号の偶数・奇数で半分ずつに分けても、どちらでも CER が下がり、f1 も下がらない。
  地の明るさのしきい値は 0.92 から 0.17 まで変えてもほぼ同じ結果になるので、きりのよい 0.9 にしている。

試して入れなかったもの（val を半分に分けると、片方で悪くなる・f1 が下がる）
  - 文字が大きい（char_height ≥ 14）なら tesseract:invert
  - 地が白くなく、2段組の手がかり（center_gap）が高いなら easyocr:up2_lowtext
"""

DEFAULT = "tesseract:up2"  # val の単独ベスト
FALLBACK = "easyocr:up2_lowtext"  # tesseract:up2 と組み合わせたとき、一番伸びる相方
WHITE_PAGE_MIN = 0.9  # ページの地の明るさ（0〜1）がこれ未満なら、真っ白でない


def is_fragile(f: dict) -> bool:
    """Tesseract が崩れやすい画像か。ビューアの帯があり、ページの地が真っ白でない。"""
    return f["band_ratio"] > 0 and f["page_bg"] < WHITE_PAGE_MIN


def choose(f: dict) -> str:
    """特徴量（operator_ai/features.py）から、OCR の設定の名前を選ぶ。"""
    return FALLBACK if is_fragile(f) else DEFAULT
