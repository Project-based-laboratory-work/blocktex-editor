"""
文字のモデル（学習しない）。text・code のブロックにラベル・見出しレベルを付け、中で太字のモデル（bold_detector）を呼ぶ。
コードのブロックは行頭の空白（字下げ）を戻す。
"""

from operator_ai.text_model.read import Line, TextBlock, TextResult, read_text

__all__ = ["read_text", "TextBlock", "TextResult", "Line"]
