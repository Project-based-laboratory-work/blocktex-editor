"""
太字のモデル（学習しない）。オペレータが渡した候補の箱を行に分け、文字の線の太さを測って、
本文の箱の太さ（中央値）の BOLD_RATIO 倍以上なら太字とみなす。
"""

from operator_ai.bold_detector.judge import BoxResult, LineResult, judge

__all__ = ["judge", "BoxResult", "LineResult"]
