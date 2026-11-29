"""専門家たち。

ラベルの専門家: 1ブロックを見て「自分のラベルである自信（0〜1）」を答える。

最初は全員ルール版（自信は 1.0 か 0.0）。Step 8 で、1人ずつ自作AIの専門家に入れ替える。
入れ替えるときは、同じ形の Expert を作って operator_rules.py の LABEL_EXPERTS に入れるだけでよい。

    Expert(name="list_rule", label="list", judge=関数)
        judge(ブロック, 文書の情報) → 自信 0〜1

文中の数式の専門家: 段落などのブロックの文字の並びを見て、文中の数式（$...$）の範囲を答える。
最初はルール版（math_reader.inline_math_spans）。AI版を作ったら INLINE_MATH_EXPERTS に足し、
比較実験（inline_math_eval.py の --finder）でルール版と比べる。

    InlineMathExpert(name="inline_math_rule", find=関数)
        find(ブロックの文字の並び, ページの幅, ページの高さ) → 数式の範囲 [(start, end), ...]
        （文字の並びの添字。end は含まない。ページの大きさは、AI版が文字の位置を 0〜1 に直すのに使う）
"""

import re
from collections.abc import Callable
from dataclasses import dataclass, field

from hybrid_extractor.extract import Block
from hybrid_extractor.math_reader import inline_math_spans

SECTION_NUMBER = re.compile(r"^(\d+(?:\.\d+)*)\.?\s")
HEADING_SIZE_RATIO = 1.15   # 本文の文字サイズのこの倍以上なら見出し
HEADING_MAX_CHARS = 80
CODE_RATIO = 0.6
MATH_RATIO = 0.3


@dataclass
class DocInfo:
    """文書全体から分かる情報（専門家が「本文と比べてどうか」を見るのに使う）"""
    body_size: float  # 本文の文字サイズ
    body_font: str    # 本文の書体
    # AI の専門家が読む特徴（ブロックの id → features.block_features）。オペレータの AI モードが前もって作る
    features: dict[int, list[float]] = field(default_factory=dict)


@dataclass
class Expert:
    name: str                                   # 専門家の名前（どの専門家が決めたかを記録するため）
    label: str                                  # この専門家が答えるラベル
    judge: Callable[[Block, DocInfo], float]    # 自分のラベルである自信 0〜1
    # 手がかりの並び（ブロックの数 × 手がかり）→ 自信の並び。まとめて判定できる専門家（AI）だけが持つ。
    # 1ブロックずつ judge を呼ぶより、1回で全部判定するほうがずっと速い（答えは同じ）
    judge_many: Callable[[list[list[float]]], list[float]] | None = None


def text_of(block: Block) -> str:
    return (block.text or "").strip()


# ---- ルール版の専門家 ----


def code_rule(block: Block, info: DocInfo) -> float:
    """等幅フォントの文字が多ければコード"""
    return 1.0 if block.mono_ratio >= CODE_RATIO else 0.0


def math_rule(block: Block, info: DocInfo) -> float:
    """数式のフォントの文字が多ければ数式"""
    return 1.0 if block.math_ratio >= MATH_RATIO else 0.0


def list_rule(block: Block, info: DocInfo) -> float:
    """• や 1. で始まれば箇条書き"""
    return 1.0 if block.list_head else 0.0


def heading_rule(block: Block, info: DocInfo) -> float:
    """短くて、本文より大きいか、番号から始まる1行で太字か本文と違う書体なら見出し"""
    text = text_of(block)
    short = len(text) <= HEADING_MAX_CHARS and block.n_rows <= 2
    big = (block.font_size or 0) >= info.body_size * HEADING_SIZE_RATIO
    numbered = block.n_rows == 1 and bool(SECTION_NUMBER.match(text)) and (bool(block.bold) or block.font != info.body_font)
    return 1.0 if short and (big or numbered) else 0.0


RULE_EXPERTS = {
    "code": Expert("code_rule", "code", code_rule),
    "math": Expert("math_rule", "math", math_rule),
    "list": Expert("list_rule", "list", list_rule),
    "heading": Expert("heading_rule", "heading", heading_rule),
}


# ---- 文中の数式の専門家 ----


@dataclass
class InlineMathExpert:
    name: str                                               # 専門家の名前
    find: Callable[[list[dict], float, float], list[tuple[int, int]]]  # (文字の並び, 幅, 高さ) → 数式の範囲の一覧
    # いくつもの段落を1回で探す（[(文字の並び, 幅, 高さ), …] → 段落ごとの数式の範囲）。まとめて計算できる専門家（AI）だけが持つ。
    # 答えは find を1段落ずつ呼んだときと同じで、速い
    find_many: Callable[[list[tuple[list[dict], float, float]]], list[list[tuple[int, int]]]] | None = None


# 名前 → 文中の数式の専門家。比較実験の --finder で選ぶ
INLINE_MATH_EXPERTS = {
    "rule": InlineMathExpert("inline_math_rule", lambda chars, width, height: inline_math_spans(chars)),
}
INLINE_MATH_FINDERS = ("rule", "ai")


def get_inline_expert(name: str, checkpoint: str | None = None) -> InlineMathExpert:
    """名前から文中の数式の専門家を返す。"ai" は学習した重み（既定は checkpoints/inline_math.pt。checkpoint で
    checkpoints/ の中の別の重み、例えば蒸留した inline_student.pt を選べる）を読む（torch が要る）"""
    if name == "ai":
        from hybrid_extractor.ai_experts import CHECKPOINTS, inline_expert
        return inline_expert(CHECKPOINTS / checkpoint) if checkpoint else inline_expert()
    return INLINE_MATH_EXPERTS[name]
