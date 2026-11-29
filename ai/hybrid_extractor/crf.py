"""CRF（条件付き確率場。線形の鎖の形）の部品。ブロックのラベルを1つずつではなく、「並び」として決める。

1つずつ決めると「前のブロックが箇条書きなら、次も箇条書きになりやすい」「キャプションの次に見出しは来にくい」
のような、並びのくせが使えない。CRF は、ラベルの並び全体の点数を
    点数 = Σ（各ブロックがそのラベルである点数＝放出の点数） + Σ（前のラベル → 次のラベルの点数＝遷移の点数）
で付け、点数が一番高い並びを選ぶ。一番高い並びは、ビタビ（Viterbi）のアルゴリズムで、並びの長さに比例する手間で探せる
（全部の並びを試すと ラベルの数 ^ ブロックの数 通りになる）。

使い方は2つ:
  - 見直し役（後処理）: 放出の点数 = 専門家の自信の log、遷移の点数 = 学習データで数えた「前 → 次」の割合の log。
    重みは学習しない（数えるだけ）。count_transitions と viterbi
  - モデル: 放出の点数を出すネットワーク（MLP・GRU など）と遷移の点数を、いっしょに学習する。ChainCRF
"""

import numpy as np
import torch
from torch import nn

NEG = -1e4   # 「このラベルにはならない」の点数（-∞ の代わり。-∞ だと計算で NaN が出ることがある）


def count_transitions(sequences: list[list[int]], k: int, smoothing: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """正解のラベルの並びから、遷移の点数 log P(次 | 前)（k×k）と、最初のラベルの点数 log P(最初)（k）を数える。
    1回も見ていない遷移が -∞ にならないように、どの数にも smoothing を足す（ラプラス平滑化）"""
    trans = np.full((k, k), smoothing)
    start = np.full(k, smoothing)
    for seq in sequences:
        if not seq:
            continue
        start[seq[0]] += 1
        for a, b in zip(seq, seq[1:]):
            trans[a, b] += 1
    return np.log(trans / trans.sum(axis=1, keepdims=True)), np.log(start / start.sum())


def viterbi(emit: np.ndarray, trans: np.ndarray, start: np.ndarray | None = None,
            end: np.ndarray | None = None) -> list[int]:
    """点数が一番高いラベルの並び。emit: (長さ, k) 放出の点数、trans: (k, k) 遷移の点数（trans[前, 次]）。

    score[j] = 「今のブロックがラベル j で終わる並び」の中で一番高い点数。1ブロック進むごとに
    score_new[j] = max_i (score[i] + trans[i, j]) + emit[t, j] と更新し、どの i から来たかを back に覚えておく。
    最後に一番高い j から back をたどって戻ると、一番高い並びになる"""
    length, k = emit.shape
    if length == 0:
        return []
    score = emit[0] + (start if start is not None else 0.0)
    back = np.zeros((length, k), dtype=np.int64)
    for t in range(1, length):
        cand = score[:, None] + trans + emit[t][None, :]   # cand[i, j]: 前が i、今が j
        back[t] = cand.argmax(axis=0)
        score = cand.max(axis=0)
    if end is not None:
        score = score + end
    path = [int(score.argmax())]
    for t in range(length - 1, 0, -1):
        path.append(int(back[t, path[-1]]))
    return path[::-1]


class ChainCRF(nn.Module):
    """学習できる遷移の点数（trans・start・end）。放出の点数は外のネットワークが出す。

    学習の損失は、正解の並びの確率の -log:
        P(正解の並び) = exp(正解の並びの点数) / Σ_すべての並び exp(点数)
    分母（分配関数 Z）は、ビタビの max を logsumexp に変えた前向きアルゴリズムで計算できる"""

    def __init__(self, k: int):
        super().__init__()
        self.trans = nn.Parameter(torch.zeros(k, k))
        self.start = nn.Parameter(torch.zeros(k))
        self.end = nn.Parameter(torch.zeros(k))

    def nll(self, emit: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """emit: (B, L, k)、tags: (B, L) 正解、mask: (B, L) 本物のブロックなら True（埋め草は後ろにだけある）→ 平均の損失"""
        batch, length, _ = emit.shape
        rows = torch.arange(batch)
        # 正解の並びの点数
        gold = self.start[tags[:, 0]] + emit[rows, 0, tags[:, 0]]
        for t in range(1, length):
            step = self.trans[tags[:, t - 1], tags[:, t]] + emit[rows, t, tags[:, t]]
            gold = gold + step * mask[:, t]
        last = tags[rows, mask.sum(dim=1) - 1]
        gold = gold + self.end[last]
        # すべての並びの点数の logsumexp（前向きアルゴリズム）
        alpha = self.start[None, :] + emit[:, 0]
        for t in range(1, length):
            nxt = torch.logsumexp(alpha[:, :, None] + self.trans[None], dim=1) + emit[:, t]
            alpha = torch.where(mask[:, t, None], nxt, alpha)
        log_z = torch.logsumexp(alpha + self.end[None, :], dim=1)
        return (log_z - gold).mean()

    def decode(self, emit: np.ndarray) -> list[int]:
        """1つの並び（長さ, k）の、点数が一番高いラベルの並び"""
        return viterbi(emit, self.trans.detach().numpy(), self.start.detach().numpy(), self.end.detach().numpy())
