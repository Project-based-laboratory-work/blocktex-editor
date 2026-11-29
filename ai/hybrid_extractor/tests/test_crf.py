"""CRF の部品（crf.py）: ビタビと前向きアルゴリズムが、全部の並びを試した答えと一致するか"""

import itertools

import numpy as np
import torch

from hybrid_extractor.crf import ChainCRF, count_transitions, viterbi


def brute_scores(emit, trans, start, end):
    """全部の並び → 点数"""
    length, k = emit.shape
    out = {}
    for seq in itertools.product(range(k), repeat=length):
        s = start[seq[0]] + emit[0, seq[0]] + end[seq[-1]]
        for t in range(1, length):
            s += trans[seq[t - 1], seq[t]] + emit[t, seq[t]]
        out[seq] = s
    return out


def test_viterbi_finds_best_sequence():
    rng = np.random.default_rng(0)
    for _ in range(20):
        emit, trans = rng.normal(size=(4, 3)), rng.normal(size=(3, 3))
        start, end = rng.normal(size=3), rng.normal(size=3)
        scores = brute_scores(emit, trans, start, end)
        assert tuple(viterbi(emit, trans, start, end)) == max(scores, key=scores.get)


def test_viterbi_without_transitions_is_argmax():
    emit = np.array([[0.1, 0.9], [0.8, 0.2], [0.3, 0.7]])
    assert viterbi(emit, np.zeros((2, 2))) == [1, 0, 1]


def test_strong_transition_overrides_weak_emission():
    # 真ん中だけ少し 0 が強いが、「1 → 1」の遷移が強いので 1 のまま続ける
    emit = np.log(np.array([[0.1, 0.9], [0.55, 0.45], [0.1, 0.9]]))
    trans = np.log(np.array([[0.5, 0.5], [0.1, 0.9]]))
    assert viterbi(emit, trans) == [1, 1, 1]


def test_count_transitions():
    trans, start = count_transitions([[0, 0, 1], [1, 1]], 2, smoothing=0.0 + 1e-9)
    assert np.allclose(np.exp(trans), [[0.5, 0.5], [0.0, 1.0]], atol=1e-6)
    assert np.allclose(np.exp(start), [0.5, 0.5], atol=1e-6)


def test_crf_nll_matches_brute_force():
    torch.manual_seed(0)
    crf = ChainCRF(3)
    with torch.no_grad():
        for p in crf.parameters():
            p.normal_()
    emit = torch.randn(2, 4, 3)
    tags = torch.tensor([[0, 2, 1, 0], [1, 1, 0, 0]])
    mask = torch.tensor([[True] * 4, [True, True, True, False]])   # 2つ目は長さ 3
    expected = []
    for b, length in enumerate([4, 3]):
        scores = brute_scores(emit[b, :length].numpy(), crf.trans.detach().numpy(), crf.start.detach().numpy(),
                              crf.end.detach().numpy())
        log_z = np.log(np.sum(np.exp(list(scores.values()))))
        expected.append(log_z - scores[tuple(tags[b, :length].tolist())])
    assert abs(crf.nll(emit, tags, mask).item() - np.mean(expected)) < 1e-4


def test_level_emissions_fix_numbered_headings():
    # 番号のある見出し（fixed にその深さ）はそのレベルしか選べない。番号の無い見出しは自信の log
    from hybrid_extractor.ai_experts import level_emissions

    probs = np.array([[0.9, 0.1, 0.1], [0.2, 0.7, 0.1]])
    emit = level_emissions(probs, np.array([3, 0]))
    assert int(emit[0].argmax()) == 2 and emit[0, 0] < -1e3
    assert int(emit[1].argmax()) == 1
    assert np.isclose(np.exp(emit[1]).sum(), 1.0)
