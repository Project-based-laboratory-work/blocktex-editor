import numpy as np
import pytest


def test_fit_platt_recovers_the_scale():
    from hybrid_extractor.ai_experts import platt
    from hybrid_extractor.calibrate import fit_platt

    rng = np.random.default_rng(0)
    z = rng.normal(0, 2, 20000)
    y = (rng.random(20000) < 1 / (1 + np.exp(-(2.0 * z - 1.0)))).astype(float)   # 本当の自信は sigmoid(2z - 1)
    p = 1 / (1 + np.exp(-z))                                                     # 目盛りのずれた自信
    a, b = fit_platt(p, y)
    assert a == pytest.approx(2.0, abs=0.1) and b == pytest.approx(-1.0, abs=0.1)
    assert platt(np.array([0.3]), 1.0, 0.0)[0] == 0.3                            # a=1, b=0 はそのまま
    assert platt(np.array([0.5]), 2.0, -1.0)[0] == pytest.approx(1 / (1 + np.exp(1.0)))
