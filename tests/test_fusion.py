import numpy as np
from keylight.fusion import reliability_fusion, softmax


def test_softmax_sums_to_one():
    p = softmax(np.asarray([1.0, 2.0, 3.0]))
    assert np.isclose(p.sum(), 1.0)


def test_reliability_fusion_returns_valid_distribution():
    p, uncertainty = reliability_fusion(np.array([0, 2, 0, 0, 0]), np.array([0, 1, 0, 0, 0]), 0.4, 0.7)
    assert p.shape == (5,)
    assert np.isclose(p.sum(), 1.0)
    assert 0 <= uncertainty <= 1
