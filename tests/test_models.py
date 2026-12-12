import pytest

torch = pytest.importorskip("torch")
from keylight.models import RGBDKeyCNN, MotionTCN


def test_rgbd_cnn_multihead_shapes():
    model = RGBDKeyCNN(frames=8, channels=4, key_classes=5, hand_classes=3)
    key, hand = model(torch.randn(2, 8, 4, 20, 48))
    assert key.shape == (2, 5)
    assert hand.shape == (2, 3)


def test_temporal_model_shapes():
    model = MotionTCN(feature_count=28, key_classes=5, hand_classes=3)
    key, hand = model(torch.randn(2, 8, 28))
    assert key.shape == (2, 5)
    assert hand.shape == (2, 3)
