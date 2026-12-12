from pathlib import Path
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from keylight.inference import KeyLightInference


def test_saved_model_pair_returns_normalized_probabilities():
    root = Path(__file__).resolve().parents[1]
    model_dir = root / "models"
    if not (model_dir / "rgb_d_cnn.pt").exists():
        pytest.skip("trained checkpoints are not included")
    model = KeyLightInference(model_dir)
    result = model.predict(np.zeros((8, 4, 20, 48), np.float32), np.zeros((8, 28), np.float32))
    assert result["key_class"] in model.class_names
    assert np.isclose(sum(result["probabilities"].values()), 1.0)
    assert 0 <= result["uncertainty"] <= 1
