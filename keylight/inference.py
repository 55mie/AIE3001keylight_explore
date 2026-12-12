from __future__ import annotations

from pathlib import Path

import numpy as np

try:
    import torch
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("Install torch to load trained KeyLight models") from exc

from .fusion import reliability_fusion, softmax
from .models import MotionTCN, RGBDKeyCNN


class KeyLightInference:
    """Load the trained CNN/TCN pair and perform reliability-aware clip inference."""

    def __init__(self, model_dir: str | Path, device: str = "cpu"):
        self.model_dir = Path(model_dir)
        self.device = torch.device(device)
        norm = np.load(self.model_dir / "feature_normalization.npz", allow_pickle=False)
        self.mean = norm["mean"].astype(np.float32)
        self.std = norm["std"].astype(np.float32)
        cnn_checkpoint = torch.load(self.model_dir / "rgb_d_cnn.pt", map_location=self.device, weights_only=False)
        tcn_checkpoint = torch.load(self.model_dir / "motion_tcn.pt", map_location=self.device, weights_only=False)
        if cnn_checkpoint.get("data_kind") != ["generated_sensor_stress"]:
            raise ValueError("CNN checkpoint provenance is not the expected benchmark split")
        if tcn_checkpoint.get("data_kind") != ["generated_sensor_stress"]:
            raise ValueError("TCN checkpoint provenance is not the expected benchmark split")
        self.cnn = RGBDKeyCNN(frames=8, channels=4, key_classes=5, hand_classes=3).to(self.device)
        self.tcn = MotionTCN(feature_count=28, key_classes=5, hand_classes=3).to(self.device)
        self.cnn.load_state_dict(cnn_checkpoint["state_dict"])
        self.tcn.load_state_dict(tcn_checkpoint["state_dict"])
        self.cnn.eval()
        self.tcn.eval()
        self.class_names = ["no_press", "key_1", "key_2", "key_3", "key_4"]
        self.hand_names = ["no_hand", "hover_or_rest", "press_related"]

    @torch.inference_mode()
    def predict(self, clip: np.ndarray, features: np.ndarray) -> dict:
        clip = np.asarray(clip, dtype=np.float32)
        features = np.asarray(features, dtype=np.float32)
        if clip.shape != (8, 4, 20, 48):
            raise ValueError("clip must have shape [8,4,20,48]")
        if features.shape != (8, 28):
            raise ValueError("features must have shape [8,28]")
        normalized = np.clip((features - self.mean.reshape(28)) / self.std.reshape(28), -5, 5)
        x = torch.from_numpy(clip[None]).to(self.device)
        f = torch.from_numpy(normalized[None]).to(self.device)
        cnn_key, cnn_hand = self.cnn(x)
        tcn_key, tcn_hand = self.tcn(f)
        validity = float(np.clip(np.mean(features[:, 2:24:6]), 0, 1))
        hand_overlap = float(np.clip(np.mean(features[:, 5:24:6]), 0, 1))
        probs, uncertainty = reliability_fusion(
            cnn_key[0].cpu().numpy(), tcn_key[0].cpu().numpy(), validity, hand_overlap,
        )
        hand_probs = 0.55 * softmax(cnn_hand[0].cpu().numpy()) + 0.45 * softmax(tcn_hand[0].cpu().numpy())
        key_id = int(np.argmax(probs))
        hand_id = int(np.argmax(hand_probs))
        return {
            "key_class": self.class_names[key_id],
            "key_confidence": float(probs[key_id]),
            "uncertainty": float(uncertainty),
            "hand_action": self.hand_names[hand_id],
            "hand_confidence": float(hand_probs[hand_id]),
            "probabilities": {name: float(value) for name, value in zip(self.class_names, probs)},
            "hand_probabilities": {name: float(value) for name, value in zip(self.hand_names, hand_probs)},
        }
