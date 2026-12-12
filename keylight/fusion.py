from __future__ import annotations

import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.maximum(e.sum(axis=-1, keepdims=True), 1e-12)


def reliability_fusion(
    cnn_logits: np.ndarray,
    temporal_logits: np.ndarray,
    depth_validity: float,
    hand_occlusion: float,
    registration_quality: float = 1.0,
) -> tuple[np.ndarray, float]:
    """Late fusion with an explicit observability gate and calibrated uncertainty score."""
    p_cnn = softmax(cnn_logits)
    p_temporal = softmax(temporal_logits)
    visibility = float(np.clip(depth_validity, 0.0, 1.0))
    occlusion = float(np.clip(hand_occlusion, 0.0, 1.0))
    registration = float(np.clip(registration_quality, 0.0, 1.0))
    w_temporal = 0.30 + 0.30 * visibility
    w_cnn = 0.70 - 0.30 * visibility
    if occlusion > 0.55:
        w_temporal *= 0.65
        w_cnn *= 1.15
    if registration < 0.4:
        w_temporal *= 0.6
        w_cnn *= 0.6
    total = w_cnn + w_temporal
    probs = (w_cnn * p_cnn + w_temporal * p_temporal) / max(total, 1e-9)
    confidence = float(np.max(probs) * (0.5 + 0.5 * visibility) * (0.65 + 0.35 * registration))
    uncertainty = float(1.0 - confidence)
    return probs.astype(np.float32), uncertainty


def depth_rule_logits(features: np.ndarray) -> np.ndarray:
    """A transparent baseline: rank keys by coherent positive depth motion."""
    x = np.asarray(features, dtype=np.float32)
    # Per key: [median displacement, q90, valid ratio, coherence, velocity, hand overlap].
    key_scores = []
    for i in range(4):
        block = x[..., i * 6:(i + 1) * 6]
        disp = np.nanmean(block[..., 0])
        coherence = np.nanmean(block[..., 3])
        velocity = np.nanmean(block[..., 4])
        visibility = np.nanmean(block[..., 2])
        key_scores.append((disp * 0.25 + velocity * 0.012) * coherence * visibility)
    key_scores = np.asarray(key_scores)
    logits = np.concatenate(([1.8 - np.max(key_scores) * 0.2], key_scores * 0.35))
    return logits.astype(np.float32)
