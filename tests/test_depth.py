import numpy as np

from keylight.depth import DepthBaseline, measure_zone


def test_mad_baseline_rejects_unstable_pixels():
    rng = np.random.default_rng(7)
    frames = np.full((24, 20, 30), 520.0, np.float32)
    frames += rng.normal(0, 0.35, frames.shape)
    frames[:, 5, 5] += np.linspace(-20, 20, len(frames))
    frames[:, 0, 0] = 0
    baseline = DepthBaseline.from_empty_frames(frames, max_noise_mm=2.0)
    assert baseline.valid_mask[10, 10]
    assert not baseline.valid_mask[5, 5]
    assert not baseline.valid_mask[0, 0]


def test_zone_measurement_uses_robust_median():
    base = np.full((30, 30), 520.0, np.float32)
    baseline = DepthBaseline.from_empty_frames(np.stack([base] * 24))
    current = base.copy()
    current[5:25, 5:25] += 4.0
    current[5, 5] = 600.0
    poly = np.asarray([[4, 4], [26, 4], [26, 26], [4, 26]], np.float32)
    result = measure_zone(current, baseline, poly, None, "test", min_pixels=10)
    assert result.reliable
    assert 3.0 <= result.displacement_mm <= 5.0


def test_hand_mask_reduces_visible_ratio():
    base = np.full((30, 30), 520.0, np.float32)
    baseline = DepthBaseline.from_empty_frames(np.stack([base] * 24))
    hand = np.zeros((30, 30), np.uint8)
    hand[5:25, 5:20] = 1
    poly = np.asarray([[4, 4], [26, 4], [26, 26], [4, 26]], np.float32)
    no_mask = measure_zone(base, baseline, poly, None, "a")
    with_mask = measure_zone(base, baseline, poly, hand, "a")
    assert with_mask.visible_ratio < no_mask.visible_ratio
