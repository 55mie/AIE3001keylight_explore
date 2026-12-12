from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(slots=True)
class SensorDatasetConfig:
    sessions: int = 12
    samples_per_class_per_session: int = 8
    frames: int = 8
    height: int = 20
    key_width: int = 12
    key_count: int = 4
    seed: int = 20261110

    @property
    def width(self) -> int:
        return self.key_width * self.key_count


class SensorConditionedDatasetGenerator:
    """Generate a controlled RGB-D sensor-condition dataset for algorithm iteration."""

    def __init__(self, config: SensorDatasetConfig | None = None):
        self.cfg = config or SensorDatasetConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        self.envelope = np.asarray([0.0, 0.08, 0.28, 0.62, 0.95, 1.0, 0.72, 0.18], np.float32)

    def _base_scene(self, light_shift: float) -> tuple[np.ndarray, np.ndarray]:
        h, w, kw = self.cfg.height, self.cfg.width, self.cfg.key_width
        rgb = np.zeros((h, w, 3), dtype=np.float32)
        rgb[:] = np.asarray([38, 40, 44], np.float32) + light_shift
        depth = np.full((h, w), 520.0, dtype=np.float32)
        for i in range(self.cfg.key_count):
            x0, x1 = i * kw, (i + 1) * kw
            tone = 224 + self.rng.normal(0, 3)
            rgb[3:, x0:x1] = tone
            rgb[3:, x0:x1, 1] -= 3
            rgb[3:, x0:x1, 2] -= 8
            # Fine key texture and narrow borders.
            rgb[3:, x0:x0 + 1] -= 24
            rgb[3:, x1 - 1:x1] -= 20
            rgb[7::4, x0 + 1:x1 - 1] -= 1.5
        # A small, regular black-key pattern gives spatial context without relying on visible key gaps.
        for i in range(self.cfg.key_count - 1):
            if i % 7 in (0, 1, 3, 4, 5):
                x = (i + 1) * kw - kw // 3
                rgb[3:11, x:x + 4] = np.asarray([24, 25, 28])
                depth[3:11, x:x + 4] = 516.0
        return np.clip(rgb, 0, 255), depth

    def _render_sample(self, label: int, session: int) -> tuple[np.ndarray, np.ndarray, int, np.ndarray]:
        cfg = self.cfg
        h, w, kw = cfg.height, cfg.width, cfg.key_width
        test_domain = session >= int(cfg.sessions * 0.75)
        if test_domain:
            severity = session - int(cfg.sessions * 0.75)
            condition_ranges = (
                (4.6, 5.8, 0.58, 0.72, 2, 0.24, 0.38),
                (5.2, 6.8, 0.72, 0.86, 3, 0.30, 0.48),
                (6.2, 8.0, 0.85, 0.98, 4, 0.42, 0.58),
            )
            lo_n, hi_n, lo_o, hi_o, max_shift, lo_h, hi_h = condition_ranges[min(severity, 2)]
            noise_sigma = self.rng.uniform(lo_n, hi_n)
            max_occlusion = self.rng.uniform(lo_o, hi_o)
            hole_rate = self.rng.uniform(lo_h, hi_h)
        else:
            noise_sigma = self.rng.uniform(1.0, 2.5)
            max_occlusion = self.rng.uniform(0.18, 0.62)
            max_shift = 1
            hole_rate = self.rng.uniform(0.05, 0.20)
        light_shift = self.rng.uniform(-16, 16)
        rgb0, depth0 = self._base_scene(light_shift)
        clips = np.zeros((cfg.frames, 4, h, w), dtype=np.float32)
        # Auxiliary hand-action classes are sampled independently from the key label.
        hand_class = int(self.rng.choice(3, p=[0.20, 0.40, 0.40]))
        hand_present = hand_class != 0
        if label == 0 or hand_class != 2:
            hand_target = int(self.rng.integers(0, cfg.key_count))
        else:
            hand_target = label - 1
        if test_domain and self.rng.random() < 0.65:
            hand_target = int(self.rng.integers(0, cfg.key_count))

        hand_centers = []
        press_amp = self.rng.uniform(1.3, 3.8) if (label > 0 and test_domain) else (self.rng.uniform(2.8, 6.2) if label > 0 else 0.0)
        if label == 0 and self.rng.random() < 0.38:
            # Small coherent background/neighbor movement is a hard negative.
            press_amp = self.rng.uniform(1.4, 2.8)
            hand_target = int(self.rng.integers(0, cfg.key_count))

        for t in range(cfg.frames):
            rgb = rgb0.copy()
            depth = depth0.copy()
            if label > 0:
                x0, x1 = (label - 1) * kw, label * kw
                depth[3:, x0:x1] += press_amp * self.envelope[t]
                # Mechanical coupling into adjacent keys is weaker but not zero.
                for n in (label - 2, label):
                    if 0 <= n < cfg.key_count:
                        nx0, nx1 = n * kw, (n + 1) * kw
                        depth[7:, nx0:nx1] += press_amp * self.envelope[t] * self.rng.uniform(0.08, 0.28)
            elif press_amp > 0:
                x0, x1 = hand_target * kw, (hand_target + 1) * kw
                depth[7:, x0:x1] += press_amp * self.envelope[t] * 0.7

            hand_mask = np.zeros((h, w), dtype=np.uint8)
            if hand_present:
                cx = (hand_target + 0.5) * kw + self.rng.normal(0, kw * 0.15) + (t - cfg.frames / 2) * self.rng.normal(0, 0.16)
                cy = self.rng.uniform(9, 14)
                rx = max(3, int(kw * max_occlusion * self.rng.uniform(0.70, 1.05)))
                ry = max(3, int(self.rng.uniform(8, 11) if test_domain else self.rng.uniform(4, 7)))
                cv2.ellipse(hand_mask, (int(cx), int(cy)), (rx, ry), self.rng.uniform(-15, 15), 0, 360, 1, -1)
                skin = np.asarray([160, 112, 88], np.float32) + self.rng.normal(0, 9, 3)
                rgb[hand_mask > 0] = skin
                depth[hand_mask > 0] = 465.0 + self.rng.normal(0, 2.5, int(hand_mask.sum()))
                hand_centers.append(cx / max(1, w))

            # Low-cost depth characteristics: quantization, spatially correlated noise,
            # invalid returns, edge mixing and frame-to-frame baseline drift.
            drift = self.rng.normal(0, 0.55) + self.rng.normal(0, 0.20) * t
            row_bias = self.rng.normal(0, noise_sigma * 0.24, (h, 1)).astype(np.float32)
            col_bias = self.rng.normal(0, noise_sigma * 0.12, (1, w)).astype(np.float32)
            depth += self.rng.normal(0, noise_sigma, (h, w)).astype(np.float32) + row_bias + col_bias + drift
            depth = np.round(depth / 1.0) * 1.0

            # Random invalid pixels and short contiguous holes.
            invalid = self.rng.random((h, w)) < hole_rate
            for _ in range(self.rng.integers(1, 4)):
                hx = int(self.rng.integers(0, max(1, w - 8)))
                hy = int(self.rng.integers(0, max(1, h - 5)))
                invalid[hy:hy + self.rng.integers(2, 5), hx:hx + self.rng.integers(3, 9)] = True
            depth[invalid] = 0

            shift_x = int(self.rng.integers(-max_shift, max_shift + 1))
            if shift_x:
                depth = np.roll(depth, shift_x, axis=1)
            rgb = np.clip(rgb + self.rng.normal(0, 2.0, rgb.shape), 0, 255)
            residual = np.clip(depth - 520.0, -55, 16) / 16.0
            residual[depth <= 0] = -3.5
            clips[t, :3] = np.moveaxis(rgb / 255.0, -1, 0)
            clips[t, 3] = residual

        # Hand-action label is a separate auxiliary target.
        return clips, hand_centers, hand_class, np.asarray([noise_sigma, max_occlusion, hole_rate], np.float32)

    @staticmethod
    def _extract_features(clip: np.ndarray, hand_centers: list[float], meta: np.ndarray) -> np.ndarray:
        # clip: [T,4,H,W], normalized RGB and signed depth residual.
        t_count, _, h, w = clip.shape
        kw = w // 4
        feats = np.zeros((t_count, 28), dtype=np.float32)
        previous = np.zeros(4, dtype=np.float32)
        for t in range(t_count):
            rgb = np.moveaxis(clip[t, :3], 0, -1)
            depth = clip[t, 3] * 16.0
            for k in range(4):
                x0, x1 = k * kw, (k + 1) * kw
                d = depth[3:, x0:x1]
                # Very negative values are foreground hand returns; zero can be a missing return.
                valid = (d > -25.0) & (np.max(rgb[3:, x0:x1], axis=-1) > 0.02)
                vals = d[valid]
                if len(vals):
                    med = float(np.median(vals))
                    q90 = float(np.percentile(vals, 90))
                    spread = float(np.percentile(vals, 75) - np.percentile(vals, 25))
                    visible = float(len(vals) / d.size)
                    # Divide the key into three strips to estimate spatial consistency.
                    strip_meds = []
                    for sy in np.array_split(np.arange(d.shape[0]), 3):
                        strip = d[sy]
                        strip_valid = (strip > -25.0)
                        if strip_valid.sum() >= 3:
                            strip_meds.append(float(np.median(strip[strip_valid])))
                    coherence = float(np.exp(-np.std(strip_meds) / 4.0)) if len(strip_meds) >= 2 else 0.0
                else:
                    med, q90, spread, visible, coherence = 0.0, 0.0, 0.0, 0.0, 0.0
                patch_rgb = rgb[3:, x0:x1]
                hand_fraction = float(np.mean((patch_rgb[..., 0] > patch_rgb[..., 1] * 1.15) &
                                              (patch_rgb[..., 0] > patch_rgb[..., 2] * 1.25) &
                                              (patch_rgb[..., 0] < 0.85)))
                velocity = med - previous[k]
                previous[k] = med
                base = k * 6
                feats[t, base:base + 6] = [med / 8.0, q90 / 8.0, visible, coherence,
                                           velocity / 8.0, hand_fraction]
            feats[t, 24] = float(np.mean(clip[t, 3] <= -3.0))
            feats[t, 25] = float(meta[0] / 5.0)
            feats[t, 26] = float(meta[1])
            feats[t, 27] = float(np.mean(np.abs(np.diff(clip[t, 3], axis=1))))
        if hand_centers:
            # Add a weak global hand-motion cue to the first key's hand channel.
            feats[:, 5] += np.linspace(hand_centers[0], hand_centers[-1], t_count).astype(np.float32) * 0.1
        return feats

    def build(self) -> dict[str, np.ndarray]:
        cfg = self.cfg
        clips, features, labels, hand_labels, groups, metadata = [], [], [], [], [], []
        for session in range(cfg.sessions):
            for label in range(5):
                for _ in range(cfg.samples_per_class_per_session):
                    clip, centers, hand_label, meta = self._render_sample(label, session)
                    feat = self._extract_features(clip, centers, meta)
                    clips.append(clip.astype(np.float16))
                    features.append(feat.astype(np.float32))
                    labels.append(label)
                    hand_labels.append(hand_label)
                    groups.append(session)
                    metadata.append(meta)
        order = self.rng.permutation(len(labels))
        return {
            "clips": np.asarray(clips, dtype=np.float16)[order],
            "features": np.asarray(features, dtype=np.float32)[order],
            "labels": np.asarray(labels, dtype=np.int64)[order],
            "hand_labels": np.asarray(hand_labels, dtype=np.int64)[order],
            "groups": np.asarray(groups, dtype=np.int64)[order],
            "sensor_conditions": np.asarray(metadata, dtype=np.float32)[order],
            "data_kind": np.asarray(["generated_sensor_stress"]),
            "sensor_model": np.asarray(["AstraPro-inspired low-cost structured-light noise model"]),
            "class_names": np.asarray(["no_press", "key_1", "key_2", "key_3", "key_4"]),
        }
