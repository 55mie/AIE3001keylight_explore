from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass

import numpy as np

from .types import KeyRegion, KeyFeatures, ZoneMeasurement


@dataclass(slots=True)
class MotionPoint:
    timestamp_ns: int
    displacement_mm: float
    zones: dict[str, float]


class MotionEstimator:
    """Local quadratic regression gives noise-tolerant derivatives for irregular frame times."""

    def __init__(self, history_size: int = 9, fit_window: int = 5):
        self.history_size = history_size
        self.fit_window = fit_window
        self.history: dict[int, deque[MotionPoint]] = defaultdict(
            lambda: deque(maxlen=self.history_size)
        )

    @staticmethod
    def _fit_derivatives(times_s: np.ndarray, values: np.ndarray) -> tuple[float, float]:
        t = times_s - times_s[-1]
        if len(t) < 3 or np.ptp(t) < 1e-4:
            return 0.0, 0.0
        # Robust reweighting suppresses one-frame depth spikes.
        weights = np.ones_like(t)
        coeff = np.zeros(3)
        for _ in range(3):
            design = np.column_stack((t * t, t, np.ones_like(t)))
            root_w = np.sqrt(weights)
            coeff, *_ = np.linalg.lstsq(design * root_w[:, None], values * root_w, rcond=None)
            residual = values - design @ coeff
            scale = 1.4826 * np.median(np.abs(residual - np.median(residual))) + 1e-5
            u = np.abs(residual) / (1.5 * scale)
            weights = np.ones_like(u)
            np.divide(1.0, u, out=weights, where=u > 1.0)
        return float(coeff[1]), float(2.0 * coeff[0])

    def update(
        self,
        midi_note: int,
        timestamp_ns: int,
        displacement_mm: float | None,
        zones: dict[str, ZoneMeasurement],
    ) -> tuple[float | None, float | None, float | None, dict[str, float]]:
        if displacement_mm is None:
            return None, None, None, {}
        zone_values = {
            name: float(m.displacement_mm)
            for name, m in zones.items()
            if m.reliable and m.displacement_mm is not None
        }
        hist = self.history[midi_note]
        hist.append(MotionPoint(timestamp_ns, float(displacement_mm), zone_values))
        samples = list(hist)[-self.fit_window:]
        if len(samples) < 3:
            return displacement_mm, None, None, {}
        times = np.asarray([(p.timestamp_ns - samples[-1].timestamp_ns) / 1e9 for p in samples])
        values = np.asarray([p.displacement_mm for p in samples])
        velocity, acceleration = self._fit_derivatives(times, values)
        deltas = {}
        for name, value in samples[-1].zones.items():
            previous = next((p for p in reversed(samples[:-1]) if name in p.zones), None)
            if previous is not None:
                deltas[name] = value - previous.zones[name]
        return float(displacement_mm), velocity, acceleration, deltas


def summarize_key_features(
    key: KeyRegion,
    timestamp_ns: int,
    displacement: float | None,
    visible: float,
    zones: dict[str, ZoneMeasurement],
    velocity: float | None,
    acceleration: float | None,
    hand_overlap: float,
) -> KeyFeatures:
    valid = [m.displacement_mm for m in zones.values() if m.reliable and m.displacement_mm is not None]
    coherence = 0.0
    if len(valid) >= 2:
        values = np.asarray(valid)
        med = np.median(values)
        coherence = float(np.exp(-np.median(np.abs(values - med)) / 3.0))
    quality = float(np.clip(0.55 * visible + 0.30 * coherence + 0.15 * (1.0 - hand_overlap), 0, 1))
    return KeyFeatures(
        key.midi_note, timestamp_ns, displacement, velocity, acceleration,
        visible, coherence, hand_overlap, quality, zones,
    )
