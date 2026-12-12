from __future__ import annotations

import numpy as np

from .decision import KeyDecision
from .depth import DepthBaseline, measure_key
from .geometry import overlap_ratio
from .motion import MotionEstimator, summarize_key_features
from .types import KeyEvent, KeyRegion, RGBDFrame


class RGBDPipeline:
    """Per-key local measurement and temporal evidence extraction."""

    def __init__(self, baseline: DepthBaseline, keys: list[KeyRegion], max_pairing_ms: float = 45.0):
        self.baseline = baseline
        self.max_pairing_ms = float(max_pairing_ms)
        self.keys = keys
        self.motion = MotionEstimator()
        self.decisions = {k.midi_note: KeyDecision(k.midi_note) for k in keys}
        self.last_timestamp_ns: int | None = None

    def process(self, frame: RGBDFrame) -> tuple[list[KeyEvent], list[dict]]:
        frame.validate()
        if frame.depth_mm.shape != self.baseline.median_mm.shape:
            raise ValueError("Frame shape differs from the depth baseline")
        if self.last_timestamp_ns is not None and frame.timestamp_ns <= self.last_timestamp_ns:
            raise ValueError("Timestamps must be strictly increasing")
        self.last_timestamp_ns = frame.timestamp_ns
        if frame.pairing_latency_ms > self.max_pairing_ms:
            return [], [{"status": "dropped", "reason": "rgbd_pairing_latency",
                         "pairing_latency_ms": frame.pairing_latency_ms}]
        events: list[KeyEvent] = []
        telemetry = []
        for key in self.keys:
            displacement, visible, zones = measure_key(frame.depth_mm, self.baseline, key, frame.hand_mask)
            _, velocity, acceleration, zone_deltas = self.motion.update(
                key.midi_note, frame.timestamp_ns, displacement, zones
            )
            hand_overlap = overlap_ratio(frame.hand_mask, key.polygon)
            feat = summarize_key_features(
                key, frame.timestamp_ns, displacement, visible, zones,
                velocity, acceleration, hand_overlap,
            )
            # A compact rule prior is kept as a baseline and for model sanity checks.
            if displacement is None:
                probability = 0.5
            else:
                noise = np.median([m.noise_mm for m in zones.values() if m.reliable] or [4.0])
                threshold = max(3.5, 2.8 * float(noise))
                z = (displacement - threshold) / max(1.0, 1.4 * float(noise))
                if velocity is not None:
                    z += float(np.clip(velocity / 45.0, -1.0, 1.0)) * 0.55
                probability = float(1.0 / (1.0 + np.exp(-np.clip(z, -20, 20))))
            for event in self.decisions[key.midi_note].update(frame.timestamp_ns, probability, feat.depth_quality):
                events.append(event)
            telemetry.append({
                "midi_note": key.midi_note,
                "displacement_mm": feat.displacement_mm,
                "velocity_mm_s": feat.velocity_mm_s,
                "acceleration_mm_s2": feat.acceleration_mm_s2,
                "visible_ratio": feat.visible_ratio,
                "zone_coherence": feat.zone_coherence,
                "hand_overlap": feat.hand_overlap,
                "quality": feat.depth_quality,
                "press_probability": probability,
                "zone_deltas_mm": zone_deltas,
                "pairing_latency_ms": frame.pairing_latency_ms,
                "zones": {n: m.displacement_mm for n, m in zones.items()},
            })
        return events, telemetry
