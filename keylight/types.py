from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class KeyState(str, Enum):
    IDLE = "idle"
    PRESSED = "pressed"
    UNKNOWN = "unknown"


class EventType(str, Enum):
    DOWN = "key_down"
    UP = "key_up"
    UNKNOWN = "unknown"


@dataclass(slots=True)
class RGBDFrame:
    rgb: np.ndarray
    depth_mm: np.ndarray
    timestamp_ns: int
    sequence: int = 0
    pairing_latency_ms: float = 0.0
    hand_mask: np.ndarray | None = None

    def validate(self) -> None:
        if self.rgb.ndim != 3 or self.rgb.shape[2] != 3:
            raise ValueError("rgb must have shape [H,W,3]")
        if self.depth_mm.ndim != 2 or self.depth_mm.shape != self.rgb.shape[:2]:
            raise ValueError("depth_mm must have shape [H,W] and match RGB resolution")
        if self.hand_mask is not None and self.hand_mask.shape != self.depth_mm.shape:
            raise ValueError("hand_mask must match depth resolution")
        if not np.isfinite(self.pairing_latency_ms) or self.pairing_latency_ms < 0:
            raise ValueError("pairing_latency_ms must be a finite non-negative value")


@dataclass(slots=True)
class KeyRegion:
    midi_note: int
    polygon: np.ndarray
    zones: dict[str, np.ndarray]
    index: int = 0


@dataclass(slots=True)
class ZoneMeasurement:
    name: str
    displacement_mm: float | None
    q25_mm: float | None
    q75_mm: float | None
    visible_ratio: float
    noise_mm: float
    valid_pixels: int
    total_pixels: int
    reliable: bool


@dataclass(slots=True)
class KeyFeatures:
    midi_note: int
    timestamp_ns: int
    displacement_mm: float | None
    velocity_mm_s: float | None
    acceleration_mm_s2: float | None
    visible_ratio: float
    zone_coherence: float
    hand_overlap: float
    depth_quality: float
    zones: dict[str, ZoneMeasurement] = field(default_factory=dict)


@dataclass(slots=True)
class KeyEvent:
    event: EventType
    midi_note: int
    timestamp_ns: int
    confidence: float
    sequence: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "event": self.event.value,
            "midi_note": self.midi_note,
            "timestamp_ns": self.timestamp_ns,
            "confidence": float(self.confidence),
            "sequence": self.sequence,
            "metadata": self.metadata,
        }
