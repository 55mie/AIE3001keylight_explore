from __future__ import annotations

from dataclasses import dataclass

from .types import EventType, KeyEvent, KeyState


@dataclass(slots=True)
class KeyRuntime:
    state: KeyState = KeyState.IDLE
    press_count: int = 0
    release_count: int = 0
    last_valid_ns: int = 0
    last_event_ns: int = 0


class KeyDecision:
    """Hysteresis and temporal confirmation. Missing depth is UNKNOWN, never a release."""

    def __init__(self, midi_note: int, press_threshold: float = 0.72, release_threshold: float = 0.30,
                 confirm_frames: int = 2, min_gap_ms: float = 45.0, unknown_timeout_ms: float = 300.0):
        self.midi_note = midi_note
        self.press_threshold = press_threshold
        self.release_threshold = release_threshold
        self.confirm_frames = confirm_frames
        self.min_gap_ns = int(min_gap_ms * 1e6)
        self.unknown_timeout_ns = int(unknown_timeout_ms * 1e6)
        self.runtime = KeyRuntime()
        self.sequence = 0

    def update(self, timestamp_ns: int, press_probability: float, quality: float) -> list[KeyEvent]:
        r = self.runtime
        events = []
        observable = quality >= 0.20
        if not observable:
            r.press_count = r.release_count = 0
            if r.state == KeyState.PRESSED and r.last_valid_ns and timestamp_ns - r.last_valid_ns > self.unknown_timeout_ns:
                r.state = KeyState.UNKNOWN
                self.sequence += 1
                events.append(KeyEvent(EventType.UNKNOWN, self.midi_note, timestamp_ns, 0.0,
                                       self.sequence, {"reason": "occlusion_timeout"}))
            return events

        r.last_valid_ns = timestamp_ns
        if r.state != KeyState.PRESSED:
            r.press_count = r.press_count + 1 if press_probability >= self.press_threshold else 0
            if r.press_count >= self.confirm_frames and timestamp_ns - r.last_event_ns >= self.min_gap_ns:
                r.state = KeyState.PRESSED
                r.press_count = r.release_count = 0
                r.last_event_ns = timestamp_ns
                self.sequence += 1
                events.append(KeyEvent(EventType.DOWN, self.midi_note, timestamp_ns,
                                       float(press_probability), self.sequence))
        else:
            r.release_count = r.release_count + 1 if press_probability <= self.release_threshold else 0
            if r.release_count >= self.confirm_frames:
                r.state = KeyState.IDLE
                r.press_count = r.release_count = 0
                r.last_event_ns = timestamp_ns
                self.sequence += 1
                events.append(KeyEvent(EventType.UP, self.midi_note, timestamp_ns,
                                       float(1.0 - press_probability), self.sequence))
        return events
