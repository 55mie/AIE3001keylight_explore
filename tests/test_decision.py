from keylight.decision import KeyDecision
from keylight.types import EventType


def test_press_and_release_hysteresis():
    machine = KeyDecision(60, confirm_frames=2, min_gap_ms=0)
    assert machine.update(1_000_000_000, 0.9, 0.8) == []
    down = machine.update(1_033_000_000, 0.9, 0.8)
    assert len(down) == 1 and down[0].event == EventType.DOWN
    assert machine.update(1_066_000_000, 0.1, 0.8) == []
    up = machine.update(1_099_000_000, 0.1, 0.8)
    assert len(up) == 1 and up[0].event == EventType.UP


def test_occlusion_timeout_is_not_a_release():
    machine = KeyDecision(60, confirm_frames=1, min_gap_ms=0, unknown_timeout_ms=50)
    down = machine.update(1_000_000_000, 0.9, 0.8)
    assert down[0].event == EventType.DOWN
    unknown = machine.update(1_100_000_000, 0.5, 0.0)
    assert len(unknown) == 1
    assert unknown[0].event == EventType.UNKNOWN


def test_low_quality_evidence_does_not_trigger_press():
    machine = KeyDecision(60, confirm_frames=1, min_gap_ms=0)
    assert machine.update(1_000_000_000, 0.99, 0.05) == []
