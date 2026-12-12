import numpy as np

from keylight.depth import DepthBaseline
from keylight.geometry import build_key_regions
from keylight.pipeline import RGBDPipeline
from keylight.types import EventType, RGBDFrame


def test_pipeline_emits_press_and_release_edges():
    h, w = 60, 200
    empty = np.full((24, h, w), 520.0, dtype=np.float32)
    baseline = DepthBaseline.from_empty_frames(empty)
    quad = np.asarray([[10, 5], [190, 5], [190, 55], [10, 55]], np.float32)
    keys = build_key_regions(quad, 4, 60)
    pipeline = RGBDPipeline(baseline, keys[:1])
    rgb = np.full((h, w, 3), 220, dtype=np.uint8)
    down = []
    for i in range(3):
        depth = np.full((h, w), 520.0, dtype=np.float32)
        depth[5:55, 10:55] += 5.0
        events, _ = pipeline.process(RGBDFrame(rgb, depth, 1_000_000_000 + i * 33_000_000, i))
        down.extend(events)
    assert any(e.event == EventType.DOWN for e in down)

    up = []
    for i in range(3, 6):
        depth = np.full((h, w), 520.0, dtype=np.float32)
        events, _ = pipeline.process(RGBDFrame(rgb, depth, 1_000_000_000 + i * 33_000_000, i))
        up.extend(events)
    assert any(e.event == EventType.UP for e in up)


def test_pipeline_rejects_non_monotonic_timestamps():
    import pytest
    h, w = 60, 200
    baseline = DepthBaseline.from_empty_frames(np.full((24, h, w), 520.0, np.float32))
    quad = np.asarray([[10, 5], [190, 5], [190, 55], [10, 55]], np.float32)
    pipeline = RGBDPipeline(baseline, build_key_regions(quad, 4, 60)[:1])
    rgb = np.full((h, w, 3), 220, np.uint8)
    depth = np.full((h, w), 520.0, np.float32)
    pipeline.process(RGBDFrame(rgb, depth, 2_000_000_000, 0))
    with pytest.raises(ValueError):
        pipeline.process(RGBDFrame(rgb, depth, 1_000_000_000, 1))


def test_pipeline_drops_slow_rgbd_pair_without_emitting_events():
    h, w = 60, 200
    baseline = DepthBaseline.from_empty_frames(np.full((24, h, w), 520.0, np.float32))
    quad = np.asarray([[10, 5], [190, 5], [190, 55], [10, 55]], np.float32)
    pipeline = RGBDPipeline(baseline, build_key_regions(quad, 4, 60), max_pairing_ms=45.0)
    frame = RGBDFrame(np.zeros((h, w, 3), np.uint8), np.full((h, w), 520.0, np.float32),
                      1_000_000_000, 0, pairing_latency_ms=52.0)
    events, telemetry = pipeline.process(frame)
    assert events == []
    assert telemetry[0]["reason"] == "rgbd_pairing_latency"
