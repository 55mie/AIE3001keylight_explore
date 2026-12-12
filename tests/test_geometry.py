import json
import numpy as np

from keylight.geometry import build_key_regions, load_key_regions


def test_key_regions_partition_quad():
    quad = np.asarray([[0, 0], [400, 0], [400, 200], [0, 200]], np.float32)
    keys = build_key_regions(quad, 4, 60)
    assert len(keys) == 4
    assert [k.midi_note for k in keys] == [60, 61, 62, 63]
    assert set(keys[0].zones) == {"front_left", "front_right", "inner_left", "inner_right", "middle", "rear"}


def test_load_manual_regions(tmp_path):
    path = tmp_path / "keys.json"
    path.write_text(json.dumps({"keys": [{"midi_note": 60, "polygon": [[0,0],[10,0],[10,30],[0,30]]}]}))
    keys = load_key_regions(str(path))
    assert len(keys) == 1
    assert keys[0].midi_note == 60


def test_overlap_ratio_counts_mask_intersection():
    from keylight.geometry import overlap_ratio
    mask = np.zeros((20, 20), dtype=np.uint8)
    mask[5:15, 5:15] = 1
    poly = np.asarray([[0, 0], [19, 0], [19, 19], [0, 19]], np.float32)
    assert 0.20 < overlap_ratio(mask, poly) < 0.30
