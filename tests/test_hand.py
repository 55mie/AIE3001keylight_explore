import numpy as np
from keylight.hand import HandKinematics


def _landmarks(x):
    pts = []
    for i in range(21):
        pts.append((x + (i % 5) * 0.01, 0.4 + (i // 5) * 0.01, 0.0))
    return pts


def test_hand_kinematics_tracks_palm_velocity():
    tracker = HandKinematics()
    tracker.update([_landmarks(0.1)], 1_000_000_000)
    result = tracker.update([_landmarks(0.2)], 1_100_000_000)
    assert len(result) == 1
    assert np.linalg.norm(result[0]["palm_velocity"]) > 0
