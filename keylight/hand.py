from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


class HandLandmarkDetector:
    """Optional MediaPipe Tasks wrapper. Hand cues are auxiliary evidence only."""

    def __init__(self, model_path: str | Path, max_hands: int = 2):
        try:
            import mediapipe as mp
        except ImportError as exc:
            raise RuntimeError("Install the optional 'mediapipe' dependency first") from exc
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        self.mp = mp

    def detect(self, rgb: np.ndarray, timestamp_ms: int) -> dict:
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        result = self.detector.detect_for_video(image, timestamp_ms)
        height, width = rgb.shape[:2]
        mask = np.zeros((height, width), dtype=np.uint8)
        landmarks = []
        scores = []
        for hand in result.hand_landmarks:
            pts = np.asarray([(int(p.x * width), int(p.y * height)) for p in hand], dtype=np.int32)
            landmarks.append([(float(p.x), float(p.y), float(p.z)) for p in hand])
            if len(pts):
                hull = cv2.convexHull(pts)
                cv2.fillConvexPoly(mask, hull, 255)
                for a, b in ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
                             (0, 9), (9, 10), (10, 11), (11, 12), (0, 13), (13, 14),
                             (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)):
                    cv2.line(mask, tuple(pts[a]), tuple(pts[b]), 255, 11)
        for row in getattr(result, "handedness", []):
            if row:
                scores.append(float(getattr(row[0], "score", 0.0)))
        return {"mask": mask, "landmarks": landmarks, "confidence": float(np.mean(scores)) if scores else 0.0}


class HandKinematics:
    """Track palm and fingertip motion without forcing uncertain finger identities."""

    FINGERTIPS = (4, 8, 12, 16, 20)
    PALM = (0, 5, 9, 13, 17)

    def __init__(self, max_gap_ms: float = 180.0):
        self.max_gap_ns = int(max_gap_ms * 1e6)
        self.previous: dict[int, tuple[int, np.ndarray, np.ndarray, np.ndarray]] = {}

    def update(self, hands: list[list[tuple[float, float, float]]], timestamp_ns: int) -> list[dict]:
        output = []
        for hand_id, points in enumerate(hands):
            if len(points) < 21:
                continue
            arr = np.asarray(points, dtype=np.float32)
            palm = arr[list(self.PALM), :2].mean(axis=0)
            old = self.previous.get(hand_id)
            if old is None or timestamp_ns - old[0] > self.max_gap_ns:
                velocity = np.zeros(2, dtype=np.float32)
                acceleration = np.zeros(2, dtype=np.float32)
                tip_speed = np.zeros(5, dtype=np.float32)
            else:
                dt = max((timestamp_ns - old[0]) / 1e9, 1e-4)
                velocity = (palm - old[1]) / dt
                acceleration = (velocity - old[2]) / dt
                tip_speed = np.linalg.norm(arr[list(self.FINGERTIPS), :2] - old[3], axis=1) / dt if len(old) > 3 else np.zeros(5)
            self.previous[hand_id] = (timestamp_ns, palm, velocity, arr[list(self.FINGERTIPS), :2].copy())
            output.append({
                "hand_id": hand_id,
                "palm_xy": palm.tolist(),
                "palm_velocity": velocity.tolist(),
                "palm_acceleration": acceleration.tolist(),
                "fingertip_speed": np.asarray(tip_speed).tolist(),
            })
        stale = [k for k, v in self.previous.items() if timestamp_ns - v[0] > 3 * self.max_gap_ns]
        for k in stale:
            del self.previous[k]
        return output
