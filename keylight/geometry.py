from __future__ import annotations

import cv2
import numpy as np

from .types import KeyRegion

ZONE_NAMES = ("front_left", "front_right", "inner_left", "inner_right", "middle", "rear")


def _bilinear(quad: np.ndarray, u: float, v: float) -> np.ndarray:
    tl, tr, br, bl = np.asarray(quad, dtype=np.float32).reshape(4, 2)
    top = tl * (1.0 - u) + tr * u
    bottom = bl * (1.0 - u) + br * u
    return top * (1.0 - v) + bottom * v


def sub_quad(quad: np.ndarray, u0: float, u1: float, v0: float, v1: float) -> np.ndarray:
    return np.asarray([
        _bilinear(quad, u0, v0), _bilinear(quad, u1, v0),
        _bilinear(quad, u1, v1), _bilinear(quad, u0, v1),
    ], dtype=np.float32)


def make_zones(key_quad: np.ndarray) -> dict[str, np.ndarray]:
    # Front is the side closest to the player.
    return {
        "front_left": sub_quad(key_quad, 0.04, 0.47, 0.68, 0.96),
        "front_right": sub_quad(key_quad, 0.53, 0.96, 0.68, 0.96),
        "inner_left": sub_quad(key_quad, 0.04, 0.47, 0.40, 0.66),
        "inner_right": sub_quad(key_quad, 0.53, 0.96, 0.40, 0.66),
        "middle": sub_quad(key_quad, 0.08, 0.92, 0.20, 0.38),
        "rear": sub_quad(key_quad, 0.08, 0.92, 0.04, 0.18),
    }


def build_key_regions(
    keyboard_quad: np.ndarray,
    key_count: int,
    first_midi: int = 48,
) -> list[KeyRegion]:
    quad = np.asarray(keyboard_quad, dtype=np.float32).reshape(4, 2)
    if key_count < 1:
        raise ValueError("key_count must be positive")
    keys = []
    for i in range(key_count):
        poly = sub_quad(quad, i / key_count, (i + 1) / key_count, 0.0, 1.0)
        keys.append(KeyRegion(first_midi + i, poly, make_zones(poly), i))
    return keys


def polygon_mask(shape: tuple[int, int], polygon: np.ndarray) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(mask, [np.round(polygon).astype(np.int32)], 1)
    return mask.astype(bool)


def overlap_ratio(mask: np.ndarray | None, polygon: np.ndarray) -> float:
    if mask is None:
        return 0.0
    region_mask = polygon_mask(mask.shape, polygon)
    area = int(region_mask.sum())
    return float(np.logical_and(mask > 0, region_mask).sum() / max(1, area))


def load_key_regions(path: str) -> list[KeyRegion]:
    """Load manually specified image-space polygons; no automatic key calibration is implied."""
    import json
    from pathlib import Path

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    keys = []
    for i, item in enumerate(payload.get("keys", [])):
        polygon = np.asarray(item["polygon"], dtype=np.float32).reshape(4, 2)
        zones = make_zones(polygon)
        keys.append(KeyRegion(int(item["midi_note"]), polygon, zones, int(item.get("index", i))))
    if not keys:
        raise ValueError("The keyboard-region configuration contains no keys")
    return keys
