from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import warnings

from .types import KeyRegion, ZoneMeasurement


@dataclass(slots=True)
class DepthBaseline:
    median_mm: np.ndarray
    noise_mm: np.ndarray
    valid_mask: np.ndarray
    valid_count: np.ndarray

    @classmethod
    def from_empty_frames(
        cls,
        frames: np.ndarray,
        min_valid_ratio: float = 0.70,
        max_noise_mm: float = 5.0,
        min_stable_frames: int = 20,
    ) -> "DepthBaseline":
        stack = np.asarray(frames, dtype=np.float32)
        if stack.ndim != 3 or len(stack) < min_stable_frames:
            raise ValueError(f"frames must be [N,H,W] with at least {min_stable_frames} frames")
        valid = np.isfinite(stack) & (stack > 0)
        clean = np.where(valid, stack, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            median = np.nanmedian(clean, axis=0)
            mad = np.nanmedian(np.abs(clean - median[None]), axis=0)
        count = valid.sum(axis=0).astype(np.uint16)
        noise = 1.4826 * mad
        stable = (count >= max(min_stable_frames, int(np.ceil(min_valid_ratio * len(stack)))))
        stable &= np.isfinite(median) & np.isfinite(noise) & (noise <= max_noise_mm)
        return cls(
            np.nan_to_num(median, nan=0.0).astype(np.float32),
            np.nan_to_num(noise, nan=999.0).astype(np.float32),
            stable.astype(bool),
            count,
        )


def _polygon_crop(poly: np.ndarray, shape: tuple[int, int]):
    points = np.round(np.asarray(poly)).astype(np.int32)
    x, y, w, h = cv2.boundingRect(points)
    height, width = shape
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(width, x + w), min(height, y + h)
    if x1 <= x0 or y1 <= y0:
        return None
    local = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.fillPoly(local, [points - np.array([x0, y0])], 1)
    return x0, y0, x1, y1, local.astype(bool)


def measure_zone(
    depth_mm: np.ndarray,
    baseline: DepthBaseline,
    polygon: np.ndarray,
    hand_mask: np.ndarray | None,
    name: str,
    min_pixels: int = 6,
    min_visible_ratio: float = 0.22,
) -> ZoneMeasurement:
    crop = _polygon_crop(polygon, depth_mm.shape)
    if crop is None:
        return ZoneMeasurement(name, None, None, None, 0.0, 999.0, 0, 0, False)
    x0, y0, x1, y1, region_mask = crop
    current = np.asarray(depth_mm[y0:y1, x0:x1], dtype=np.float32)
    base = baseline.median_mm[y0:y1, x0:x1]
    noise = baseline.noise_mm[y0:y1, x0:x1]
    stable = baseline.valid_mask[y0:y1, x0:x1]
    valid = region_mask & stable & np.isfinite(current) & (current > 0)
    if hand_mask is not None:
        valid &= hand_mask[y0:y1, x0:x1] == 0

    delta = current - base
    # Reject foreground returns and isolated multipath spikes, not coherent key motion.
    foreground = delta < -np.maximum(4.0, 3.0 * noise)
    too_far = delta > 35.0
    valid &= ~foreground & ~too_far
    values = delta[valid]
    total = int(region_mask.sum())
    ratio = len(values) / max(1, total)
    sigma = float(np.median(noise[region_mask & stable])) if np.any(region_mask & stable) else 999.0
    if len(values) < min_pixels or ratio < min_visible_ratio:
        return ZoneMeasurement(name, None, None, None, ratio, sigma, len(values), total, False)

    # Winsorization limits isolated depth spikes while retaining coherent displacement.
    lo, hi = np.percentile(values, [10, 90])
    values = np.clip(values, lo, hi)
    q25, med, q75 = np.percentile(values, [25, 50, 75])
    spread_limit = max(4.0, 3.0 * sigma)
    reliable = bool((q75 - q25) <= spread_limit)
    return ZoneMeasurement(
        name, float(med) if reliable else None, float(q25), float(q75),
        float(ratio), sigma, len(values), total, reliable,
    )


def measure_key(
    depth_mm: np.ndarray,
    baseline: DepthBaseline,
    key: KeyRegion,
    hand_mask: np.ndarray | None = None,
) -> tuple[float | None, float, dict[str, ZoneMeasurement]]:
    zones = {
        name: measure_zone(depth_mm, baseline, poly, hand_mask, name)
        for name, poly in key.zones.items()
    }
    good = [m for m in zones.values() if m.reliable and m.displacement_mm is not None]
    total = sum(m.total_pixels for m in zones.values())
    valid = sum(m.valid_pixels for m in good)
    visible = valid / max(1, total)
    if len(good) < 2:
        return None, float(visible), zones
    displacement = float(np.median([m.displacement_mm for m in good]))
    return displacement, float(visible), zones
