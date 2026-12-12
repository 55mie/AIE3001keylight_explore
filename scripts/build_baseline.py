from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from keylight.depth import DepthBaseline


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate a per-pixel empty-key depth reference")
    parser.add_argument("session", help="RGB-D NPZ recorded with the keys at rest")
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--output", default="data/real_sessions/baseline.npz")
    args = parser.parse_args()
    session = np.load(args.session, allow_pickle=False)
    if "data_kind" not in session or session["data_kind"][0] != "real_rgbd":
        raise SystemExit("Expected a real_rgbd capture file")
    depth_all = session["depth_mm"].astype(np.float32)
    if "pairing_latency_ms" in session:
        keep = session["pairing_latency_ms"] <= 45.0
        depth_all = depth_all[keep]
    depth = depth_all[:args.frames]
    if len(depth) < 20:
        raise SystemExit(f"Need at least 20 usable empty-key frames, got {len(depth)}")
    baseline = DepthBaseline.from_empty_frames(depth)
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, median_mm=baseline.median_mm, noise_mm=baseline.noise_mm,
                        valid_mask=baseline.valid_mask, valid_count=baseline.valid_count,
                        data_kind=np.asarray(["real_rgbd_baseline"]))
    print({"output": str(output), "frames_used": len(depth),
           "valid_pixel_ratio": float(baseline.valid_mask.mean()),
           "median_noise_mm": float(np.median(baseline.noise_mm[baseline.valid_mask]))})


if __name__ == "__main__":
    main()
