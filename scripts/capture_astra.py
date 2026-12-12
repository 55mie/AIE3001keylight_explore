from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from keylight.camera import AstraConfig, AstraProSource


def main() -> None:
    parser = argparse.ArgumentParser(description="Record synchronized RGB-D frames from Astra Pro")
    parser.add_argument("--seconds", type=float, default=15.0)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--output", default="data/real_sessions/session_001.npz")
    parser.add_argument("--no-registration", action="store_true")
    args = parser.parse_args()
    source = AstraProSource(AstraConfig(fps=args.fps, registration=not args.no_registration))
    rgbs, depths, timestamps, pairing_latencies = [], [], [], []
    start = time.monotonic()
    try:
        while time.monotonic() - start < args.seconds:
            frame = source.read()
            rgbs.append(frame.rgb)
            depths.append(frame.depth_mm)
            timestamps.append(frame.timestamp_ns)
            pairing_latencies.append(frame.pairing_latency_ms)
    finally:
        source.close()
    if not rgbs:
        raise SystemExit("No frames were captured")
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        rgb=np.asarray(rgbs, dtype=np.uint8),
        depth_mm=np.asarray(depths, dtype=np.uint16),
        timestamps_ns=np.asarray(timestamps, dtype=np.int64),
        pairing_latency_ms=np.asarray(pairing_latencies, dtype=np.float32),
        data_kind=np.asarray(["real_rgbd"]),
        device=np.asarray(["Orbbec Astra Pro"]),
        registration=np.asarray([not args.no_registration]),
    )
    print({"output": str(output), "frames": len(rgbs),
           "duration_s": round((timestamps[-1] - timestamps[0]) / 1e9, 3),
           "shape": list(rgbs[0].shape), "pairing_latency_p95_ms": float(np.percentile(pairing_latencies, 95)),
           "data_kind": "real_rgbd"})


if __name__ == "__main__":
    main()
