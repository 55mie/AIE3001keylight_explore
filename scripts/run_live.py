from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from keylight.camera import AstraConfig, AstraProSource
from keylight.depth import DepthBaseline
from keylight.geometry import load_key_regions
from keylight.pipeline import RGBDPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run per-key RGB-D motion analysis on Astra Pro")
    parser.add_argument("--baseline", default="data/real_sessions/baseline.npz")
    parser.add_argument("--regions", default="configs/keyboard_regions.example.json")
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--output", default="data/real_sessions/predicted_events.jsonl")
    args = parser.parse_args()
    baseline_data = np.load(ROOT / args.baseline, allow_pickle=False)
    baseline = DepthBaseline(
        baseline_data["median_mm"], baseline_data["noise_mm"],
        baseline_data["valid_mask"].astype(bool), baseline_data["valid_count"],
    )
    keys = load_key_regions(str(ROOT / args.regions))
    source = AstraProSource(AstraConfig())
    pipeline = RGBDPipeline(baseline, keys, max_pairing_ms=source.config.max_pairing_ms)
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    start = __import__("time").monotonic()
    try:
        with output.open("w", encoding="utf-8") as f:
            while __import__("time").monotonic() - start < args.seconds:
                frame = source.read()
                events, telemetry = pipeline.process(frame)
                for event in events:
                    f.write(json.dumps(event.as_dict(), ensure_ascii=False) + "\n")
                if frame.sequence % 30 == 0:
                    print(json.dumps({"timestamp_ns": frame.timestamp_ns, "keys": telemetry}, ensure_ascii=False))
    finally:
        source.close()
    print({"event_log": str(output), "status": "finished"})


if __name__ == "__main__":
    main()
