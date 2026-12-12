from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from keylight.dataset import SensorConditionedDatasetGenerator, SensorDatasetConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the RGB-D sensor-condition benchmark")
    parser.add_argument("--output", default="data/sensor_test_v1.npz")
    parser.add_argument("--sessions", type=int, default=12)
    parser.add_argument("--samples-per-class", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261110)
    args = parser.parse_args()
    cfg = SensorDatasetConfig(
        sessions=args.sessions,
        samples_per_class_per_session=args.samples_per_class,
        seed=args.seed,
    )
    dataset = SensorConditionedDatasetGenerator(cfg).build()
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **dataset)
    print({
        "output": str(output),
        "samples": int(len(dataset["labels"])),
        "clips_shape": dataset["clips"].shape,
        "features_shape": dataset["features"].shape,
        "classes": dataset["class_names"].tolist(),
        "groups": np.unique(dataset["groups"]).tolist(),
        "data_kind": dataset["data_kind"].tolist(),
    })


if __name__ == "__main__":
    main()
