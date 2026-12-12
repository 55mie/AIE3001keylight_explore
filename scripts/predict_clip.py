from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from keylight.inference import KeyLightInference


def main() -> None:
    parser = argparse.ArgumentParser(description="Run trained CNN/TCN inference on a benchmark clip")
    parser.add_argument("--dataset", default="data/sensor_test_v1.npz")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--models", default="models")
    args = parser.parse_args()
    data = np.load(ROOT / args.dataset, allow_pickle=False)
    if args.index < 0 or args.index >= len(data["labels"]):
        raise SystemExit("sample index out of range")
    model = KeyLightInference(ROOT / args.models)
    prediction = model.predict(data["clips"][args.index].astype(np.float32), data["features"][args.index])
    print({"reference": data["class_names"][int(data["labels"][args.index])], **prediction})


if __name__ == "__main__":
    main()
