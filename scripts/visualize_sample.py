from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description="Visualize one RGB-D clip and its local motion features")
    parser.add_argument("--dataset", default="data/sensor_test_v1.npz")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--output", default="experiments/figures/sample_rgbd_motion.png")
    args = parser.parse_args()
    data = np.load(ROOT / args.dataset, allow_pickle=False)
    clip = data["clips"][args.index].astype(np.float32)
    features = data["features"][args.index]
    label = str(data["class_names"][int(data["labels"][args.index])])
    t = np.arange(len(clip))

    fig = plt.figure(figsize=(13, 7.2), constrained_layout=True)
    grid = fig.add_gridspec(3, 1, height_ratios=[1.15, 1.0, 1.15], hspace=0.38)
    rgb_grid = grid[0].subgridspec(1, len(clip), wspace=0.04)
    for i in range(len(clip)):
        ax = fig.add_subplot(rgb_grid[0, i])
        rgb = np.moveaxis(clip[i, :3], 0, -1)
        ax.imshow(np.clip(rgb, 0, 1), aspect="auto")
        ax.set_title(f"t{i}", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])


    depth_grid = grid[1].subgridspec(1, len(clip), wspace=0.04)
    for i in range(len(clip)):
        ax = fig.add_subplot(depth_grid[0, i])
        im = ax.imshow(clip[i, 3] * 16.0, cmap="coolwarm", vmin=-35, vmax=8, aspect="auto")
        ax.set_xticks([])
        ax.set_yticks([])
    cbar = fig.colorbar(im, ax=fig.axes[-len(clip):], fraction=0.018, pad=0.01)
    cbar.set_label("Depth residual (mm)", fontsize=8)


    ax = fig.add_subplot(grid[2])
    for k in range(4):
        base = k * 6
        ax.plot(t, features[:, base], marker="o", linewidth=1.5, label=f"key {k+1} displacement")
    ax.set_xlabel("Frame index")
    ax.set_ylabel("Normalized displacement")
    ax.set_title("Local key motion features")
    ax.grid(alpha=0.25)
    ax.legend(ncol=4, fontsize=8)
    ax2 = ax.twinx()
    for k in range(4):
        ax2.plot(t, features[:, k * 6 + 2], linestyle="--", alpha=0.45, linewidth=1,
                 label=f"key {k+1} visibility")
    ax2.set_ylabel("Visible ratio")
    ax2.set_ylim(0, 1.05)
    fig.suptitle(f"RGB-D clip and motion evidence | reference={label}", fontsize=13)
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print({"output": str(output), "index": args.index, "label": label})


if __name__ == "__main__":
    main()
