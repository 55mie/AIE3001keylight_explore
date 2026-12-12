from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, precision_recall_curve,
)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from keylight.fusion import reliability_fusion, softmax, depth_rule_logits
from keylight.models import RGBDKeyCNN, MotionTCN


def train_cnn(x_train, y_train, h_train, x_test, y_test, h_test, channels: int, seed: int, epochs: int):
    torch.manual_seed(seed)
    model = RGBDKeyCNN(frames=x_train.shape[1], channels=channels, key_classes=5, hand_classes=3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2e-4)
    loss_key, loss_hand = nn.CrossEntropyLoss(), nn.CrossEntropyLoss()
    loader = DataLoader(
        TensorDataset(x_train, y_train, h_train), batch_size=48, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    history = []
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for x, y, hand in loader:
            optimizer.zero_grad(set_to_none=True)
            key_logits, hand_logits = model(x)
            loss = loss_key(key_logits, y) + 0.22 * loss_hand(hand_logits, hand)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
            total += float(loss.detach()) * len(y)
        model.eval()
        with torch.no_grad():
            pred, hand_pred = model(x_test)
            acc = float((pred.argmax(1) == y_test).float().mean())
            hacc = float((hand_pred.argmax(1) == h_test).float().mean())
        history.append({"epoch": epoch + 1, "loss": total / len(x_train),
                        "validation_accuracy": acc, "hand_accuracy": hacc})
    model.eval()
    with torch.no_grad():
        key_logits, hand_logits = model(x_test)
    return model, key_logits.cpu().numpy(), hand_logits.cpu().numpy(), history


def train_tcn(x_train, y_train, h_train, x_test, y_test, h_test, seed: int, epochs: int):
    torch.manual_seed(seed)
    model = MotionTCN(feature_count=x_train.shape[-1], key_classes=5, hand_classes=3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2e-4)
    key_loss, hand_loss = nn.CrossEntropyLoss(), nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(x_train, y_train, h_train), batch_size=48, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    history = []
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for x, y, hand in loader:
            optimizer.zero_grad(set_to_none=True)
            key_logits, hand_logits = model(x)
            loss = key_loss(key_logits, y) + 0.22 * hand_loss(hand_logits, hand)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()
            total += float(loss.detach()) * len(y)
        model.eval()
        with torch.no_grad():
            pred, hpred = model(x_test)
            acc = float((pred.argmax(1) == y_test).float().mean())
            hacc = float((hpred.argmax(1) == h_test).float().mean())
        history.append({"epoch": epoch + 1, "loss": total / len(x_train),
                        "validation_accuracy": acc, "hand_accuracy": hacc})
    model.eval()
    with torch.no_grad():
        key_logits, hand_logits = model(x_test)
    return model, key_logits.cpu().numpy(), hand_logits.cpu().numpy(), history


def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, seed: int = 2026) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    values = []
    for _ in range(1000):
        idx = rng.integers(0, n, n)
        values.append(accuracy_score(y_true[idx], y_pred[idx]))
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def metric_row(name: str, y_true: np.ndarray, y_pred: np.ndarray,
               hand_true=None, hand_pred=None) -> dict:
    row = {
        "method": name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "accuracy_ci95": bootstrap_ci(y_true, y_pred),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    if hand_true is not None and hand_pred is not None:
        row["hand_action_accuracy"] = float(accuracy_score(hand_true, hand_pred))
        row["hand_action_macro_f1"] = float(f1_score(hand_true, hand_pred, average="macro", zero_division=0))
    return row


def plot_results(methods, confusion, class_names, histories, fused, y_true, conditions, figure_dir):
    import matplotlib.pyplot as plt

    names = [m["method"] for m in methods]
    accs = [m["accuracy"] for m in methods]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    bars = ax.bar(names, accs)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy")
    ax.set_title("Grouped evaluation: RGB, depth and temporal models")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.012, f"{value:.1%}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(figure_dir / "model_comparison.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(confusion, interpolation="nearest")
    ax.set_title("Late-fusion confusion matrix")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Reference class")
    ax.set_xticks(range(len(class_names)), class_names, rotation=30, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(figure_dir / "confusion_matrix.png", dpi=180)
    plt.close(fig)

    for field, title, filename in ((1, "Occlusion severity", "occlusion_sensitivity.png"),
                                   (0, "Depth noise level", "noise_sensitivity.png")):
        values = conditions[:, field]
        if field == 1:
            bins = [0.0, 0.55, 0.72, 0.85, 1.01]
            labels = ["<0.55", "0.55–0.72", "0.72–0.85", ">=0.85"]
        else:
            bins = [0.0, 5.0, 6.0, 7.0, 10.0]
            labels = ["<5mm", "5–6mm", "6–7mm", ">=7mm"]
        acc_by_bin = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            idx = (values >= lo) & (values < hi)
            acc_by_bin.append(float(np.mean(fused.argmax(1)[idx] == y_true[idx])) if idx.any() else np.nan)
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        ax.plot(labels, acc_by_bin, marker="o")
        ax.set_ylim(0, 1)
        ax.set_xlabel(title)
        ax.set_ylabel("Accuracy")
        ax.set_title(f"Recognition sensitivity to {title.lower()}")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(figure_dir / filename, dpi=180)
        plt.close(fig)

    # One-vs-rest PR curves show which note classes remain separable under heavy corruption.
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for cls, label in enumerate(class_names):
        binary = (y_true == cls).astype(np.int32)
        precision, recall, _ = precision_recall_curve(binary, fused[:, cls])
        ap = average_precision_score(binary, fused[:, cls])
        ax.plot(recall, precision, label=f"{label} (AP={ap:.2f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Late-fusion one-vs-rest precision-recall")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(figure_dir / "precision_recall.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name in ("RGB-CNN", "Depth-CNN", "RGB-D-CNN", "Motion-TCN"):
        if name in histories:
            h = histories[name]
            ax.plot([v["epoch"] for v in h], [v["validation_accuracy"] for v in h], marker="o", label=name)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation accuracy")
    ax.set_ylim(0, 1)
    ax.set_title("Training trace on the held-out groups")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(figure_dir / "training_curves.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run grouped RGB-D model comparison and ablations")
    parser.add_argument("--dataset", default="data/sensor_test_v1.npz")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261112)
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = np.load(ROOT / args.dataset, allow_pickle=False)
    groups = data["groups"]
    train_mask = groups < np.quantile(np.unique(groups), 0.75)
    test_mask = ~train_mask
    y = torch.tensor(data["labels"], dtype=torch.long)
    hy = torch.tensor(data["hand_labels"], dtype=torch.long)
    y_train, y_test = y[train_mask], y[test_mask]
    h_train, h_test = hy[train_mask], hy[test_mask]
    clips = data["clips"].astype(np.float32)
    features = data["features"].astype(np.float32)
    # Normalization statistics are fitted on training sessions only.
    mean = features[train_mask].mean(axis=(0, 1), keepdims=True)
    std = features[train_mask].std(axis=(0, 1), keepdims=True) + 1e-3
    features = np.clip((features - mean) / std, -5, 5)
    x_test = torch.tensor(clips[test_mask], dtype=torch.float32)
    x_train_all = torch.tensor(clips[train_mask], dtype=torch.float32)
    f_train = torch.tensor(features[train_mask], dtype=torch.float32)
    f_test = torch.tensor(features[test_mask], dtype=torch.float32)
    class_names = data["class_names"].tolist()

    methods, histories, logits, models = [], {}, {}, {}
    started = time.perf_counter()
    for name, channels, sl in (("RGB-CNN", 3, slice(0, 3)),
                               ("Depth-CNN", 1, slice(3, 4)),
                               ("RGB-D-CNN", 4, slice(0, 4))):
        trained_model, key_logits, hand_logits, hist = train_cnn(
            x_train_all[:, :, sl], y_train, h_train, x_test[:, :, sl], y_test, h_test,
            channels, args.seed, args.epochs,
        )
        logits[name], models[name], histories[name] = key_logits, trained_model, hist
        methods.append(metric_row(name, y_test.numpy(), key_logits.argmax(1),
                                  h_test.numpy(), hand_logits.argmax(1)))

    trained_tcn, tcn_logits, tcn_hand_logits, tcn_hist = train_tcn(
        f_train, y_train, h_train, f_test, y_test, h_test, args.seed + 1, args.epochs,
    )
    logits["Motion-TCN"], models["Motion-TCN"], histories["Motion-TCN"] = tcn_logits, trained_tcn, tcn_hist
    methods.append(metric_row("Motion-TCN", y_test.numpy(), tcn_logits.argmax(1),
                              h_test.numpy(), tcn_hand_logits.argmax(1)))

    raw_test_features = data["features"][test_mask]
    fused = []
    for i in range(len(y_test)):
        sample = raw_test_features[i]
        validity = float(np.clip(np.mean(sample[:, 2:24:6]), 0, 1))
        hand_occ = float(np.clip(np.mean(sample[:, 5:24:6]), 0, 1))
        probs, _ = reliability_fusion(logits["RGB-D-CNN"][i], tcn_logits[i], validity, hand_occ)
        fused.append(probs)
    fused = np.asarray(fused)
    methods.append(metric_row("Late-Fusion", y_test.numpy(), fused.argmax(1)))

    # Transparent baseline: the maximum local displacement is treated as the selected key.
    rule_pred = [int(depth_rule_logits(sample[-3:]).argmax()) for sample in raw_test_features]
    methods.insert(0, metric_row("Depth-Rule", y_test.numpy(), np.asarray(rule_pred)))

    ablation_rows = []
    for name, keep in (
        ("TCN-no-velocity", [j for j in range(28) if j % 6 != 4 or j >= 24]),
        ("TCN-no-hand", [j for j in range(28) if j % 6 != 5 or j >= 24]),
    ):
        _, ab_logits, ab_hand, ab_hist = train_tcn(
            f_train[:, :, keep], y_train, h_train, f_test[:, :, keep], y_test, h_test,
            args.seed + len(ablation_rows) + 10, args.epochs,
        )
        row = metric_row(name, y_test.numpy(), ab_logits.argmax(1))
        ablation_rows.append(row)
        histories[name] = ab_hist
    methods.extend(ablation_rows)

    output_dir = ROOT / "experiments" / "results"
    figure_dir = ROOT / "experiments" / "figures"
    model_dir = ROOT / "models"
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    y_np = y_test.numpy()
    cm = confusion_matrix(y_np, fused.argmax(1), labels=list(range(len(class_names))))
    result = {
        "experiment": "grouped_rgbd_sensor_benchmark_v1",
        "data_kind": data["data_kind"].tolist(),
        "sensor_model": data["sensor_model"].tolist(),
        "seed": args.seed,
        "train_groups": np.unique(groups[train_mask]).tolist(),
        "test_groups": np.unique(groups[test_mask]).tolist(),
        "train_samples": int(train_mask.sum()),
        "test_samples": int(test_mask.sum()),
        "epochs": args.epochs,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "class_names": class_names,
        "class_counts_test": {name: int(np.sum(y_np == i)) for i, name in enumerate(class_names)},
        "test_noise_mean_mm": float(np.mean(data["sensor_conditions"][test_mask, 0])),
        "test_occlusion_parameter_mean": float(np.mean(data["sensor_conditions"][test_mask, 1])),
        "test_invalid_depth_rate_mean": float(np.mean(data["sensor_conditions"][test_mask, 2])),
        "metrics": methods,
        "confusion_matrix_late_fusion": cm.tolist(),
        "histories": histories,
    }
    (output_dir / "benchmark_v1.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (output_dir / "benchmark_v1.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fields = sorted({k for row in methods for k in row})
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(methods)
    np.savez_compressed(
        output_dir / "predictions_v1.npz", y_true=y_np, fused_probabilities=fused,
        cnn_logits=logits["RGB-D-CNN"], tcn_logits=tcn_logits,
        test_groups=groups[test_mask], sensor_conditions=data["sensor_conditions"][test_mask],
    )
    for model_name, model in models.items():
        torch.save({
            "state_dict": model.state_dict(), "model": model_name,
            "data_kind": data["data_kind"].tolist(),
            "train_groups": np.unique(groups[train_mask]).tolist(),
            "test_groups": np.unique(groups[test_mask]).tolist(),
            "seed": args.seed,
        }, model_dir / (model_name.lower().replace("-", "_") + ".pt"))
    np.savez_compressed(model_dir / "feature_normalization.npz", mean=mean, std=std)

    plot_results(methods, cm, class_names, histories, fused, y_np,
                 data["sensor_conditions"][test_mask], figure_dir)
    print(json.dumps({
        "elapsed_seconds": result["elapsed_seconds"],
        "train_samples": result["train_samples"],
        "test_samples": result["test_samples"],
        "metrics": methods,
    }, indent=2))


if __name__ == "__main__":
    main()
