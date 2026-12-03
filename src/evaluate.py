import argparse
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from train import UNet, WeightedBCEDiceLoss, load_config


def compute_metrics_from_counts(
    tp: float,
    fp: float,
    tn: float,
    fn: float,
    eps: float = 1e-7,
) -> dict[str, float]:
    total = tp + fp + tn + fn
    iou = tp / (tp + fp + fn + eps)
    dice = (2.0 * tp) / (2.0 * tp + fp + fn + eps)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    accuracy = (tp + tn) / (total + eps)
    specificity = tn / (tn + fp + eps)

    return {
        "iou": float(iou),
        "dice": float(dice),
        "precision": float(precision),
        "recall": float(recall),
        "accuracy": float(accuracy),
        "specificity": float(specificity),
    }


@torch.no_grad()
def evaluate_test_set(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    threshold: float,
    sweep_thresholds: list[float],
) -> dict:
    model.eval()
    total_loss = 0.0
    batches = 0

    tp = 0.0
    fp = 0.0
    tn = 0.0
    fn = 0.0

    sweep_counts = {
        th: {"tp": 0.0, "fp": 0.0, "tn": 0.0, "fn": 0.0}
        for th in sweep_thresholds
    }

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device, non_blocking=True)
        y_batch = y_batch.to(device, non_blocking=True)
        y_bin = (y_batch > 0.5).float()

        logits = model(x_batch)
        loss = criterion(logits, y_bin)
        total_loss += float(loss.item())
        batches += 1

        probs = torch.sigmoid(logits)
        preds = (probs >= threshold).float()

        tp += float(torch.sum(preds * y_bin).item())
        fp += float(torch.sum(preds * (1.0 - y_bin)).item())
        tn += float(torch.sum((1.0 - preds) * (1.0 - y_bin)).item())
        fn += float(torch.sum((1.0 - preds) * y_bin).item())

        for th, counts in sweep_counts.items():
            th_preds = (probs >= th).float()
            counts["tp"] += float(torch.sum(th_preds * y_bin).item())
            counts["fp"] += float(torch.sum(th_preds * (1.0 - y_bin)).item())
            counts["tn"] += float(torch.sum((1.0 - th_preds) * (1.0 - y_bin)).item())
            counts["fn"] += float(torch.sum((1.0 - th_preds) * y_bin).item())

    metrics = compute_metrics_from_counts(tp=tp, fp=fp, tn=tn, fn=fn)
    metrics["loss"] = float(total_loss / max(batches, 1))

    threshold_sweep = {}
    for th in sweep_thresholds:
        c = sweep_counts[th]
        threshold_sweep[f"{th:.2f}"] = compute_metrics_from_counts(
            tp=c["tp"], fp=c["fp"], tn=c["tn"], fn=c["fn"]
        )

    return {
        "threshold": float(threshold),
        "metrics": metrics,
        "confusion_counts": {
            "tp": int(tp),
            "fp": int(fp),
            "tn": int(tn),
            "fn": int(fn),
        },
        "threshold_sweep": threshold_sweep,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained mineral segmentation checkpoint on test patches."
    )
    parser.add_argument(
        "--config", default="configs/config.yaml", help="Path to YAML config."
    )
    parser.add_argument(
        "--data-dir",
        default="data/processed",
        help="Directory containing X_test.npy and y_test.npy.",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Optional path to model checkpoint (defaults to <output.directory>/best_model.pt).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional probability threshold override (defaults to prediction.threshold in config).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    expected_channels = int(cfg["data"]["input_channels"])
    out_channels = int(cfg["data"]["output_channels"])

    batch_size = int(cfg.get("training", {}).get("batch_size", 16))
    pos_weight = float(cfg.get("training", {}).get("positive_class_weight", 45.0))
    config_threshold = float(cfg.get("prediction", {}).get("threshold", 0.30))
    threshold = float(args.threshold) if args.threshold is not None else config_threshold

    out_dir = Path(cfg["output"]["directory"])
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = (
        Path(args.checkpoint) if args.checkpoint else out_dir / "best_model.pt"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    data_dir = Path(args.data_dir)
    x_test_path = data_dir / "X_test.npy"
    y_test_path = data_dir / "y_test.npy"
    if not x_test_path.exists() or not y_test_path.exists():
        raise FileNotFoundError(
            f"Test patch files not found in {data_dir}. Expected X_test.npy and y_test.npy."
        )

    x_test = np.load(x_test_path)
    y_test = np.load(y_test_path)

    test_ds = TensorDataset(
        torch.from_numpy(x_test).float(),
        torch.from_numpy(y_test).float(),
    )
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device)

    arch = str(
        checkpoint.get("architecture") or cfg["model"]["architecture"]
    ).lower()
    if arch not in {"unet", "attention_unet", "residual_unet"}:
        raise ValueError(
            f"Unsupported architecture '{arch}'. Expected unet, attention_unet, or residual_unet."
        )

    model = UNet(
        in_channels=expected_channels,
        out_channels=out_channels,
        variant=arch,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    criterion = WeightedBCEDiceLoss(pos_weight=pos_weight)
    sweep_thresholds = [0.20, 0.30, 0.40, 0.50, 0.60]

    results = evaluate_test_set(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
        threshold=threshold,
        sweep_thresholds=sweep_thresholds,
    )
    report = {
        "project": cfg.get("project", {}).get("name", "salem_mineral_segmentation"),
        "architecture": arch,
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "num_test_patches": int(len(test_ds)),
        **results,
    }

    m = report["metrics"]
    print(f"Architecture : {arch} (checkpoint: {checkpoint_path})")
    print(f"Test patches : {len(test_ds)} | Threshold: {threshold:.2f}")
    print(f"Test Loss    : {m['loss']:.4f}")
    print(f"IoU          : {m['iou']:.4f}")
    print(f"Dice / F1    : {m['dice']:.4f}")
    print(f"Precision    : {m['precision']:.4f}")
    print(f"Recall       : {m['recall']:.4f}")
    print(f"Accuracy     : {m['accuracy']:.4f}")

    if cfg.get("output", {}).get("save_metrics", True):
        metrics_path = out_dir / "test_metrics.json"
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"Saved test metrics to: {metrics_path}")


if __name__ == "__main__":
    main()
