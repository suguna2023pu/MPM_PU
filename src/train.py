import argparse
import json
from pathlib import Path
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import yaml


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + residual)


class AttentionGate(nn.Module):
    def __init__(self, gate_ch: int, skip_ch: int, inter_ch: int) -> None:
        super().__init__()
        self.w_gate = nn.Sequential(
            nn.Conv2d(gate_ch, inter_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_ch),
        )
        self.w_skip = nn.Sequential(
            nn.Conv2d(skip_ch, inter_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_ch),
        )
        self.psi = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Conv2d(inter_ch, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, gate: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        attn = self.psi(self.w_gate(gate) + self.w_skip(skip))
        return skip * attn


class UNet(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        variant: str = "unet",
        base_ch: int = 32,
    ) -> None:
        super().__init__()
        self.variant = variant.lower()
        block_cls = ResConvBlock if self.variant == "residual_unet" else DoubleConv
        use_attn = self.variant == "attention_unet"

        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8

        self.enc1 = block_cls(in_channels, c1)
        self.enc2 = block_cls(c1, c2)
        self.enc3 = block_cls(c2, c3)
        self.enc4 = block_cls(c3, c4)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bottleneck = block_cls(c4, c4 * 2)

        self.up4 = nn.ConvTranspose2d(c4 * 2, c4, kernel_size=2, stride=2)
        self.att4 = AttentionGate(c4, c4, c4 // 2) if use_attn else None
        self.dec4 = block_cls(c4 * 2, c4)

        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.att3 = AttentionGate(c3, c3, c3 // 2) if use_attn else None
        self.dec3 = block_cls(c3 * 2, c3)

        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.att2 = AttentionGate(c2, c2, c2 // 2) if use_attn else None
        self.dec2 = block_cls(c2 * 2, c2)

        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.att1 = AttentionGate(c1, c1, max(c1 // 2, 8)) if use_attn else None
        self.dec1 = block_cls(c1 * 2, c1)

        self.out_conv = nn.Conv2d(c1, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool(s1))
        s3 = self.enc3(self.pool(s2))
        s4 = self.enc4(self.pool(s3))

        b = self.bottleneck(self.pool(s4))

        d4 = self.up4(b)
        if self.att4 is not None:
            s4 = self.att4(d4, s4)
        d4 = self.dec4(torch.cat([d4, s4], dim=1))

        d3 = self.up3(d4)
        if self.att3 is not None:
            s3 = self.att3(d3, s3)
        d3 = self.dec3(torch.cat([d3, s3], dim=1))

        d2 = self.up2(d3)
        if self.att2 is not None:
            s2 = self.att2(d2, s2)
        d2 = self.dec2(torch.cat([d2, s2], dim=1))

        d1 = self.up1(d2)
        if self.att1 is not None:
            s1 = self.att1(d1, s1)
        d1 = self.dec1(torch.cat([d1, s1], dim=1))

        return self.out_conv(d1)


class WeightedBCEDiceLoss(nn.Module):
    def __init__(self, pos_weight: float = 45.0, smooth: float = 1.0) -> None:
        super().__init__()
        self.pos_weight = pos_weight
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        weight = torch.tensor([self.pos_weight], device=logits.device, dtype=logits.dtype)
        weight = weight.view(1, 1, 1, 1)
        bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=weight)

        probs = torch.sigmoid(logits)
        dims = (0, 2, 3)
        intersection = torch.sum(probs * targets, dim=dims)
        union = torch.sum(probs, dim=dims) + torch.sum(targets, dim=dims)
        dice = 1.0 - (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 0.5 * bce + 0.5 * dice.mean()


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    threshold: float,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    tp = 0.0
    fp = 0.0
    fn = 0.0
    batches = 0

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device, non_blocking=True)
        y_batch = y_batch.to(device, non_blocking=True)

        logits = model(x_batch)
        loss = criterion(logits, y_batch)
        total_loss += float(loss.item())
        batches += 1

        preds = (torch.sigmoid(logits) >= threshold).float()
        tp += float(torch.sum(preds * y_batch).item())
        fp += float(torch.sum(preds * (1.0 - y_batch)).item())
        fn += float(torch.sum((1.0 - preds) * y_batch).item())

    eps = 1e-7
    iou = tp / (tp + fp + fn + eps)
    dice = (2.0 * tp) / (2.0 * tp + fp + fn + eps)
    return {
        "loss": total_loss / max(batches, 1),
        "iou": iou,
        "dice": dice,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train segmentation models on preprocessed Salem patches."
    )
    parser.add_argument(
        "--config", default="configs/config.yaml", help="Path to YAML config."
    )
    parser.add_argument(
        "--data-dir",
        default="data/processed",
        help="Directory containing X_train.npy, y_train.npy, etc.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg["project"]["random_seed"])
    set_seed(seed)

    in_channels = int(cfg["data"]["input_channels"])
    out_channels = int(cfg["data"]["output_channels"])

    arch = str(cfg["model"]["architecture"]).lower()
    if arch not in {"unet", "attention_unet", "residual_unet"}:
        raise ValueError(
            f"Unsupported architecture '{arch}'. Expected unet, attention_unet, or residual_unet."
        )

    batch_size = int(cfg["training"]["batch_size"])
    epochs = int(cfg["training"]["epochs"])
    lr = float(cfg["training"]["learning_rate"])
    pos_weight = float(cfg["training"].get("positive_class_weight", 45.0))
    threshold = float(cfg.get("prediction", {}).get("threshold", 0.30))

    out_dir = Path(cfg["output"]["directory"])
    out_dir.mkdir(parents=True, exist_ok=True)

    data_dir = Path(args.data_dir)
    x_train = np.load(data_dir / "X_train.npy")
    y_train = np.load(data_dir / "y_train.npy")
    x_val = np.load(data_dir / "X_val.npy")
    y_val = np.load(data_dir / "y_val.npy")

    train_ds = TensorDataset(
        torch.from_numpy(x_train).float(),
        torch.from_numpy(y_train).float(),
    )
    val_ds = TensorDataset(
        torch.from_numpy(x_val).float(),
        torch.from_numpy(y_val).float(),
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet(
        in_channels=in_channels,
        out_channels=out_channels,
        variant=arch,
    ).to(device)

    criterion = WeightedBCEDiceLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_val_dice = -1.0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        steps = 0

        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)

            optimizer.zero_grad()
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            train_loss += float(loss.item())
            steps += 1

        avg_train_loss = train_loss / max(steps, 1)
        val_metrics = evaluate_loader(model, val_loader, criterion, device, threshold)

        record = {
            "epoch": epoch,
            "train_loss": avg_train_loss,
            "val_loss": val_metrics["loss"],
            "val_iou": val_metrics["iou"],
            "val_dice": val_metrics["dice"],
        }
        history.append(record)

        print(
            f"Epoch {epoch:03d}/{epochs:03d} | "
            f"train_loss: {avg_train_loss:.4f} | "
            f"val_loss: {val_metrics['loss']:.4f} | "
            f"val_dice: {val_metrics['dice']:.4f} | "
            f"val_iou: {val_metrics['iou']:.4f}"
        )

        if cfg["output"].get("save_model", True) and val_metrics["dice"] > best_val_dice:
            best_val_dice = val_metrics["dice"]
            torch.save(
                {
                    "epoch": epoch,
                    "architecture": arch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_dice": best_val_dice,
                    "val_iou": val_metrics["iou"],
                    "config": cfg,
                },
                out_dir / "best_model.pt",
            )

    if cfg["output"].get("save_model", True):
        torch.save(
            {
                "epoch": epochs,
                "architecture": arch,
                "model_state_dict": model.state_dict(),
                "config": cfg,
            },
            out_dir / "last_model.pt",
        )

    if cfg["output"].get("save_metrics", True):
        with open(out_dir / "training_history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
