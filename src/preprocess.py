import argparse
from pathlib import Path
import numpy as np
import rasterio
import yaml


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def extract_patches(
    features: np.ndarray,
    mask: np.ndarray,
    patch_size: int,
    stride: int,
    min_valid_ratio: float = 0.8,
) -> tuple[np.ndarray, np.ndarray]:
    """
    features: (C, H, W) float32 array
    mask: (H, W) binary array (0 or 1)
    returns: X (N, C, P, P), y (N, 1, P, P)
    """
    _, height, width = features.shape
    x_patches = []
    y_patches = []

    for top in range(0, max(height - patch_size + 1, 1), stride):
        for left in range(0, max(width - patch_size + 1, 1), stride):
            bottom = top + patch_size
            right = left + patch_size
            if bottom > height or right > width:
                continue

            x_patch = features[:, top:bottom, left:right]
            y_patch = mask[top:bottom, left:right]

            # Skip patches dominated by NaNs / nodata
            valid_ratio = np.mean(np.isfinite(x_patch))
            if valid_ratio < min_valid_ratio:
                continue

            x_clean = np.nan_to_num(x_patch, nan=0.0, posinf=0.0, neginf=0.0).astype(
                np.float32
            )
            y_clean = (y_patch > 0).astype(np.float32)[np.newaxis, :, :]

            x_patches.append(x_clean)
            y_patches.append(y_clean)

    if not x_patches:
        raise ValueError(
            "No valid patches extracted. Check raster dimensions and nodata values."
        )

    return np.stack(x_patches, axis=0), np.stack(y_patches, axis=0)


def split_dataset(
    x: np.ndarray,
    y: np.ndarray,
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(x))

    n_total = len(indices)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    train_idx = indices[:n_train]
    val_idx = indices[n_train : n_train + n_val]
    test_idx = indices[n_train + n_val :]

    return {
        "train": (x[train_idx], y[train_idx]),
        "val": (x[val_idx], y[val_idx]),
        "test": (x[test_idx], y[test_idx]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preprocess Salem mineral layers into patches."
    )
    parser.add_argument(
        "--config", default="configs/config.yaml", help="Path to YAML config."
    )
    parser.add_argument(
        "--features", required=True, help="Path to multi-band feature GeoTIFF."
    )
    parser.add_argument(
        "--mask", required=True, help="Path to binary mineral mask GeoTIFF."
    )
    parser.add_argument(
        "--out-dir", default="data/processed", help="Output directory for patches."
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg["project"]["random_seed"])
    expected_crs = str(cfg["project"]["crs"])

    patch_size = int(cfg["data"]["patch_size"])
    stride = int(cfg["data"]["patch_stride"])
    expected_channels = int(cfg["data"]["input_channels"])

    split_cfg = cfg["data"]["split"]
    train_ratio = float(split_cfg["train"])
    val_ratio = float(split_cfg["val"])
    test_ratio = float(split_cfg["test"])
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Train, val, and test split ratios must sum to 1.0.")

    with rasterio.open(args.features) as src_feat:
        if (
            src_feat.crs is None
            or src_feat.crs.to_string().upper() != expected_crs.upper()
        ):
            raise ValueError(f"Expected CRS {expected_crs}, got {src_feat.crs}")
        if src_feat.count != expected_channels:
            raise ValueError(
                f"Expected {expected_channels} feature channels from config, got {src_feat.count}"
            )
        features = src_feat.read().astype(np.float32)

    with rasterio.open(args.mask) as src_mask:
        if (
            src_mask.crs is None
            or src_mask.crs.to_string().upper() != expected_crs.upper()
        ):
            raise ValueError(f"Expected CRS {expected_crs}, got {src_mask.crs}")
        mask = src_mask.read(1)

    if features.shape[1:] != mask.shape:
        raise ValueError(
            f"Spatial shape mismatch: features {features.shape[1:]} vs mask {mask.shape}"
        )

    # Per-channel standardization across valid pixels
    for c in range(features.shape[0]):
        band = features[c]
        valid = np.isfinite(band)
        if np.any(valid):
            mean = float(np.mean(band[valid]))
            std = float(np.std(band[valid]))
            if std > 1e-8:
                features[c] = np.where(valid, (band - mean) / std, np.nan)

    x_patches, y_patches = extract_patches(features, mask, patch_size, stride)
    splits = split_dataset(x_patches, y_patches, train_ratio, val_ratio, seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for split_name, (x_split, y_split) in splits.items():
        np.save(out_dir / f"X_{split_name}.npy", x_split)
        np.save(out_dir / f"y_{split_name}.npy", y_split)
        print(f"{split_name}: X={x_split.shape}, y={y_split.shape}")


if __name__ == "__main__":
    main()
