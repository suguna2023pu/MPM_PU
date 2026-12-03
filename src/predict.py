import argparse
from pathlib import Path
import numpy as np
import rasterio
import torch
import yaml

from train import UNet, load_config


def build_window_coords(length: int, patch_size: int, stride: int) -> list[int]:
    """Return top/left window offsets covering length without dropping the right/bottom edge."""
    if length <= patch_size:
        return [0]
    coords = list(range(0, length - patch_size + 1, stride))
    last_start = length - patch_size
    if coords[-1] != last_start:
        coords.append(last_start)
    return coords


def normalize_features_for_inference(features: np.ndarray) -> np.ndarray:
    """Match per-channel standardization used in src/preprocess.py across valid pixels."""
    norm = features.astype(np.float32).copy()
    for c in range(norm.shape[0]):
        band = norm[c]
        valid = np.isfinite(band)
        if np.any(valid):
            mean = float(np.mean(band[valid]))
            std = float(np.std(band[valid]))
            if std > 1e-8:
                norm[c] = np.where(valid, (band - mean) / std, np.nan)
    return np.nan_to_num(norm, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


@torch.no_grad()
def predict_full_raster(
    model: torch.nn.Module,
    features: np.ndarray,
    patch_size: int,
    stride: int,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    """
    features: (C, H, W) float32 array
    returns: prob_map (H, W) float32 array with averaged sigmoid probabilities
    """
    model.eval()
    _, height, width = features.shape
    valid_mask = np.all(np.isfinite(features), axis=0)

    clean_features = normalize_features_for_inference(features)
    prob_sum = np.zeros((height, width), dtype=np.float32)
    weight_sum = np.zeros((height, width), dtype=np.float32)

    y_coords = build_window_coords(height, patch_size, stride)
    x_coords = build_window_coords(width, patch_size, stride)

    windows: list[tuple[int, int, int, int, np.ndarray]] = []
    for top in y_coords:
        for left in x_coords:
            bottom = min(top + patch_size, height)
            right = min(left + patch_size, width)

            patch = clean_features[:, top:bottom, left:right]
            pad_h = patch_size - patch.shape[1]
            pad_w = patch_size - patch.shape[2]
            if pad_h > 0 or pad_w > 0:
                patch = np.pad(
                    patch,
                    ((0, 0), (0, pad_h), (0, pad_w)),
                    mode="constant",
                    constant_values=0.0,
                )
            windows.append((top, left, bottom, right, patch))

    for start in range(0, len(windows), batch_size):
        chunk = windows[start : start + batch_size]
        batch_tensor = torch.from_numpy(
            np.stack([item[4] for item in chunk], axis=0)
        ).float().to(device, non_blocking=True)

        logits = model(batch_tensor)
        probs = torch.sigmoid(logits).squeeze(1).cpu().numpy()

        for idx, (top, left, bottom, right, _) in enumerate(chunk):
            valid_h = bottom - top
            valid_w = right - left
            prob_sum[top:bottom, left:right] += probs[idx, :valid_h, :valid_w]
            weight_sum[top:bottom, left:right] += 1.0

    prob_map = np.divide(
        prob_sum,
        np.maximum(weight_sum, 1.0),
        out=np.zeros_like(prob_sum),
        where=weight_sum > 0,
    )
    prob_map = np.where(valid_mask, prob_map, np.nan).astype(np.float32)
    return prob_map


def write_geotiff(
    out_path: Path,
    array: np.ndarray,
    profile: dict,
    dtype: str,
    nodata: float | int,
) -> None:
    out_profile = profile.copy()
    out_profile.update(
        driver="GTiff",
        count=1,
        dtype=dtype,
        nodata=nodata,
        compress="lzw",
    )
    with rasterio.open(out_path, "w", **out_profile) as dst:
        dst.write(array.astype(dtype), 1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run sliding-window mineral segmentation inference on a GeoTIFF."
    )
    parser.add_argument(
        "--config", default="configs/config.yaml", help="Path to YAML config."
    )
    parser.add_argument(
        "--features", required=True, help="Path to multi-band feature GeoTIFF."
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Optional path to model checkpoint (defaults to <output.directory>/best_model.pt).",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Optional output directory (defaults to <output.directory>/predictions).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    expected_crs = str(cfg["project"]["crs"])
    expected_channels = int(cfg["data"]["input_channels"])
    out_channels = int(cfg["data"]["output_channels"])

    patch_size = int(cfg["data"]["patch_size"])
    stride = int(cfg["data"]["patch_stride"])
    batch_size = int(cfg.get("training", {}).get("batch_size", 16))
    threshold = float(cfg.get("prediction", {}).get("threshold", 0.30))
    save_full_map = bool(cfg.get("prediction", {}).get("full_map", True))

    base_out_dir = Path(cfg["output"]["directory"])
    checkpoint_path = (
        Path(args.checkpoint) if args.checkpoint else base_out_dir / "best_model.pt"
    )
    out_dir = Path(args.out_dir) if args.out_dir else base_out_dir / "predictions"

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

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

    with rasterio.open(args.features) as src:
        if src.crs is None or src.crs.to_string().upper() != expected_crs.upper():
            raise ValueError(f"Expected CRS {expected_crs}, got {src.crs}")
        if src.count != expected_channels:
            raise ValueError(
                f"Expected {expected_channels} feature channels from config, got {src.count}"
            )

        raw_features = src.read().astype(np.float32)
        nodata_val = src.nodata
        if nodata_val is not None and np.isfinite(nodata_val):
            raw_features = np.where(
                np.isclose(raw_features, nodata_val), np.nan, raw_features
            )

        profile = src.profile.copy()

    prob_map = predict_full_raster(
        model=model,
        features=raw_features,
        patch_size=patch_size,
        stride=stride,
        batch_size=batch_size,
        device=device,
    )

    valid_mask = np.isfinite(prob_map)
    binary_map = np.where(valid_mask, (prob_map >= threshold).astype(np.uint8), 255)
    prob_out = np.where(valid_mask, prob_map, -9999.0).astype(np.float32)

    out_dir.mkdir(parents=True, exist_ok=True)
    prob_path = out_dir / f"{arch}_mineral_prob.tif"
    mask_path = out_dir / f"{arch}_mineral_mask.tif"

    if save_full_map:
        write_geotiff(
            out_path=prob_path,
            array=prob_out,
            profile=profile,
            dtype="float32",
            nodata=-9999.0,
        )
        print(f"Saved probability raster: {prob_path}")

    write_geotiff(
        out_path=mask_path,
        array=binary_map,
        profile=profile,
        dtype="uint8",
        nodata=255,
    )
    print(f"Saved binary prediction raster (threshold={threshold}): {mask_path}")


if __name__ == "__main__":
    main()
