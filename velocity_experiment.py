"""Measure how scaling both velocity components changes fracture predictions."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt

from dataset import FracturePatchDataset
from load_data import PREDICTOR_NAMES, load_raw_data, normalize_predictors_with_stats
from model import UNet
from spatial_split import make_spatial_splits
from visualize_dec1 import load_checkpoint


FACTORS = (0.9, 1.1)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--test-patches", type=int, default=30, help="Positive test patches to sample.")
    parser.add_argument("--nearby-radius", type=int, default=3, help="Maximum Euclidean distance in pixels.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("velocity_experiment.csv"))
    args = parser.parse_args()
    if args.test_patches < 1 or args.nearby_radius < 1 or args.seed < 0:
        parser.error("Patch count and radius must be positive, and seed must be non-negative.")
    return args


def scaled_patch(patch, velocity_channels, velocity_valid, stats, factor):
    edited = patch.clone()
    for position, channel_stats in zip(velocity_channels, stats):
        mean = channel_stats["mean"]
        std = max(channel_stats["std"], 1e-6)
        # Convert back to physical units before scaling, then normalize again.
        raw = patch[position, velocity_valid] * std + mean
        edited[position, velocity_valid] = (factor * raw - mean) / std
    return edited


def comparison_masks(labels, valid, radius):
    fractures = labels & valid
    if not fractures.any():
        return fractures, np.zeros_like(fractures)
    distance = distance_transform_edt(~fractures)
    nearby = valid & ~labels & (distance <= radius)
    return fractures, nearby


@torch.inference_mode()
def evaluate_patches(model, dataset, device, velocity_channels, stats, radius):
    rows = []
    velocity_mask_index = PREDICTOR_NAMES.index("velocity_mask")
    for index, (row, col) in enumerate(dataset.patch_coords):
        patch, target, ice = dataset[index]
        size = dataset.patch_size
        velocity_mask = dataset.X_full[velocity_mask_index, row:row + size, col:col + size]
        valid = (ice[0].numpy() > 0) & (velocity_mask > 0)
        fractures, nearby = comparison_masks(target[0].numpy() > 0.5, valid, radius)
        if not nearby.any():
            continue

        patches = [patch]
        for factor in FACTORS:
            patches.append(scaled_patch(patch, velocity_channels, valid, stats, factor))
        logits = model(torch.stack(patches).to(device))[:, 0].cpu()
        probabilities = logits.sigmoid()

        for factor, edited_logits, edited_probabilities in zip(
            FACTORS, logits[1:], probabilities[1:]
        ):
            logit_change = edited_logits - logits[0]
            probability_change = edited_probabilities - probabilities[0]
            fracture_pp = 100 * probability_change[fractures].mean().item()
            nearby_pp = 100 * probability_change[nearby].mean().item()
            rows.append({
                "patch": index,
                "raster_row": row,
                "raster_col": col,
                "factor": factor,
                "fracture_pixels": int(fractures.sum()),
                "nearby_pixels": int(nearby.sum()),
                "fracture_delta_logit": logit_change[fractures].mean().item(),
                "nearby_delta_logit": logit_change[nearby].mean().item(),
                "fracture_delta_pp": fracture_pp,
                "nearby_delta_pp": nearby_pp,
                "fracture_minus_nearby_pp": fracture_pp - nearby_pp,
            })
    return rows


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = load_checkpoint(args.checkpoint, torch.device("cpu"))
    indices = checkpoint.get("input_channel_indices")
    if indices is None:
        indices = tuple(range(checkpoint["input_channels"]))
    else:
        indices = tuple(indices)
    velocity_indices = tuple(PREDICTOR_NAMES.index(name) for name in ("vx", "vy"))
    if any(index not in indices for index in velocity_indices):
        raise ValueError("The checkpoint must include both vx and vy.")
    velocity_channels = tuple(indices.index(index) for index in velocity_indices)
    stats = checkpoint["normalization_stats"]

    raw, targets = load_raw_data()
    size = checkpoint["patch_size"]
    _, _, test_region = make_spatial_splits(*targets.shape, size)
    predictors = normalize_predictors_with_stats(raw, stats, copy=False)
    dataset = FracturePatchDataset(
        predictors, targets, predictors[PREDICTOR_NAMES.index("mask")], size,
        positive_patches=args.test_patches, negative_patches=0,
        seed=args.seed + 2, allowed_mask=test_region,
        min_positive_pixels=checkpoint.get("evaluation_min_positive_pixels", 8),
        input_channel_indices=indices,
    )
    model = UNet(len(indices), 1, checkpoint["base_channels"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    rows = evaluate_patches(
        model, dataset, device, velocity_channels,
        [stats[index] for index in velocity_indices], args.nearby_radius,
    )
    if not rows:
        raise ValueError("No sampled patches had both valid fractures and nearby comparison pixels.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Device: {device} | seed: {args.seed} | nearby radius: {args.nearby_radius} px")
    print(f"Compared {len(rows) // len(FACTORS)} of {len(dataset)} sampled test patches.")
    print("Mean change from baseline in probability points, with equal weight per patch:")
    print(f"{'Scale':>6} {'Fracture':>12} {'Nearby ice':>12} {'Difference':>12}")
    for factor in FACTORS:
        group = [row for row in rows if row["factor"] == factor]
        fracture, nearby, difference = (
            np.mean([row[key] for row in group])
            for key in ("fracture_delta_pp", "nearby_delta_pp", "fracture_minus_nearby_pp")
        )
        print(f"{factor:>5.1f}× {fracture:>+12.3f} {nearby:>+12.3f} {difference:>+12.3f}")
    print(f"Saved per-patch probability and logit changes to {args.output.resolve()}")


if __name__ == "__main__":
    main()
