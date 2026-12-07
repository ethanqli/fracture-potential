"""Find a small surface-elevation edit that raises a frozen U-Net's fracture score."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from load_data import PREDICTOR_NAMES
from model import UNet
from visualize_dec1 import load_checkpoint, make_test_dataset

import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
from matplotlib.patches import Rectangle


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", type=Path, default=Path("activation_maximization.png"))
    parser.add_argument("--samples-per-class", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sample-index", type=int, help="Select a specific sampled patch.")
    parser.add_argument("--roi-size", type=int, default=9, help="Odd target window width in pixels.")
    parser.add_argument("--steps", type=int, default=60)
    args = parser.parse_args()
    if args.roi_size < 1 or args.roi_size % 2 == 0:
        parser.error("--roi-size must be a positive odd number")
    if args.samples_per_class < 1 or args.steps < 1:
        parser.error("--samples-per-class and --steps must be positive")
    return args


def select_patch(dataset, roi_size, sample_index):
    radius = roi_size // 2
    if sample_index is None:
        indices = range(len(dataset))
    elif 0 <= sample_index < len(dataset):
        indices = (sample_index,)
    else:
        raise ValueError(f"--sample-index must be between 0 and {len(dataset) - 1}")

    for index in indices:
        patch, target, ice = dataset[index]
        height, width = target.shape[-2:]
        interior = target[0, radius:height - radius, radius:width - radius]
        pixels = (interior > 0.5).nonzero()
        if len(pixels):
            row, col = (pixels[len(pixels) // 2] + radius).tolist()
            return index, patch, ice, row, col

    raise ValueError(
        "No labeled fracture fits the target window in the selected patches. "
        "Try a smaller --roi-size, more --samples-per-class, or a different --sample-index."
    )


def maximize_surface(model, inputs, ice, surface_channel, roi, steps):
    grid = inputs.new_zeros((1, 1, 8, 8), requires_grad=True)
    optimizer = torch.optim.Adam([grid], lr=0.05)

    def edited_patch():
        # Upsample a bounded coarse grid to keep the surface edit spatially smooth.
        delta = 0.5 * F.interpolate(
            grid.tanh(), size=inputs.shape[-2:], mode="bilinear", align_corners=False
        ) * ice
        edited = inputs.clone()
        edited[:, surface_channel:surface_channel + 1] += delta
        return edited, delta

    with torch.no_grad():
        before = model(inputs)

    for _ in range(steps):
        optimizer.zero_grad()
        edited, delta = edited_patch()
        # Adam minimizes, so the negative sign rewards higher fracture logits.
        loss = -model(edited)[roi].mean() + 0.1 * delta.square().mean()
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        edited, delta = edited_patch()
        after = model(edited)
    return before, after, delta


def save_maps(output, surface, ice, delta, before, after, target_pixel, roi_size, title):
    row, col = target_pixel
    valid = ice.bool()
    edited_surface = surface + delta
    logit_change = after - before
    surface_min = min(surface[valid].min().item(), edited_surface[valid].min().item())
    surface_max = max(surface[valid].max().item(), edited_surface[valid].max().item())
    if surface_min == surface_max:
        surface_min -= 0.5
        surface_max += 0.5
    edit_limit = delta[valid].abs().max().item() or 1.0
    logit_limit = logit_change[valid].abs().max().item() or 1.0

    fig, axes = plt.subplots(
        2, 3, figsize=(13, 8.5), sharex=True, sharey=True, layout="constrained"
    )
    panels = (
        (surface, "Original surface", "viridis", surface_min, surface_max),
        (edited_surface, "Edited surface", "viridis", surface_min, surface_max),
        (delta, "Surface edit", "RdBu_r", -edit_limit, edit_limit),
        (before.sigmoid(), "Original fracture probability", "magma", 0.0, 1.0),
        (after.sigmoid(), "Post-edit fracture probability", "magma", 0.0, 1.0),
        (logit_change, "Change in fracture logit", "RdBu_r", -logit_limit, logit_limit),
    )
    images = []
    for ax, (values, label, cmap, vmin, vmax) in zip(axes.flat, panels):
        image = ax.imshow(
            values.masked_fill(~valid, float("nan")).cpu().numpy(),
            cmap=cmap, vmin=vmin, vmax=vmax,
        )
        images.append(image)
        marker, = ax.plot(col, row, "kx")
        marker.set_path_effects([path_effects.withStroke(linewidth=3, foreground="white")])
        ax.add_patch(Rectangle(
            (col - roi_size / 2, row - roi_size / 2), roi_size, roi_size,
            fill=False, edgecolor="black", linewidth=0.8,
            path_effects=[path_effects.withStroke(linewidth=2, foreground="white")],
        ))
        ax.set_title(label)
    fig.colorbar(images[1], ax=axes[0, :2], shrink=0.8, label="Normalized elevation")
    fig.colorbar(images[2], ax=axes[0, 2], shrink=0.8, label="Normalized elevation change")
    fig.colorbar(images[4], ax=axes[1, :2], shrink=0.8, label="Probability")
    fig.colorbar(images[5], ax=axes[1, 2], shrink=0.8, label="Logit change")
    fig.supxlabel("Column (pixels)")
    fig.supylabel("Row (pixels)")
    fig.suptitle(title)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = load_checkpoint(args.checkpoint, torch.device("cpu"))
    if args.roi_size > checkpoint["patch_size"]:
        raise ValueError("--roi-size cannot exceed the checkpoint's patch size")

    dataset, indices = make_test_dataset(
        checkpoint, args.samples_per_class, args.seed,
        int(checkpoint.get("evaluation_min_positive_pixels", 8)),
    )
    input_names = tuple(PREDICTOR_NAMES[index] for index in indices)
    if "surface" not in input_names:
        raise ValueError("The checkpoint has no surface elevation input")
    model = UNet(len(indices), 1, checkpoint["base_channels"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval().requires_grad_(False)

    index, patch, ice, row, col = select_patch(dataset, args.roi_size, args.sample_index)
    radius = args.roi_size // 2
    roi = (..., slice(row - radius, row + radius + 1), slice(col - radius, col + radius + 1))
    surface_channel = input_names.index("surface")
    before, after, delta = maximize_surface(
        model, patch[None].to(device), ice[None].to(device),
        surface_channel, roi, args.steps,
    )
    start = before[roi].mean().item()
    end = after[roi].mean().item()
    save_maps(
        args.output, patch[surface_channel], ice[0], delta[0, 0].cpu(),
        before[0, 0].cpu(), after[0, 0].cpu(), (row, col), args.roi_size,
        f"Patch {index} | {args.roi_size}×{args.roi_size} mean logit: {start:.3f} → {end:.3f}",
    )

    print(f"Device: {device}")
    print(f"Patch {index}, raster origin {dataset.patch_coords[index]}, target pixel ({row}, {col})")
    print(f"Mean target-window logit: {start:.4f} → {end:.4f} (change {end - start:+.4f})")
    print(f"Saved figure to {args.output.resolve()}")


if __name__ == "__main__":
    main()
