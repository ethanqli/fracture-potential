"""Find small input edits that raise a frozen U-Net's fracture score."""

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


VELOCITY_CHANNELS = {"vx", "vy", "effective_strain_rate", "effective_stress"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", type=Path, default=Path("activation_maximization.png"))
    parser.add_argument("--samples-per-class", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42, help="Seed for sampling held-out patches.")
    parser.add_argument("--sample-index", type=int, help="Select a specific sampled patch.")
    parser.add_argument("--roi-size", type=int, default=9, help="Odd target window width in pixels.")
    parser.add_argument(
        "--all-ice", action="store_true",
        help="Optimize over all valid ice pixels in the patch.",
    )
    parser.add_argument(
        "--objective", choices=("logit", "probability"), default="logit",
        help="Fracture score to average and maximize (default: logit).",
    )
    parser.add_argument(
        "--channel", choices=(*PREDICTOR_NAMES[:-2], "velocity"), default="surface",
        help="Input to edit. Use 'velocity' to edit vx and vy jointly (default: surface).",
    )
    parser.add_argument("--steps", type=int, default=60)
    args = parser.parse_args()
    if not args.all_ice and (args.roi_size < 1 or args.roi_size % 2 == 0):
        parser.error("--roi-size must be a positive odd number")
    if args.samples_per_class < 1 or args.steps < 1:
        parser.error("--samples-per-class and --steps must be positive")
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    return args


def select_patch(dataset, roi_size, sample_index):
    if sample_index is None:
        indices = range(len(dataset))
    elif 0 <= sample_index < len(dataset):
        indices = (sample_index,)
    else:
        raise ValueError(f"--sample-index must be between 0 and {len(dataset) - 1}")

    for index in indices:
        patch, target, ice = dataset[index]
        if roi_size is None:
            if ice.any():
                return index, patch, ice, None
            continue
        radius = roi_size // 2
        height, width = target.shape[-2:]
        interior = target[0, radius:height - radius, radius:width - radius]
        pixels = (interior > 0.5).nonzero()
        if len(pixels):
            row, col = (pixels[len(pixels) // 2] + radius).tolist()
            return index, patch, ice, (row, col)

    if roi_size is None:
        raise ValueError("No valid ice pixels found in the selected patches.")
    raise ValueError(
        "No labeled fracture fits the target window in the selected patches. "
        "Try a smaller --roi-size, more --samples-per-class, or a different --sample-index."
    )


def maximize_channels(
    model, inputs, edit_mask, channel_indices, objective_mask, steps, objective="logit",
):
    grid = inputs.new_zeros((1, len(channel_indices), 8, 8), requires_grad=True)
    optimizer = torch.optim.Adam([grid], lr=0.05)

    def edited_patch():
        # Upsample a bounded coarse grid to keep the input edit spatially smooth.
        delta = 0.5 * F.interpolate(
            grid.tanh(), size=inputs.shape[-2:], mode="bilinear", align_corners=False
        ) * edit_mask
        edited = inputs.clone()
        edited[:, channel_indices] += delta
        return edited, delta

    with torch.no_grad():
        before = model(inputs)

    for _ in range(steps):
        optimizer.zero_grad()
        edited, delta = edited_patch()
        scores = model(edited)[0, 0][objective_mask]
        if objective == "probability":
            scores = scores.sigmoid()
        # Adam minimizes, so the negative sign rewards higher fracture scores.
        edit_penalty = delta.square().mean(dim=(-2, -1)).sum()
        loss = -scores.mean() + 0.1 * edit_penalty
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        edited, delta = edited_patch()
        after = model(edited)
    return before, after, delta


def input_panels(channel_name, original, delta, edit_mask):
    label = channel_name.replace("_", " ")
    edited = original + delta
    input_min = min(original[edit_mask].min().item(), edited[edit_mask].min().item())
    input_max = max(original[edit_mask].max().item(), edited[edit_mask].max().item())
    if input_min == input_max:
        input_min -= 0.5
        input_max += 0.5
    edit_limit = delta[edit_mask].abs().max().item() or 1.0
    return (
        (original, f"Original {label}", "viridis", input_min, input_max),
        (edited, f"Edited {label}", "viridis", input_min, input_max),
        (delta, f"Edit to {label}", "RdBu_r", -edit_limit, edit_limit),
    )


def save_maps(
    output, channel_names, originals, edit_mask, ice, deltas, before, after,
    target_pixel, roi_size, title, objective="logit",
):
    before_probability = before.sigmoid()
    after_probability = after.sigmoid()
    if objective == "probability":
        change = 100 * (after_probability - before_probability)
        change_label = "Probability change (percentage points)"
    else:
        change = after - before
        change_label = "Logit change"
    change_limit = change[ice].abs().max().item() or 1.0
    plot_rows = [
        (input_panels(name, original, delta, edit_mask), edit_mask,
         "Normalized input", "Normalized input change")
        for name, original, delta in zip(channel_names, originals, deltas)
    ]
    plot_rows.append((
        (
            (before_probability, "Original fracture probability", "magma", 0.0, 1.0),
            (after_probability, "Post-edit fracture probability", "magma", 0.0, 1.0),
            (change, f"Change in fracture {objective}", "RdBu_r", -change_limit, change_limit),
        ),
        ice, "Probability", change_label,
    ))
    fig, axes = plt.subplots(
        len(plot_rows), 3, figsize=(13, 4.25 * len(plot_rows)),
        sharex=True, sharey=True, layout="constrained",
    )
    for row_axes, (panels, valid, value_label, change_label) in zip(axes, plot_rows):
        images = []
        for ax, (values, panel_title, cmap, vmin, vmax) in zip(row_axes, panels):
            image = ax.imshow(
                values.masked_fill(~valid, float("nan")).cpu().numpy(),
                cmap=cmap, vmin=vmin, vmax=vmax,
            )
            images.append(image)
            if target_pixel is not None:
                row, col = target_pixel
                marker, = ax.plot(col, row, "kx")
                marker.set_path_effects([path_effects.withStroke(linewidth=3, foreground="white")])
                ax.add_patch(Rectangle(
                    (col - roi_size / 2, row - roi_size / 2), roi_size, roi_size,
                    fill=False, edgecolor="black", linewidth=0.8,
                    path_effects=[path_effects.withStroke(linewidth=2, foreground="white")],
                ))
            ax.set_title(panel_title)
        fig.colorbar(images[1], ax=row_axes[:2], shrink=0.8, label=value_label)
        fig.colorbar(images[2], ax=row_axes[2], shrink=0.8, label=change_label)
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
    roi_size = None if args.all_ice else args.roi_size
    if roi_size is not None and roi_size > checkpoint["patch_size"]:
        raise ValueError("--roi-size cannot exceed the checkpoint's patch size")

    dataset, indices = make_test_dataset(
        checkpoint, args.samples_per_class, args.seed,
        int(checkpoint.get("evaluation_min_positive_pixels", 8)),
    )
    input_names = tuple(PREDICTOR_NAMES[index] for index in indices)
    channel_names = ("vx", "vy") if args.channel == "velocity" else (args.channel,)
    missing = [name for name in channel_names if name not in input_names]
    if missing:
        raise ValueError(
            f"Missing checkpoint inputs: {', '.join(missing)}. Available inputs: "
            + ", ".join(input_names)
        )
    model = UNet(len(indices), 1, checkpoint["base_channels"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval().requires_grad_(False)

    index, patch, ice, target_pixel = select_patch(dataset, roi_size, args.sample_index)
    ice = ice[0].bool()
    objective_mask = ice
    objective_name = "all valid ice"
    if target_pixel is not None:
        row, col = target_pixel
        radius = roi_size // 2
        objective_mask = torch.zeros_like(ice)
        objective_mask[row - radius:row + radius + 1, col - radius:col + radius + 1] = True
        objective_name = f"{roi_size}×{roi_size} window"

    patch_row, patch_col = dataset.patch_coords[index]
    edit_mask = ice
    if channel_names[0] in VELOCITY_CHANNELS:
        height, width = ice.shape
        velocity_mask = dataset.X_full[
            PREDICTOR_NAMES.index("velocity_mask"),
            patch_row:patch_row + height,
            patch_col:patch_col + width,
        ]
        edit_mask = ice & (torch.from_numpy(velocity_mask) > 0)
    if not edit_mask.any():
        raise ValueError(f"The selected patch has no editable {args.channel} pixels")

    channel_indices = [input_names.index(name) for name in channel_names]
    before, after, deltas = maximize_channels(
        model, patch[None].to(device), edit_mask.to(device),
        channel_indices, objective_mask.to(device), args.steps, objective=args.objective,
    )
    before, after = (values[0, 0].cpu() for values in (before, after))
    start = before[objective_mask].mean().item()
    end = after[objective_mask].mean().item()
    start_probability = before[objective_mask].sigmoid().mean().item()
    end_probability = after[objective_mask].sigmoid().mean().item()
    if args.objective == "probability":
        title_scores = f"mean probability: {start_probability:.2%} → {end_probability:.2%}"
    else:
        title_scores = f"mean logit: {start:.3f} → {end:.3f}"
    save_maps(
        args.output, channel_names, patch[channel_indices], edit_mask, ice, deltas[0].cpu(),
        before, after, target_pixel, roi_size,
        f"Patch {index} | {objective_name} {title_scores}", objective=args.objective,
    )

    print(f"Device: {device}")
    print(f"Patch {index}, raster origin ({patch_row}, {patch_col}), sampling seed {args.seed}")
    if target_pixel is not None:
        print(f"Target pixel (row, column): {target_pixel}")
    print(f"Edited channels: {', '.join(channel_names)}")
    print(f"Objective: mean {args.objective} over {objective_name} ({objective_mask.sum().item()} pixels)")
    print(f"Mean fracture logit: {start:.4f} → {end:.4f} (change {end - start:+.4f})")
    print(f"Mean fracture probability: {start_probability:.2%} → {end_probability:.2%}")
    print(f"Saved figure to {args.output.resolve()}")


if __name__ == "__main__":
    main()
