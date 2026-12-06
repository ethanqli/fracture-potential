import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

from load_data import PREDICTOR_NAMES, load_raw_data, normalize_predictors_with_stats
from model import UNet
from spatial_split import make_spatial_splits
from train import (
    auc_from_scores,
    boundary_tolerant_threshold_metrics,
    make_dataset,
    pixel_auc_metrics,
    run_epoch,
    segmentation_metrics,
)
from visualize_results import plot_auc_curves, visualize_test_region_maps


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate an existing fracture U-Net checkpoint."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--val-per-class", type=int, default=1000)
    parser.add_argument("--test-per-class", type=int, default=1000)
    parser.add_argument("--evaluation-min-positive-pixels", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--threshold",
        type=float,
        help="Fixed threshold override. Defaults to the checkpoint threshold or 0.5.",
    )
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[
            0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40,
            0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80,
        ],
        help="Candidate thresholds for validation sweeps.",
    )
    parser.add_argument(
        "--boundary-tolerances", type=int, nargs="+", default=[1, 2, 3]
    )
    parser.add_argument(
        "--ablate",
        action="append",
        nargs="+",
        choices=PREDICTOR_NAMES,
        metavar="CHANNEL",
        help=(
            "Run only ablation evaluation. Zero the named normalized inputs "
            "together. Repeat this option for separate groups. Choices: "
            + ", ".join(PREDICTOR_NAMES)
        ),
    )
    parser.add_argument(
        "--ablation-sweep",
        action="store_true",
        help=(
            "Also select a threshold for each condition by validation Dice "
            "and report test metrics at the selected thresholds."
        ),
    )
    return parser, parser.parse_args()


@torch.inference_mode()
def ablation_predictions(model, loader, device, channel_positions):
    """Return scores and labels on valid ice after zeroing selected inputs."""
    model.eval()
    all_scores = []
    all_targets = []
    for inputs, targets, ice in loader:
        inputs = inputs.to(device)
        if channel_positions:
            inputs = inputs.clone()
            inputs[:, list(channel_positions)] = 0.0
        valid = ice > 0
        probabilities = torch.sigmoid(model(inputs)).cpu()
        all_scores.append(probabilities[valid].numpy())
        all_targets.append((targets[valid] > 0.5).numpy())

    return np.concatenate(all_scores), np.concatenate(all_targets)


def metrics_at_threshold(scores, targets, threshold):
    predicted = scores >= threshold
    true_positives = np.count_nonzero(predicted & targets)
    return segmentation_metrics(
        true_positives,
        np.count_nonzero(predicted) - true_positives,
        np.count_nonzero(targets) - true_positives,
    )


def select_ablation_threshold(model, loader, device, positions, thresholds):
    scores, targets = ablation_predictions(model, loader, device, positions)
    candidates = (
        (threshold, metrics_at_threshold(scores, targets, threshold)["dice"])
        for threshold in thresholds
    )
    return max(candidates, key=lambda candidate: candidate[1])


def report_ablations(
    model, test_loader, device, threshold, ablations, val_loader=None, thresholds=()
):
    fixed_results = []
    tuned_results = []
    for label, positions in [("Baseline", ()), *ablations]:
        if val_loader is not None:
            selected, validation_dice = select_ablation_threshold(
                model, val_loader, device, positions, thresholds
            )
        scores, targets = ablation_predictions(model, test_loader, device, positions)
        ap = auc_from_scores(targets, scores)["pr_auc"]
        fixed_metrics = metrics_at_threshold(scores, targets, threshold)
        fixed_results.append((label, ap, fixed_metrics))
        if val_loader is not None:
            metrics = metrics_at_threshold(scores, targets, selected)
            tuned_results.append((label, selected, validation_dice, metrics))
        del scores, targets

    width = max(28, max(len(label) for label, _, _ in fixed_results))
    _, baseline_ap, baseline_metrics = fixed_results[0]
    print(
        f"Ablation results on {len(test_loader.dataset)} test patches "
        f"at threshold {threshold:g}"
    )
    print(
        f"{'Zeroed inputs':<{width}} {'AP':>8} {'Dice':>8} {'Precision':>10} "
        f"{'Recall':>8} {'ΔAP':>8} {'ΔDice':>8}"
    )
    for label, ap, metrics in fixed_results:
        print(
            f"{label:<{width}} {ap:8.4f} {metrics['dice']:8.4f} "
            f"{metrics['precision']:10.4f} {metrics['recall']:8.4f} "
            f"{ap - baseline_ap:+8.4f} "
            f"{metrics['dice'] - baseline_metrics['dice']:+8.4f}"
        )

    if val_loader is None:
        return
    print(
        f"\nThreshold sweep on {len(val_loader.dataset)} validation patches "
        f"across {len(thresholds)} cutoffs ({min(thresholds):g}–{max(thresholds):g})"
    )
    print(
        f"{'Zeroed inputs':<{width}} {'Cutoff':>8} {'Val Dice':>9} "
        f"{'Test Dice':>10} {'Test Prec.':>10} {'Test Recall':>11}"
    )
    for label, selected, validation_dice, metrics in tuned_results:
        print(
            f"{label:<{width}} {selected:8.4g} {validation_dice:9.4f} "
            f"{metrics['dice']:10.4f} {metrics['precision']:10.4f} "
            f"{metrics['recall']:11.4f}"
        )


def main():
    parser, args = parse_args()
    if not args.thresholds or any(not 0 <= value <= 1 for value in args.thresholds):
        raise ValueError("Thresholds must be between 0 and 1")
    if args.threshold is not None and not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    if not args.boundary_tolerances or any(
        radius < 0 for radius in args.boundary_tolerances
    ):
        raise ValueError("Boundary tolerances must be non-negative")

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print("Device:", device)

    checkpoint = torch.load(
        args.checkpoint, map_location=device, weights_only=True
    )
    exact_threshold = args.threshold
    if exact_threshold is None:
        exact_threshold = checkpoint.get("inference_threshold")
    if exact_threshold is None:
        exact_threshold = 0.5
        print("Checkpoint has no saved inference threshold. Using 0.5.")
    patch_size = checkpoint["patch_size"]
    base_channels = checkpoint["base_channels"]
    input_channel_indices = tuple(
        checkpoint.get("input_channel_indices", range(checkpoint["input_channels"]))
    )
    channel_positions = {
        PREDICTOR_NAMES[index]: position
        for position, index in enumerate(input_channel_indices)
    }
    ablations = []
    for group in args.ablate or ():
        missing = set(group).difference(channel_positions)
        if missing:
            parser.error(
                f"Ablation inputs absent from checkpoint: {', '.join(sorted(missing))}. "
                f"Available inputs: {', '.join(channel_positions)}."
            )
        group = tuple(dict.fromkeys(group))
        positions = tuple(channel_positions[name] for name in group)
        ablations.append(("+".join(group), positions))

    X_raw, y = load_raw_data()
    _, height, width = X_raw.shape
    _, val_region, test_region = make_spatial_splits(
        height, width, patch_size
    )
    X = normalize_predictors_with_stats(
        X_raw, checkpoint["normalization_stats"], copy=False
    )

    test_dataset = make_dataset(
        X,
        y,
        test_region,
        patch_size,
        args.test_per_class,
        args.test_per_class,
        args.seed + 2,
        min_positive_pixels=args.evaluation_min_positive_pixels,
        input_channel_indices=input_channel_indices,
    )
    loader_args = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
    }
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_args)

    model = UNet(
        in_channels=checkpoint["input_channels"],
        out_channels=1,
        base_channels=base_channels,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    if ablations and not args.ablation_sweep:
        report_ablations(model, test_loader, device, exact_threshold, ablations)
        return

    val_dataset = make_dataset(
        X,
        y,
        val_region,
        patch_size,
        args.val_per_class,
        args.val_per_class,
        args.seed + 1,
        min_positive_pixels=args.evaluation_min_positive_pixels,
        input_channel_indices=input_channel_indices,
    )
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_args)
    if args.ablation_sweep:
        report_ablations(
            model, test_loader, device, exact_threshold, ablations,
            val_loader=val_loader, thresholds=args.thresholds,
        )
        return

    test_metrics = run_epoch(
        model,
        test_loader,
        device,
        checkpoint.get("bce_weight", 0.5),
        checkpoint.get("dice_weight", 0.5),
        checkpoint.get("tversky_weight", 0.0),
        checkpoint.get("tversky_alpha", 0.3),
        checkpoint.get("tversky_beta", 0.7),
        threshold=exact_threshold,
    )
    print(
        f"Exact test at threshold {exact_threshold:.2f}: "
        f"dice={test_metrics['dice']:.4f} "
        f"precision={test_metrics['precision']:.4f} "
        f"recall={test_metrics['recall']:.4f}"
    )
    auc_metrics = pixel_auc_metrics(model, test_loader, device)
    print(
        "Sampled test valid-ice pixels: "
        f"PR-AUC (average precision)={auc_metrics['pr_auc']:.4f} "
        f"ROC-AUC={auc_metrics['roc_auc']:.4f} "
        f"fracture prevalence={auc_metrics['prevalence']:.4f}"
    )
    plot_auc_curves(auc_metrics, output="auc_curves.png")

    validation_results = boundary_tolerant_threshold_metrics(
        model,
        val_loader,
        device,
        args.thresholds,
        args.boundary_tolerances,
    )
    selected_thresholds = {
        radius: max(
            args.thresholds,
            key=lambda threshold: results[threshold]["dice"],
        )
        for radius, results in validation_results.items()
    }
    test_results = boundary_tolerant_threshold_metrics(
        model,
        test_loader,
        device,
        selected_thresholds.values(),
        args.boundary_tolerances,
    )

    for radius, threshold in selected_thresholds.items():
        validation = validation_results[radius][threshold]
        test = test_results[radius][threshold]
        print(
            f"Tolerance {radius} px selected threshold {threshold:.2f}: "
            f"validation dice={validation['dice']:.4f} "
            f"precision={validation['precision']:.4f} "
            f"recall={validation['recall']:.4f}"
        )
        print(
            f"Tolerance {radius} px test: dice={test['dice']:.4f} "
            f"precision={test['precision']:.4f} "
            f"recall={test['recall']:.4f}"
        )

    visualize_test_region_maps(
        model,
        X,
        y,
        test_region,
        device,
        patch_size,
        exact_threshold,
        output="test_region_maps.png",
        batch_size=args.batch_size,
        input_channel_indices=input_channel_indices,
    )


if __name__ == "__main__":
    main()
