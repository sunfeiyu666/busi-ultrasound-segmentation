"""Compare probability thresholds and component filtering on BUSI validation data."""

import csv
import json

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from .experiment import COMMON, DATA, RUNS, manifest_digest
from .train import ROOT, UNet, read_split, score_masks


OUTPUT = ROOT / "runs" / "busi_improvement"
THRESHOLDS = tuple(value / 100 for value in range(30, 81, 5))
MIN_COMPONENT_PIXELS = (0, 8, 16, 32, 64)
MAX_NORMAL_ERRORS = 4
MAX_EMPTY_LESION_PREDICTIONS = 9


def validation_data():
    dataset, _ = read_split(DATA, "val", COMMON["image_size"])
    loader = DataLoader(dataset, batch_size=COMMON["batch_size"])
    truth = dataset.tensors[1].numpy()[:, 0] > 0
    if int(truth.any(axis=(1, 2)).sum()) != 94 or len(truth) != 114:
        raise ValueError("Unexpected validation split")
    return loader, truth


@torch.inference_mode()
def probabilities(folder, loss, loader):
    config = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))["config"]
    expected = {**COMMON, "model": "unet", "preprocess": "raw", "loss": loss,
                "manifest_sha256": manifest_digest()}
    if any(config.get(name) != value for name, value in expected.items()):
        raise ValueError(f"Training settings do not match the validation comparison: {folder}")
    model = UNet()
    model.load_state_dict(torch.load(folder / "best_unet.pt", map_location="cpu", weights_only=True))
    model.eval()
    return np.concatenate([model(images).sigmoid().numpy()[:, 0] for images, _ in loader])


def foreground_component_sizes(masks):
    sizes = []
    for mask in masks:
        _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        component_area = stats[:, cv2.CC_STAT_AREA].copy()
        component_area[0] = 0
        sizes.append(component_area[labels])
    return np.stack(sizes)


def sweep(prediction_probabilities, truth, experiment):
    rows = []
    for threshold in THRESHOLDS:
        binary = prediction_probabilities >= threshold
        component_sizes = foreground_component_sizes(binary)
        for min_pixels in MIN_COMPONENT_PIXELS:
            predicted = binary if min_pixels == 0 else component_sizes >= min_pixels
            scores, _ = score_masks(predicted, truth)
            rows.append({
                "experiment": experiment,
                "threshold": threshold,
                "min_component_pixels": min_pixels,
                **scores,
            })
    return rows


def summarize(rows):
    def rank(row):
        return (row["lesion_dice"], -row["normal_false_positives"],
                -row["lesions_with_empty_prediction"], -row["min_component_pixels"],
                -abs(row["threshold"] - 0.5))

    eligible = [
        row for row in rows
        if row["normal_false_positives"] <= MAX_NORMAL_ERRORS
        and row["lesions_with_empty_prediction"] <= MAX_EMPTY_LESION_PREDICTIONS
    ]
    default = next(row for row in rows if row["threshold"] == 0.5 and row["min_component_pixels"] == 0)
    return {
        "default": default,
        "max_dice": max(rows, key=rank),
        "balanced": max(eligible, key=rank, default=None),
        "balanced_threshold_only": max(
            (row for row in eligible if row["min_component_pixels"] == 0), key=rank, default=None,
        ),
    }


def scores_by_lesion_size(prediction_probabilities, truth):
    areas = truth.sum(axis=(1, 2))
    positives = np.flatnonzero(areas > 0)
    ranked = positives[np.argsort(areas[positives], kind="stable")]
    small, large = np.array_split(ranked, 2)
    predicted = prediction_probabilities >= 0.5
    summary = {}
    for label, indices in (("smaller_half", small), ("larger_half", large)):
        scores, _ = score_masks(predicted[indices], truth[indices])
        summary[label] = {
            "count": len(indices),
            "median_target_pixels": float(np.median(areas[indices])),
            "dice": scores["lesion_dice"],
            "empty_predictions": scores["lesions_with_empty_prediction"],
        }
    return summary


def main():
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    loader, truth = validation_data()
    results = {
        "selection_split": "val",
        "manifest_sha256": manifest_digest(),
        "max_normal_errors_out_of_20": MAX_NORMAL_ERRORS,
        "max_empty_lesion_predictions_out_of_94": MAX_EMPTY_LESION_PREDICTIONS,
        "experiments": {},
    }
    all_rows = []
    for loss, folder in (("bce", RUNS / "E2"), ("bce-dice", OUTPUT / "bce_dice")):
        prediction_probabilities = probabilities(folder, loss, loader)
        rows = sweep(prediction_probabilities, truth, loss)
        all_rows.extend(rows)
        results["experiments"][loss] = {
            **summarize(rows),
            "default_by_lesion_size": scores_by_lesion_size(prediction_probabilities, truth),
        }

    with (OUTPUT / "validation_sweep.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    (OUTPUT / "validation_summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
