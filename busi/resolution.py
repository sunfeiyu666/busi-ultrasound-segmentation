"""Compare two U-Net input sizes against native BUSI validation masks."""

import csv
import json
from statistics import fmean, median

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from .experiment import COMMON, DATA, manifest_digest
from .train import ROOT, THRESHOLD, UNet, read_split, score_masks


OUTPUT = ROOT / "runs" / "busi_improvement"
EXPERIMENTS = {
    128: OUTPUT / "bce_dice",
    192: OUTPUT / "bce_dice_192",
}


@torch.inference_mode()
def infer_validation_probabilities(size, folder):
    result = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    expected = {
        **COMMON, "image_size": size, "model": "unet", "preprocess": "raw", "loss": "bce-dice",
        "manifest_sha256": manifest_digest(),
    }
    if any(result["config"].get(key) != value for key, value in expected.items()):
        raise ValueError(f"Training settings differ from the resolution comparison: {folder}")
    history = result["history"]
    best = max(history, key=lambda record: record["val"]["lesion_dice"])
    if len(history) != COMMON["epochs"] or (best["epoch"], best["val"]) != (result["best_epoch"], result["best_val"]):
        raise ValueError(f"Incomplete training or inconsistent checkpoint selection: {folder}")
    model = UNet()
    model.load_state_dict(torch.load(folder / "best_unet.pt", map_location="cpu", weights_only=True))
    model.eval()
    dataset, names = read_split(DATA, "val", size)
    loader = DataLoader(dataset, batch_size=COMMON["batch_size"])
    probabilities = np.concatenate([model(images).sigmoid().numpy()[:, 0] for images, _ in loader])
    return dict(zip(names, probabilities)), result


def load_native_masks():
    targets = {}
    mask_dir = DATA / "val" / "masks"
    for mask_path in sorted(mask_dir.glob("*.png")):
        with Image.open(mask_path) as mask:
            targets[mask_path.stem] = np.asarray(mask.convert("L")) > 0
    if len(targets) != 114 or sum(bool(mask.any()) for mask in targets.values()) != 94:
        raise ValueError("Unexpected validation set")
    return targets


def scores_at_native_size(size, probabilities, targets):
    if probabilities.keys() != targets.keys():
        raise ValueError("Predictions and masks are from different samples")
    rows = []
    for name, truth in targets.items():
        native_size = (truth.shape[1], truth.shape[0])
        resized = Image.fromarray(probabilities[name]).resize(native_size, Image.Resampling.BILINEAR)
        predicted = np.asarray(resized) >= THRESHOLD
        target_pixels = int(truth.sum())
        predicted_pixels = int(predicted.sum())
        metrics, _ = score_masks(predicted[None], truth[None])
        rows.append({
            "image_size_used_for_training": size,
            "sample_id": name,
            "width": native_size[0],
            "height": native_size[1],
            "target_pixels": target_pixels,
            "target_fraction": target_pixels / truth.size,
            "predicted_pixels": predicted_pixels,
            "lesion_dice": metrics["lesion_dice"],
            "lesion_iou": metrics["lesion_iou"],
        })
    return rows


def summarize(size, rows, run):
    lesions = sorted((row for row in rows if row["target_pixels"]), key=lambda row: row["target_fraction"])
    normal = [row for row in rows if not row["target_pixels"]]
    smaller = lesions[:len(lesions) // 2]
    return {
        "input_size": size,
        "training_seconds": run["training_seconds"],
        "best_epoch": run["best_epoch"],
        "validation_dice_at_model_size": run["best_val"]["lesion_dice"],
        "native_lesion_dice": fmean(row["lesion_dice"] for row in lesions),
        "native_lesion_iou": fmean(row["lesion_iou"] for row in lesions),
        "lesion_images": len(lesions),
        "normal_images": len(normal),
        "normal_false_positives": sum(row["predicted_pixels"] > 0 for row in normal),
        "lesions_with_empty_prediction": sum(row["predicted_pixels"] == 0 for row in lesions),
        "smaller_lesions": len(smaller),
        "smaller_lesion_median_image_fraction": median(row["target_fraction"] for row in smaller),
        "smaller_lesion_dice": fmean(row["lesion_dice"] for row in smaller),
        "smaller_lesions_with_empty_prediction": sum(row["predicted_pixels"] == 0 for row in smaller),
    }


def main():
    torch.set_num_threads(4)
    targets = load_native_masks()
    all_rows = []
    summary = {
        "selection_split": "val",
        "manifest_sha256": manifest_digest(),
        "threshold": THRESHOLD,
        "comparison_space": "native mask dimensions, bilinear resize before thresholding",
        "experiments": [],
    }
    for size, folder in EXPERIMENTS.items():
        probabilities, result = infer_validation_probabilities(size, folder)
        rows = scores_at_native_size(size, probabilities, targets)
        all_rows.extend(rows)
        summary["experiments"].append(summarize(size, rows, result))
    with (OUTPUT / "resolution_per_image.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    (OUTPUT / "resolution_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
