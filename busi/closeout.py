"""Run the remaining BUSI coursework experiments and collect handoff results."""

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from .experiment import (
    COMMON, DATA, LABELS, RUNS, TRAINERS, load_checkpoint, manifest_digest, otsu_mask,
    save_test_comparison, train_configuration, verify_training_run,
)
from .train import ROOT, THRESHOLD, prepare_image, read_split, score_masks


OUTPUT = ROOT / "runs" / "busi_closeout"
THRESHOLDS = (0.30, 0.40, 0.50, 0.60, 0.70)


@dataclass(frozen=True)
class Experiment:
    label: str
    folder: Path
    model: str
    preprocess: str
    loss: str


SUPPLEMENTS = {
    "E5": Experiment("U-Net + BCE + Dice", ROOT / "runs" / "busi_improvement" / "bce_dice", "unet", "raw", "bce-dice"),
    "E6": Experiment("CLAHE + Attention U-Net + BCE + Dice", OUTPUT / "E6", "attention-unet", "clahe", "bce-dice"),
    "E7": Experiment("Bilateral + U-Net", OUTPUT / "E7", "unet", "bilateral", "bce"),
    "M1": Experiment("Median + U-Net", OUTPUT / "M1", "unet", "median", "bce"),
}
EXPERIMENTS = {
    **{key: Experiment(LABELS[key], RUNS / key, model, mode, COMMON["loss"])
       for key, (model, mode) in TRAINERS.items()},
    **SUPPLEMENTS,
}


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def data_summary():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    counts = json.loads((DATA / "split_summary.json").read_text(encoding="utf-8"))
    sizes = []
    foreground_fractions = []
    image_directory = DATA / "train" / "images"
    for image_path in sorted(image_directory.glob("*.png")):
        with Image.open(image_path) as image, Image.open(DATA / "train" / "masks" / image_path.name) as mask:
            if image.size != mask.size:
                raise ValueError(f"Size mismatch: {image_path}")
            sizes.append(image.size)
            foreground = np.asarray(mask) > 0
            if foreground.any():
                foreground_fractions.append(float(foreground.mean()))
    summary = {
        "split_counts": counts["counts_by_category"],
        "manifest_sha256": manifest_digest(),
        "training_images": len(sizes),
        "training_width_range": [min(w for w, _ in sizes), max(w for w, _ in sizes)],
        "training_height_range": [min(h for _, h in sizes), max(h for _, h in sizes)],
        "training_lesion_images": len(foreground_fractions),
        "training_lesion_median_image_fraction": median(foreground_fractions),
    }
    (OUTPUT / "data_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    modes = ("raw", "clahe", "median", "bilateral")
    board = Image.new("RGB", (700, 335), "#101820")
    draw = ImageDraw.Draw(board)
    for column, heading in enumerate(("Raw", "CLAHE", "Median 3x3", "Bilateral", "Otsu mask")):
        draw.text((10 + 138 * column, 8), heading, fill="white")
    for row, category in enumerate(("benign", "malignant")):
        path = min(image_directory.glob(f"{category}_*.png"))
        with Image.open(path) as image:
            variants = [np.rint(prepare_image(image, 128, mode) * 255).astype(np.uint8) for mode in modes]
        variants.append(otsu_mask(variants[0]).astype(np.uint8) * 255)
        for column, pixels in enumerate(variants):
            board.paste(Image.fromarray(pixels), (10 + column * 138, 28 + row * 152))
        draw.text((10, 160 + row * 152), path.stem, fill="white")
    board.save(OUTPUT / "preprocessing_examples.png")
    print(json.dumps(summary), flush=True)


def aligned_split(split, modes):
    raw, names = read_split(DATA, split, COMMON["image_size"])
    if len(names) != 114:
        raise ValueError(f"Expected 114 samples in {split}")
    truth = raw.tensors[1]
    images = {"raw": raw.tensors[0]}
    for mode in sorted(set(modes) - {"raw"}):
        processed, processed_names = read_split(DATA, split, COMMON["image_size"], mode)
        if processed_names != names or not torch.equal(processed.tensors[1], truth):
            raise ValueError(f"Misaligned {mode} inputs in {split}")
        images[mode] = processed.tensors[0]
    return images, names, truth.numpy()[:, 0] > 0


@torch.inference_mode()
def predict_probabilities(model, inputs):
    return np.concatenate([
        model(batch).sigmoid()[:, 0].numpy()
        for batch in inputs.split(COMMON["batch_size"])
    ])


def overlap_scores(predicted, truth):
    scores, dice = score_masks(predicted, truth)
    positive = truth.any(axis=(1, 2))
    detected = predicted[positive]
    target = truth[positive]
    tp = int((detected & target).sum())
    predicted_pixels = int(detected.sum())
    scores["lesion_pixel_precision"] = tp / predicted_pixels if predicted_pixels else 0.0
    scores["lesion_pixel_recall"] = tp / int(target.sum())
    return scores, dice


@torch.inference_mode()
def latency_ms(predict, samples):
    for sample in samples[:3]:
        predict(sample)
    times = []
    for sample in samples[:32]:
        started = perf_counter()
        predict(sample)
        times.append((perf_counter() - started) * 1000)
    return median(times)


def compare_test():
    protocols = {
        key: verify_training_run(item.folder, item.model, item.preprocess, item.loss)
        for key, item in EXPERIMENTS.items()
    }
    output = OUTPUT / "assessment"
    if output.exists():
        raise FileExistsError(output)
    images, names, truth = aligned_split("test", [item.preprocess for item in EXPERIMENTS.values()])
    gray = np.rint(images["raw"].numpy()[:, 0] * 255).astype(np.uint8)
    otsu_predictions = np.stack([otsu_mask(image) for image in gray])
    predictions = {"E1": (*overlap_scores(otsu_predictions, truth), otsu_predictions)}
    timings = {"E1": latency_ms(otsu_mask, gray)}
    for key, item in EXPERIMENTS.items():
        model = load_checkpoint(item.model, item.folder)
        inputs = images[item.preprocess]
        candidate = predict_probabilities(model, inputs) >= THRESHOLD
        predictions[key] = (*overlap_scores(candidate, truth), candidate)
        timings[key] = latency_ms(lambda sample: model(sample[None]).sigmoid() >= THRESHOLD, inputs)

    output.mkdir(parents=True, exist_ok=False)
    summary_rows = []
    image_rows = []
    for key, (scores, dice, masks) in predictions.items():
        summary_rows.append({
            "experiment": key,
            "method": LABELS["E1"] if key == "E1" else EXPERIMENTS[key].label,
            **scores,
            "parameters": 0 if key == "E1" else protocols[key]["config"]["parameters"],
            "cpu_inference_median_ms": timings[key],
        })
        for name, predicted, target, image_dice in zip(names, masks, truth, dice):
            image_rows.append({
                "experiment": key, "sample_id": name, "tp_pixels": int((predicted & target).sum()),
                "target_pixels": int(target.sum()), "predicted_pixels": int(predicted.sum()),
                "lesion_dice": float(image_dice) if target.any() else "",
            })
    write_csv(output / "test_metrics.csv", summary_rows)
    write_csv(output / "test_per_image.csv", image_rows)
    save_test_comparison(output / "test_comparison.png", gray, truth, names, {
        key: (scores, masks, dice) for key, (scores, dice, masks) in predictions.items()
    })
    details = {
        "evaluation": "Supplementary comparison on the previously reported test split",
        "threshold": THRESHOLD, "manifest_sha256": manifest_digest(),
        "latency": "Median of 32 single-image CPU calls at 4 Torch threads, after 3 warm-up calls, using preprocessed inputs",
        "protocol": protocols, "metrics": summary_rows,
    }
    (output / "test_metrics.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary_rows), flush=True)


def threshold_study():
    selected = {key: EXPERIMENTS[key] for key in ("E2", "E5", "E6")}
    images, _, truth = aligned_split("val", [item.preprocess for item in selected.values()])
    rows = []
    for key, item in selected.items():
        verify_training_run(item.folder, item.model, item.preprocess, item.loss)
        model = load_checkpoint(item.model, item.folder)
        probability = predict_probabilities(model, images[item.preprocess])
        for threshold in THRESHOLDS:
            scores, _ = overlap_scores(probability >= threshold, truth)
            rows.append({"experiment": key, "threshold": threshold, **scores})
    write_csv(OUTPUT / "validation_thresholds.csv", rows)
    print(f"Saved {len(rows)} validation threshold results", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("data-summary")
    train = commands.add_parser("train")
    train.add_argument("experiment", choices=("E6", "E7", "M1"))
    commands.add_parser("evaluate")
    commands.add_parser("thresholds")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    if args.command == "train":
        item = SUPPLEMENTS[args.experiment]
        train_configuration(item.folder, item.model, item.preprocess, item.loss)
    elif args.command == "data-summary":
        data_summary()
    elif args.command == "evaluate":
        compare_test()
    else:
        threshold_study()


if __name__ == "__main__":
    main()
