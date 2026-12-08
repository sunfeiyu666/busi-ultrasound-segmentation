"""Run the fixed BUSI experiment protocol and evaluate the held-out split."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter, defaultdict

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from .train import ROOT, THRESHOLD, UNet, evaluate, overlay_mask, read_split, save_examples, score_masks

DATA = ROOT / "Dataset_BUSI" / "splits"
RUNS = ROOT / "runs" / "busi_experiment"
TRAINERS = {
    "E2": ("unet", "raw"),
    "E3": ("unet", "clahe"),
    "E4": ("attention-unet", "raw"),
}
LABELS = {
    "E1": "Otsu",
    "E2": "U-Net",
    "E3": "CLAHE + U-Net",
    "E4": "Attention U-Net",
}
COMMON = {
    "epochs": 30,
    "image_size": 128,
    "batch_size": 16,
    "seed": 42,
    "loss": "bce",
    "threshold": THRESHOLD,
    "learning_rate": 0.001,
    "train_images": 533,
    "val_images": 114,
}


def manifest_digest():
    return hashlib.sha256((DATA / "split_manifest.csv").read_bytes()).hexdigest()


def audit_data():
    with (DATA / "split_manifest.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected = json.loads((DATA / "split_summary.json").read_text(encoding="utf-8"))
    checked = defaultdict(dict)
    seen_groups = defaultdict(set)
    paths_by_split = defaultdict(set)
    if len({row["sample_id"] for row in rows}) != 780 or len(rows) != 780:
        raise ValueError("Expected 780 uniquely identified manifest rows")

    for row in rows:
        split, category = row["split"], row["category"]
        checked[split][category] = checked[split].get(category, 0) + 1
        seen_groups[row["duplicate_group_id"]].add(split)
        if split == "excluded":
            if row["output_image"] or row["output_mask"] or not row["exclusion_reason"]:
                raise ValueError(f"Invalid excluded entry: {row['sample_id']}")
            continue
        image = DATA / row["output_image"]
        mask = DATA / row["output_mask"]
        if image.name != mask.name or mask.parent != DATA / split / "masks" or image.parent != DATA / split / "images":
            raise ValueError(f"Invalid image/mask paths: {row['sample_id']}")
        with Image.open(image) as im, Image.open(mask) as label:
            labels = np.asarray(label)
            if im.size != label.size or label.mode != "L":
                raise ValueError(f"Mismatched image and mask geometry: {image.name}")
            if not np.all((labels == 0) | (labels == 255)) or bool(labels.any()) != (category != "normal"):
                raise ValueError(f"Unexpected mask values: {mask.name}")
        paths_by_split[split].add(image.name)

    if dict(checked) != expected["counts_by_category"] or any(len(splits) != 1 for splits in seen_groups.values()):
        raise ValueError("Manifest counts or duplicate group assignments do not match the split")
    for split, names in paths_by_split.items():
        for kind in ("images", "masks"):
            if {p.name for p in (DATA / split / kind).glob("*.png")} != names:
                raise ValueError(f"Unexpected files in {split}/{kind}")
    summary = {
        "counts": checked,
        "manifest_sha256": manifest_digest(),
        "known_duplicate_groups_spanning_splits": 0,
        "image_mask_pairs_checked": sum(len(paths) for paths in paths_by_split.values()),
    }
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "data_audit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


def train_experiment(experiment):
    model, preprocess = TRAINERS[experiment]
    train_configuration(RUNS / experiment, model, preprocess, COMMON["loss"])


def train_configuration(output, model, preprocess, loss):
    subprocess.run(
        [
            sys.executable, "-u", "-m", "busi.train",
            "--data", str(DATA), "--output", str(output),
            "--model", model, "--preprocess", preprocess, "--device", "cpu",
            "--epochs", str(COMMON["epochs"]), "--size", str(COMMON["image_size"]),
            "--batch-size", str(COMMON["batch_size"]), "--seed", str(COMMON["seed"]), "--loss", loss,
        ],
        check=True, cwd=ROOT,
    )


def load_model(experiment):
    model_name, _ = TRAINERS[experiment]
    return load_checkpoint(model_name, RUNS / experiment)


def load_checkpoint(model_name, folder):
    model = UNet(attention=model_name == "attention-unet")
    weights = torch.load(folder / "best_unet.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    return model.eval()


def otsu_mask(gray):
    _, dark = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    return dark > 0


def verify_training_run(folder, model, preprocess, loss):
    result = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    expected = {
        **COMMON, "model": model, "preprocess": preprocess, "loss": loss,
        "manifest_sha256": manifest_digest(),
    }
    if any(result["config"].get(key) != value for key, value in expected.items()):
        raise ValueError(f"{folder} does not match the fixed experiment settings")
    history = result["history"]
    best = max(history, key=lambda row: row["val"]["lesion_dice"])
    if len(history) != COMMON["epochs"] or (best["epoch"], best["val"]) != (result["best_epoch"], result["best_val"]):
        raise ValueError(f"{folder} has incomplete training results or inconsistent checkpoint selection")
    return {
        "config": result["config"], "best_epoch": best["epoch"],
        "checkpoint_sha256": hashlib.sha256((folder / "best_unet.pt").read_bytes()).hexdigest(),
    }


def verify_training_runs():
    return {
        experiment: verify_training_run(RUNS / experiment, model, preprocess, COMMON["loss"])
        for experiment, (model, preprocess) in TRAINERS.items()
    }


def save_test_comparison(path, images, truth, names, predictions):
    _, baseline_masks, baseline_dice = predictions["E2"]
    positive = np.flatnonzero(truth.any(axis=(1, 2)))
    ranked = positive[np.argsort(baseline_dice[positive], kind="stable")]
    normal = np.flatnonzero(~truth.any(axis=(1, 2)))
    largest_normal_prediction = normal[baseline_masks[normal].sum(axis=(1, 2)).argmax()]
    cases = (
        (ranked[len(ranked) // 2], "Median E2 lesion overlap"),
        (ranked[0], "Lowest E2 lesion overlap"),
        (largest_normal_prediction, "Largest E2 prediction on a normal image"),
    )
    tile, padding, heading = 128, 10, 26
    columns = ("Ultrasound", "Ground truth", *predictions)
    row_height = tile + heading
    width = padding + (tile + padding) * len(columns)
    board = Image.new("RGB", (width, heading + row_height * len(cases)), "#101820")
    draw = ImageDraw.Draw(board)
    for column, label in enumerate(columns):
        draw.text((padding + column * (tile + padding), 6), label, fill="white")
    for row, (index, label) in enumerate(cases):
        y = heading + row * row_height
        gray = images[index]
        panels = [Image.fromarray(gray), overlay_mask(gray, truth[index], (60, 230, 140))]
        panels.extend(overlay_mask(gray, comparison[1][index], (255, 100, 85)) for comparison in predictions.values())
        for column, panel in enumerate(panels):
            board.paste(panel, (padding + column * (tile + padding), y))
        draw.text((padding, y + tile + 3), f"{names[index]} | {label}", fill="white")
    board.save(path)


def evaluate_test():
    protocols = verify_training_runs()
    output = RUNS / "test"
    if output.exists():
        raise FileExistsError(output)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    raw, names = read_split(DATA, "test", COMMON["image_size"])
    enhanced, enhanced_names = read_split(DATA, "test", COMMON["image_size"], "clahe")
    truth = raw.tensors[1].numpy()[:, 0] > 0
    if len(names) != 114 or enhanced_names != names or not torch.equal(raw.tensors[1], enhanced.tensors[1]):
        raise ValueError("Test images or masks do not match across runs")
    images = np.rint(raw.tensors[0].numpy()[:, 0] * 255).astype(np.uint8)
    baseline_mask = np.stack([otsu_mask(image) for image in images])
    baseline_scores, baseline_dice = score_masks(baseline_mask, truth)
    predictions = {"E1": (baseline_scores, baseline_mask, baseline_dice)}
    for experiment, (_, preprocess) in TRAINERS.items():
        model = load_model(experiment)
        dataset = enhanced if preprocess == "clahe" else raw
        scores, masks, dice = evaluate(model, DataLoader(dataset, COMMON["batch_size"]), "cpu", COMMON["loss"])
        scores.pop("loss")
        predictions[experiment] = scores, masks, dice

    output.mkdir(parents=True, exist_ok=False)
    summary = []
    rows_by_image = []
    for experiment, (scores, masks, dice) in predictions.items():
        summary.append({"experiment": experiment, "method": LABELS[experiment], **scores})
        save_examples(output / f"{experiment}_examples.png", raw, names, masks, dice)
        for index, name in enumerate(names):
            target = truth[index]
            prediction = masks[index]
            has_lesion = bool(target.any())
            rows_by_image.append({
                "experiment": experiment,
                "sample_id": name,
                "category": name.split("_")[0],
                "target_pixels": int(target.sum()),
                "predicted_pixels": int(prediction.sum()),
                "lesion_dice": float(dice[index]) if has_lesion else "",
                "lesion_iou": float((target & prediction).sum() / (target | prediction).sum()) if has_lesion else "",
            })

    for path, rows in ((output / "test_metrics.csv", summary), (output / "per_image.csv", rows_by_image)):
        with path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    save_test_comparison(output / "test_comparison.png", images, truth, names, predictions)
    payload = {
        "manifest_sha256": manifest_digest(),
        "test_counts": dict(Counter(name.split("_")[0] for name in names)),
        "protocol": protocols,
        "metrics": summary,
    }
    (output / "test_metrics.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("audit")
    train = commands.add_parser("train")
    train.add_argument("experiment", choices=TRAINERS.keys())
    commands.add_parser("evaluate")
    args = parser.parse_args()
    if args.command == "audit":
        audit_data()
    elif args.command == "train":
        train_experiment(args.experiment)
    else:
        evaluate_test()


if __name__ == "__main__":
    main()
