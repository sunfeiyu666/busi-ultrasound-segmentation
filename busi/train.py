"""Train a small pixelwise U-Net on the fixed BUSI training and validation splits."""

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from . import ROOT

THRESHOLD = 0.5
PREPROCESSING = ("raw", "clahe", "median", "bilateral")


def prepare_image(image, size, preprocess="raw"):
    pixels = np.asarray(image.convert("L").resize((size, size), Image.Resampling.BILINEAR))
    if preprocess != "raw":
        import cv2

        if preprocess == "clahe":
            pixels = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(pixels)
        elif preprocess == "median":
            pixels = cv2.medianBlur(pixels, 3)
        elif preprocess == "bilateral":
            pixels = cv2.bilateralFilter(pixels, d=5, sigmaColor=30, sigmaSpace=5)
        else:
            raise ValueError(f"Unknown preprocessing method: {preprocess}")
    return pixels.astype(np.float32) / 255


def read_split(root, split, size, preprocess="raw"):
    image_paths = sorted((root / split / "images").glob("*.png"))
    mask_paths = {path.name: path for path in (root / split / "masks").glob("*.png")}
    if not image_paths or {path.name for path in image_paths} != set(mask_paths):
        raise ValueError(f"{split}: each image must have one mask with the same filename")

    images = []
    masks = []
    names = []
    for path in image_paths:
        with Image.open(path) as image, Image.open(mask_paths[path.name]) as mask:
            if image.size != mask.size:
                raise ValueError(f"{split}: image and mask dimensions differ for {path.name}")
            mask = mask.convert("L").resize((size, size), Image.Resampling.NEAREST)
            target = np.asarray(mask) > 0
            if target.any() == path.stem.startswith("normal_"):
                raise ValueError(f"{split}: unexpected mask foreground for {path.name}")
            images.append(prepare_image(image, size, preprocess))
            masks.append(target.astype(np.float32))
            names.append(path.stem)

    tensors = [torch.from_numpy(np.stack(items)[:, None]) for items in (images, masks)]
    return TensorDataset(*tensors), names


def double_conv(input_channels, output_channels):
    return nn.Sequential(
        nn.Conv2d(input_channels, output_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(output_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(output_channels),
        nn.ReLU(inplace=True),
    )


class AttentionGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(1, channels // 2)
        self.skip_projection = nn.Conv2d(channels, hidden, 1)
        self.decoder_projection = nn.Conv2d(channels, hidden, 1)
        self.score = nn.Conv2d(hidden, 1, 1)

    def forward(self, skip, decoder):
        activation = F.relu(self.skip_projection(skip) + self.decoder_projection(decoder))
        return skip * self.score(activation).sigmoid()


class UNet(nn.Module):
    def __init__(self, attention=False):
        super().__init__()
        widths = (8, 16, 32, 64)
        self.encoders = nn.ModuleList(
            double_conv(inputs, outputs) for inputs, outputs in zip((1,) + widths, widths)
        )
        self.pool = nn.MaxPool2d(2)
        decoder_widths = list(zip(widths[:0:-1], widths[-2::-1]))
        self.upsamples = nn.ModuleList(
            nn.ConvTranspose2d(inputs, outputs, 2, stride=2) for inputs, outputs in decoder_widths
        )
        self.decoders = nn.ModuleList(
            double_conv(2 * outputs, outputs) for _, outputs in decoder_widths
        )
        self.output = nn.Conv2d(widths[0], 1, 1)
        self.gates = nn.ModuleList(AttentionGate(outputs) for _, outputs in decoder_widths) if attention else None

    def forward(self, x):
        skips = []
        for encoder in self.encoders[:-1]:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)
        x = self.encoders[-1](x)
        for index, (upsample, decoder, skip) in enumerate(zip(self.upsamples, self.decoders, reversed(skips))):
            x = upsample(x)
            if self.gates is not None:
                skip = self.gates[index](skip, x)
            x = decoder(torch.cat((x, skip), dim=1))
        return self.output(x)


def segmentation_loss(logits, targets, loss_name):
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    if loss_name == "bce":
        return bce
    probabilities = logits.sigmoid().flatten(1)
    targets = targets.flatten(1)
    dice = (2 * (probabilities * targets).sum(1) + 1) / (
        probabilities.sum(1) + targets.sum(1) + 1
    )
    return bce + (1 - dice).mean()


@torch.inference_mode()
def evaluate(model, loader, device, loss_name):
    model.eval()
    predictions = []
    total_loss = 0
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        logits = model(images)
        total_loss += segmentation_loss(logits, masks, loss_name).item() * len(images)
        predictions.append((logits.sigmoid() >= THRESHOLD).cpu())
    predicted = torch.cat(predictions).numpy()[:, 0]
    truth = loader.dataset.tensors[1].numpy()[:, 0] > 0
    metrics, dice = score_masks(predicted, truth)
    return {"loss": total_loss / len(truth), **metrics}, predicted, dice


def score_masks(predicted, truth):
    predicted_area = predicted.sum(axis=(1, 2))
    truth_area = truth.sum(axis=(1, 2))
    overlap = (predicted & truth).sum(axis=(1, 2))
    lesion = truth_area > 0
    dice = np.zeros(len(truth))
    dice[lesion] = 2 * overlap[lesion] / (predicted_area[lesion] + truth_area[lesion])
    iou = overlap[lesion] / (predicted_area[lesion] + truth_area[lesion] - overlap[lesion])
    normal_count = int((~lesion).sum())
    normal_false_positives = int(((~lesion) & (predicted_area > 0)).sum())
    metrics = {
        "lesion_dice": float(dice[lesion].mean()) if lesion.any() else None,
        "lesion_iou": float(iou.mean()) if lesion.any() else None,
        "lesion_count": int(lesion.sum()),
        "normal_count": normal_count,
        "normal_false_positives": normal_false_positives,
        "normal_false_positive_rate": normal_false_positives / normal_count if normal_count else None,
        "lesions_with_empty_prediction": int((lesion & (predicted_area == 0)).sum()),
    }
    return metrics, dice


def overlay_mask(gray, region, color):
    rgb = np.repeat(gray[..., None], 3, axis=2)
    rgb[region] = (0.55 * rgb[region] + 0.45 * np.asarray(color)).astype(np.uint8)
    return Image.fromarray(rgb)


def save_examples(path, dataset, names, predicted, dice):
    images, masks = (tensor.numpy()[:, 0] for tensor in dataset.tensors)
    truth = masks > 0
    lesion = truth.any(axis=(1, 2))
    ranked = np.flatnonzero(lesion)
    ranked = ranked[np.argsort(dice[ranked])]
    selected = [ranked[-1], ranked[len(ranked) // 2], ranked[0]]
    normal = np.flatnonzero(~lesion)
    normal_areas = predicted[normal].sum(axis=(1, 2))
    selected.extend(dict.fromkeys((normal[normal_areas.argmax()], normal[normal_areas.argmin()])))

    tile, margin, label_height = 144, 12, 22
    row_height = tile + label_height + margin
    canvas = Image.new("RGB", (3 * tile + 4 * margin, label_height + margin + len(selected) * row_height), "#101820")
    draw = ImageDraw.Draw(canvas)
    for column, title in enumerate(("Ultrasound", "Ground truth", "Prediction")):
        draw.text((margin + column * (tile + margin), margin), title, fill="#ffffff")
    for row, index in enumerate(selected):
        y = label_height + margin + row * row_height
        gray = np.rint(images[index] * 255).astype(np.uint8)
        panels = (
            Image.fromarray(gray),
            overlay_mask(gray, truth[index], (60, 230, 140)),
            overlay_mask(gray, predicted[index], (255, 100, 85)),
        )
        for column, panel in enumerate(panels):
            tile_image = panel.resize((tile, tile), Image.Resampling.BILINEAR)
            canvas.paste(tile_image, (margin + column * (tile + margin), y))
        label = f"Dice {dice[index]:.3f}" if lesion[index] else (
            "False positive" if predicted[index].any() else "Empty prediction"
        )
        draw.text((margin, y + tile + 5), f"{names[index]}   |   {label}", fill="#ffffff")
    canvas.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "Dataset_BUSI" / "splits")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "busi_pilot")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--loss", choices=("bce", "bce-dice"), default="bce")
    parser.add_argument("--model", choices=("unet", "attention-unet"), default="unet")
    parser.add_argument("--preprocess", choices=PREPROCESSING, default="raw")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.size < 8 or args.size % 8:
        parser.error("epochs and batch size must be positive, and size must be a positive multiple of 8")

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch environment")
    torch.set_num_threads(min(6, os.cpu_count() or 1))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if args.preprocess != "raw":
        import cv2

        cv2.setNumThreads(1)
    train, _ = read_split(args.data, "train", args.size, args.preprocess)
    val, val_names = read_split(args.data, "val", args.size, args.preprocess)
    if val.tensors[1].flatten(1).any(1).unique().numel() != 2:
        raise ValueError("Validation requires both lesion and normal images")

    shuffle_seed = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train, args.batch_size, shuffle=True, generator=shuffle_seed)
    val_loader = DataLoader(val, args.batch_size)
    model = UNet(attention=args.model == "attention-unet").to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    manifest = args.data / "split_manifest.csv"
    config = {
        "model": args.model,
        "preprocess": args.preprocess,
        "epochs": args.epochs,
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest.is_file() else None,
        "parameters": sum(p.numel() for p in model.parameters()),
        "device": str(device),
        "device_name": device_name,
        "torch_version": torch.__version__,
        "image_size": args.size,
        "batch_size": args.batch_size,
        "learning_rate": 1e-3,
        "seed": args.seed,
        "loss": args.loss,
        "threshold": THRESHOLD,
        "train_images": len(train),
        "val_images": len(val),
    }
    print(json.dumps(config), flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    checkpoint = args.output / "best_unet.pt"
    best_dice = -1.0
    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        epoch_started = time.perf_counter()
        model.train()
        epoch_loss = 0
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = segmentation_loss(model(images), masks, args.loss)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(images)

        val_metrics, _, _ = evaluate(model, val_loader, device, args.loss)
        record = {
            "epoch": epoch,
            "seconds": round(time.perf_counter() - epoch_started, 3),
            "train_loss": epoch_loss / len(train),
            "val": val_metrics,
        }
        history.append(record)
        if val_metrics["lesion_dice"] > best_dice:
            best_dice = val_metrics["lesion_dice"]
            best_epoch = epoch
            torch.save(model.state_dict(), checkpoint)
        print(json.dumps(record), flush=True)

    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    best_metrics, predictions, dice = evaluate(model, val_loader, device, args.loss)
    save_examples(args.output / "val_examples.png", val, val_names, predictions, dice)
    summary = {
        "config": config,
        "training_seconds": round(time.perf_counter() - started, 3),
        "peak_gpu_allocated_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 1)
        if device.type == "cuda" else None,
        "best_epoch": best_epoch,
        "best_val": best_metrics,
        "history": history,
    }
    (args.output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Saved verified checkpoint and validation outputs in {args.output}", flush=True)


if __name__ == "__main__":
    main()
