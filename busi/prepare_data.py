"""Rebuild the fixed BUSI split from an extracted Dataset_BUSI_with_GT folder."""

import argparse
import csv
import shutil
from contextlib import ExitStack
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

from . import ROOT


METADATA = ROOT / "data"
DATASET = ROOT / "Dataset_BUSI"
SPLITS = ("train", "val", "test")
CATEGORIES = ("benign", "malignant", "normal")


def find_source(source, entry, category):
    parts = PurePosixPath(entry).parts
    if len(parts) != 3 or parts[:2] != ("Dataset_BUSI_with_GT", category):
        raise ValueError(f"Unexpected source path in manifest: {entry}")
    path = (source / category / parts[2]).resolve(strict=True)
    if not path.is_relative_to(source) or not path.is_file() or path.suffix != ".png":
        raise ValueError(f"Invalid source image or mask: {entry}")
    return path


def read_samples(source):
    with (METADATA / "split_manifest.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    samples = []
    names = set()
    for row in rows:
        split, category = row["split"], row["category"]
        if split == "excluded":
            continue
        name = row["sample_id"] + ".png"
        if split not in SPLITS or category not in CATEGORIES or PurePosixPath(name).name != name or "\\" in name:
            raise ValueError(f"Invalid sample entry: {row['sample_id']}")
        if name in names:
            raise ValueError(f"Duplicate sample ID: {name}")
        names.add(name)
        image = find_source(source, row["source_image"], category)
        masks = [find_source(source, entry, category) for entry in row["source_masks"].split("|")]
        samples.append((split, category, name, image, masks))
    return samples


def merge_masks(image_path, mask_paths, category):
    with Image.open(image_path) as image:
        size = image.size
    merged = np.zeros((size[1], size[0]), dtype=bool)
    for mask_path in mask_paths:
        with Image.open(mask_path) as mask:
            if mask.size != size:
                raise ValueError(f"Image and mask dimensions differ: {mask_path}")
            pixels = np.asarray(mask.convert("L"))
            if not np.all((pixels == 0) | (pixels == 255)):
                raise ValueError(f"Non-binary mask: {mask_path}")
            merged |= pixels > 0
    if bool(merged.any()) != (category != "normal"):
        raise ValueError(f"Unexpected foreground pixels: {image_path}")
    return Image.fromarray(merged.astype(np.uint8) * 255)


def prepare(source, output):
    source = source.resolve(strict=True)
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Destination already exists: {output}")
    samples = read_samples(source)
    if len(samples) != 761:
        raise ValueError("The split manifest must contain 761 included samples")
    output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as rollback:
        output.mkdir()
        rollback.callback(output.rmdir)
        for split in SPLITS:
            split_folder = output / split
            split_folder.mkdir()
            rollback.callback(split_folder.rmdir)
            for kind in ("images", "masks"):
                folder = split_folder / kind
                folder.mkdir()
                rollback.callback(folder.rmdir)
        for split, category, name, source_image, source_masks in samples:
            target_image = output / split / "images" / name
            target_mask = output / split / "masks" / name
            mask = merge_masks(source_image, source_masks, category)
            rollback.callback(target_image.unlink, missing_ok=True)
            shutil.copyfile(source_image, target_image)
            rollback.callback(target_mask.unlink, missing_ok=True)
            mask.save(target_mask)
        for filename in ("split_summary.json", "split_manifest.csv"):
            target = output / filename
            rollback.callback(target.unlink, missing_ok=True)
            shutil.copyfile(METADATA / filename, target)
        rollback.pop_all()
    print(f"Prepared {len(samples)} image and mask pairs at {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATASET / "Dataset_BUSI_with_GT")
    parser.add_argument("--output", type=Path, default=DATASET / "splits")
    args = parser.parse_args()
    prepare(args.source, args.output)


if __name__ == "__main__":
    main()
