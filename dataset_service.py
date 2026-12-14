"""Dataset discovery, validation, and statistics for the tomato image folders."""

import os
from collections import Counter
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageStat

PROJECT_ROOT = Path(__file__).resolve().parent
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}
SKIP_DIRECTORIES = {".git", "__pycache__", ".venv", "venv", "node_modules"}


def discover_splits():
    """Find sibling train/val directories without assuming their exact location."""
    for current, directories, _ in os.walk(PROJECT_ROOT):
        directories[:] = sorted(
            name for name in directories
            if name not in SKIP_DIRECTORIES and not name.startswith(".")
        )
        names = set(directories)
        if {"train", "val"}.issubset(names):
            return Path(current) / "train", Path(current) / "val"
    return None, None


@lru_cache(maxsize=1)
def dataset_snapshot():
    train_root, val_root = discover_splits()
    if train_root is None or val_root is None:
        return {
            "available": False,
            "error": "Matching train and val dataset folders were not found.",
            "classes": [],
            "paths": {"train": {}, "val": {}},
            "invalid_images": 0,
            "image_dimensions": [],
            "image_formats": [],
        }

    split_classes = {}
    all_classes = set()
    metadata_invalid_images = 0
    dimensions = Counter()
    formats = Counter()

    for split, root in (("train", train_root), ("val", val_root)):
        class_paths = {}
        for class_dir in sorted(root.iterdir(), key=lambda path: path.name.casefold()):
            if not class_dir.is_dir():
                continue
            all_classes.add(class_dir.name)
            valid_paths = []
            sampled_dimensions = False
            try:
                with os.scandir(class_dir) as entries:
                    filenames = sorted(
                        entry.name for entry in entries
                        if entry.is_file(follow_symlinks=False)
                        and Path(entry.name).suffix.lower() in IMAGE_EXTENSIONS
                    )
            except OSError:
                filenames = []
            for filename in filenames:
                path = class_dir / filename
                valid_paths.append(path)
                formats[path.suffix.lstrip(".").upper()] += 1
                if not sampled_dimensions:
                    try:
                        with Image.open(path) as image:
                            dimensions[image.size] += 1
                        sampled_dimensions = True
                    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
                        metadata_invalid_images += 1
            class_paths[class_dir.name] = valid_paths
        split_classes[split] = class_paths

    classes = sorted(all_classes, key=str.casefold)
    class_rows = []
    for class_name in classes:
        train_count = len(split_classes["train"].get(class_name, []))
        val_count = len(split_classes["val"].get(class_name, []))
        class_rows.append({
            "name": class_name,
            "train": train_count,
            "val": val_count,
            "total": train_count + val_count,
        })

    train_total = sum(row["train"] for row in class_rows)
    val_total = sum(row["val"] for row in class_rows)
    return {
        "available": True,
        "train_root": train_root,
        "val_root": val_root,
        "classes": class_rows,
        "paths": split_classes,
        "train_total": train_total,
        "val_total": val_total,
        "total": train_total + val_total,
        "invalid_images": None,
        "metadata_invalid_images": metadata_invalid_images,
        "image_dimensions": [
            {"width": width, "height": height, "count": count}
            for (width, height), count in sorted(dimensions.items())
        ],
        "image_formats": [
            {"format": image_format, "count": count}
            for image_format, count in sorted(formats.items())
        ],
    }


def verified_image_paths(progress_callback=None, include_training=True, expected_class_names=None):
    """Return readable split paths and labels using the shared class ordering."""
    snapshot = dataset_snapshot()
    if not snapshot["available"]:
        raise RuntimeError(snapshot["error"])
    class_names = [row["name"] for row in snapshot["classes"]]
    if not class_names:
        raise RuntimeError("The dataset has no class folders.")
    if expected_class_names is not None and class_names != expected_class_names:
        raise RuntimeError(
            "Dataset class names changed since this model was saved. Retrain the model."
        )

    class_indices = {name: index for index, name in enumerate(class_names)}
    train_paths, train_labels, val_paths, val_labels = [], [], [], []
    candidates = []
    for class_name in class_names:
        if include_training:
            candidates.extend(
                (path, class_indices[class_name], "train")
                for path in snapshot["paths"]["train"].get(class_name, [])
            )
        candidates.extend(
            (path, class_indices[class_name], "val")
            for path in snapshot["paths"]["val"].get(class_name, [])
        )

    invalid_images = 0
    for checked, (path, label, split) in enumerate(candidates, start=1):
        try:
            with Image.open(path) as image:
                image.verify()
            if split == "train":
                train_paths.append(path)
                train_labels.append(label)
            else:
                val_paths.append(path)
                val_labels.append(label)
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            invalid_images += 1
        if progress_callback and (checked % 250 == 0 or checked == len(candidates)):
            progress_callback({
                "stage": "validating",
                "checked": checked,
                "total": len(candidates),
                "invalid_images": invalid_images,
            })

    return (
        class_names,
        train_paths,
        train_labels,
        val_paths,
        val_labels,
        invalid_images,
    )


def gallery_samples(per_class=3):
    snapshot = dataset_snapshot()
    samples = []
    if not snapshot["available"]:
        return samples
    for row in snapshot["classes"]:
        for split in ("train", "val"):
            for path in snapshot["paths"][split].get(row["name"], [])[:per_class]:
                samples.append({
                    "class_name": row["name"],
                    "split": split,
                    "filename": path.name,
                    "url": f"/dataset/image/{split}/{row['name']}/{path.name}",
                })
    return samples


def resolve_image(split, class_name, filename):
    """Resolve only a known class image contained by a discovered split."""
    snapshot = dataset_snapshot()
    if not snapshot["available"] or split not in ("train", "val"):
        return None
    if class_name not in snapshot["paths"][split]:
        return None
    if Path(filename).name != filename:
        return None
    for path in snapshot["paths"][split][class_name]:
        if path.name == filename:
            return path
    return None


def eda_summary(samples_per_class=2):
    snapshot = dataset_snapshot()
    if not snapshot["available"]:
        return {"available": False, "error": snapshot["error"]}

    channel_histograms = [[0] * 256 for _ in range(3)]
    analyzed = 0
    sample_invalid_images = 0
    property_rows = []
    for row in snapshot["classes"]:
        for split in ("train", "val"):
            paths = snapshot["paths"][split].get(row["name"], [])[:samples_per_class]
            for path in paths:
                try:
                    with Image.open(path) as source:
                        image = source.convert("RGB")
                        image.thumbnail((128, 128))
                        pixels = image.histogram()
                        for channel in range(3):
                            channel_values = pixels[channel * 256:(channel + 1) * 256]
                            channel_histograms[channel] = [
                                total + count for total, count in
                                zip(channel_histograms[channel], channel_values)
                            ]
                        stats = ImageStat.Stat(image)
                        extrema = image.getextrema()
                        property_rows.append({
                            "class_name": row["name"],
                            "width": source.width,
                            "height": source.height,
                            "channels": len(image.getbands()),
                            "format": source.format or path.suffix.lstrip(".").upper(),
                            "minimum": min(channel[0] for channel in extrema),
                            "maximum": max(channel[1] for channel in extrema),
                            "average_intensity": round(sum(stats.mean) / 3, 2),
                        })
                        analyzed += 1
                except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
                    sample_invalid_images += 1
                    continue

    train_counts = [row["train"] for row in snapshot["classes"]]
    return {
        "available": True,
        "classes": [row["name"] for row in snapshot["classes"]],
        "train_counts": train_counts,
        "val_counts": [row["val"] for row in snapshot["classes"]],
        "totals": [row["total"] for row in snapshot["classes"]],
        "total_images": snapshot["total"],
        "class_count": len(snapshot["classes"]),
        "class_balance": (
            "Balanced" if train_counts and min(train_counts) == max(train_counts)
            else "Imbalanced"
        ),
        "invalid_images": sample_invalid_images,
        "analyzed_images": analyzed,
        "property_rows": property_rows,
        "histograms": {
            "red": channel_histograms[0],
            "green": channel_histograms[1],
            "blue": channel_histograms[2],
        },
        "dimensions": snapshot["image_dimensions"],
        "formats": snapshot["image_formats"],
    }
