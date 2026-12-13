"""Dataset validation, reproducible splits and ordered RGB batches."""
import csv
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random
from shutil import copy2
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps

from config import (
    BATCH_SIZE, CLASS_NAMES, DATASET_PROCESSED_DIR, IMAGE_CHANNELS, IMAGE_SIZE,
    OUTPUT_DIR, RANDOM_SEED, TRAIN_SPLIT, VAL_SPLIT,
)

SPLITS = ("train", "val", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif"}


def _labeled_paths(directory):
    directory = Path(directory)
    present = {entry.name for entry in directory.iterdir() if entry.is_dir()}
    if present != set(CLASS_NAMES):
        raise ValueError(f"{directory}: missing classes {set(CLASS_NAMES) - present}, "
                         f"unexpected classes {present - set(CLASS_NAMES)}")
    for index, name in enumerate(CLASS_NAMES):
        for path in sorted((directory / name).rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                yield path, index


def _decode(path, *, resize=False):
    with Image.open(path) as source:
        source.load()
        image = ImageOps.exif_transpose(source).convert("RGB")
    if resize:
        height, width = IMAGE_SIZE
        return image.resize((width, height), Image.Resampling.BILINEAR)
    return image


def _scan(directory):
    counts = dict.fromkeys(CLASS_NAMES, 0)
    flagged = []
    hashes = set()
    for path, index in _labeled_paths(directory):
        try:
            _decode(path)
            digest = sha256(path.read_bytes()).digest()
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            flagged.append(path)
            continue
        counts[CLASS_NAMES[index]] += 1
        if digest in hashes:
            flagged.append(path)
        hashes.add(digest)
    return counts, flagged


def validate_dataset(raw_dir: Path) -> dict[str, int]:
    """Count decodable images, including any exact duplicates."""
    return _scan(raw_dir)[0]


def clean_dataset(raw_dir: Path) -> list[Path]:
    """Identify broken files and additional exact copies for review."""
    return _scan(raw_dir)[1]


def split_dataset(raw_dir: Path, processed_dir: Path, seed: int = RANDOM_SEED) -> None:
    """Copy validated class folders into reproducible, stratified splits."""
    processed_dir = Path(processed_dir)
    counts, flagged = _scan(raw_dir)
    if flagged:
        raise ValueError(f"Review {len(flagged)} broken or duplicate files before splitting")
    if min(counts.values()) < 3:
        raise ValueError("Each class needs at least three decodable images")
    processed_dir.mkdir(parents=True, exist_ok=True)
    if any((processed_dir / split).exists() for split in SPLITS):
        raise FileExistsError(f"Split already exists in {processed_dir}")
    rng = Random(seed)
    paths = list(_labeled_paths(raw_dir))
    with TemporaryDirectory(dir=processed_dir) as temporary:
        staging = Path(temporary)
        for index, name in enumerate(CLASS_NAMES):
            members = [path for path, label in paths if label == index]
            rng.shuffle(members)
            total = len(members)
            train_end = min(total - 2, max(1, round(total * TRAIN_SPLIT)))
            val_end = min(total - 1, train_end + max(1, round(total * VAL_SPLIT)))
            for split, subset in zip(SPLITS, (members[:train_end], members[train_end:val_end], members[val_end:])):
                destination = staging / split / name
                destination.mkdir(parents=True)
                for source in subset:
                    target = destination / source.relative_to(Path(raw_dir) / name)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    copy2(source, target)
        published = []
        try:
            for split in SPLITS:
                destination = processed_dir / split
                (staging / split).rename(destination)
                published.append(split)
        except OSError:
            for split in reversed(published):
                (processed_dir / split).rename(staging / split)
            raise


def _count_paths(paths):
    counts = dict.fromkeys(CLASS_NAMES, 0)
    for _, index in paths:
        counts[CLASS_NAMES[index]] += 1
    return counts


def summarize_class_distribution(processed_dir: Path = DATASET_PROCESSED_DIR) -> dict[str, dict[str, int]]:
    """Count supported files by split and class."""
    return {split: _count_paths(_labeled_paths(Path(processed_dir) / split)) for split in SPLITS}


def calculate_class_weights(train_dir: Path = DATASET_PROCESSED_DIR / "train") -> dict[int, float]:
    """Return N / (K * n_c) weights keyed by CLASS_NAMES indices."""
    counts = _count_paths(_labeled_paths(train_dir))
    if not all(counts.values()):
        raise ValueError(f"Training data needs all classes: {counts}")
    total = sum(counts.values())
    return {index: total / (len(CLASS_NAMES) * counts[name])
            for index, name in enumerate(CLASS_NAMES)}


def load_dataset(split_dir: Path = DATASET_PROCESSED_DIR / "train", *, shuffle: bool = False,
                 batch_size: int = BATCH_SIZE, seed: int = RANDOM_SEED):
    """Load ordered sparse labels and RGB float32 pixels in [0, 255]."""
    import numpy as np
    import tensorflow as tf

    paths = list(_labeled_paths(split_dir))
    if not all(_count_paths(paths).values()):
        raise ValueError(f"{split_dir}: each class needs at least one image")

    def read_image(path):
        filename = Path(path.numpy().decode("utf-8"))
        return np.asarray(_decode(filename, resize=True), dtype=np.float32)

    def load_example(path, label):
        image = tf.py_function(read_image, [path], Tout=tf.float32)
        image.set_shape((*IMAGE_SIZE, IMAGE_CHANNELS))
        return image, label

    dataset = tf.data.Dataset.from_tensor_slices(
        ([str(path) for path, _ in paths], [label for _, label in paths])
    )
    if shuffle:
        dataset = dataset.shuffle(len(paths), seed=seed)
    return dataset.map(load_example, num_parallel_calls=tf.data.AUTOTUNE).batch(
        batch_size
    ).prefetch(tf.data.AUTOTUNE)


DISPLAY_CLASS_NAMES = {
    "xe_may": "Xe máy",
    "o_to": "Ô tô",
    "xe_tai": "Xe tải",
    "xe_buyt": "Xe buýt",
}

RAW_ARCHIVE_FOLDER_MAP = {
    "xe_may": "Motobikes",
    "o_to": "Cars",
    "xe_tai": "Trucks",
    "xe_buyt": "Buses",
}


def _scan_raw_archive(archive_dir: Path) -> dict[str, dict[str, int]]:
    """Summarize raw archive folders before cleaning (exact duplicates and non-images)."""
    summary = {}
    seen_hashes = set()
    for name in CLASS_NAMES:
        folder_name = RAW_ARCHIVE_FOLDER_MAP[name]
        folder = archive_dir / folder_name
        if not folder.is_dir():
            raise FileNotFoundError(f"Missing raw archive folder: {folder}")
        files = sorted(p for p in folder.rglob("*") if p.is_file())
        supported = [p for p in files if p.suffix.lower() in IMAGE_EXTENSIONS]
        broken = 0
        duplicates = 0
        valid = 0
        for path in supported:
            raw_bytes = path.read_bytes()
            try:
                with Image.open(path) as img:
                    img.verify()
                digest = sha256(raw_bytes).digest()
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
                broken += 1
                continue
            valid += 1
            if digest in seen_hashes:
                duplicates += 1
            seen_hashes.add(digest)
        summary[name] = {
            "raw_folder": folder_name,
            "raw_total_files": len(files),
            "supported_images": len(supported),
            "non_image_files": len(files) - len(supported),
            "broken_images": broken,
            "exact_duplicates": duplicates,
            "unique_valid_raw": valid - duplicates,
        }
    return summary


def _inspect_processed_metadata(processed_dir: Path) -> dict:
    """Collect extension, resolution, and duplicate statistics from processed splits."""
    widths, heights = [], []
    extensions = Counter()
    hashes = Counter()
    for split in SPLITS:
        for path, _ in _labeled_paths(processed_dir / split):
            extensions[path.suffix.lower()] += 1
            with Image.open(path) as img:
                w, h = img.size
                widths.append(w)
                heights.append(h)
            hashes[sha256(path.read_bytes()).digest()] += 1
    widths.sort()
    heights.sort()
    mid = len(widths) // 2
    return {
        "total_images": len(widths),
        "extensions": dict(extensions),
        "exact_duplicates": sum(count - 1 for count in hashes.values() if count > 1),
        "width_px": {"min": widths[0], "median": widths[mid], "max": widths[-1]},
        "height_px": {"min": heights[0], "median": heights[mid], "max": heights[-1]},
    }


def plot_class_distribution(
    distribution: dict[str, dict[str, int]],
    output_path: Path = OUTPUT_DIR / "figures" / "dataset_class_distribution.png",
) -> Path:
    """Save a two-panel Vietnamese chart of total class balance and train/val/test splits."""
    import numpy as np
    from matplotlib.figure import Figure

    totals = [sum(distribution[split][name] for split in SPLITS) for name in CLASS_NAMES]
    grand_total = sum(totals)
    labels = [f"{DISPLAY_CLASS_NAMES[name]}\n({name})" for name in CLASS_NAMES]

    fig = Figure(figsize=(11.5, 4.8), constrained_layout=True)
    ax_total, ax_split = fig.subplots(1, 2)

    # Panel 1: Overall class counts and percentages
    x = np.arange(len(CLASS_NAMES))
    palette = ["#1f5a99", "#3b82c4", "#6baed6", "#9ecae1"]
    bars = ax_total.bar(x, totals, color=palette, width=0.58, edgecolor="#163d66", linewidth=0.8)
    total_str = f"{grand_total:,}".replace(",", ".")
    ax_total.set_title(
        f"Tổng số ảnh và tỉ trọng theo lớp (N = {total_str})",
        fontsize=11.5,
        fontweight="bold",
    )
    ax_total.set_xticks(x, labels, fontsize=9.5)
    ax_total.set_ylabel("Số lượng ảnh", fontsize=10)
    ax_total.set_ylim(0, max(totals) * 1.18)
    ax_total.grid(axis="y", linestyle="--", alpha=0.35)
    ax_total.set_axisbelow(True)
    ax_total.spines["top"].set_visible(False)
    ax_total.spines["right"].set_visible(False)
    for bar, count in zip(bars, totals):
        pct = count / grand_total * 100.0
        ax_total.text(
            bar.get_x() + bar.get_width() / 2,
            count + max(totals) * 0.025,
            f"{count:,}\n({pct:.1f}%)".replace(",", "."),
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#1b263b",
        )

    # Panel 2: Train / Val / Test split per class
    split_labels = {"train": "Train (70%)", "val": "Val (15%)", "test": "Test (15%)"}
    split_colors = {"train": "#1f5a99", "val": "#f28e2b", "test": "#59a14f"}
    bar_width = 0.25
    offsets = (-bar_width, 0.0, bar_width)
    max_split = max(distribution[split][name] for split in SPLITS for name in CLASS_NAMES)
    for offset, split in zip(offsets, SPLITS):
        counts = [distribution[split][name] for name in CLASS_NAMES]
        rects = ax_split.bar(
            x + offset,
            counts,
            width=bar_width,
            label=f"{split_labels[split]} · {sum(counts):,}".replace(",", "."),
            color=split_colors[split],
            edgecolor="white",
            linewidth=0.6,
        )
        for rect, count in zip(rects, counts):
            ax_split.text(
                rect.get_x() + rect.get_width() / 2,
                count + max_split * 0.018,
                str(count),
                ha="center",
                va="bottom",
                fontsize=8.2,
                color="#1b263b",
            )
    ax_split.set_title("Phân bố ảnh theo tập Train / Val / Test", fontsize=11.5, fontweight="bold")
    ax_split.set_xticks(x, labels, fontsize=9.5)
    ax_split.set_ylabel("Số lượng ảnh", fontsize=10)
    ax_split.set_ylim(0, max_split * 1.18)
    ax_split.grid(axis="y", linestyle="--", alpha=0.35)
    ax_split.set_axisbelow(True)
    ax_split.spines["top"].set_visible(False)
    ax_split.spines["right"].set_visible(False)
    ax_split.legend(frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=9)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    return output_path


def export_dataset_report(
    processed_dir: Path = DATASET_PROCESSED_DIR,
    output_dir: Path = OUTPUT_DIR,
    raw_archive_dir: Path | None = None,
) -> dict:
    """Export distribution CSV, optional cleaning CSV, JSON summary, and class chart."""
    processed_dir = Path(processed_dir)
    output_dir = Path(output_dir)
    tables_dir = output_dir / "tables"
    figures_dir = output_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    distribution = summarize_class_distribution(processed_dir)
    class_weights = calculate_class_weights(processed_dir / "train")
    metadata = _inspect_processed_metadata(processed_dir)

    totals_by_class = {
        name: sum(distribution[split][name] for split in SPLITS) for name in CLASS_NAMES
    }
    totals_by_split = {
        split: sum(distribution[split].values()) for split in SPLITS
    }
    grand_total = sum(totals_by_class.values())

    dist_csv = tables_dir / "dataset_distribution.csv"
    with dist_csv.open("w", encoding="utf-8", newline="") as out:
        fieldnames = [
            "class_index",
            "class_name",
            "display_name",
            "train",
            "val",
            "test",
            "total",
            "ratio_pct",
            "train_class_weight",
        ]
        writer = csv.DictWriter(out, fieldnames=fieldnames)
        writer.writeheader()
        for index, name in enumerate(CLASS_NAMES):
            total = totals_by_class[name]
            writer.writerow({
                "class_index": index,
                "class_name": name,
                "display_name": DISPLAY_CLASS_NAMES[name],
                "train": distribution["train"][name],
                "val": distribution["val"][name],
                "test": distribution["test"][name],
                "total": total,
                "ratio_pct": round(total / grand_total * 100.0, 2),
                "train_class_weight": round(class_weights[index], 4),
            })
        writer.writerow({
            "class_index": "",
            "class_name": "total",
            "display_name": "Tổng cộng",
            "train": totals_by_split["train"],
            "val": totals_by_split["val"],
            "test": totals_by_split["test"],
            "total": grand_total,
            "ratio_pct": 100.0,
            "train_class_weight": "",
        })

    cleaning_summary = None
    cleaning_csv = None
    if raw_archive_dir is not None and Path(raw_archive_dir).is_dir():
        raw_stats = _scan_raw_archive(Path(raw_archive_dir))
        cleaning_summary = {}
        cleaning_csv = tables_dir / "dataset_cleaning_summary.csv"
        with cleaning_csv.open("w", encoding="utf-8", newline="") as out:
            fieldnames = [
                "class_name",
                "display_name",
                "raw_folder",
                "raw_total_files",
                "non_image_files",
                "broken_images",
                "exact_duplicates",
                "unique_valid_raw",
                "additional_filtered",
                "processed_total",
                "removed_total",
                "retention_pct",
            ]
            writer = csv.DictWriter(out, fieldnames=fieldnames)
            writer.writeheader()
            agg = Counter()
            for name in CLASS_NAMES:
                item = raw_stats[name]
                processed_count = totals_by_class[name]
                additional_filtered = item["unique_valid_raw"] - processed_count
                removed_total = item["raw_total_files"] - processed_count
                retention_pct = round(processed_count / item["raw_total_files"] * 100.0, 2)
                row = {
                    "class_name": name,
                    "display_name": DISPLAY_CLASS_NAMES[name],
                    "raw_folder": item["raw_folder"],
                    "raw_total_files": item["raw_total_files"],
                    "non_image_files": item["non_image_files"],
                    "broken_images": item["broken_images"],
                    "exact_duplicates": item["exact_duplicates"],
                    "unique_valid_raw": item["unique_valid_raw"],
                    "additional_filtered": additional_filtered,
                    "processed_total": processed_count,
                    "removed_total": removed_total,
                    "retention_pct": retention_pct,
                }
                cleaning_summary[name] = row
                writer.writerow(row)
                for key in (
                    "raw_total_files",
                    "non_image_files",
                    "broken_images",
                    "exact_duplicates",
                    "unique_valid_raw",
                    "additional_filtered",
                    "processed_total",
                    "removed_total",
                ):
                    agg[key] += row[key]
            writer.writerow({
                "class_name": "total",
                "display_name": "Tổng cộng",
                "raw_folder": "Datasets/*",
                "raw_total_files": agg["raw_total_files"],
                "non_image_files": agg["non_image_files"],
                "broken_images": agg["broken_images"],
                "exact_duplicates": agg["exact_duplicates"],
                "unique_valid_raw": agg["unique_valid_raw"],
                "additional_filtered": agg["additional_filtered"],
                "processed_total": agg["processed_total"],
                "removed_total": agg["removed_total"],
                "retention_pct": round(agg["processed_total"] / agg["raw_total_files"] * 100.0, 2),
            })

    chart_path = plot_class_distribution(
        distribution, figures_dir / "dataset_class_distribution.png"
    )

    imbalance_ratio = max(totals_by_class.values()) / min(totals_by_class.values())
    summary = {
        "class_names": list(CLASS_NAMES),
        "split_ratios_actual_pct": {
            split: round(totals_by_split[split] / grand_total * 100.0, 2) for split in SPLITS
        },
        "distribution": distribution,
        "totals_by_split": totals_by_split,
        "totals_by_class": totals_by_class,
        "grand_total": grand_total,
        "imbalance_ratio_max_to_min": round(imbalance_ratio, 2),
        "train_class_weights": {
            CLASS_NAMES[index]: round(weight, 6) for index, weight in class_weights.items()
        },
        "train_class_weights_by_index": {
            str(index): round(weight, 6) for index, weight in class_weights.items()
        },
        "processed_metadata": metadata,
        "cleaning_summary": cleaning_summary,
        "artifacts": {
            "distribution_csv": dist_csv.relative_to(output_dir.parent).as_posix()
            if dist_csv.is_relative_to(output_dir.parent)
            else dist_csv.as_posix(),
            "cleaning_csv": (
                cleaning_csv.relative_to(output_dir.parent).as_posix()
                if cleaning_csv.is_relative_to(output_dir.parent)
                else cleaning_csv.as_posix()
            )
            if cleaning_csv
            else None,
            "class_distribution_figure": chart_path.relative_to(output_dir.parent).as_posix()
            if chart_path.is_relative_to(output_dir.parent)
            else chart_path.as_posix(),
        },
    }
    summary_json = tables_dir / "dataset_summary.json"
    summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    default_archive = Path(__file__).resolve().parents[2] / "archive" / "Dataset" / "Datasets"
    report = export_dataset_report(
        processed_dir=DATASET_PROCESSED_DIR,
        output_dir=OUTPUT_DIR,
        raw_archive_dir=default_archive if default_archive.is_dir() else None,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
