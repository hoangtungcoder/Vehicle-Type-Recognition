"""Đánh giá model trên tập test (mục 2.2).

Người phụ trách: A. Mục tiêu phiếu chấm: 2.2 (và cung cấp dữ liệu cho 2.3).
Hàm cần viết: Accuracy, Precision/Recall/F1 từng lớp, FPS và lưu bảng số liệu.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import tensorflow as tf

from config import (
    BATCH_SIZE,
    CLASS_NAMES,
    DATASET_PROCESSED_DIR,
    IMAGE_SIZE,
    MODEL_BASE_PATH,
    PROJECT_ROOT,
)

RESULTS_TABLES_DIR = PROJECT_ROOT / "results" / "tables"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _load_test_set(test_dir: Path) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Đọc toàn bộ ảnh trong test_dir theo đúng thứ tự CLASS_NAMES (không trộn)."""
    test_dir = Path(test_dir)
    if not test_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục test: {test_dir}")

    images: List[np.ndarray] = []
    labels: List[int] = []
    file_paths: List[str] = []

    for idx, cls in enumerate(CLASS_NAMES):
        cls_dir = test_dir / cls
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Thiếu thư mục lớp '{cls}' trong {test_dir}")
        for img_path in sorted(cls_dir.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
                img = Image.open(img_path).convert("RGB").resize(
                    IMAGE_SIZE, Image.Resampling.BILINEAR
                )
                images.append(np.asarray(img, dtype=np.float32))
                labels.append(idx)
                file_paths.append(str(img_path))

    if not images:
        raise RuntimeError(f"Không có ảnh hợp lệ nào trong {test_dir}")

    return np.stack(images, axis=0), np.asarray(labels, dtype=np.int64), file_paths


def measure_fps(
    model: Any,
    images: Any,
    batch_size: int = 1,
    max_samples: int = 100,
) -> float:
    """Đo tốc độ suy luận trên images (có warm-up trước); trả về FPS."""
    arr = np.asarray(images, dtype=np.float32)
    if arr.ndim == 3:
        arr = np.expand_dims(arr, axis=0)

    n_samples = min(len(arr), max_samples)
    subset = arr[:n_samples]

    # Warm-up 1 lượt để loại trừ thời gian khởi tạo đồ thị lần đầu của TensorFlow.
    _ = model(subset[:1], training=False)

    start = time.perf_counter()
    for i in range(0, n_samples, batch_size):
        batch = subset[i : i + batch_size]
        _ = model(batch, training=False)
    elapsed = time.perf_counter() - start

    return float(n_samples / elapsed) if elapsed > 0 else 0.0


def _save_metrics_tables(
    model_path: Path,
    accuracy: float,
    report: Dict[str, Any],
    cm: np.ndarray,
    fps_single: float,
    fps_batch: float,
    num_samples: int,
    save_dir: Path,
) -> Tuple[Path, Path]:
    """Lưu bảng metrics ra CSV và JSON trong results/tables/."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    if model_path.stem == "model_base":
        tag = "base"
    elif model_path.stem == "model_improved":
        tag = "improved"
    else:
        tag = model_path.stem

    csv_path = save_dir / f"eval_metrics_{tag}.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "precision", "recall", "f1_score", "support"])
        for row_name in [*CLASS_NAMES, "macro avg", "weighted avg"]:
            row = report[row_name]
            writer.writerow(
                [
                    row_name,
                    round(float(row["precision"]), 4),
                    round(float(row["recall"]), 4),
                    round(float(row["f1-score"]), 4),
                    int(row["support"]),
                ]
            )
        writer.writerow(["accuracy", "", "", round(accuracy, 4), num_samples])
        writer.writerow(["fps_single_image", "", "", round(fps_single, 2), ""])
        writer.writerow(["fps_batch_32", "", "", round(fps_batch, 2), ""])

    json_path = save_dir / f"eval_metrics_{tag}.json"
    payload = {
        "model_path": str(model_path),
        "num_test_samples": num_samples,
        "class_names": CLASS_NAMES,
        "accuracy": round(accuracy, 4),
        "fps_single_image": round(fps_single, 2),
        "fps_batch_32": round(fps_batch, 2),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return csv_path, json_path


def evaluate_model(
    model_path: Path = MODEL_BASE_PATH,
    test_dir: Path = DATASET_PROCESSED_DIR / "test",
    save_dir: Path = RESULTS_TABLES_DIR,
) -> Dict[str, Any]:
    """Đánh giá model_path trên test_dir; trả về metrics, FPS và dữ liệu cho mục 2.3."""
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file model: {model_path}")

    model = tf.keras.models.load_model(str(model_path))
    x_test, y_true, file_paths = _load_test_set(Path(test_dir))

    probs = model.predict(x_test, batch_size=BATCH_SIZE, verbose=0)
    y_pred = np.argmax(probs, axis=1)

    acc = float(accuracy_score(y_true, y_pred))
    report = classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))

    fps_single = measure_fps(model, x_test, batch_size=1, max_samples=100)
    fps_batch = measure_fps(model, x_test, batch_size=BATCH_SIZE, max_samples=len(x_test))

    csv_path, json_path = _save_metrics_tables(
        model_path=model_path,
        accuracy=acc,
        report=report,
        cm=cm,
        fps_single=fps_single,
        fps_batch=fps_batch,
        num_samples=len(y_true),
        save_dir=save_dir,
    )

    print(f"\n=== ĐÁNH GIÁ TRÊN TẬP TEST ({len(y_true)} ảnh) — {model_path.name} ===")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4, zero_division=0))
    print(f"Accuracy          : {acc * 100:.2f}%")
    print(f"FPS (1 ảnh/lần)   : {fps_single:.2f} ảnh/giây")
    print(f"FPS (batch={BATCH_SIZE})    : {fps_batch:.2f} ảnh/giây")
    print(f"Đã lưu bảng CSV   : {csv_path}")
    print(f"Đã lưu bảng JSON  : {json_path}")

    return {
        "accuracy": acc,
        "report": report,
        "confusion_matrix": cm,
        "fps": fps_single,
        "fps_batch": fps_batch,
        "y_true": y_true,
        "y_pred": y_pred,
        "probs": probs,
        "file_paths": file_paths,
        "csv_path": str(csv_path),
        "json_path": str(json_path),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Đánh giá model trên tập test (mục 2.2)")
    parser.add_argument("--model", type=Path, default=MODEL_BASE_PATH, help="Đường dẫn file .h5")
    parser.add_argument(
        "--test-dir",
        type=Path,
        default=DATASET_PROCESSED_DIR / "test",
        help="Thư mục tập test",
    )
    args = parser.parse_args()
    evaluate_model(model_path=args.model, test_dir=args.test_dir)
