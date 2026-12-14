"""Stress Test (Cách 1): tăng độ khó tập test với 6 điều kiện biến dạng thực tế.

- Nằm gọn trong temp/, KHÔNG sửa ảnh gốc trong data/processed/test/ và KHÔNG sửa src/.
- Chạy đánh giá so sánh tất cả các model .h5 trong models/ (hoặc danh sách chỉ định qua --models).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import cv2
import matplotlib
import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
import tensorflow as tf

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import CLASS_NAMES, DATASET_PROCESSED_DIR, IMAGE_SIZE, RANDOM_SEED

TEMP_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"


def _corrupt_gaussian_blur(img: np.ndarray, _rng: np.random.Generator) -> np.ndarray:
    return cv2.GaussianBlur(img, (15, 15), sigmaX=0)


def _corrupt_motion_blur(img: np.ndarray, _rng: np.random.Generator) -> np.ndarray:
    kernel = np.zeros((17, 17), dtype=np.float32)
    kernel[8, :] = 1.0 / 17.0
    return cv2.filter2D(img, -1, kernel)


def _corrupt_low_light(img: np.ndarray, _rng: np.random.Generator) -> np.ndarray:
    return np.clip(img.astype(np.float32) * 0.35, 0, 255).astype(np.uint8)


def _corrupt_gaussian_noise(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    noise = rng.normal(0.0, 35.0, size=img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _corrupt_occlusion(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    box_h, box_w = int(h * 0.5), int(w * 0.5)  # ~25% diện tích ảnh
    y0 = int(rng.integers(0, h - box_h + 1))
    x0 = int(rng.integers(0, w - box_w + 1))
    out[y0 : y0 + box_h, x0 : x0 + box_w] = 0
    return out


def _corrupt_low_resolution(img: np.ndarray, _rng: np.random.Generator) -> np.ndarray:
    small = cv2.resize(img, (36, 36), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, IMAGE_SIZE, interpolation=cv2.INTER_LINEAR)


CONDITIONS: Dict[str, Tuple[str, Callable[[np.ndarray, np.random.Generator], np.ndarray]]] = {
    "clean": ("Ảnh gốc", lambda img, _rng: img),
    "gaussian_blur": ("Mờ ống kính (15x15)", _corrupt_gaussian_blur),
    "motion_blur": ("Mờ chuyển động (1x17)", _corrupt_motion_blur),
    "low_light": ("Thiếu sáng (x0.35)", _corrupt_low_light),
    "gaussian_noise": ("Nhiễu hạt (std=35)", _corrupt_gaussian_noise),
    "occlusion": ("Che khuất (25%)", _corrupt_occlusion),
    "low_resolution": ("Phân giải thấp (36px)", _corrupt_low_resolution),
}


def load_test_images(test_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Đọc toàn bộ ảnh từ data/processed/test theo đúng thứ tự CLASS_NAMES."""
    images: List[np.ndarray] = []
    labels: List[int] = []
    for idx, cls in enumerate(CLASS_NAMES):
        cls_dir = Path(test_dir) / cls
        for img_path in sorted(cls_dir.glob("*")):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                continue
            img = Image.open(img_path).convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
            images.append(np.asarray(img, dtype=np.uint8))
            labels.append(idx)
    return np.stack(images, axis=0), np.asarray(labels, dtype=np.int64)


def save_corruption_preview(sample_img: np.ndarray, out_path: Path) -> None:
    """Lưu hình minh họa 1 ảnh qua 7 điều kiện test."""
    rng = np.random.default_rng(RANDOM_SEED)
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for ax, (key, (label, fn)) in zip(axes.flat, CONDITIONS.items()):
        corrupted = fn(sample_img, rng)
        ax.imshow(corrupted)
        ax.set_title(f"{label}\n({key})", fontsize=9)
        ax.axis("off")
    axes.flat[-1].axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_stress_test(model_paths: List[Path], test_dir: Path) -> Dict[str, Dict[str, Dict[str, float]]]:
    print(f"Đang nạp ảnh test từ: {test_dir}")
    x_clean, y_true = load_test_images(test_dir)
    print(f"Tổng số ảnh test: {len(x_clean)}")

    preview_path = TEMP_DIR / "stress_test_preview.png"
    save_corruption_preview(x_clean[0], preview_path)
    print(f"Đã lưu ảnh minh họa 7 điều kiện tại: {preview_path}")

    # Tạo trước dữ liệu đã biến dạng để các model được chấm trên ĐÚNG CÙNG 1 bộ ảnh.
    corrupted_sets: Dict[str, np.ndarray] = {}
    for key, (_, fn) in CONDITIONS.items():
        rng = np.random.default_rng(RANDOM_SEED)
        corrupted_sets[key] = np.stack(
            [fn(img, rng) for img in x_clean], axis=0
        ).astype(np.float32)

    results: Dict[str, Dict[str, Dict[str, float]]] = {}
    for m_path in model_paths:
        print(f"\n--- Đang đánh giá: {m_path.name} ---")
        model = tf.keras.models.load_model(str(m_path))
        model_res: Dict[str, Dict[str, float]] = {}
        for key, (label, _) in CONDITIONS.items():
            probs = model.predict(corrupted_sets[key], batch_size=32, verbose=0)
            y_pred = np.argmax(probs, axis=1)
            acc = float(accuracy_score(y_true, y_pred))
            macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
            model_res[key] = {"accuracy": round(acc, 4), "macro_f1": round(macro_f1, 4)}
            print(f"  {label:24s} | Acc: {acc * 100:6.2f}% | Macro-F1: {macro_f1 * 100:6.2f}%")
        results[m_path.name] = model_res

    out_json = TEMP_DIR / "stress_test_results.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nĐã lưu bảng kết quả Stress Test tại: {out_json}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy Stress Test 6 điều kiện khó trên tập test")
    parser.add_argument(
        "--models",
        nargs="+",
        type=Path,
        default=None,
        help="Danh sách file .h5 cần test (mặc định: tất cả .h5 trong models/)",
    )
    parser.add_argument("--test-dir", type=Path, default=DATASET_PROCESSED_DIR / "test")
    args = parser.parse_args()

    model_paths = args.models if args.models else sorted(MODELS_DIR.glob("*.h5"))
    if not model_paths:
        print(f"Không tìm thấy file .h5 nào trong {MODELS_DIR}.")
        return

    run_stress_test(model_paths=model_paths, test_dir=args.test_dir)


if __name__ == "__main__":
    main()

