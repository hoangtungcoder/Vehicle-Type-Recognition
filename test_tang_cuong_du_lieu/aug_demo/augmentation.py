"""Module riêng (nằm ngoài src/) minh họa và huấn luyện với Data Augmentation + Blur + class_weight.

- Không chỉnh sửa src/preprocess.py (của B) hay src/train.py (của A).
- Hỗ trợ 2 chế độ:
  1. Xem trước ảnh sau khi áp dụng Data Augmentation + Blur (--preview <duong_dan_anh>).
  2. Huấn luyện MobileNetV2 có Data Augmentation, Blur ngẫu nhiên và class_weight (--train).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Optional

import matplotlib
import numpy as np
from PIL import Image
import tensorflow as tf

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    BATCH_SIZE,
    CLASS_NAMES,
    DATASET_PROCESSED_DIR,
    EPOCHS,
    IMAGE_SIZE,
    LEARNING_RATE,
    RANDOM_SEED,
)
from src.train import _load_split, build_transfer_model

AUG_DIR = Path(__file__).resolve().parent
RESULTS_TABLES_DIR = PROJECT_ROOT / "results" / "tables"


def build_augmentation_layer(strong: bool = False) -> tf.keras.Sequential:
    """Tạo chuỗi Data Augmentation hình học & ánh sáng (chỉ dùng cho tập train)."""
    if strong:
        return tf.keras.Sequential(
            [
                tf.keras.layers.RandomFlip("horizontal"),
                tf.keras.layers.RandomRotation(0.15),
                tf.keras.layers.RandomZoom(0.15),
                tf.keras.layers.RandomContrast(0.2),
                tf.keras.layers.RandomBrightness(0.2),
            ],
            name="augmentation_strong",
        )
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.08),
            tf.keras.layers.RandomZoom(0.1),
            tf.keras.layers.RandomContrast(0.1),
        ],
        name="augmentation_base",
    )


def apply_random_blur(images: tf.Tensor, blur_prob: float = 0.35) -> tf.Tensor:
    """Áp dụng ngẫu nhiên Gaussian-like blur hoặc Motion blur ngang trên batch ảnh [0, 255]."""
    batch_size = tf.shape(images)[0]

    # Làm mờ dạng Gaussian (2 lần avg_pool 7x7 cho hiệu ứng mờ mượt, chạy nhanh bằng C++).
    gauss_blur = tf.nn.avg_pool2d(images, ksize=(7, 7), strides=1, padding="SAME")
    gauss_blur = tf.nn.avg_pool2d(gauss_blur, ksize=(7, 7), strides=1, padding="SAME")

    # Làm mờ chuyển động ngang (motion blur 1x11 giả lập xe chạy nhanh).
    motion_blur = tf.nn.avg_pool2d(images, ksize=(1, 11), strides=1, padding="SAME")

    rand_apply = tf.random.uniform((batch_size, 1, 1, 1), 0.0, 1.0)
    rand_type = tf.random.uniform((batch_size, 1, 1, 1), 0.0, 1.0)

    blurred = tf.where(rand_type < 0.6, gauss_blur, motion_blur)
    return tf.where(rand_apply < blur_prob, blurred, images)


def compute_class_weights(train_dir: Path) -> Dict[int, float]:
    """Tính trọng số cân bằng lớp (balanced class_weight) từ số ảnh trong thư mục train."""
    counts = [
        len(list((Path(train_dir) / cls).glob("*")))
        for cls in CLASS_NAMES
    ]
    total = sum(counts)
    num_classes = len(CLASS_NAMES)
    weights: Dict[int, float] = {}
    for idx, count in enumerate(counts):
        weights[idx] = float(total / (num_classes * count)) if count > 0 else 1.0
    return weights


def preview_augmentation(image_path: Path, strong: bool = False, save_path: Optional[Path] = None) -> Path:
    """Tạo lưới ảnh trước / sau Data Augmentation + Blur (1 ảnh gốc + 5 biến thể)."""
    pil_img = Image.open(image_path).convert("RGB").resize(IMAGE_SIZE)
    img_arr = np.asarray(pil_img, dtype=np.float32)
    batch = tf.expand_dims(img_arr, axis=0)

    aug = build_augmentation_layer(strong=strong)
    fig, axes = plt.subplots(2, 3, figsize=(9, 6))
    axes[0, 0].imshow(img_arr.astype(np.uint8))
    axes[0, 0].set_title("Ảnh gốc")
    axes[0, 0].axis("off")

    for i in range(1, 6):
        r, c = divmod(i, 3)
        aug_img = aug(batch, training=True)
        # Ép 2 biến thể cuối luôn có blur để dễ quan sát hiệu ứng làm mờ.
        blur_p = 1.0 if i >= 4 else 0.35
        aug_img = apply_random_blur(aug_img, blur_prob=blur_p)[0].numpy()
        axes[r, c].imshow(np.clip(aug_img, 0, 255).astype(np.uint8))
        title = f"Biến thể #{i} (+Blur)" if i >= 4 else f"Biến thể #{i}"
        axes[r, c].set_title(title)
        axes[r, c].axis("off")

    fig.tight_layout()
    out = save_path or (AUG_DIR / "aug_preview.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Đã lưu ảnh minh họa Data Augmentation tại: {out}")
    return out


def train_with_augmentation(
    data_dir: Path = DATASET_PROCESSED_DIR,
    output_path: Path = PROJECT_ROOT / "models" / "model_aug_blur.h5",
    strong: bool = False,
    blur_prob: float = 0.35,
    use_class_weight: bool = True,
    finetune: bool = False,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
) -> dict:
    """Huấn luyện MobileNetV2 với Data Augmentation + Random Blur + class_weight."""
    tf.keras.utils.set_random_seed(RANDOM_SEED)

    data_dir = Path(data_dir)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    train_ds = _load_split(data_dir / "train", batch_size=batch_size, shuffle=True)
    val_ds = _load_split(data_dir / "val", batch_size=batch_size, shuffle=False)

    aug_layer = build_augmentation_layer(strong=strong)

    def _augment_batch(x: tf.Tensor, y: tf.Tensor):
        x = aug_layer(x, training=True)
        if blur_prob > 0:
            x = apply_random_blur(x, blur_prob=blur_prob)
        return x, y

    train_ds = train_ds.map(_augment_batch, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)

    class_weights = compute_class_weights(data_dir / "train") if use_class_weight else None
    if class_weights:
        print("Class weights áp dụng:")
        for idx, cls in enumerate(CLASS_NAMES):
            print(f"  - {cls:8s}: {class_weights[idx]:.4f}")

    model = build_transfer_model(
        num_classes=len(CLASS_NAMES),
        learning_rate=learning_rate,
        improved=finetune,
    )

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(output_path),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    fit_kwargs = {
        "validation_data": val_ds,
        "epochs": epochs,
        "callbacks": callbacks,
        "verbose": 1,
    }
    if class_weights is not None:
        fit_kwargs["class_weight"] = class_weights

    history = model.fit(train_ds, **fit_kwargs)

    if not output_path.exists():
        model.save(str(output_path))

    hist_clean = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    RESULTS_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    log_path = RESULTS_TABLES_DIR / f"train_history_{output_path.stem}.json"
    log_payload = {
        "model_path": str(output_path),
        "augmentation": "strong" if strong else "base",
        "blur_prob": blur_prob,
        "class_weight": class_weights,
        "finetune": finetune,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "epochs_requested": epochs,
        "epochs_ran": len(hist_clean.get("loss", [])),
        "best_val_accuracy": max(hist_clean["val_accuracy"]) if "val_accuracy" in hist_clean else None,
        "best_val_loss": min(hist_clean["val_loss"]) if "val_loss" in hist_clean else None,
        "history": hist_clean,
    }
    log_path.write_text(json.dumps(log_payload, indent=2), encoding="utf-8")

    print("\n=== TỔNG KẾT TRAIN CÓ AUGMENTATION + BLUR + CLASS WEIGHT ===")
    print(f"Augmentation  : {log_payload['augmentation']} | Blur prob: {blur_prob} | Fine-tune: {finetune}")
    print(f"Best Val Acc  : {log_payload['best_val_accuracy']:.4f}")
    print(f"Best Val Loss : {log_payload['best_val_loss']:.4f}")
    print(f"Model đã lưu  : {output_path}")
    print(f"Log đã lưu    : {log_path}")
    return hist_clean


def main() -> None:
    parser = argparse.ArgumentParser(description="Minh họa & huấn luyện với Data Augmentation + Blur + class_weight")
    parser.add_argument("--preview", type=Path, default=None, help="Đường dẫn 1 ảnh để xem thử ảnh sau augmentation")
    parser.add_argument("--train", action="store_true", help="Chạy huấn luyện")
    parser.add_argument("--strong", action="store_true", help="Dùng augmentation mạnh hơn")
    parser.add_argument("--blur-prob", type=float, default=0.35, help="Xác suất làm mờ ảnh train (0.0 - 1.0)")
    parser.add_argument("--no-class-weight", action="store_true", help="Tắt class_weight")
    parser.add_argument("--finetune", action="store_true", help="Mở khóa 30 tầng cuối MobileNetV2 để fine-tune")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "models" / "model_aug_blur.h5")
    args = parser.parse_args()

    if args.preview:
        preview_augmentation(args.preview, strong=args.strong)
    if args.train:
        train_with_augmentation(
            output_path=args.output,
            strong=args.strong,
            blur_prob=args.blur_prob,
            use_class_weight=not args.no_class_weight,
            finetune=args.finetune,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
        )
    if not args.preview and not args.train:
        parser.print_help()


if __name__ == "__main__":
    main()
