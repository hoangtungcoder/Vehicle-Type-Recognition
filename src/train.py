import argparse
import json
from pathlib import Path
from typing import Any, Optional

import tensorflow as tf

from config import (
    BATCH_SIZE,
    CLASS_NAMES,
    DATASET_PROCESSED_DIR,
    EPOCHS,
    IMAGE_CHANNELS,
    IMAGE_SIZE,
    LEARNING_RATE,
    MODEL_BASE_PATH,
    PROJECT_ROOT,
    RANDOM_SEED,
)

RESULTS_TABLES_DIR = PROJECT_ROOT / "results" / "tables"


def build_transfer_model(
    num_classes: int = len(CLASS_NAMES),
    learning_rate: float = LEARNING_RATE,
    improved: bool = False,
) -> tf.keras.Model:

    # 1. Đầu vào: ảnh RGB 224x224 và chuẩn hóa pixel từ [0, 255] về [-1, 1].
    input_shape = (*IMAGE_SIZE, IMAGE_CHANNELS)
    inputs = tf.keras.Input(shape=input_shape)
    x = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1.0)(inputs)

    # 2. Backbone (trích xuất đặc trưng): MobileNetV2 pre-trained, bỏ head 1000 lớp gốc.
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )

    if not improved:
        base_model.trainable = False
    else:
        base_model.trainable = True
        for layer in base_model.layers[:-30]:
            layer.trainable = False
        for layer in base_model.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False

    x = base_model(x, training=False)

    # 3. Pooling: gộp bản đồ đặc trưng (7x7x1280) thành vector 1 chiều (1280,).
    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    # 4. Classification Head (phần đầu phân loại mới cho 4 loại phương tiện).
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    lr = learning_rate * 0.5 if improved else learning_rate
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def _load_split(split_dir: Path, batch_size: int, shuffle: bool) -> tf.data.Dataset:
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục dữ liệu: {split_dir}")

    ds = tf.keras.utils.image_dataset_from_directory(
        split_dir,
        class_names=CLASS_NAMES,
        color_mode="rgb",
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
        shuffle=shuffle,
        seed=RANDOM_SEED if shuffle else None,
    )
    return ds.prefetch(tf.data.AUTOTUNE)


def train_model(
    data_dir: Path = DATASET_PROCESSED_DIR,
    output_path: Path = MODEL_BASE_PATH,
    improved: bool = False,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
    log_path: Optional[Path] = None,
) -> Any:
    tf.keras.utils.set_random_seed(RANDOM_SEED)

    data_dir = Path(data_dir)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    train_ds = _load_split(data_dir / "train", batch_size=batch_size, shuffle=True)
    val_ds = _load_split(data_dir / "val", batch_size=batch_size, shuffle=False)

    model = build_transfer_model(
        num_classes=len(CLASS_NAMES),
        learning_rate=learning_rate,
        improved=improved,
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

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1,
    )

    if not output_path.exists():
        model.save(str(output_path))

    hist_clean = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    if log_path is None:
        if output_path.stem == "model_base":
            log_name = "train_history_base.json"
        elif output_path.stem == "model_improved":
            log_name = "train_history_improved.json"
        else:
            log_name = f"train_history_{output_path.stem}.json"
        log_path = RESULTS_TABLES_DIR / log_name
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    log_payload = {
        "model_path": str(output_path),
        "improved": improved,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "epochs_requested": epochs,
        "epochs_ran": len(hist_clean.get("loss", [])),
        "best_val_accuracy": max(hist_clean["val_accuracy"]) if "val_accuracy" in hist_clean else None,
        "best_val_loss": min(hist_clean["val_loss"]) if "val_loss" in hist_clean else None,
        "history": hist_clean,
    }
    log_path.write_text(json.dumps(log_payload, indent=2), encoding="utf-8")

    print("\n=== TỔNG KẾT HUẤN LUYỆN ===")
    print(f"Learning rate : {learning_rate} | Batch size: {batch_size} | Epochs chạy: {log_payload['epochs_ran']}/{epochs}")
    print(f"Best Val Acc  : {log_payload['best_val_accuracy']:.4f}")
    print(f"Best Val Loss : {log_payload['best_val_loss']:.4f}")
    print(f"Model đã lưu  : {output_path}")
    print(f"Log đã lưu    : {log_path}")

    return hist_clean


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Huấn luyện MobileNetV2 trên data/processed")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Batch size")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Số epoch tối đa")
    parser.add_argument("--output", type=Path, default=MODEL_BASE_PATH, help="Đường dẫn lưu .h5")
    args = parser.parse_args()

    train_model(
        data_dir=DATASET_PROCESSED_DIR,
        output_path=args.output,
        improved=False,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
    )
