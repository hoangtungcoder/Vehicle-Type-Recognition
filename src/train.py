"""Huấn luyện CNN transfer learning bằng MobileNetV2.

Người phụ trách: A. Mục tiêu phiếu chấm: 1.3.
Hàm cần viết: tạo model, chuẩn bị dữ liệu, huấn luyện và lưu model gốc/cải tiến.
"""

from pathlib import Path
from typing import Any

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
    RANDOM_SEED,
)


def build_transfer_model(
    num_classes: int = len(CLASS_NAMES),
    learning_rate: float = LEARNING_RATE,
    improved: bool = False,
) -> tf.keras.Model:
    """Tạo model MobileNetV2 transfer learning đã compile.

    - improved=False: đóng băng toàn bộ backbone (feature extraction).
    - improved=True: mở khóa 30 tầng cuối của backbone để fine-tune.
    """
    input_shape = (*IMAGE_SIZE, IMAGE_CHANNELS)
    inputs = tf.keras.Input(shape=input_shape)
    x = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1.0)(inputs)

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
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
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
    """Nạp một tập dữ liệu (train hoặc val) theo đúng thứ tự CLASS_NAMES."""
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
) -> Any:
    """Huấn luyện từ data_dir/{train,val} và lưu vào output_path; trả về history."""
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
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
    )

    if not output_path.exists():
        model.save(str(output_path))

    return history.history


if __name__ == "__main__":
    train_model(
        data_dir=DATASET_PROCESSED_DIR,
        output_path=MODEL_BASE_PATH,
        improved=False,
    )
