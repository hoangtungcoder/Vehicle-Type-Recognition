"""Hàm suy luận dùng chung cho kiểm thử và web demo.

Người phụ trách: A. Mục tiêu phiếu chấm: 1.3, 1.5.
Hàm cần viết: nạp model, chuẩn bị ảnh RGB 224x224 và trả về lớp cùng xác suất.
"""

from pathlib import Path
from typing import Any, Dict

import numpy as np
from PIL import Image
import tensorflow as tf

from config import CLASS_NAMES, IMAGE_SIZE, MODEL_BASE_PATH

_MODEL_CACHE: Dict[Path, tf.keras.Model] = {}


def _load_model(model_path: Path) -> tf.keras.Model:
    """Nạp model .h5 và cache lại theo đường dẫn để tránh load nhiều lần."""
    resolved = Path(model_path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Không tìm thấy file model: {resolved}")

    if resolved not in _MODEL_CACHE:
        _MODEL_CACHE[resolved] = tf.keras.models.load_model(str(resolved))
    return _MODEL_CACHE[resolved]


def _prepare_image(image: Any) -> np.ndarray:
    """Chuyển đường dẫn ảnh / PIL.Image / numpy array về batch (1, 224, 224, 3) RGB."""
    if isinstance(image, (str, Path)):
        pil_img = Image.open(image).convert("RGB")
    elif isinstance(image, Image.Image):
        pil_img = image.convert("RGB")
    elif isinstance(image, np.ndarray):
        arr = image
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        pil_img = Image.fromarray(arr).convert("RGB")
    else:
        raise TypeError(
            "image phải là đường dẫn (str/Path), PIL.Image.Image hoặc numpy.ndarray."
        )

    resized = pil_img.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    batch = np.expand_dims(np.asarray(resized, dtype=np.float32), axis=0)
    return batch


def predict(image: Any, model_path: Path = MODEL_BASE_PATH) -> Dict[str, Any]:
    """Nhận ảnh và đường dẫn model; trả về lớp dự đoán và xác suất từng lớp."""
    model = _load_model(model_path)
    batch = _prepare_image(image)

    probs = model.predict(batch, verbose=0)[0]
    best_idx = int(np.argmax(probs))

    return {
        "label": CLASS_NAMES[best_idx],
        "confidence": float(probs[best_idx]),
        "probabilities": {
            class_name: float(probs[i]) for i, class_name in enumerate(CLASS_NAMES)
        },
    }
