"""Classification metrics using the configured class order."""
from pathlib import Path
from time import perf_counter

from config import CLASS_NAMES
from src.dataset import load_dataset


def classification_metrics(y_true, y_pred) -> dict:
    """Return a matrix with actual labels as rows and predictions as columns."""
    size = len(CLASS_NAMES)
    indices = range(size)
    matrix = [[0] * size for _ in indices]
    for actual, predicted in zip(y_true, y_pred, strict=True):
        if actual not in indices or predicted not in indices:
            raise ValueError("Labels must be indices in CLASS_NAMES")
        matrix[actual][predicted] += 1
    actual_counts = list(map(sum, matrix))
    predicted_counts = list(map(sum, zip(*matrix)))
    correct = [matrix[index][index] for index in indices]
    total = sum(actual_counts)
    if not total:
        raise ValueError("Evaluation requires at least one prediction")
    recall = [hits / count if count else 0.0
              for hits, count in zip(correct, actual_counts)]
    f1 = [2 * hits / (actual + predicted) if actual + predicted else 0.0
          for hits, actual, predicted in zip(correct, actual_counts, predicted_counts)]
    return {
        "class_names": list(CLASS_NAMES),
        "accuracy": sum(correct) / total,
        "macro_f1": sum(f1) / size,
        "recall_per_class": dict(zip(CLASS_NAMES, recall)),
        "confusion_matrix": matrix,
    }


def evaluate_model(model_path: Path, test_dir: Path) -> dict:
    """Evaluate a saved Keras classifier on the test folder."""
    import tensorflow as tf

    model = tf.keras.models.load_model(model_path, compile=False)
    if model.output_shape[-1] != len(CLASS_NAMES):
        raise ValueError(f"Expected {len(CLASS_NAMES)} outputs in CLASS_NAMES order")
    actual, predicted = [], []
    for images, labels in load_dataset(test_dir):
        actual.extend(labels.numpy().tolist())
        predicted.extend(tf.argmax(model(images, training=False), axis=1).numpy().tolist())
    return classification_metrics(actual, predicted)


def measure_fps(model, images) -> float:
    """Measure inference throughput for one non-empty batch."""
    if not len(images):
        raise ValueError("FPS requires a non-empty image batch")
    model.predict_on_batch(images)
    start = perf_counter()
    model.predict_on_batch(images)
    return len(images) / (perf_counter() - start)
