"""Train and evaluate locally with python -m src.baseline."""
import csv
import json
from pathlib import Path

import cv2
import joblib
import numpy as np
from matplotlib.figure import Figure
from skimage.feature import hog
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from config import CHECKPOINT_DIR, CLASS_NAMES, DATASET_PROCESSED_DIR, OUTPUT_DIR, RANDOM_SEED
from src.dataset import IMAGE_EXTENSIONS
from src.evaluate import classification_metrics

HOG_SIZE = (64, 64)
HOG_OPTIONS = dict(orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                   block_norm="L2-Hys", feature_vector=True)
C_VALUES = (0.001, 0.01, 0.1, 1.0)
MODEL_PATH = CHECKPOINT_DIR / "baseline_hog_svm.joblib"


def extract_hog_features(image: np.ndarray) -> np.ndarray:
    """Convert an OpenCV BGR or grayscale image to 1,764 HOG features."""
    resized = cv2.resize(image, HOG_SIZE, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY) if resized.ndim == 3 else resized
    return hog(gray, **HOG_OPTIONS).astype(np.float32)


def _load_features(directory: Path):
    features, labels = [], []
    for index, name in enumerate(CLASS_NAMES):
        folder = directory / name
        paths = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS and p.is_file())
        if not paths:
            raise ValueError(f"No images in {folder}")
        for path in paths:
            image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Cannot decode {path}")
            features.append(extract_hog_features(image))
            labels.append(index)
    return np.stack(features), np.asarray(labels)


def train_svm(train_dir: Path):
    """Fit on train only and save the pipeline with highest validation macro F1."""
    train_dir = Path(train_dir)
    x_train, y_train = _load_features(train_dir)
    x_val, y_val = _load_features(train_dir.parent / "val")
    scores = {}
    best_score = -1.0
    for c in C_VALUES:
        candidate = make_pipeline(StandardScaler(), LinearSVC(C=c, dual=False,
                                       max_iter=5000, random_state=RANDOM_SEED))
        candidate.fit(x_train, y_train)
        score = float(f1_score(y_val, candidate.predict(x_val), average="macro"))
        scores[c] = score
        if score > best_score:
            best, best_score = candidate, score
    best.baseline_metadata_ = dict(class_names=list(CLASS_NAMES), image_size=HOG_SIZE,
                                   hog_options=HOG_OPTIONS, validation_macro_f1=scores,
                                   selected_c=best.named_steps["linearsvc"].C)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, MODEL_PATH)
    return best


def evaluate_baseline(model, test_dir: Path) -> dict:
    """Evaluate a frozen pipeline and save the four-class report and confusion matrix."""
    x_test, actual = _load_features(Path(test_dir))
    predicted = model.predict(x_test)
    metrics = classification_metrics(actual.tolist(), predicted.tolist())
    metrics["classification_report"] = classification_report(
        actual, predicted, labels=range(len(CLASS_NAMES)), target_names=CLASS_NAMES,
        output_dict=True, zero_division=0)
    metrics["training"] = model.baseline_metadata_
    tables, figures = OUTPUT_DIR / "tables", OUTPUT_DIR / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    (tables / "baseline_hog_svm.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with (tables / "baseline_classification_report.csv").open("w", encoding="utf-8", newline="") as out:
        columns = ["precision", "recall", "f1-score", "support"]
        writer = csv.DictWriter(out, fieldnames=["class", *columns])
        writer.writeheader()
        for name in [*CLASS_NAMES, "macro avg", "weighted avg"]:
            writer.writerow({"class": name, **metrics["classification_report"][name]})
    fig = Figure(figsize=(6, 5), constrained_layout=True)
    ax = fig.subplots()
    ConfusionMatrixDisplay(np.asarray(metrics["confusion_matrix"]), display_labels=CLASS_NAMES).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set(title="HOG + LinearSVC · Tập test", xlabel="Nhãn dự đoán", ylabel="Nhãn thực tế")
    fig.savefig(figures / "baseline_confusion_matrix.png", dpi=180)
    return metrics


if __name__ == "__main__":
    train_svm(DATASET_PROCESSED_DIR / "train")
    result = evaluate_baseline(joblib.load(MODEL_PATH), DATASET_PROCESSED_DIR / "test")
    print(json.dumps(result, indent=2))
