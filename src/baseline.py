"""Baseline HOG + SVM.

Người phụ trách: C. Mục tiêu phiếu chấm: 2.4. Hàm cần viết: trích xuất HOG,
huấn luyện SVM và đánh giá baseline.
"""

from pathlib import Path
from typing import Any, Dict


def extract_hog_features(image: Any) -> Any:
    """Nhận một ảnh; trả về vector đặc trưng HOG."""
    raise NotImplementedError("TODO: trích xuất đặc trưng HOG")


def train_svm(train_dir: Path) -> Any:
    """Nhận thư mục train; trả về mô hình SVM đã huấn luyện."""
    raise NotImplementedError("TODO: huấn luyện HOG + SVM")


def evaluate_baseline(model: Any, test_dir: Path) -> Dict[str, Any]:
    """Đánh giá SVM trên test_dir; trả về metrics baseline."""
    raise NotImplementedError("TODO: đánh giá baseline")
