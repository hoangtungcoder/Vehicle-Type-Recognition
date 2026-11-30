"""Đánh giá model trên test set.

Người phụ trách: A. Mục tiêu phiếu chấm: 2.2, 2.3. Hàm cần viết: Accuracy,
Precision/Recall/F1, ma trận nhầm lẫn, ảnh đúng/sai và FPS.
"""

from pathlib import Path
from typing import Any, Dict


def evaluate_model(model_path: Path, test_dir: Path) -> Dict[str, Any]:
    """Đánh giá model_path trên test_dir; trả về các số đo và dữ liệu cần vẽ."""
    raise NotImplementedError("TODO: tính các metrics trên tập test")


def measure_fps(model: Any, images: Any) -> float:
    """Đo tốc độ suy luận trên images; trả về FPS."""
    raise NotImplementedError("TODO: đo FPS suy luận")
