"""Huấn luyện CNN transfer learning.

Người phụ trách: A. Mục tiêu phiếu chấm: 1.3. Hàm cần viết: tạo model,
chuẩn bị dữ liệu, huấn luyện và lưu model gốc/cải tiến.
"""

from pathlib import Path
from typing import Any


def build_transfer_model(num_classes: int = 4) -> Any:
    """Tạo model transfer learning; trả về model Keras chưa huấn luyện."""
    raise NotImplementedError("TODO: tạo model MobileNetV2 hoặc ResNet50")


def train_model(data_dir: Path, output_path: Path, improved: bool = False) -> Any:
    """Huấn luyện từ data_dir và lưu vào output_path; trả về lịch sử huấn luyện."""
    raise NotImplementedError("TODO: huấn luyện model")
