"""Quản lý dataset: kiểm tra, làm sạch, chia tập và thống kê lớp.

Người phụ trách: C. Mục tiêu phiếu chấm: 2.1. Hàm cần viết: kiểm tra ảnh,
làm sạch dữ liệu, chia train/val/test và thống kê phân bố lớp.
"""

from pathlib import Path
from typing import Dict, List, Tuple


def validate_dataset(raw_dir: Path) -> Dict[str, int]:
    """Kiểm tra dataset tại raw_dir; trả về số ảnh hợp lệ theo lớp."""
    raise NotImplementedError("TODO: kiểm tra dataset và nhãn")


def clean_dataset(raw_dir: Path) -> List[Path]:
    """Phát hiện ảnh lỗi/trùng trong raw_dir; trả về danh sách cần xử lý."""
    raise NotImplementedError("TODO: làm sạch ảnh lỗi và ảnh trùng")


def split_dataset(raw_dir: Path, processed_dir: Path, seed: int = 42) -> None:
    """Chia dữ liệu thành train/val/test theo quy ước 70/15/15."""
    raise NotImplementedError("TODO: chia dataset theo tỉ lệ cấu hình")


def summarize_class_distribution(processed_dir: Path) -> Dict[str, Dict[str, int]]:
    """Thống kê số ảnh mỗi lớp trong từng split; trả về dictionary kết quả."""
    raise NotImplementedError("TODO: thống kê phân bố lớp")
