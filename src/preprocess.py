"""Tiền xử lý và augmentation ảnh.

Người phụ trách: B. Mục tiêu phiếu chấm: 1.2. Hàm cần viết: resize, chuẩn hóa,
cân bằng histogram, khử nhiễu và augmentation.
"""

from typing import Any


def resize_image(image: Any, size: tuple = (224, 224)) -> Any:
    """Nhận ảnh đầu vào và kích thước; trả về ảnh đã resize."""
    raise NotImplementedError("TODO: resize ảnh về kích thước cấu hình")


def normalize_image(image: Any) -> Any:
    """Nhận ảnh RGB; trả về ảnh đã chuẩn hóa."""
    raise NotImplementedError("TODO: chuẩn hóa giá trị pixel")


def equalize_histogram(image: Any) -> Any:
    """Nhận ảnh; trả về ảnh sau cân bằng histogram."""
    raise NotImplementedError("TODO: cân bằng histogram")


def denoise_image(image: Any) -> Any:
    """Nhận ảnh; trả về ảnh sau khử nhiễu."""
    raise NotImplementedError("TODO: khử nhiễu ảnh")


def augment_image(image: Any, training: bool = True) -> Any:
    """Nhận ảnh và cờ training; trả về ảnh augmentation khi phù hợp."""
    raise NotImplementedError("TODO: augmentation cho tập huấn luyện")
