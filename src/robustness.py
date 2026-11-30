"""Thử độ bền vững và ablation.

Người phụ trách: B. Mục tiêu phiếu chấm: 2.5. Hàm cần viết: tạo biến đổi ánh
sáng/nhiễu/mờ/xoay/độ phân giải và chạy các thí nghiệm ablation.
"""

from typing import Any, Dict, Iterable


def apply_corruption(image: Any, condition: str) -> Any:
    """Nhận ảnh và điều kiện biến đổi; trả về ảnh bị biến đổi."""
    raise NotImplementedError("TODO: tạo điều kiện robustness")


def run_robustness_tests(model: Any, images: Iterable[Any]) -> Dict[str, float]:
    """Chạy test độ bền vững trên images; trả về độ chính xác theo điều kiện."""
    raise NotImplementedError("TODO: chạy thử nghiệm độ bền vững")


def run_ablation_experiments(configurations: Iterable[str]) -> Dict[str, Any]:
    """Nhận các cấu hình ablation; trả về kết quả so sánh."""
    raise NotImplementedError("TODO: chạy ablation")
