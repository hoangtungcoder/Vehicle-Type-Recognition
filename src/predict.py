"""Hàm suy luận dùng chung cho web demo.

Người phụ trách: A. Mục tiêu phiếu chấm: 1.3, 1.5. Hàm cần viết: nạp model,
tiền xử lý ảnh RGB 224x224 và trả về lớp cùng xác suất.
"""

from pathlib import Path
from typing import Any, Dict


def predict(image: Any, model_path: Path) -> Dict[str, Any]:
    """Nhận ảnh và đường dẫn model; trả về lớp dự đoán và xác suất từng lớp."""
    raise NotImplementedError("TODO: dự đoán một ảnh")
