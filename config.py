"""Cấu hình dùng chung cho dự án nhận dạng phương tiện."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
IMAGE_SIZE = (224, 224)
IMAGE_CHANNELS = 3
CLASS_NAMES = ["xe_may", "o_to", "xe_tai", "xe_buyt"]
DATASET_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATASET_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_BASE_PATH = PROJECT_ROOT / "models" / "model_base.h5"
MODEL_IMPROVED_PATH = PROJECT_ROOT / "models" / "model_improved.h5"
TRAIN_SPLIT = 0.70
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15
RANDOM_SEED = 42

# Giá trị khởi đầu để chỉnh trong quá trình thử nghiệm.
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 1e-4
