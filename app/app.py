"""Web demo nhận dạng phương tiện. Chạy từ thư mục gốc bằng streamlit run app/app.py."""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import logging
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from html import escape
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

# Streamlit đưa app/ vào sys.path khi chạy trực tiếp.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import (
    CHECKPOINT_DIR, CLASS_NAMES, DATASET_PROCESSED_DIR, IMAGE_SIZE,
    MODEL_BASE_PATH, MODEL_IMPROVED_PATH, OUTPUT_DIR, RANDOM_SEED,
)
from src import preprocess
from src.dataset import IMAGE_EXTENSIONS

try:
    import joblib
    from skimage.feature import hog
    from src.baseline import HOG_OPTIONS, HOG_SIZE, MODEL_PATH, extract_hog_features
    HOG_ERROR = None
except ImportError as exc:
    # Vẫn có thể dùng CNN khi máy thiếu thư viện của baseline.
    MODEL_PATH = CHECKPOINT_DIR / "baseline_hog_svm.joblib"
    HOG_ERROR = str(exc)

MODELS = {
    MODEL_PATH: "HOG + SVM",
    MODEL_BASE_PATH: "CNN gốc",
    MODEL_IMPROVED_PATH: "CNN cải tiến",
}
TEST_DIR = DATASET_PROCESSED_DIR / "test"
IMAGE_TYPES = ("jpg", "jpeg", "png", "webp")
VIDEO_TYPES = ("mp4", "avi", "mov")
LOW_MARGIN = 0.15
LOGGER = logging.getLogger(__name__)
MODEL_READY = "Sẵn sàng"
MODEL_PENDING = "Chưa nạp"
DENOISE_NAMES = {"Gaussian": "Gaussian", "Median": "Trung vị"}
MODES = ("Ảnh & Camera", "Video & Hàng loạt", "So sánh & Kiểm thử")
LOG_STEPS = ("Đọc ảnh", "Tiền xử lý", "Trích đặc trưng", "Suy luận")


def read_table(name):
    try:
        data = json.loads((OUTPUT_DIR / "tables" / name).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def display_names():
    summary = read_table("dataset_summary.json").get("cleaning_summary", {})
    translations = ("Xe máy", "Ô tô", "Xe tải", "Xe buýt")
    return {key: summary.get(key, {}).get("display_name") or title
            for key, title in zip(CLASS_NAMES, translations, strict=True)}


NAMES = display_names()


def stamp(path):
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return None


def test_images():
    # Kiểm tra thư mục trước khi tra cache để ẩn ngay lựa chọn nếu mất tập test.
    @st.cache_data(show_spinner=False, ttl=60)
    def scan(directories):
        return {
            folder.name: tuple(sorted(
                p for p in folder.rglob("*")
                if p.suffix.lower() in IMAGE_EXTENSIONS and p.is_file()
            ))
            for folder, modified in directories if modified is not None
        }

    folders = [(TEST_DIR / key, stamp(TEST_DIR / key)) for key in CLASS_NAMES]
    return {k: paths for k, paths in scan(folders).items() if paths}


@st.cache_resource(show_spinner=False, max_entries=6)
def load_model(path: Path, modified: int):
    """Khóa cache gồm cả thời gian sửa để nhận checkpoint mới cùng tên."""
    if path == MODEL_PATH:
        if HOG_ERROR:
            raise ImportError(HOG_ERROR)
        model = joblib.load(path)
        order = getattr(model, "baseline_metadata_", {}).get("class_names", CLASS_NAMES)
        if (list(order) != list(CLASS_NAMES) or
                list(model.classes_) != list(range(len(CLASS_NAMES))) or
                not callable(getattr(model, "decision_function", None))):
            raise ValueError("Checkpoint không khớp thứ tự lớp hoặc thiếu decision_function.")
        return model
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise ImportError("Thiếu TensorFlow hoặc phụ thuộc của TensorFlow") from exc

    from src import predict as cnn
    # Sau khi gộp nhánh A, dùng chung bộ nạp của predict để không giữ hai bản CNN.
    cache = getattr(cnn, "_MODEL_CACHE", None)
    resolved = path.resolve()
    if isinstance(cache, dict):
        cache.pop(resolved, None)
    loader = getattr(cnn, "_load_model", None)
    try:
        model = loader(path) if loader else tf.keras.models.load_model(str(path), compile=False)
    except Exception:
        # Tránh lỗi giải mã optimizer khi model .h5 được train trên bản Keras/Colab khác.
        model = tf.keras.models.load_model(str(path), compile=False)
        if isinstance(cache, dict):
            cache[resolved] = model
    if model.output_shape[-1] != len(CLASS_NAMES):
        if isinstance(cache, dict):
            cache.pop(resolved, None)
        raise ValueError("Số lớp đầu ra không khớp config.py.")
    return model


def discover_models():
    ready, problems = {}, {}
    for path in MODELS:
        if not path.is_file():
            problems[path] = "Chưa có tệp mô hình"
            continue
        try:
            ready[path] = load_model(path, stamp(path))
        except ImportError:
            LOGGER.exception("Không nạp được thư viện cho %s", path)
            problems[path] = "Thiếu thư viện cần thiết"
        except Exception:
            LOGGER.exception("Không nạp được mô hình %s", path)
            problems[path] = "Không đọc được tệp mô hình"
    return ready, problems


def decode_image(source):
    if isinstance(source, Path):
        data = source.read_bytes()
    else:
        data = source if isinstance(source, bytes) else source.getvalue()
    try:
        with Image.open(io.BytesIO(data)) as image:
            return np.asarray(ImageOps.exif_transpose(image).convert("RGB")).copy()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Không đọc được ảnh. Hãy kiểm tra định dạng, dung lượng và nội dung tệp.") from exc


@dataclass(frozen=True)
class Filters:
    denoise: str | None
    clahe: bool


def equalize_lab(rgb):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def apply_step(function, rgb, fallback, *args):
    try:
        return np.asarray(function(rgb.copy(), *args)), "src.preprocess"
    except NotImplementedError:
        return fallback(rgb), "OpenCV (fallback)"


def prepare(rgb, filters):
    resized, origin = apply_step(
        preprocess.resize_image, rgb,
        lambda img: cv2.resize(img, IMAGE_SIZE, interpolation=cv2.INTER_LINEAR), IMAGE_SIZE,
    )
    sources = [origin]
    clean = resized
    if filters.denoise == "Median":
        # Hàm chung chưa có tham số chọn Median.
        clean = cv2.medianBlur(resized, 3)
        sources.append("OpenCV (Median)")
    elif filters.denoise:
        clean, origin = apply_step(
            preprocess.denoise_image, resized, lambda img: cv2.GaussianBlur(img, (3, 3), 0)
        )
        sources.append(origin)
    enhanced = clean
    if filters.clahe:
        enhanced, origin = apply_step(preprocess.equalize_histogram, clean, equalize_lab)
        sources.append(origin)
    return (rgb, resized, clean, enhanced), list(dict.fromkeys(sources))


def feature_preview(rgb, path):
    if path == MODEL_PATH:
        small = cv2.resize(rgb, HOG_SIZE, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        _, gradient = hog(gray, visualize=True, **HOG_OPTIONS)
        return cv2.normalize(gradient, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U), "HOG"
    # Chỉ chuẩn hóa để minh họa. CNN của A đã có lớp Rescaling.
    normalized, origin = apply_step(
        preprocess.normalize_image, rgb,
        lambda img: cv2.multiply(img.astype(np.float32), (1 / 255,) * 3),
    )
    if normalized.min() < 0:
        normalized = (normalized + 1) / 2
    return np.clip(normalized * 255, 0, 255).astype(np.uint8), origin


def predict(features, path, model):
    """Cả hai loại model trả về cùng contract như src.predict.predict."""
    if path == MODEL_PATH:
        scores = np.asarray(model.decision_function(features)[0], dtype=np.float64)
        weights = np.exp(scores - np.max(scores))
        values = weights / weights.sum()
    else:
        from src import predict as cnn
        try:
            result = cnn.predict(features, path)
            values = [result["probabilities"][key] for key in CLASS_NAMES]
        except NotImplementedError:
            # Cùng đầu vào float32 RGB 0..255 với nhánh cnn-transfer-learning.
            values = model.predict(features[None].astype(np.float32), verbose=0)[0]
    values = np.asarray(values, dtype=float)
    if (values.shape != (len(CLASS_NAMES),) or not np.isfinite(values).all()
            or (values < 0).any() or not np.isclose(values.sum(), 1, atol=1e-3)):
        raise ValueError("Phân bố xác suất không hợp lệ.")
    best = int(np.argmax(values))
    return {
        "label": CLASS_NAMES[best],
        "confidence": float(values[best]),
        "probabilities": dict(zip(CLASS_NAMES, values.tolist(), strict=True)),
    }


@dataclass
class Result:
    stages: tuple
    sources: list[str]
    prediction: dict
    times: list[float]

    @property
    def ms(self):
        return sum(self.times)

    @property
    def fps(self):
        return 1000 / self.ms if self.ms else 0

    @property
    def label(self):
        return NAMES[self.prediction["label"]]

    @property
    def confidence(self):
        return self.prediction["confidence"]


def analyze(read_rgb, path, model, filters, on_step=None):
    """Đo từng bước độc lập, loại thời gian gửi nhật ký và vẽ minh họa."""
    times = []

    def measured(function, *args):
        start = time.perf_counter()
        value = function(*args)
        times.append((time.perf_counter() - start) * 1000)
        if on_step:
            on_step(times)
        return value

    rgb = measured(read_rgb)
    stages, sources = measured(prepare, rgb, filters)
    if path == MODEL_PATH:
        features = measured(lambda: extract_hog_features(
            cv2.cvtColor(stages[-1], cv2.COLOR_RGB2BGR)
        )[None])
    else:
        # Trích đặc trưng CNN nằm trong lần suy luận của mạng.
        features = measured(np.ascontiguousarray, stages[-1], np.uint8)
    prediction = measured(predict, features, path, model)
    return Result(stages, sources, prediction, times)


def distort(rgb, brightness, blur, noise, angle):
    image = np.clip(rgb.astype(np.int16) + brightness, 0, 255).astype(np.uint8)
    if blur:
        image = cv2.GaussianBlur(image, (0, 0), sigmaX=blur)
    if noise:
        # Giữ cùng mẫu nhiễu khi thay đổi các thanh trượt khác.
        rng = np.random.default_rng(RANDOM_SEED)
        image = np.clip(image + rng.normal(0, noise, image.shape), 0, 255).astype(np.uint8)
    if angle:
        h, w = image.shape[:2]
        rotation = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle, 1)
        image = cv2.warpAffine(image, rotation, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    return image


# Hình trang trí, biểu tượng và biểu đồ đều là SVG nội tuyến.
ICONS = {
    "scan": "M8 3H5a2 2 0 0 0-2 2v3m13-5h3a2 2 0 0 1 2 2v3M3 16v3a2 2 0 0 0 2 2h3m8 0h3a2 2 0 0 0 2-2v-3M6 12h12M7 12l2-4h6l2 4v4H7z",
    "clock": "M21 13a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 8v5l3 2M9 1h6",
    "gap": "M4 6h16m-3-3 3 3-3 3M20 18H4m3-3-3 3 3 3M8 12h8",
    "stack": "m12 3 10 5-10 5L2 8zM2 12l10 5 10-5M2 16l10 5 10-5",
    "chart": "M3 3v18h18M8 16v-5m5 5V5m5 11V8",
    "controls": "M3 7h4m4 0h10M3 17h10m4 0h4M11 7a2 2 0 1 1-4 0 2 2 0 1 1 4 0M17 17a2 2 0 1 1-4 0 2 2 0 1 1 4 0",
    "pulse": "M2 12h5l3-9 4 18 3-9h5",
    "image": "M5 3h14q2 0 2 2v14q0 2-2 2H5q-2 0-2-2V5q0-2 2-2M3 17l6-6 5 5 3-3 4 4M16 8a1 1 0 1 1-2 0 1 1 0 1 1 2 0",
    "resize": "M4 14v6h6m-6 0 6-6M20 10V4h-6m6 0-6 6M4 9V4h5m6 16h5v-5",
    "denoise": "M2 8q5-6 10-1t10-1M2 13q5-6 10-1t10-1M2 18q5-6 10-1t10-1",
    "sun": "M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1 1m12 12 1 1M5 19l1-1M18 6l1-1",
    "hog": "M4 4l3 3m4 0 2-3m4 2h3M4 13l2-3m5 0 2 3m4 0 3-3M4 18h3m4 2 2-3m4 0 3 3",
    "cpu": "M5 5h14v14H5zM9 9h6v6H9zM9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3",
    "video": "M3 5h13v14H3zM16 10l6-4v12l-6-4z",
    "test": "M9 3h6M10 3v6L4 19q-1 2 2 2h12q3 0 2-2L14 9V3M8 14h8",
}
VEHICLES = dict(zip(CLASS_NAMES, (
    "M11 16a4.5 4.5 0 1 1-9 0 4.5 4.5 0 1 1 9 0M30 16a4.5 4.5 0 1 1-9 0 4.5 4.5 0 1 1 9 0M6.5 16L12 9h7l-4 7H6.5M15 16l-4-9H6m19.5 9L20 4h-4m6 4 4-1",
    "M9 17a3 3 0 1 1-6 0 3 3 0 1 1 6 0M28 17a3 3 0 1 1-6 0 3 3 0 1 1 6 0M9 17h13M3 17H1v-5l4-2 4-5h11l5 6 5 1v5h-2M5 10h19M15 5v5",
    "M10 17a3 3 0 1 1-6 0 3 3 0 1 1 6 0M27 17a3 3 0 1 1-6 0 3 3 0 1 1 6 0M10 17h11M4 17H2V4h17v13M19 7h6l5 6v4h-3M23 7v6h7",
    "M10 17a3 3 0 1 1-6 0 3 3 0 1 1 6 0M27 17a3 3 0 1 1-6 0 3 3 0 1 1 6 0M10 17h11M4 17H2V6q0-3 3-3h21q3 0 3 3l1 11h-3M2 11h27M9 4v7m7-7v7m6-7v7",
), strict=True))


def svg_image(svg, css, attrs=""):
    # st.html lọc thẻ svg trực tiếp. Giữ SVG vector dưới dạng ảnh độc lập.
    svg = svg.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1)
    data = base64.b64encode(svg.encode()).decode("ascii")
    return f'<img class="{css}" alt="" {attrs} src="data:image/svg+xml;base64,{data}">'


def icon(name, size=18):
    vehicle = name in VEHICLES
    view = "0 0 32 24" if vehicle else "0 0 24 24"
    line = VEHICLES[name] if vehicle else ICONS[name]
    svg = (f'<svg viewBox="{view}" fill="none" stroke="#181C25" stroke-width="1.8" '
           f'stroke-linecap="round" stroke-linejoin="round"><path d="{line}"/></svg>')
    return svg_image(svg, "vicon", f'width="{size}" height="{size}"')


def eye_logo(watermark=False):
    """Hai dải đối xứng quay quanh đồng tử, chung đường bao cho logo và nền."""
    ribbon = (
        "M170 194 C196 168 218 141 255 141 Q263 141 270.5 142.6 "
        "Q255 150 242.5 162.6 C225 166.6 211 181 198.2 194 "
        "C216 212 232.5 227 255.5 227 C280 227 296 211 313.3 194 "
        "Q299.7 179.8 288.8 172 Q302.2 166 317.6 169.9 "
        "L341.6 194 C313.4 222 292 247 255.5 247 C219 247 197 221 170 194Z"
    )
    paint = "url(#ice)" if watermark else "#FFFFFF"
    svg = f"""<svg viewBox="169 140 224.5 108" preserveAspectRatio="xMidYMid meet">
      <defs><linearGradient id="ice" x1="0" y1="0" x2="0.45" y2="1">
        <stop offset="0%" stop-color="#ffffff" stop-opacity="0.96"/>
        <stop offset="52%" stop-color="#eef8ff" stop-opacity="0.78"/>
        <stop offset="100%" stop-color="#b8dcf7" stop-opacity="0.38"/>
      </linearGradient></defs>
      <g fill="{paint}">
        <path d="{ribbon}"/><path d="{ribbon}" transform="rotate(180 281.25 194)"/>
        <circle cx="281.25" cy="194" r="12"/>
      </g></svg>"""
    return svg_image(svg, "eye-mark" if watermark else "eye-logo")


def heading(symbol, title, aside=""):
    return (f'<div class="heading">{icon(symbol)}{title}'
            f'<span class="aside">{aside}</span></div>')


def format_number(value, digits=1, *, signed=False):
    """Hiển thị số thập phân theo quy ước tiếng Việt, giữ nguyên giá trị để tính toán."""
    if value is None:
        return "—"
    spec = ("+" if signed else "") + (f".{digits}f" if digits is not None else "")
    return format(value, spec).replace(".", ",")


def percent(value, *, signed=False):
    return format_number(100 * value, signed=signed) + "%" if value is not None else "—"


def dimensions(size):
    return " × ".join(map(str, size))


def image_tag(rgb, alt, limit=720):
    """Chỉ mã hóa ảnh đã đọc từ nguồn thật. Giới hạn kích thước bản xem trước."""
    image = Image.fromarray(rgb)
    image.thumbnail((limit, limit))
    buf = io.BytesIO()
    image.save(buf, format="PNG" if rgb.ndim == 2 else "JPEG", quality=90)
    mime = "png" if rgb.ndim == 2 else "jpeg"
    data = base64.b64encode(buf.getvalue()).decode("ascii")
    return f'<img alt="{escape(alt)}" src="data:image/{mime};base64,{data}">'


def hero(mode):
    title = ("Nhận dạng xe", "Thống kê xe", "Kiểm thử mô hình")[MODES.index(mode)]
    return f"""
    <div class="hero">
      <div class="title"><div>Phân loại phương tiện</div><h1>{title}</h1></div>
    </div>"""


def barcode(ratio, color):
    ticks = []
    active = round(40 * ratio) if ratio is not None else 0
    for i in range(40):
        stroke = color if i < active else "#e1e7ef"
        ticks.append(f'<path d="M{i * 6 + 2} 1v26" stroke="{stroke}" stroke-width="1.65"/>')
    return svg_image('<svg viewBox="0 0 238 28" preserveAspectRatio="none">' +
                     "".join(ticks) + "</svg>", "ticks")


def kpi(symbol, title, main, subtitle, left, right, ratio, color):
    return f"""
    <section class="card kpi">
      {heading(symbol, title)}
      <div class="big">{main}</div><div class="sub">{subtitle}</div>
      {barcode(ratio, color)}
      <div class="ends"><span>{left}</span><span>{right}</span></div>
    </section>"""


def indicators(result):
    conf = margin = share = None
    label = speed = duration = "—"
    pair = "—"
    if result:
        conf = result.confidence
        label = escape(result.label)
        top, second = sorted(result.prediction["probabilities"].items(), key=lambda p: -p[1])[:2]
        margin = top[1] - second[1]
        pair = f"{escape(NAMES[top[0]])} hơn {escape(NAMES[second[0]])}"
        duration = format_number(result.ms, 2)
        speed = format_number(result.fps)
        share = result.times[-1] / result.ms if result.ms else None
    low = margin is not None and margin < LOW_MARGIN
    return '<div class="indicators">' + "".join([
        kpi("scan", "Loại xe", label, "Độ tin cậy", "Cao nhất", percent(conf), conf,
            "#F59E0B" if low else "#22C55E"),
        kpi("clock", "Thời gian xử lý", f'{duration} <em>ms</em>', f"{speed} FPS",
            "Tỉ lệ suy luận", percent(share), share, "#4a9cec"),
        kpi("gap", "Chênh lệch", percent(margin), pair, "So với lớp thứ 2",
            '<b class="alert">Dễ nhầm lẫn</b>' if low else ("Rõ ràng" if result else "—"),
            margin, "#EF4444" if low else "#22C55E"),
    ]) + "</div>"


def pipeline_steps(result, path, filters):
    """Dùng cùng ảnh và mô tả cho bản thu nhỏ và cửa sổ chi tiết."""
    baseline = path == MODEL_PATH
    images = [None] * 6
    shape = "Chờ ảnh"
    if result:
        visual, _ = feature_preview(result.stages[-1], path)
        images = [*result.stages, visual, result.stages[0]]
        shape = dimensions(images[0].shape[1::-1])
    output = f"{escape(result.label)} · {percent(result.confidence)}" if result else "—"
    steps = [
        ("image", "Ảnh gốc", shape, ""),
        ("resize", "Đổi kích thước", dimensions(IMAGE_SIZE), ""),
        ("denoise", "Khử nhiễu", DENOISE_NAMES.get(filters.denoise, "Đang tắt"),
         "" if filters.denoise else "inactive"),
        ("sun", "Cân bằng sáng", "CLAHE · LAB" if filters.clahe else "Đang tắt",
         "" if filters.clahe else "inactive"),
        ("hog", "Gradient HOG" if baseline else "Chuẩn hóa",
         dimensions(HOG_SIZE) if baseline else "RGB", "gradient" if baseline else ""),
        ("scan", "Kết quả", output, "output" if result else ""),
    ]
    return [(*step, image) for step, image in zip(steps, images, strict=True)]


def step_grid(steps, *, enlarged=False):
    tiles = []
    for index, (symbol, title, note, style, image) in enumerate(steps, 1):
        content = image_tag(image, title, 1200 if enlarged else 440) if image is not None else icon(symbol, 25)
        if style == "output":
            content += f'<span class="verdict">{note}</span>'
            note = ""
        tiles.append(f'<div class="step {style}"><div class="thumb">{content}</div>'
                     f'<div class="caption"><span>{index:02} · </span>{title}</div><small>{note}</small></div>')
    return f'<div class="steps{" enlarged" if enlarged else ""}">{"".join(tiles)}</div>'


@st.dialog("Ảnh trung gian chi tiết", width="large")
def image_dialog(steps):
    st.html(step_grid(steps, enlarged=True))


@st.fragment
def details_button(steps):
    # Việc mở cửa sổ không làm chạy lại dự đoán và thay đổi số đo thời gian.
    if st.button("Xem chi tiết", key="show_steps", icon=":material/zoom_in:", type="tertiary"):
        image_dialog(steps)


def pipeline(result, path, filters, *, can_enlarge=False):
    steps = pipeline_steps(result, path, filters)
    with st.container(key="process", gap=None):
        with st.container(key="process_header", horizontal=True, horizontal_alignment="distribute",
                          vertical_alignment="center", gap=None):
            st.html(heading("stack", "Quy trình xử lý"), width="content")
            if result and can_enlarge:
                details_button(steps)
            else:
                st.html(f'<span class="step-count">{len(steps)} bước</span>', width="content")
        st.html(step_grid(steps))


def distribution(result):
    values = result.prediction["probabilities"] if result else {}
    rows = []
    for key in CLASS_NAMES:
        value = values.get(key)
        selected = result and key == result.prediction["label"]
        width = 100 * value if value is not None else 0
        rows.append(f'<div class="probability{" winner" if selected else ""}">'
                    f'<div class="prob-label">{icon(key, 26)}{escape(NAMES[key])}<b>{percent(value)}</b></div>'
                    f'<div class="track"><span style="width:{width}%"></span></div></div>')
    return (f'<section class="card distribution">{heading("chart", "Phân bố xác suất")}'
            f'<div class="probabilities">{"".join(rows)}</div></section>')


def timeline(times, path, message="", first_step="Đọc ảnh"):
    labels = list(LOG_STEPS)
    labels[0] = first_step
    if path and path != MODEL_PATH:
        labels[2:] = ["Chuẩn bị RGB", "Trích đặc trưng và suy luận"]
    items = []
    for i, label in enumerate(labels):
        done = i < len(times)
        duration = f"{format_number(times[i], 2)} ms" if done else "—"
        items.append(f'<div class="event {"done" if done else ""}"><i></i>{label}'
                     f'<span>{duration}</span></div>')
    state = message or ("Hoàn tất" if len(times) == len(labels) else
                        "Đang xử lý" if times else "Chờ dữ liệu")
    return (f'<div class="log">{heading("pulse", "Nhật ký xử lý", escape(state))}'
            f'<div class="events">{"".join(items)}</div></div>')



def model_report(result, problems):
    lines = [heading("cpu", "Thông tin nhận dạng"), " · ".join(map(escape, NAMES.values()))]
    if MODEL_PATH not in problems:
        report = read_table(MODEL_PATH.with_suffix(".json").name)
        lines.append("<b>HOG + SVM</b>")
        if report.get("class_names") == list(CLASS_NAMES) and "accuracy" in report:
            lines.append(f"Độ chính xác {percent(report['accuracy'])}"
                         f" · F1 trung bình {percent(report.get('macro_f1'))}")
        lines.append("Quy đổi Softmax từ điểm LinearSVC")
    if result:
        sources = dict.fromkeys("OpenCV" if s.startswith("OpenCV") else "Bộ xử lý của dự án"
                                for s in result.sources)
        lines.append("Tiền xử lý · " + " và ".join(sources))
    for path, reason in problems.items():
        lines.append(f"{MODELS[path]} · {escape(reason)}")
    return f'<div class="model-note">{"<br>".join(lines)}</div>'


def choice(label, values, key, symbols=(), **kwargs):
    def format_option(value):
        idx = values.index(value)
        return f":material/{symbols[idx]}: {value}" if symbols else value

    return st.radio(label, values, key=key, horizontal=True, label_visibility="collapsed",
                    format_func=format_option, width="stretch", **kwargs)


def navigation():
    st.html(eye_logo(watermark=True))
    with st.container(key="topbar", gap=None):
        st.html(f'<div class="brand">{eye_logo()} VTR Vision</div>')
        mode = choice("Chế độ", MODES, "mode", ("image", "movie", "science"))
        with st.container(key="specs", horizontal=True, horizontal_alignment="right",
                          vertical_alignment="center", gap=None):
            st.html(f'<span class="spec-size">{icon("resize", 15)}{dimensions(IMAGE_SIZE)} px</span>',
                    width="content")
            report = st.popover(f"{len(CLASS_NAMES)} lớp xe", icon=":material/info:", key="report")
    return mode, report


def select_model(path):
    st.session_state.active_model = path


def model_selector(ready):
    if st.session_state.get("active_model") not in ready:
        select_model(next(iter(ready), None))
    selected = st.session_state.active_model
    with st.container(key="models", horizontal=True, width="content", gap=None):
        for (path, name), symbol in zip(MODELS.items(), ("memory", "hub", "tune"), strict=True):
            status = MODEL_READY if path in ready else MODEL_PENDING
            st.button(
                f"**{name}** *{status}*", key=f"model_{path.stem}",
                type="primary" if path == selected else "secondary",
                icon=f":material/{symbol}:", disabled=path not in ready,
                on_click=select_model, args=(path,),
            )
    if selected is None:
        st.warning("Chưa có mô hình sẵn sàng. Xem trạng thái ở đầu trang.")
    return selected


def clear_image(reset_source=False):
    st.session_state.pop("current_image", None)
    if reset_source:
        st.session_state.source = "Tải ảnh"


def remember_upload(widget_key, source):
    # Giữ dữ liệu độc lập với vòng đời widget, kể cả khi người dùng đổi chế độ.
    file = st.session_state.get(widget_key)
    if file is not None:
        st.session_state.current_image = {
            "bytes": file.getvalue(), "name": file.name, "source": source,
        }


def file_row():
    return st.container(key="current_file", horizontal=True, vertical_alignment="center", gap=None)


def clear_button():
    st.button("Xóa ảnh", icon=":material/close:", key="clear_image", type="tertiary",
              on_click=clear_image, args=(True,))


def image_source(samples):
    state = st.session_state
    options = ["Tải ảnh", "Camera"]
    if samples:
        options.append("Ảnh mẫu")
    saved = state.get("current_image", {})
    if saved.get("source") == "Ảnh mẫu" and saved.get("path") not in samples.get(saved["class"], ()):
        clear_image(True)
        saved = {}
    if "source" not in state:
        state.source = saved.get("source", options[0])
    source = choice("Nguồn ảnh", options, "source", ("cloud_upload", "photo_camera", "imagesmode"),
                    on_change=clear_image)
    if source == "Ảnh mẫu":
        if "sample_class" not in state and saved.get("class") in samples:
            state.sample_class = saved["class"]
        key = st.selectbox("Loại xe trong tập kiểm thử", list(samples),
                           format_func=lambda k: f"{NAMES[k]} · {len(samples[k])} ảnh",
                           key="sample_class", label_visibility="collapsed")
        selector = f"sample_{key}"
        if selector not in state and saved.get("path") in samples[key]:
            state[selector] = saved["path"]
        with file_row():
            path = st.selectbox("Ảnh mẫu", samples[key], format_func=lambda p: p.name,
                                key=selector, label_visibility="collapsed")
            clear_button()
        modified = stamp(path)
        if saved.get("path") != path or saved.get("modified") != modified:
            try:
                state.current_image = {
                    "bytes": path.read_bytes(), "name": path.name, "source": source,
                    "path": path, "class": key, "modified": modified,
                }
            except OSError:
                LOGGER.exception("Không đọc được ảnh mẫu %s", path)
                clear_image()
                st.error("Không đọc được ảnh mẫu. Vui lòng chọn ảnh khác.")
    elif not saved:
        if source == "Camera":
            st.camera_input("Chụp ảnh phương tiện", key="camera", label_visibility="collapsed",
                            on_change=remember_upload, args=("camera", source))
        else:
            st.file_uploader("Tải ảnh lên", type=IMAGE_TYPES, key="one", label_visibility="collapsed",
                             on_change=remember_upload, args=("one", source))

    current = state.get("current_image")
    if not current:
        return None
    if source != "Ảnh mẫu":
        with file_row():
            name = escape(current["name"])
            st.html(f'<div class="filename" title="{name}">{name}</div>')
            clear_button()
    return current["bytes"]


def settings():
    with st.container(key="switches", horizontal=True, gap="medium"):
        smooth = st.toggle("Khử nhiễu", key="smooth")
        equalize = st.toggle("CLAHE", key="equalize", help="Cân bằng sáng trên kênh L trong LAB")
    method = None
    if smooth:
        method = st.radio("Bộ lọc", list(DENOISE_NAMES), key="method", horizontal=True,
                          format_func=DENOISE_NAMES.__getitem__, label_visibility="collapsed",
                          width="stretch")
    return Filters(method, equalize)


def image_summary(result, current, filters):
    name = escape(current["name"])
    size = dimensions(result.stages[0].shape[1::-1])
    active = [DENOISE_NAMES[filters.denoise]] if filters.denoise else []
    if filters.clahe:
        active.append("CLAHE")
    status = " · ".join(active) or "Không lọc"
    return (f'<div class="image-summary">{icon("image", 21)}'
            f'<div><b title="{name}">{name}</b><small>Ảnh gốc · {size} px</small></div>'
            f'<span class="{"filtered" if active else ""}">{status}</span></div>')


def single_view(source, path, ready, filters, log):
    result = None
    if source is not None and path:
        try:
            result = analyze(lambda: decode_image(source), path, ready[path], filters,
                             on_step=lambda times: log.html(timeline(times, path)))
        except Exception:
            LOGGER.exception("Không xử lý được ảnh")
            st.error("Không xử lý được ảnh. Hãy kiểm tra tệp hoặc chọn ảnh khác.")
            log.html(timeline([], path, "Có lỗi"))
    with st.container(key="overview", height="stretch"):
        st.html(indicators(result))
        with st.container(key="analysis", height="stretch", gap=None):
            pipeline(result, path, filters, can_enlarge=True)
            st.html(distribution(result))
    return result



def counts_view(counts, unit, finished=False):
    total = sum(counts.values())
    tiles, bars = [], []
    colors = ("#2563EB", "#0EA5E9", "#10B981", "#64748B")
    for key, color in zip(CLASS_NAMES, colors, strict=True):
        number = counts.get(key, 0)
        value = number if total or finished else "—"
        share = number / total if total else None
        tiles.append(f'<section class="card count">{heading(key, escape(NAMES[key]))}'
                     f'<div class="big">{value} <em>{unit}</em></div>'
                     f'{barcode(share, color)}<small>{percent(share)}</small></section>')
        if number:
            bars.append(f'<span style="flex:{number};background:{color}" '
                        f'title="{escape(NAMES[key])} · {percent(share)}"></span>')
    chart = ""
    if total:
        chart = (f'<div class="card breakdown">{heading("chart", "Tỉ lệ theo loại xe", f"{total} {unit}")}'
                 f'<div class="segments">{"".join(bars)}</div></div>')
    return '<div class="counts">' + "".join(tiles) + "</div>" + chart


def batch_csv(rows):
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(["Tệp", "Nhãn", "Độ tin cậy", *CLASS_NAMES, "Thời gian (ms)", "Lỗi"])
    for row in rows:
        name, prediction, elapsed, error, _ = row
        if name.lstrip().startswith(("=", "+", "-", "@")):
            name = "'" + name
        # CSV giữ đủ độ chính xác. csv.writer tự đặt số chứa dấu phẩy trong ngoặc kép.
        numbers = [prediction.get("confidence"),
                   *(prediction.get("probabilities", {}).get(k) for k in CLASS_NAMES), elapsed]
        writer.writerow([name, prediction.get("label"),
                         *(format_number(n, None) if n is not None else "" for n in numbers), error])
    return buffer.getvalue().encode("utf-8-sig")


def process_batch(files, path, model, filters, update):
    counts = Counter()
    rows = []
    last = None
    for i, file in enumerate(files, 1):
        try:
            result = analyze(lambda: decode_image(file), path, model, filters)
            preview = image_tag(result.stages[0], file.name, 340)
            rows.append((file.name, result.prediction, result.ms, "", preview))
            counts[result.prediction["label"]] += 1
            last = result
        except Exception:
            LOGGER.exception("Không xử lý được ảnh %s", file.name)
            rows.append((file.name, {}, None, "Không xử lý được ảnh", ""))
        update(counts, last, i, len(files))
    return counts, rows, last


def batch_gallery(rows, counts):
    with st.container(key="gallery_header", horizontal=True, vertical_alignment="center"):
        st.html(heading("image", "Kết quả từng ảnh", f"{sum(counts.values())}/{len(rows)} ảnh hợp lệ"))
        st.download_button("Tải kết quả CSV", batch_csv(rows), "ket_qua_phan_loai.csv",
                           mime="text/csv", icon=":material/download:", on_click="ignore")
    page_size = 12
    page = 1
    if len(rows) > page_size:
        page = st.number_input("Trang", 1, (len(rows) + page_size - 1) // page_size, 1)
    tiles = []
    for name, pred, ms, error, preview in rows[(page - 1) * page_size:page * page_size]:
        info = (f'{escape(NAMES[pred["label"]])} · {percent(pred["confidence"])}' if pred
                else f'<span class="alert">Lỗi · {escape(error)}</span>')
        tiles.append(f'<div>{preview}<b>{info}</b><small>{escape(name)}</small></div>')
    st.html(f'<div class="gallery">{"".join(tiles)}</div>')


def frame_view(result, frame_number):
    return f"""<div class="frame">{image_tag(result.stages[0], "Khung hình", 1100)}
      <span>{escape(result.label)} · {percent(result.confidence)} · {format_number(result.fps)} FPS</span>
      <small>Khung {frame_number}</small></div>"""


def process_video(file, stride, path, model, filters, update):
    counts = Counter()
    last = None
    number = last_number = 0
    with tempfile.TemporaryDirectory(prefix="vtr_") as folder:
        target = Path(folder) / ("input" + Path(file.name).suffix.lower())
        target.write_bytes(file.getbuffer())
        stream = cv2.VideoCapture(str(target))
        try:
            if not stream.isOpened():
                raise ValueError("Không mở được video. Hãy kiểm tra định dạng và codec.")
            total = int(stream.get(cv2.CAP_PROP_FRAME_COUNT))
            start = time.perf_counter()
            while True:
                if number % stride:
                    if not stream.grab():
                        break
                else:
                    before = time.perf_counter()
                    ok, bgr = stream.read()
                    if not ok:
                        break
                    elapsed = (time.perf_counter() - before) * 1000
                    last = analyze(lambda: cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), path, model, filters)
                    last.times[0] += elapsed
                    counts[last.prediction["label"]] += 1
                    last_number = number + 1
                    update(counts, last, last_number, total)
                number += 1
            duration = time.perf_counter() - start
        finally:
            stream.release()
    if last is None:
        raise ValueError("Video không có khung hình đọc được.")
    return counts, (last_number, sum(counts.values()) / duration, number, total), last


def sample_batch(samples, per_class=3):
    if not all(len(samples.get(key, ())) >= per_class for key in CLASS_NAMES):
        return []
    # Chọn bộ ảnh tái lập được để so sánh giữa các lần trình diễn.
    rng = np.random.default_rng(RANDOM_SEED)
    return [samples[key][i] for key in CLASS_NAMES
            for i in rng.choice(len(samples[key]), per_class, replace=False)]


def reset_demo_batch():
    st.session_state.use_sample_batch = False


def collection_controls():
    kind = choice("Kiểu dữ liệu", ["Nhiều ảnh", "Video"], "kind", ("collections", "movie"),
                  on_change=reset_demo_batch)
    video = kind == "Video"
    files = st.file_uploader("Nạp video" if video else "Nạp nhiều ảnh",
                             type=VIDEO_TYPES if video else IMAGE_TYPES,
                             accept_multiple_files=not video, key="video" if video else "batch",
                             label_visibility="collapsed", on_change=reset_demo_batch)
    stride = 1
    if video:
        stride = st.number_input(
            "Bước nhảy khung hình", 1, value=5, step=1,
            help=("Bắt đầu từ khung đầu tiên, lấy một khung trong mỗi nhóm có kích thước đã chọn. "
                  "Thống kê đếm khung hình nên một xe có thể xuất hiện nhiều lần. "
                  "FPS trung bình bao gồm cả thời gian đọc video."),
        )
    return files, video, stride


def collection_view(files, video, stride, path, ready, filters, log, run):
    unit = "khung" if video else "ảnh"
    keys = [files] if video and files else files or []
    inputs = tuple((str(f), stamp(f)) if isinstance(f, Path)
                   else (f.name, hashlib.sha256(f.getbuffer()).digest()) for f in keys)
    signature = (video, inputs, stride, path, stamp(path) if path else None, filters.denoise, filters.clahe)
    if st.session_state.get("signature") != signature or run:
        st.session_state.pop("collection", None)
        st.session_state.signature = signature

    chart = st.empty()
    chart.html(counts_view({}, unit))
    progress = st.empty()
    preview = st.empty()
    last_refresh = 0

    def update(counts, result, index, total):
        nonlocal last_refresh
        now = time.perf_counter()
        if now - last_refresh < 0.12:
            return
        last_refresh = now
        if total > 0:
            progress.progress(min(index / total, 1.0), text=f"Đang xử lý {unit} {index}/{total}")
        else:
            progress.text(f"Đang xử lý {unit} {index}")
        chart.html(counts_view(counts, unit))
        if result:
            log.html(timeline(result.times, path, f"{unit.capitalize()} {index}"))
            if video:
                preview.html(frame_view(result, index))

    if run and files and path:
        try:
            output = (process_video(files, stride, path, ready[path], filters, update)
                      if video else process_batch(files, path, ready[path], filters, update))
            st.session_state.collection = output
        except Exception:
            LOGGER.exception("Không thể hoàn tất lượt xử lý")
            log.html(timeline([], path, "Có lỗi"))
            st.error("Không thể hoàn tất. Hãy kiểm tra định dạng và nội dung tệp.")
            return
        finally:
            progress.empty()

    if "collection" not in st.session_state:
        action = "Chọn video" if video else "Chọn nhiều ảnh"
        preview.html(f'<div class="card blank">{icon("video" if video else "image", 46)}'
                     f'<b>{action} để bắt đầu</b>Thống kê và kết quả sẽ xuất hiện tại đây.</div>')
        return
    counts, data, last = st.session_state.collection
    chart.html(counts_view(counts, unit, True))
    log.html(timeline(last.times, path, "Khung hình cuối" if video else "Ảnh hợp lệ cuối cùng")
             if last else timeline([], path, "Lỗi đọc ảnh"))
    if video:
        frame, fps, read, expected = data
        preview.html(frame_view(last, frame))
        st.html(heading("video", f"{sum(counts.values())} khung đã phân loại",
                        f"Trung bình {format_number(fps)} FPS"))
        if read < expected:
            st.warning(f"Chỉ đọc được {read}/{expected} khung hình theo thông tin video.")
        pipeline(last, path, filters)
    else:
        batch_gallery(data, counts)
    return last


def reset_lab():
    for key in ("brightness", "blur", "noise", "angle"):
        st.session_state[key] = 0


def lab_controls():
    with st.container(key="lab_header", horizontal=True, horizontal_alignment="distribute",
                      vertical_alignment="center", gap=None):
        st.html(heading("test", "Biến dạng ảnh"), width="content")
        st.button("Đặt lại", key="reset_lab", on_click=reset_lab, icon=":material/restart_alt:",
                  help="Đưa cả bốn thông số về 0")
    with st.container(key="lab_sliders"):
        brightness = st.slider("Độ sáng", -80, 80, 0, key="brightness")
        blur = st.slider("Độ mờ Gaussian", 0, 15, 0, key="blur")
        noise = st.slider("Nhiễu hạt", 0, 50, 0, key="noise")
        angle = st.slider("Góc xoay", -30, 30, 0, format="%d°", key="angle")
    return brightness, blur, noise, angle


def comparison_table(results):
    columns = ["Mô hình", "Dự đoán", "Độ tin cậy", *NAMES.values(), "ms"]
    header = "".join(f"<th>{escape(col)}</th>" for col in columns)
    body = []
    for path, name in MODELS.items():
        result = results.get(path)
        pending = path not in results
        if result:
            values = [name, result.label, percent(result.confidence),
                      *(percent(result.prediction["probabilities"][k]) for k in CLASS_NAMES),
                      format_number(result.ms, 2)]
        else:
            values = [name, MODEL_PENDING if pending else "—"] + ["—"] * (len(columns) - 2)
        row = '<tr class="pending">' if pending else "<tr>"
        body.append(row + "".join(f"<td>{escape(value)}</td>" for value in values) + "</tr>")
    return (f'<div class="scroll"><table><thead><tr>{header}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def lab_view(source, path, ready, filters, params, log):
    results = dict.fromkeys(ready)
    before = after = None
    if path and source is not None:
        for candidate, model in ready.items():
            try:
                results[candidate] = analyze(lambda: decode_image(source), candidate, model, filters)
            except Exception:
                LOGGER.exception("Không thể phân loại ảnh bằng %s", candidate)
                st.error(f"{MODELS[candidate]} không thể phân loại ảnh này.")
        before = results[path]
        if before:
            try:
                after = analyze(
                    lambda: distort(before.stages[0], *params), path, ready[path], filters,
                    lambda times: log.html(timeline(times, path, "Ảnh biến dạng", first_step="Biến dạng ảnh")),
                )
            except Exception:
                LOGGER.exception("Không xử lý được ảnh biến dạng")
                st.error("Không thể kiểm thử với ảnh và thông số đã chọn.")
    pairs = []
    for title, result in [("Ảnh gốc", before), ("Ảnh biến dạng", after)]:
        display = image_tag(result.stages[0], title) if result else icon("image", 36)
        label = f"{escape(result.label)} · {percent(result.confidence)}" if result else "—"
        pairs.append(f'<div><div class="lab-image">{display}</div><small>{title}</small><b>{label}</b></div>')
    change = "Chọn ảnh để đối chiếu dự đoán trước và sau biến dạng."
    if before and after:
        delta = after.confidence - before.confidence
        change = "Giữ nguyên nhãn" if before.label == after.label else "Thay đổi nhãn"
        change += (f" · Độ tin cậy: {percent(before.confidence)} → {percent(after.confidence)}"
                   f" ({percent(delta, signed=True)})")
    st.html(f"""<section class="card">{heading("test", "Độ bền vững", MODELS.get(path, ""))}
        <div class="pair">{"".join(pairs)}</div><div class="foot">{change}</div></section>
        <section class="card compare">{heading("chart", "So sánh mô hình", "Cùng ảnh gốc")}
        {comparison_table(results)}</section>""")
    return before


def run_app() -> None:
    st.set_page_config(page_title="Nhận dạng xe · VTR Vision", page_icon=":material/directions_car:",
                       layout="wide", initial_sidebar_state="collapsed")
    st.html(STYLE)
    ready, problems = discover_models()
    samples = test_images()
    mode, report = navigation()
    st.html(hero(mode))
    path = model_selector(ready)
    with st.container(key="dashboard", gap=None):
        left, right = st.columns([68, 32], gap="small")
        with right, st.container(key="panel", height="content" if mode == MODES[1] else "stretch"):
            st.html(heading("controls", "Bảng điều khiển"))
            if mode == MODES[1]:
                files, video, stride = collection_controls()
            else:
                source = image_source(samples)
            filters = settings()
            if mode == MODES[1]:
                run = st.button("Phân tích video" if video else "Phân loại hàng loạt",
                                type="primary", icon=":material/play_arrow:", width="stretch",
                                key="run_collection", disabled=not files or not path,
                                on_click=reset_demo_batch)
                demo_files = [] if video else sample_batch(samples)
                if demo_files:
                    label = f"Chạy thử nhanh {len(demo_files)} ảnh mẫu (3 ảnh/lớp)"
                    if st.button(label, icon=":material/bolt:", key="quick_batch",
                                 width="stretch", disabled=not path):
                        st.session_state.use_sample_batch = True
                        run = True
                    if st.session_state.get("use_sample_batch"):
                        files = demo_files
            elif mode == MODES[2]:
                params = lab_controls()
            elif source is not None:
                summary = st.empty()
            with st.container(key="journal", gap=None):
                log = st.empty()
                log.html(timeline([], path))
        with left:
            if mode == MODES[0]:
                result = single_view(source, path, ready, filters, log)
                if result:
                    summary.html(image_summary(result, st.session_state.current_image, filters))
            elif mode == MODES[1]:
                result = collection_view(files, video, stride, path, ready, filters, log, run)
            else:
                result = lab_view(source, path, ready, filters, params, log)
    report.html(model_report(result, problems))


STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');
:root {
  --text:#181C25; --muted:#63748a; --dark:#1A1D26; --bg:#F5F7FB; --blue:#387cb2;
  --shadow:0 8px 28px rgba(30,64,120,.06); --radius:24px; --pad:clamp(16px,1.5vw,26px);
  --font:Inter,"Segoe UI",sans-serif; --display:"Plus Jakarta Sans",Inter,"Segoe UI",sans-serif;
}
header[data-testid="stHeader"],footer,#MainMenu,[data-testid="stToolbar"] {display:none!important}
.stApp {
  background:
    radial-gradient(ellipse 72% 360px at 12% 0%, rgba(110, 171, 224, .52), transparent 72%),
    radial-gradient(ellipse 65% 340px at 88% 0%, rgba(136, 190, 236, .4), transparent 70%),
    linear-gradient(180deg,#86B9E4 0%,#B4D5F1 36%,#DCEBF8 68%,#F5F7FB 100%) top/100% 560px no-repeat,
    var(--bg);
  color:var(--text); color-scheme:light;
}
.stMainBlockContainer {
  padding:20px clamp(14px,3.2vw,64px) 32px!important; max-width:1670px!important;
  position:relative; isolation:isolate;
}
.stMainBlockContainer [data-testid="stVerticalBlock"] {gap:12px}
.stMainBlockContainer > [data-testid="stVerticalBlock"] {gap:0!important;position:relative}
.stMainBlockContainer .stElementContainer:has(.eye-mark) {
  position:absolute;top:-20px;left:0;right:0;width:100%!important;height:520px;
  overflow:visible;pointer-events:none;z-index:0;margin:0!important;padding:0!important;
}
.stMainBlockContainer .stElementContainer:has(.eye-mark) > [data-testid="stHtml"] {
  position:relative;width:100%!important;height:100%;margin:0;padding:0;
}
.eye-mark {
  position:absolute;top:2px;left:50%;transform:translateX(-50%);
  width:min(78vw,960px);max-width:none;height:auto;opacity:.42;
  filter:drop-shadow(0 10px 26px rgba(45,108,162,.16));
  pointer-events:none;user-select:none;
}
.stMainBlockContainer .stElementContainer:has(.hero),
.stMainBlockContainer :has(> .st-key-models),
.st-key-dashboard {position:relative;z-index:2}
.stApp, .stApp p,.stApp label,.stApp button,.stApp input,.stApp [data-testid="stHtml"],
[data-testid="stPopoverBody"] {font-family:var(--font); font-size:14px}
.stApp [data-testid="stHtml"] {line-height:1.45;color:var(--text)}
.stApp [data-testid="stHtml"] small,.registry small {display:block;font-size:12px;color:var(--muted);font-weight:400}
.stApp .vicon {flex-shrink:0;object-fit:contain}
.stApp button,.stApp [data-baseweb="select"]>div,.stApp [data-baseweb="input"] {border-radius:18px}
.stApp button[kind="primary"],.stDownloadButton button {background:var(--dark);color:white;border:none}
.stApp button[kind="primary"]:disabled {background:#e6ecf3;color:#61738b}
.stApp button[kind="primary"]:hover,.stDownloadButton button:hover {background:#2e4661;color:white}
.stApp .st-key-reset_lab button {background:#ecf4fc;color:#335d80;border:0;min-height:31px;padding:3px 10px}
.stApp .st-key-reset_lab button p {font-size:12px}
.stApp .st-key-reset_lab button:hover {background:#dcebf9}
.stApp .st-key-dashboard [data-testid="stWidgetLabel"] p,
.stApp .st-key-dashboard [data-testid="stFileUploaderFile"] {color:#35475b}
.stApp .st-key-dashboard [data-testid="stWidgetLabel"] button {color:#708598}
.stApp .st-key-dashboard [data-testid="stNumberInputContainer"],
.stApp .stSelectbox .react-aria-ComboBox [role="group"] {
  border:1px solid #e5ecf3;border-radius:15px;background:#f6f9fc;color:var(--text)
}
.stApp .st-key-dashboard [data-testid="stNumberInputContainer"] :is(input,button),
.stApp .stSelectbox .react-aria-ComboBox :is(input,button) {background:transparent;color:#314458}
.st-key-panel .stSlider {padding:0 4px}
.st-key-panel:has(.st-key-lab_sliders) {height:100%}
.stApp .st-key-lab_sliders {display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px 20px}
.stApp .st-key-dashboard [data-testid="stFileUploaderFile"] :is(button,small,span) {color:#48607a}
[data-testid="stDialog"] [role="dialog"] {background:#fff;color:var(--text);border-radius:24px}
[data-testid="stDialog"] [data-testid="stHtml"] {font:14px/1.45 var(--font);color:var(--text)}
.st-key-panel .st-key-camera {width:100%;max-width:none;margin-inline:0}
.st-key-camera [data-testid="stCameraInput"] {width:100%;max-width:100%;max-height:250px;margin:0}
.st-key-camera :is(video,canvas) {max-height:205px!important;object-fit:contain}
.st-key-camera [data-testid="stCameraInputButton"] {background:#1a1d26!important;color:#fff!important;border:none}
.st-key-camera [data-testid="stCameraInputButton"] :is(p,span,svg) {color:#fff!important}
/* Streamlit chưa cho tùy chỉnh nhãn nút chụp và liên kết cấp quyền. */
.st-key-camera [data-testid="stCameraInputWebcamComponent"] [data-testid="stCameraInputButton"],
.st-key-camera [data-testid="stCameraInput"] p:has(a[href*="enable-camera"]),
.st-key-camera [data-testid="stCameraInput"] a[href*="enable-camera"] {font-size:0;line-height:0}
.st-key-camera [data-testid="stCameraInputWebcamComponent"] [data-testid="stCameraInputButton"]:after {
  content:"Chụp ảnh";font:500 14px/1.45 var(--font)
}
.st-key-camera p:has(a[href*="enable-camera"]):before {
  content:"Cho phép truy cập camera để chụp ảnh.";font:14px/1.6 var(--font)
}
.st-key-camera a[href*="enable-camera"]:after {content:"Hướng dẫn cấp quyền";font:13px/1.6 var(--font)}
.stApp .st-key-panel .st-key-clear_image button {
  color:#476581;background:#f3f7fb;border:1px solid #e5ecf3;border-radius:15px;
  font-size:12px;min-height:38px;padding:4px 12px;white-space:nowrap
}
.stApp .st-key-panel .st-key-clear_image button:hover {background:#e7f0fa;color:#233a54;border-color:#d0e1f2}
.stApp .st-key-clear_image button p {font-size:12px}
.st-key-current_file {gap:8px!important;flex-wrap:nowrap!important}
.st-key-current_file > :first-child {flex:1 1 0;min-width:0}
.st-key-current_file .st-key-clear_image {flex:none;margin-left:auto}
.filename {font-size:13px;line-height:38px;color:#385777;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.stApp .st-key-quick_batch button {background:#edf6ff;color:#205d8b;border:1px solid #daeaf9}
.stApp .st-key-quick_batch button:hover {background:#dfeffe;color:#17476c}
.stApp .st-key-quick_batch button p {font-size:13px;font-weight:500}
[data-testid="stPopoverBody"] {background:white!important;color:#181c25!important}
.model-note {font:12.5px/1.8 var(--font);color:#4f647a}
.model-note .heading {margin-bottom:6px;font-size:14px;color:var(--text)}
.model-note b {color:var(--text);font-weight:600}
.stApp .st-key-topbar,.st-key-topbar > [data-testid="stVerticalBlock"] {
  display:grid!important;grid-template-columns:1fr auto 1fr;align-items:center;gap:6px!important;
  padding-inline:12px;position:relative;z-index:5
}
.brand,.heading,.spec-size,.prob-label,.event,
.ends,.model-line,.blank,.model-line span {display:flex;align-items:center}
.brand {gap:9px;font:700 21px var(--display);letter-spacing:-.8px;color:white;text-shadow:0 2px 14px rgba(27,74,118,.35)}
.eye-logo {width:46px;flex-shrink:0;filter:drop-shadow(0 2px 8px rgba(27,74,118,.28))}
.st-key-topbar .st-key-specs,.st-key-topbar > :last-child {justify-self:end;width:auto}
.st-key-topbar .st-key-specs {gap:6px!important;flex-wrap:nowrap!important}
.spec-size {
  gap:6px;min-height:39px;padding:0 14px;border-radius:30px;white-space:nowrap;
  background:#ffffffdc;border:1px solid #ffffff78;color:#314358;font:500 13px/1 var(--font);
  backdrop-filter:blur(10px)
}
.st-key-topbar button {
  background:#ffffffdc;border:1px solid #ffffff78;min-height:39px;color:#314358;
  padding:5px 14px;border-radius:30px;backdrop-filter:blur(10px)
}
.st-key-topbar button:hover {background:#fff;color:var(--text)}
.st-key-topbar button p {font-size:13px;font-weight:500}
.stApp .stRadio [role="radiogroup"] {display:flex;align-items:center;gap:2px;background:#f2f5f9;border-radius:40px;padding:4px}
.stApp .stRadio [role="radiogroup"] label {
  margin:0;min-height:34px;flex:1 1 auto;justify-content:center;border-radius:30px;
  padding:5px 8px;cursor:pointer;transition:background .15s;color:#5a697c;outline:none!important
}
.stApp .stRadio [role="radiogroup"] input {outline:none!important;box-shadow:none!important}
.stApp .stRadio [role="radiogroup"] label > div:first-child,
.stApp .stRadio [data-testid="stRadioOption"] > div > div:first-child:not([data-testid]) {display:none}
.stApp .stRadio [role="radiogroup"] > div:has(>label) {flex:1 1 auto;min-width:0}
.stApp .stRadio [role="radiogroup"] > div > label {width:100%}
.stApp .stRadio [role="radiogroup"] label > div:last-child {padding:0}
.stApp .stRadio [data-testid="stRadioOption"] > div:last-child {justify-content:center;text-align:center}
.stApp .stRadio [role="radiogroup"] label p {font-size:13px;font-weight:500;white-space:nowrap;line-height:1.55}
.stApp .stRadio [role="radiogroup"] label span[role="img"] {font-size:17px;vertical-align:-3px!important}
.stApp .stRadio [role="radiogroup"] label:hover {background:#ffffff70}
.stApp .stRadio [role="radiogroup"] label:has(:checked) {background:#fff;color:var(--text);box-shadow:0 2px 8px #103a6814}
.stApp .stRadio [role="radiogroup"] label:focus-visible {outline:2px solid #3979bf!important;outline-offset:1px}
.stApp .st-key-mode [role="radiogroup"] {
  background:rgba(255,255,255,.42);backdrop-filter:blur(12px);border:1px solid #ffffff66;flex-wrap:nowrap
}
.stApp .st-key-mode [role="radiogroup"] label {padding:7px clamp(11px,1.4vw,23px);color:#2c4866;min-height:37px}
.stApp .st-key-mode [role="radiogroup"] label p {font-size:14px}
.stApp .st-key-source [role="radiogroup"] {flex-wrap:nowrap}
.hero {height:96px;position:relative;isolation:isolate}
.title {position:absolute;top:50%;transform:translateY(-50%);left:1.2%;color:white;text-shadow:0 2px 16px rgba(24,68,112,.42)}
.title>div {font:600 13px var(--display);letter-spacing:.25px;color:rgba(255,255,255,.94)}
.stApp .title h1 {font:600 clamp(29px,3vw,50px)/1.2 var(--display);color:#fff;
  letter-spacing:-.048em;margin:3px 0 0;padding:0}
.stMainBlockContainer :has(> .st-key-models) {align-self:center;max-width:100%}
.stApp .st-key-models {
  align-self:center;max-width:100%;margin:0 auto 12px;padding:4px;gap:3px!important;
  border-radius:32px;border:1px solid #ffffff6e;background:#ffffff59;backdrop-filter:blur(14px);
  flex-wrap:nowrap;align-items:center;justify-content:center
}
.stApp .st-key-models button {
  min-height:38px;gap:6px;padding:6px 17px;border-radius:28px;
  color:#254762;background:transparent;border:0;transition:background .16s,box-shadow .16s
}
.stApp .st-key-models button[kind="primary"] {
  background:white;color:var(--text);box-shadow:0 2px 9px #3059881c
}
.stApp .st-key-models button:disabled {opacity:1;color:#405f7a;cursor:not-allowed}
.stApp .st-key-models button[kind="secondary"]:not(:disabled):hover {background:#ffffff9c}
.stApp .st-key-models button:focus-visible {outline:2px solid var(--blue);outline-offset:1px}
.stApp .st-key-models button p {display:flex;align-items:center;gap:11px;line-height:1.35;white-space:nowrap}
.st-key-models button strong {font:600 14px var(--display);letter-spacing:-.2px}
.st-key-models button em {font:400 12px var(--font);display:inline-flex;align-items:center;gap:5px;color:#247048}
.st-key-models button em:before {content:"";flex:none;border-radius:50%;width:7px;height:7px;background:#16a34a}
.st-key-models button:disabled em {color:#536b83}
.st-key-models button:disabled em:before {background:#869cb0}
.st-key-models button [data-testid="stIconMaterial"] {font-size:18px}
.model-line i,.event i {display:inline-block;width:8px;height:8px;border-radius:50%;flex-shrink:0}
i.ready {background:#16a34a} i.offline {background:#94a3b8}
.st-key-dashboard {position:relative;padding:12px;background:linear-gradient(#fff,#f7fbff 8%,var(--bg));
  border-radius:28px;margin:0 -4px}
.st-key-dashboard [data-testid="stHorizontalBlock"] {gap:12px}
.indicators,.steps,.counts,.gallery,.pair {display:grid;gap:12px;grid-template-columns:repeat(3,minmax(0,1fr))}
.stApp .st-key-analysis {display:grid;grid-template-columns:minmax(0,1.12fr) minmax(0,1fr);
  align-items:stretch;gap:12px}
.card,.st-key-process,.st-key-panel {
  background:#fff;border-radius:var(--radius);box-shadow:var(--shadow);padding:var(--pad);min-width:0
}
.stApp .st-key-process {height:100%;display:flex;flex-direction:column;gap:0}
.st-key-process_header {min-height:30px;flex-wrap:nowrap!important}
.st-key-process_header > :last-child {flex:none;width:auto;margin-left:auto}
.st-key-process_header .step-count {font:12px var(--font);color:var(--muted)}
.stApp .st-key-show_steps button {
  background:#eef6fe;color:#246597;padding:3px 10px;min-height:30px;white-space:nowrap;gap:4px;border:0
}
.stApp .st-key-show_steps button:hover {background:#deedfb}
.stApp .st-key-show_steps button p {font:500 12px var(--font)}
.stApp .st-key-show_steps button [data-testid="stIconMaterial"] {font-size:17px}

.heading {gap:9px;text-align:left;font:600 15px/1.4 var(--display);letter-spacing:-.2px}
.heading .aside {margin-left:auto;font:400 12px var(--font);color:var(--muted);letter-spacing:0}
.kpi,.count {display:flex;flex-direction:column;justify-content:space-between}
.big {margin:18px 0 3px;font:400 clamp(29px,2.65vw,43px)/1.19 var(--display);letter-spacing:-.055em;
  font-variant-numeric:tabular-nums;white-space:nowrap}
.big em {font:400 17px var(--font);letter-spacing:-.4px;color:var(--muted)}
.sub,.ends,.foot {font-size:12px;color:var(--muted)}
.ticks {width:100%;height:25px;display:block;margin:18px 0 7px}
.ends {justify-content:space-between;gap:5px}
.ends span:last-child {color:#46556b}
.alert {color:#df3841}
.steps {margin-top:16px;gap:16px 10px;text-align:center}
.thumb,.lab-image {background:linear-gradient(145deg,#f5f9fc,#eaf1f8);border-radius:14px;
  display:grid;place-items:center;position:relative;overflow:hidden}
.thumb {aspect-ratio:1.08/1;width:100%;max-height:132px}
.thumb .vicon,.lab-image .vicon,.blank .vicon {filter:invert(69%) sepia(10%) saturate(624%) hue-rotate(171deg)}
.thumb img:not(.vicon),.lab-image img:not(.vicon),.gallery img {width:100%;height:100%;object-fit:contain;position:absolute;inset:0}
.gradient .thumb {background:#0F172A}
.inactive .thumb {outline:1.5px dashed #adbed1;outline-offset:-1.5px;background:#f5f8fb}
.inactive .thumb img {opacity:.45}
.inactive .caption {color:#65758b}
.output .thumb {outline:2px solid #16A34A;outline-offset:-2px;background:#edf9f1}
.verdict {position:absolute;inset:auto 0 0;background:#137644ef;color:#fff;padding:4px 1px 5px;
  font:600 clamp(10px,.82vw,13px)/1.25 var(--font);font-variant-numeric:tabular-nums;white-space:nowrap}
.caption {margin:6px 0 1px;font-size:12px;font-weight:600}
.caption span {color:#65809a;font-weight:500}
.steps small,.stApp .steps small {display:block;font-size:11px;color:var(--muted)}
.steps.enlarged {margin-top:0;gap:20px 16px}
.enlarged .thumb {max-height:29vh;aspect-ratio:1.15/1}
.enlarged .caption,.enlarged .verdict {font-size:14px}
.enlarged small {font-size:12px}
.st-key-analysis .stHtml:has(> .distribution) {height:100%}
.distribution {height:100%;display:flex;flex-direction:column}
.distribution .heading {min-height:30px}
.probabilities {flex:1;display:grid;grid-template-rows:repeat(4,1fr);align-items:center;gap:16px;margin-top:12px}
.prob-label {gap:9px;font-size:14px;color:#384e67}
.prob-label b {margin-left:auto;color:var(--text);font:600 18px var(--display);font-variant-numeric:tabular-nums}
.prob-label .vicon {filter:invert(38%) sepia(21%) saturate(1070%) hue-rotate(169deg)}
.track {height:9px;border-radius:12px;background:#EEF2F7;overflow:hidden;margin-top:10px}
.track span {display:block;height:100%;border-radius:inherit;background:#60A5FA}
.winner .track span {background:#16A34A}
.winner .prob-label b {color:#15803d}
.foot {margin-top:14px}
.st-key-panel {padding:clamp(17px,1.67vw,30px);border-radius:var(--radius);display:flex;flex-direction:column}
.st-key-dashboard:has(.st-key-overview) .st-key-panel {height:100%}
.st-key-panel > :has(> .st-key-journal) {margin-top:auto}

.st-key-panel .heading {font-size:17px}
.st-key-panel [data-testid="stFileUploaderDropzone"] {
  min-height:117px;position:relative;display:flex;align-items:center;justify-content:center;
  padding:14px 8px;background:#f7fafe;border:1.4px dashed #bbd1e5;border-radius:19px;
}
.st-key-panel [data-testid="stFileUploaderDropzone"]:hover {background:#f0f7ff;border-color:#5997cc}
.st-key-panel [data-testid="stFileUploaderDropzone"] button {position:absolute;inset:0;width:100%;height:100%;opacity:0}
.st-key-panel [data-testid="stFileUploaderDropzone"] > span {position:static;width:0;height:0}
.st-key-panel [data-testid="stFileUploaderDropzone"]:focus-within {outline:2px solid #5997cc}
.st-key-panel [data-testid="stFileUploaderDropzoneInstructions"] {
  display:flex;flex:0 0 auto;height:auto;flex-direction:column;gap:4px;align-items:center;text-align:center;
  margin:0;padding:0;pointer-events:none;width:auto
}
.st-key-panel [data-testid="stFileUploaderDropzoneInstructions"] > * {display:none}
.st-key-panel [data-testid="stFileUploaderDropzoneInstructions"]:before {
  content:"cloud_upload";font:30px "Material Symbols Rounded";color:#609ad0
}
.st-key-panel [data-testid="stFileUploaderDropzoneInstructions"]:after {
  content:"Kéo thả hoặc chọn ảnh";font:500 14px var(--font);color:#374a65
}
.st-key-panel .st-key-video [data-testid="stFileUploaderDropzoneInstructions"]:after {content:"Kéo thả hoặc chọn video"}
.st-key-panel [data-testid="stFileUploaderDropzone"] {flex-direction:column;gap:4px}
.st-key-panel [data-testid="stFileUploaderDropzone"]:after {
  content:"JPG, JPEG, PNG, WEBP";font-size:11px;color:#768ba4;pointer-events:none
}
.st-key-panel .st-key-video [data-testid="stFileUploaderDropzone"]:after {content:"MP4, AVI, MOV"}
.st-key-switches {align-items:center;flex-wrap:wrap}
.st-key-panel .stCheckbox p,.st-key-panel .stToggle p {font-size:13px}
.st-key-panel label:has([role="switch"]) > div:first-of-type {background:#d6dfe9}
.st-key-panel label:has([role="switch"]:checked) > div:first-of-type {background:#388bcd}
.st-key-panel label:has([role="switch"]) > div:first-of-type > div {background:white}
.image-summary {
  display:flex;align-items:center;gap:10px;padding:11px 13px;border-radius:16px;
  background:#f6f9fc;border:1px solid #e7eff7
}
.image-summary .vicon {
  padding:6px;width:33px;height:33px;border-radius:10px;background:#eaf3fc;
  filter:invert(35%) sepia(35%) saturate(900%) hue-rotate(174deg)
}
.image-summary > div {min-width:0;flex:1 1 auto}
.image-summary b {
  display:block;font:600 13px/1.35 var(--font);color:#24364a;
  overflow:hidden;text-overflow:ellipsis;white-space:nowrap
}
.image-summary small {font-size:11.5px;color:var(--muted)}
.image-summary span {
  flex:none;padding:4px 10px;border-radius:20px;font:500 11.5px/1.2 var(--font);
  color:#556a80;background:#e9f0f7;white-space:nowrap
}
.image-summary span.filtered {color:#1d5d8f;background:#dceefe}
.log {border-top:1px solid #edf0f4;padding-top:17px;margin-top:4px}
.log .heading {font-size:14px}
.events {margin:11px 0 -5px 5px}
.event {gap:15px;position:relative;color:#64738a;font-size:13px;min-height:34px}
.event span {margin-left:auto;font-variant-numeric:tabular-nums;font-size:12px;color:var(--muted)}
.event i {height:7px;width:7px;background:#cdd7e2;box-shadow:0 0 0 4px #f5f8fb;z-index:1}
.event:not(:last-child):before {content:"";position:absolute;width:1px;left:3px;top:50%;height:100%;background:#e1e8f0}
.event.done i {background:#22C55E;box-shadow:0 0 0 4px #ecfbf2}
.event.done {color:#374a60}
.registry {margin:15px 0}
.model-line {justify-content:space-between;gap:18px;margin-top:9px;flex-wrap:wrap;font:400 13px var(--font);overflow-wrap:anywhere}
.model-line span {gap:6px;color:#576981}
.model-line small {font-size:11px}
.counts {grid-template-columns:repeat(4,minmax(0,1fr))}
.breakdown {margin-top:12px}
.segments {height:14px;border-radius:9px;overflow:hidden;display:flex;gap:2px;margin-top:13px}
.count .big {font-size:30px}
.st-key-dashboard .stElementContainer:has(> .stHtml > .blank) {flex:1 1 auto}
.stHtml:has(> .blank),.blank {height:100%}
.blank {text-align:center;flex-direction:column;justify-content:center;gap:12px;padding:80px 18px;color:var(--muted)}
.blank b {font:600 18px var(--display);color:#4f6480}
.st-key-gallery_header {padding-inline:8px}
.gallery>div {background:#fff;padding:10px;border-radius:18px;overflow-wrap:anywhere}
.gallery img {height:155px;position:static;background:#f4f7fa;border-radius:12px;margin-bottom:8px}
.frame {position:relative;overflow:hidden;border-radius:22px;background:#141c29}
.frame img {width:100%;max-height:480px;object-fit:contain;display:block}
.frame span,.stApp .frame small {position:absolute;left:13px;top:13px;padding:8px 14px;
  border-radius:20px;background:#121d30cf;color:white;font-weight:500}
.stApp .frame small {top:auto;bottom:13px}
.pair {grid-template-columns:1fr 1fr;margin-top:20px}
.lab-image {height:clamp(170px,20vw,340px);margin-bottom:10px}
.pair b,.gallery b {display:block;font-weight:500;margin:5px 0}
.compare {margin-top:12px}
.scroll {overflow:auto}
.stApp .compare table {margin:16px 0 0;width:100%;font:400 12px var(--font);white-space:nowrap;font-variant-numeric:tabular-nums}
.stApp .compare :is(th,td) {border:none;padding:12px 6px;text-align:right}
.stApp .compare :is(th,td):first-child {text-align:left}
.stApp .compare th {background:var(--bg);font-weight:500}
.stApp .compare tr.pending td {color:#94a3b8}
.stApp .compare tr.pending td:first-child {color:#64748b}
@media(min-width:961px) and (max-height:940px) {
  .stMainBlockContainer {padding-top:14px!important}
  .stMainBlockContainer .stElementContainer:has(.eye-mark) {top:-14px}
  .hero {height:clamp(80px,10vh,94px)}
  .stMainBlockContainer {padding-bottom:12px!important}
  .st-key-dashboard {padding:10px}
  .card,.st-key-process {padding:17px 20px}
  .kpi .big {margin-top:11px}
  .kpi .ticks {margin-top:12px}
  .steps {margin-top:14px;row-gap:12px}
  .thumb {max-height:clamp(90px,11.6vh,114px)}
  .foot {margin-top:10px}
  .st-key-panel .event {min-height:31px}
  .st-key-panel [data-testid="stFileUploaderDropzone"] {min-height:105px;padding-block:10px}
}
@media(min-width:961px) {
  .st-key-dashboard:not(:has(.st-key-overview)):not(:has(.st-key-lab_sliders))
    [data-testid="stHorizontalBlock"] > [data-testid="stColumn"]:has(.st-key-panel) {
    position:sticky;top:16px;align-self:flex-start
  }
  .st-key-dashboard:has(.st-key-overview) .st-key-panel {gap:15px}
  .st-key-dashboard:has(.st-key-overview) .event {min-height:clamp(32px,4.2vh,44px)}
  .st-key-dashboard .st-key-panel:has(.st-key-camera) {gap:12px}
  .st-key-panel:has(.st-key-camera) .event {min-height:31px}
  .st-key-panel:has(.st-key-camera) .log {padding-top:12px}
  .st-key-dashboard:has(.st-key-overview) .st-key-one [data-testid="stFileUploaderDropzone"] {
    min-height:clamp(118px,17vh,180px)
  }
  .st-key-dashboard .st-key-panel:has(.st-key-lab_sliders) {gap:9px;padding-block:18px}
  .st-key-panel:has(.st-key-lab_sliders) .log {padding-top:12px}
  .st-key-panel:has(.st-key-lab_sliders) .event {min-height:27px}
}
@media(min-width:961px) and (max-height:805px) {
  .stMainBlockContainer {padding-top:9px!important}
  .stMainBlockContainer .stElementContainer:has(.eye-mark) {top:-9px}
  .hero {height:78px}
  .stApp .st-key-models button {min-height:34px}
  .st-key-dashboard {padding:9px}
  .card,.st-key-process,.st-key-panel {padding:14px 17px}
  .kpi .big {margin:7px 0 1px;font-size:30px}
  .kpi .ticks {height:21px;margin:10px 0 5px}
  .steps {margin-top:11px;gap:10px 8px}
  .caption {margin:4px 0 0}
  .thumb {max-height:clamp(64px,10vh,82px)}
  .foot {margin-top:8px}
  .stMainBlockContainer .st-key-dashboard .st-key-panel {gap:8px}
  .st-key-panel .log {padding-top:11px}
  .st-key-panel .events {margin:6px 0 0 5px}
  .st-key-dashboard .st-key-panel .event {min-height:26px}
  .st-key-panel [data-testid="stFileUploaderDropzone"] {min-height:90px;padding-block:7px}
  .st-key-panel .heading {font-size:15px}
}
@media(max-width:1200px) {
  .stApp .st-key-models button p {gap:8px}
  .st-key-models button strong {font-size:14px}
  .st-key-models button em {font-size:11px}
  .stMainBlockContainer {padding:16px 14px 30px!important}
  .stApp .stRadio [role="radiogroup"] label p {font-size:12px}
  .st-key-panel {padding:16px}
  .st-key-panel .stRadio label span[role="img"] {display:none!important}
  .heading {font-size:14px;gap:6px}
  .stApp .st-key-analysis {grid-template-columns:minmax(0,1.16fr) minmax(0,1fr)}
  .steps {gap:13px 6px}
  .stApp .steps small {font-size:10px}
  .caption {font-size:11px}
}
@media(max-width:960px) {
  .stApp .st-key-topbar,.st-key-topbar > [data-testid="stVerticalBlock"] {grid-template-columns:1fr auto}
  .st-key-mode {grid-row:2;grid-column:1/-1;justify-self:center}
  .st-key-dashboard [data-testid="stHorizontalBlock"]:has(.st-key-panel) {flex-direction:column-reverse}
  .st-key-dashboard [data-testid="stHorizontalBlock"]:has(.st-key-panel) > [data-testid="stColumn"] {
    width:100%!important;flex:1 1 auto!important;min-width:0!important
  }
  .stApp .title h1 {font-size:clamp(24px,3.6vw,32px)}
  .hero {height:96px}
  .stApp .st-key-models button {padding:6px 12px}
  .eye-mark {width:88vw;top:16px}
}
@media(max-width:670px) {
  .stMainBlockContainer {padding:12px 8px 30px!important}
  .stApp .st-key-topbar,.st-key-topbar > [data-testid="stVerticalBlock"] {padding:0}
  .brand {font-size:17px;gap:5px;padding-left:5px}
  .stApp .st-key-mode [role="radiogroup"] label {padding:5px 2px}
  .stApp .st-key-mode [role="radiogroup"] label p {font-size:11px}
  .stApp .st-key-mode [role="radiogroup"] label span[role="img"],.spec-size {display:none!important}
  .hero {height:82px}
  .title {top:50%;left:3%}
  .title>div {font-size:10px}
  .stApp .title h1 {font-size:24px;max-width:70vw}
  .eye-logo {width:35px}
  .eye-mark {width:96vw;top:24px;opacity:.32}
  .stApp .st-key-models {width:100%;max-width:435px;display:grid;grid-template-columns:repeat(3,1fr)}
  .stApp .st-key-models button {width:100%;padding:5px 2px}
  .stApp .st-key-models button p {flex-direction:column;gap:3px;align-items:center;text-align:center}
  .st-key-models button [data-testid="stIconMaterial"] {display:none}
  .st-key-models button strong {font-size:12px}
  .st-key-models button em {font-size:10px;gap:3px}
  .st-key-dashboard {padding:8px;margin:0}
  .stApp .st-key-analysis,.indicators {grid-template-columns:minmax(0,1fr)}
  .counts,.gallery {grid-template-columns:repeat(2,minmax(0,1fr))}
  .kpi .big {margin-top:9px}
  .ticks {height:17px;margin-top:10px}
  .steps {gap:18px 9px}
  .steps.enlarged {grid-template-columns:repeat(2,minmax(0,1fr));gap:12px 8px}
  .enlarged .caption,.enlarged .verdict {font-size:11px}
  .st-key-panel .stRadio label p {font-size:12px}
}
@media(max-width:380px) {
  .stApp .st-key-lab_sliders {grid-template-columns:minmax(0,1fr)}
}
</style>
"""


if __name__ == "__main__":
    run_app()
