"""Chuẩn bị dữ liệu cho K-Means: đọc ảnh, thu nhỏ, đổi không gian màu, trải phẳng thành ma trận đặc trưng."""

from pathlib import Path

from data.scripts.data_processing import flatten_image, list_images, load_image, resize_image
from model.algorithm.color_spaces import to_features
from model.config import RAW_DIR, SegmentationParams


def resolve_image(name_or_path) -> Path:
    """Chấp nhận tên ảnh trong data/raw_data (có hoặc không có đuôi) hoặc đường dẫn đầy đủ."""
    path = Path(name_or_path)
    if path.exists():
        return path
    for candidate in list_images(RAW_DIR):
        if candidate.name == str(name_or_path) or candidate.stem == str(name_or_path):
            return candidate
    raise FileNotFoundError(f"Không tìm thấy ảnh '{name_or_path}' (đã tìm trong {RAW_DIR})")


def prepare_features(path, params: SegmentationParams) -> dict:
    """Trả về ảnh gốc, ảnh thu nhỏ và ma trận đặc trưng (số điểm ảnh, 3) trong không gian màu đã chọn."""
    rgb = load_image(path)
    small = resize_image(rgb, params.resize_max_side)
    return {"original": rgb, "resized": small, "pixels": flatten_image(small),
            "features": to_features(small, params.color_space)}
