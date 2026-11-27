"""Xử lý ảnh đầu vào: đọc ảnh bằng Pillow, thu nhỏ, trải phẳng thành mảng điểm ảnh (bước 1 và 2 của đề)."""

import io
from pathlib import Path

import numpy as np
from PIL import Image

from model.config import IMAGE_EXTENSIONS, RAW_DIR


def list_images(directory: Path = RAW_DIR) -> list:
    """Danh sách file ảnh trong thư mục, sắp theo tên."""
    return sorted(p for p in Path(directory).glob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)


def _to_rgb_array(img: Image.Image) -> np.ndarray:
    if img.mode in ("RGBA", "LA", "P"):  # ảnh trong suốt: ghép lên nền trắng thay vì để nền đen
        img = img.convert("RGBA")
        background = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(background, img)
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def load_image(path) -> np.ndarray:
    """Đọc ảnh từ đường dẫn thành mảng RGB uint8 có dạng (H, W, 3)."""
    with Image.open(path) as img:
        return _to_rgb_array(img)


def load_image_bytes(data: bytes) -> np.ndarray:
    """Đọc ảnh từ dữ liệu bytes (dùng cho ảnh người dùng tải lên ở ứng dụng demo)."""
    with Image.open(io.BytesIO(data)) as img:
        return _to_rgb_array(img)


def resize_image(rgb: np.ndarray, max_side: int) -> np.ndarray:
    """Thu nhỏ ảnh sao cho cạnh dài nhất bằng max_side, giữ tỉ lệ. max_side = 0 hoặc ảnh đã nhỏ hơn thì giữ nguyên."""
    h, w = rgb.shape[:2]
    if max_side <= 0 or max(h, w) <= max_side:
        return rgb
    scale = max_side / max(h, w)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return np.asarray(Image.fromarray(rgb).resize(size, Image.LANCZOS), dtype=np.uint8)


def flatten_image(rgb: np.ndarray) -> np.ndarray:
    """Trải phẳng ảnh (H, W, 3) thành mảng 2 chiều (H*W, 3): mỗi hàng là vector đặc trưng của một điểm ảnh."""
    return rgb.reshape(-1, rgb.shape[-1])


def unflatten_image(flat: np.ndarray, shape: tuple) -> np.ndarray:
    """Đưa mảng (H*W, 3) về lại kích thước ảnh (H, W, 3)."""
    return flat.reshape(shape)


def save_image(rgb: np.ndarray, path) -> None:
    Image.fromarray(rgb).save(path)
