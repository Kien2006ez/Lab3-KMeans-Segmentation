"""Chạy thử dữ liệu: đọc ảnh, thu nhỏ, trải phẳng và xem vector đặc trưng của vài điểm ảnh trong 3 không gian màu.

Chạy:  python -m data.scripts.demol
"""

import numpy as np

from data.scripts.data_processing import flatten_image, list_images, load_image, resize_image
from model.algorithm.color_spaces import to_features
from model.config import COLOR_SPACES, SegmentationParams


def main() -> None:
    images = list_images()
    if not images:
        print("Chưa có ảnh trong data/raw_data/. Chạy `python -m data.scripts.data_collection`.")
        return
    rgb = load_image(images[0])
    small = resize_image(rgb, SegmentationParams().resize_max_side)
    flat = flatten_image(small)
    print(f"Ảnh {images[0].name}: gốc {rgb.shape} -> thu nhỏ {small.shape} -> trải phẳng {flat.shape}")
    print("5 điểm ảnh đầu tiên:")
    np.set_printoptions(precision=3, suppress=True)
    for space in COLOR_SPACES:
        print(f"  {space.upper()}:\n{to_features(small, space)[:5]}")


if __name__ == "__main__":
    main()
