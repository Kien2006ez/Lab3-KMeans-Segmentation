"""Thống kê các ảnh trong data/raw_data: kích thước, số màu, màu trung bình.

Chạy:  python -m data.scripts.eva
"""

import numpy as np
import pandas as pd

from data.scripts.data_processing import list_images, load_image
from model.config import SAMPLE_IMAGES


def image_summary() -> pd.DataFrame:
    rows = []
    for path in list_images():
        rgb = load_image(path)
        flat = rgb.reshape(-1, 3)
        rows.append({
            "image": path.stem, "width": rgb.shape[1], "height": rgb.shape[0], "pixels": flat.shape[0],
            "unique_colors": len(np.unique(flat, axis=0)),
            "mean_rgb": tuple(int(v) for v in flat.mean(axis=0).round()),
            "description": SAMPLE_IMAGES.get(path.stem, "Ảnh người dùng"),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = image_summary()
    print(df.to_string(index=False) if len(df) else "Chưa có ảnh trong data/raw_data/")
