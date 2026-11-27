"""Thu thập ảnh mẫu (public domain hoặc CC0) từ scikit-image vào data/raw_data.

Chạy:  python -m data.scripts.data_collection
Cần cài scikit-image (pip install scikit-image). Có thể tự thêm ảnh của bạn vào data/raw_data/.
"""

from data.scripts.data_processing import save_image
from model.config import RAW_DIR, SAMPLE_IMAGES


def collect_samples(force: bool = False) -> list:
    try:
        from skimage import data as skdata
    except ImportError:
        print("Chưa cài scikit-image. Hãy chạy `pip install scikit-image` hoặc tự bỏ ảnh vào data/raw_data/.")
        return []

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    saved = []
    for name, description in SAMPLE_IMAGES.items():
        path = RAW_DIR / f"{name}.png"
        if path.exists() and not force:
            print(f"Đã có: {path.name}")
            continue
        save_image(getattr(skdata, name)(), path)
        print(f"Đã lưu: {path.name} ({description})")
        saved.append(path)
    return saved


if __name__ == "__main__":
    collect_samples()
