"""Đường dẫn và toàn bộ tham số của bài phân vùng ảnh bằng K-Means.

Mọi tham số đều có giá trị mặc định ở `SegmentationParams` và có thể ghi đè từ dòng lệnh
(model/script/training.py) hoặc từ thanh bên của ứng dụng demo (demo/app.py).
"""

from dataclasses import asdict, dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "data" / "raw_data"
BACKUP_MODEL_DIR = PROJECT_ROOT / "data" / "save_model"
MODEL_DIR = PROJECT_ROOT / "model" / "save_models"
REPORT_DIR = PROJECT_ROOT / "reports"
EVAL_RESULT_DIR = REPORT_DIR / "eval-result"
DEMO_RESULT_DIR = REPORT_DIR / "demo"
EVALUATION_DIR = PROJECT_ROOT / "evaluation"

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")
COLOR_SPACES = ("rgb", "hsv", "lab")
INIT_METHODS = ("random", "kmeans++")

# Ảnh mẫu (public domain / CC0), lấy từ scikit-image.data
SAMPLE_IMAGES = {
    "astronaut": "Chân dung (NASA, public domain)",
    "coffee": "Tĩnh vật (CC0, Rachel Michetti)",
    "chelsea": "Chân dung mèo (CC0, Stefan van der Walt)",
    "rocket": "Phong cảnh bầu trời, tên lửa phóng (SpaceX, public domain)",
}

# Các giá trị K dùng khi huấn luyện hàng loạt và khi vẽ đường cong chọn K
DEFAULT_K_LIST = (2, 3, 4, 5, 8, 10, 16)
K_SEARCH_RANGE = tuple(range(2, 13))
SILHOUETTE_SAMPLE_SIZE = 2000


@dataclass(frozen=True)
class SegmentationParams:
    """Tham số của một lần phân vùng ảnh."""

    k: int = 5  # số cụm (số màu sau phân vùng)
    color_space: str = "rgb"  # không gian màu của vector đặc trưng: rgb | hsv | lab
    init: str = "random"  # khởi tạo tâm: random (chọn K điểm ảnh ngẫu nhiên) | kmeans++
    max_iter: int = 100  # số vòng lặp tối đa mỗi lần chạy
    tol: float = 1e-4  # ngưỡng hội tụ tương đối theo dịch chuyển của các tâm
    n_init: int = 3  # số lần chạy lại với khởi tạo khác nhau, lấy lần có inertia nhỏ nhất
    resize_max_side: int = 200  # cạnh dài nhất sau khi thu nhỏ (pixel); 0 = không thu nhỏ
    random_state: int = 42  # hạt giống ngẫu nhiên để kết quả lặp lại được
    apply_full_res: bool = True  # tô lại ảnh gốc độ phân giải đầy đủ bằng các tâm đã học
    chunk_size: int = 50_000  # số điểm ảnh xử lý mỗi lượt khi tính khoảng cách (tiết kiệm bộ nhớ)

    def validate(self) -> None:
        if self.k < 1:
            raise ValueError("k phải >= 1")
        if self.color_space not in COLOR_SPACES:
            raise ValueError(f"color_space phải thuộc {COLOR_SPACES}")
        if self.init not in INIT_METHODS:
            raise ValueError(f"init phải thuộc {INIT_METHODS}")
        if self.max_iter < 1 or self.n_init < 1:
            raise ValueError("max_iter và n_init phải >= 1")
        if self.tol < 0 or self.resize_max_side < 0 or self.chunk_size < 1:
            raise ValueError("tol, resize_max_side phải >= 0 và chunk_size >= 1")

    def to_dict(self) -> dict:
        return asdict(self)

    def replace(self, **changes) -> "SegmentationParams":
        return SegmentationParams(**{**asdict(self), **changes})


PARAMETER_HELP = {
    "k": "Số cụm K, cũng là số màu của ảnh sau phân vùng.",
    "color_space": "Không gian màu dùng làm vector đặc trưng của điểm ảnh (rgb, hsv, lab).",
    "init": "Cách khởi tạo tâm: random hoặc kmeans++.",
    "max_iter": "Số vòng lặp tối đa (gán cụm rồi cập nhật tâm) cho mỗi lần chạy.",
    "tol": "Ngưỡng hội tụ tương đối: dừng khi tổng bình phương dịch chuyển của các tâm nhỏ hơn tol nhân phương sai trung bình của dữ liệu.",
    "n_init": "Số lần chạy lại với khởi tạo khác nhau; giữ lần có inertia nhỏ nhất.",
    "resize_max_side": "Thu nhỏ ảnh sao cho cạnh dài nhất bằng giá trị này để chạy nhanh hơn; 0 là giữ nguyên.",
    "random_state": "Hạt giống ngẫu nhiên.",
    "apply_full_res": "Sau khi học tâm trên ảnh thu nhỏ, tô lại ảnh gốc độ phân giải đầy đủ.",
    "chunk_size": "Số điểm ảnh xử lý mỗi lượt khi tính khoảng cách.",
}
