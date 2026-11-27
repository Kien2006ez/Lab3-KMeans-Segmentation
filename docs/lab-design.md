# Thiết kế bài Lab 3: Phân vùng ảnh bằng K-Means

## Đặt vấn đề

Phân vùng ảnh (image segmentation) là chia một ảnh thành các vùng có đặc điểm giống nhau, ví dụ cùng màu. K-Means là cách đơn giản nhất để làm việc này: coi mỗi điểm ảnh là một điểm trong không gian màu, gom các điểm ảnh gần nhau về màu thành K cụm, rồi tô mỗi điểm ảnh bằng màu trung bình của cụm. Bài Lab 3 yêu cầu tự cài đặt quy trình này, từ đọc ảnh đến hiển thị ảnh gốc và ảnh phân vùng cạnh nhau.

## Mục tiêu

1. Đọc ảnh, đổi không gian màu (RGB, HSV, LAB), thu nhỏ và trải phẳng thành mảng điểm ảnh.
2. Tự cài đặt K-Means bằng NumPy: khởi tạo tâm, gán điểm vào tâm gần nhất theo khoảng cách Euclid, cập nhật tâm, lặp tới khi hội tụ.
3. Thay mỗi điểm ảnh bằng màu của tâm cụm và đưa ảnh về kích thước ban đầu.
4. Hiển thị ảnh gốc và ảnh phân vùng cạnh nhau; đánh giá bằng inertia, silhouette, Davies-Bouldin, PSNR.
5. Cho phép chỉnh mọi tham số của thuật toán và thử nhiều giá trị K, không gian màu, cách khởi tạo.
6. Làm ứng dụng web để thử với ảnh bất kỳ.

## Đầu vào / Đầu ra

- **Đầu vào**: một ảnh màu (png, jpg, jpeg, bmp, webp) và các tham số, quan trọng nhất là số cụm K.
- **Đầu ra**: ảnh phân vùng cùng kích thước ảnh gốc chỉ gồm K màu, bảng màu kèm tỉ lệ điểm ảnh của từng cụm, các chỉ số đánh giá và mô hình (tâm cụm) lưu dạng `.npz`.

## Dữ liệu

Đề cho phép dùng ảnh bất kỳ. Bài dùng 4 ảnh mẫu lấy từ `scikit-image`, đều không có hạn chế bản quyền theo mô tả của thư viện:

| Ảnh | Nội dung | Giấy phép theo mô tả của scikit-image |
|---|---|---|
| `astronaut.png` | Chân dung (NASA, public domain) | public domain (NASA) |
| `coffee.png` | Tĩnh vật (CC0, Rachel Michetti) | CC0 (Rachel Michetti) |
| `chelsea.png` | Chân dung mèo (CC0, Stefan van der Walt) | CC0 (Stefan van der Walt) |
| `rocket.png` | Phong cảnh bầu trời, tên lửa phóng (SpaceX, public domain) | public domain (SpaceX) |

Ảnh nằm trong `data/raw_data/`; chạy `python -m data.scripts.data_collection` để tạo lại (cần `scikit-image`). Muốn dùng ảnh riêng thì bỏ vào `data/raw_data/` hoặc tải lên trong ứng dụng demo. Kích thước và số màu của từng ảnh xem bằng `python -m data.scripts.eva`.

## Quy trình

| Bước của đề | File thực hiện |
|---|---|
| 1. Đọc ảnh (Pillow), đổi không gian màu | `data/scripts/data_processing.py`, `model/algorithm/color_spaces.py` |
| 2. Thu nhỏ, trải phẳng thành mảng điểm ảnh | `data/scripts/data_processing.py`, `model/script/data_preparation.py` |
| 3. K-Means | `model/algorithm/kmeans.py` |
| 4. Tô lại màu tâm cụm, đưa về kích thước ảnh | `model/algorithm/segmentation.py` |
| 5. Hiển thị ảnh gốc và ảnh phân vùng cạnh nhau | `model/script/plotting.py`, `demo/app.py` |
| Chạy hàng loạt, lưu mô hình, ghi log | `model/script/training.py` |
| Đánh giá, báo cáo | `model/script/eval.py` |
| Thí nghiệm mở rộng | `model/script/tuning.py` |

## Cấu trúc thư mục

```
BT Lab 3/
├── docs/
│   ├── lab-design.md             # Tài liệu thiết kế bài Lab (file này)
│   └── algorithm.md              # Giải thích thuật toán và công thức
├── data/
│   ├── raw_data/                 # Ảnh đầu vào (astronaut, coffee, chelsea, rocket)
│   ├── scripts/                  # Các script thu thập và xử lý dữ liệu
│   │   ├── data_collection.py    # Tạo ảnh mẫu từ scikit-image
│   │   ├── data_processing.py    # Đọc ảnh, thu nhỏ, trải phẳng
│   │   ├── eva.py                # Thống kê ảnh (kích thước, số màu)
│   │   └── demol.py              # Xem vector đặc trưng của vài điểm ảnh
│   └── save_model/               # Bản sao lưu mô hình
├── model/
│   ├── config.py                 # Đường dẫn và toàn bộ tham số (SegmentationParams)
│   ├── algorithm/                # Các thuật toán cốt lõi (tự cài đặt)
│   │   ├── kmeans.py             # K-Means
│   │   ├── color_spaces.py       # Đổi RGB, HSV, LAB
│   │   ├── metrics.py            # Inertia, silhouette, Davies-Bouldin, PSNR
│   │   └── segmentation.py       # Quy trình phân vùng ảnh hoàn chỉnh
│   ├── script/                   # Các script điều khiển
│   │   ├── data_preparation.py   # Chuẩn bị ma trận đặc trưng
│   │   ├── training.py           # Chạy K-Means, lưu mô hình, ghi log
│   │   ├── eval.py               # Đánh giá, vẽ hình, xuất báo cáo
│   │   ├── tuning.py             # Thí nghiệm mở rộng
│   │   ├── plotting.py           # Vẽ hình
│   │   └── demol.py              # Chạy thử nhanh
│   └── save_models/              # Mô hình đã chạy (.npz)
├── reports/
│   ├── data.html                 # Báo cáo ảnh và kết quả
│   ├── eval-result/              # metrics.csv, hình so sánh, training_log.md
│   └── demo/                     # Kết quả chạy demo
├── evaluation/                   # summary.md, extra_experiments.md
├── demo/
│   └── app.py                    # Ứng dụng web (Streamlit)
├── readme.md                     # Hướng dẫn tổng quan
├── requirements.txt              # Danh sách thư viện
└── todo.md                       # Danh sách việc đã làm
```

Ngoài cấu trúc của các lab trước, bài này thêm `model/config.py`, `model/script/plotting.py`, `model/script/tuning.py`, `requirements.txt` và các file `__init__.py` (để chạy được `python -m ...`).

## Chạy

```
pip install -r requirements.txt
python -m model.script.training      # chạy K-Means, lưu mô hình, ghi log, đánh giá
python -m model.script.tuning        # (tuỳ chọn) thí nghiệm mở rộng
streamlit run demo/app.py            # mở ứng dụng web
```

## Tham số

| Tham số | Mặc định | Giá trị hợp lệ | Ý nghĩa | Dòng lệnh |
|---|---|---|---|---|
| `k` | `5` | 1 trở lên (app: 2 đến 20) | Số cụm K, cũng là số màu của ảnh sau phân vùng. | `--k 3 5 8` |
| `color_space` | `rgb` | rgb, hsv, lab | Không gian màu dùng làm vector đặc trưng của điểm ảnh (rgb, hsv, lab). | `--color-space lab` |
| `init` | `random` | random, kmeans++ | Cách khởi tạo tâm: random hoặc kmeans++. | `--init kmeans++` |
| `max_iter` | `100` | 1 trở lên | Số vòng lặp tối đa (gán cụm rồi cập nhật tâm) cho mỗi lần chạy. | `--max-iter 200` |
| `tol` | `0.0001` | 0 trở lên (app: 1e-6 đến 1e-2) | Ngưỡng hội tụ tương đối: dừng khi tổng bình phương dịch chuyển của các tâm nhỏ hơn tol nhân phương sai trung bình của dữ liệu. | `--tol 1e-5` |
| `n_init` | `3` | 1 trở lên | Số lần chạy lại với khởi tạo khác nhau; giữ lần có inertia nhỏ nhất. | `--n-init 5` |
| `resize_max_side` | `200` | 0 trở lên (0 = giữ nguyên) | Thu nhỏ ảnh sao cho cạnh dài nhất bằng giá trị này để chạy nhanh hơn; 0 là giữ nguyên. | `--resize 300` |
| `random_state` | `42` | số nguyên | Hạt giống ngẫu nhiên. | `--seed 0` |
| `apply_full_res` | `True` | True, False | Sau khi học tâm trên ảnh thu nhỏ, tô lại ảnh gốc độ phân giải đầy đủ. | `--no-full-res` |
| `chunk_size` | `50000` | 1 trở lên | Số điểm ảnh xử lý mỗi lượt khi tính khoảng cách. | `--chunk-size 20000` |

Giá trị mặc định đặt trong `SegmentationParams` (`model/config.py`). Có thể ghi đè bằng dòng lệnh của `training.py` (xem `--help`) hoặc ở thanh bên của ứng dụng demo.

## Hạn chế

- Phải chọn K trước; khuỷu tay và silhouette thường cho K khác nhau (silhouette hay nghiêng về K nhỏ).
- K-Means chỉ tìm được cực tiểu cục bộ nên kết quả phụ thuộc khởi tạo; `n_init` lớn hơn giúp giảm rủi ro.
- Chỉ dùng màu, không dùng vị trí điểm ảnh, nên một cụm có thể gồm các vùng rời nhau trên ảnh.
- Trong HSV, hue là góc vòng tròn (đỏ nằm ở cả hai đầu thang) nhưng K-Means coi như số thực, nên có thể tách sai các màu đỏ.
- Inertia chỉ so sánh được khi cùng không gian màu và cùng kích thước thu nhỏ.
- Số vòng lặp tối đa quá nhỏ với K lớn có thể khiến thuật toán chưa hội tụ; log sẽ ghi rõ.
