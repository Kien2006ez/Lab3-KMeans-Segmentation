# Lab 3: Phân vùng ảnh bằng K-Means

Phân vùng một ảnh thành K cụm màu bằng thuật toán K-Means **tự cài đặt bằng NumPy**, có đủ các bước của đề: đọc ảnh, đổi không gian màu (RGB, HSV, LAB), thu nhỏ, trải phẳng, K-Means, tô lại màu tâm cụm và hiển thị ảnh gốc cạnh ảnh phân vùng.

- **Đầu vào**: một ảnh màu và các tham số (quan trọng nhất là số cụm K).
- **Đầu ra**: ảnh phân vùng chỉ có K màu, bảng màu, các chỉ số đánh giá và mô hình (tâm cụm).

## Cách chạy

```powershell
pip install -r requirements.txt
python -m model.script.training      # chạy K-Means cho các ảnh và nhiều giá trị K, lưu mô hình, ghi log, đánh giá
python -m model.script.tuning        # (tuỳ chọn) chọn K, so sánh khởi tạo và không gian màu, kiểm chứng
streamlit run demo/app.py            # ứng dụng web: chọn ảnh, chỉnh tham số, xem kết quả
```

Chạy các lệnh từ thư mục gốc của dự án. Ví dụ chạy một cấu hình riêng:

```powershell
python -m model.script.training --image astronaut --k 4 6 --color-space lab --init kmeans++ --n-init 5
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

Giá trị mặc định đặt trong `SegmentationParams` (`model/config.py`); xem đủ tuỳ chọn bằng `python -m model.script.training --help`.

## Cấu trúc

```
data/raw_data/        ảnh đầu vào (4 ảnh mẫu public domain hoặc CC0)
data/scripts/         đọc ảnh, thu nhỏ, trải phẳng, thống kê ảnh
data/save_model/      bản sao lưu mô hình
model/algorithm/      K-Means, đổi không gian màu, chỉ số đánh giá, quy trình phân vùng
model/script/         huấn luyện, đánh giá, thí nghiệm mở rộng, vẽ hình
model/save_models/    mô hình đã chạy (.npz)
reports/              data.html, eval-result/ (kèm training_log.md), demo/
evaluation/           summary.md, extra_experiments.md
demo/app.py           ứng dụng web Streamlit
docs/                 thiết kế bài lab, giải thích thuật toán
```

## Tài liệu

- `docs/lab-design.md`: đặt vấn đề, mục tiêu, dữ liệu, quy trình, cấu trúc thư mục, tham số, hạn chế.
- `docs/algorithm.md`: công thức và cách hoạt động của K-Means, đổi không gian màu và các chỉ số.

## Kết quả

Xem `evaluation/summary.md` (chỉ số từng ảnh và từng K), `evaluation/extra_experiments.md` (thí nghiệm mở rộng), hình trong `reports/eval-result/` và báo cáo `reports/data.html`. Các file này được sinh lại mỗi lần chạy.

Ghi chú: K-Means chỉ gom theo màu (không dùng vị trí điểm ảnh) và kết quả phụ thuộc vào cách khởi tạo; xem mục "Hạn chế" trong `docs/lab-design.md`.
