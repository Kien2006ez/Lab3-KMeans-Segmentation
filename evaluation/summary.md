# Tóm tắt đánh giá K-Means

Số liệu sinh ra bởi `python -m model.script.eval` từ `reports/eval-result/metrics.csv`.

- **Inertia**: tổng bình phương khoảng cách tới tâm cụm, càng nhỏ càng gọn. Chỉ so sánh trong cùng một không gian màu.
- **Silhouette**: từ -1 đến 1, càng cao thì các cụm càng tách bạch.
- **Davies-Bouldin**: càng nhỏ càng tốt.
- **PSNR (dB)**: độ giống giữa ảnh phân vùng và ảnh gốc trong RGB, càng cao càng giống.
- **Tỉ lệ nén**: nếu lưu ảnh dưới dạng bảng K màu và chỉ số cụm của từng điểm ảnh.

## astronaut (RGB, khởi tạo random)

| K | Số vòng | Inertia | Silhouette | Davies-Bouldin | PSNR (dB) | Tỉ lệ nén |
|---|---|---|---|---|---|---|
| 2 | 6 | 3,516.11 | 0.582 | 0.595 | 15.33 | 24.0 |
| 3 | 7 | 1,702.79 | 0.570 | 0.638 | 18.48 | 12.0 |
| 4 | 15 | 1,224.05 | 0.557 | 0.773 | 19.91 | 12.0 |
| 5 | 42 | 873.90 | 0.541 | 0.670 | 21.38 | 8.0 |
| 8 | 65 | 479.93 | 0.520 | 0.743 | 23.98 | 8.0 |
| 10 | 66 | 357.62 | 0.503 | 0.735 | 25.26 | 6.0 |
| 16 | 63 | 214.86 | 0.508 | 0.800 | 27.47 | 6.0 |

Silhouette cao nhất tại K = 2 (0.582).

## chelsea (RGB, khởi tạo random)

| K | Số vòng | Inertia | Silhouette | Davies-Bouldin | PSNR (dB) | Tỉ lệ nén |
|---|---|---|---|---|---|---|
| 2 | 10 | 595.09 | 0.492 | 0.733 | 21.27 | 24.0 |
| 3 | 23 | 350.50 | 0.448 | 0.724 | 23.57 | 12.0 |
| 4 | 22 | 241.26 | 0.427 | 0.733 | 25.19 | 12.0 |
| 5 | 25 | 185.35 | 0.392 | 0.769 | 26.34 | 8.0 |
| 8 | 27 | 117.53 | 0.339 | 0.859 | 28.31 | 8.0 |
| 10 | 36 | 96.43 | 0.335 | 0.884 | 29.17 | 6.0 |
| 16 | 87 | 61.37 | 0.330 | 0.860 | 31.13 | 6.0 |

Silhouette cao nhất tại K = 2 (0.492).

## coffee (RGB, khởi tạo random)

| K | Số vòng | Inertia | Silhouette | Davies-Bouldin | PSNR (dB) | Tỉ lệ nén |
|---|---|---|---|---|---|---|
| 2 | 9 | 1,830.11 | 0.471 | 0.772 | 16.40 | 24.0 |
| 3 | 5 | 888.53 | 0.547 | 0.599 | 19.53 | 12.0 |
| 4 | 11 | 467.00 | 0.535 | 0.590 | 22.33 | 12.0 |
| 5 | 13 | 345.64 | 0.485 | 0.639 | 23.63 | 8.0 |
| 8 | 18 | 175.44 | 0.470 | 0.681 | 26.58 | 8.0 |
| 10 | 25 | 135.29 | 0.470 | 0.665 | 27.71 | 6.0 |
| 16 | 43 | 81.49 | 0.399 | 0.791 | 29.90 | 6.0 |

Silhouette cao nhất tại K = 3 (0.547).

## rocket (RGB, khởi tạo random)

| K | Số vòng | Inertia | Silhouette | Davies-Bouldin | PSNR (dB) | Tỉ lệ nén |
|---|---|---|---|---|---|---|
| 2 | 10 | 597.63 | 0.523 | 0.816 | 21.25 | 24.0 |
| 3 | 21 | 342.58 | 0.498 | 0.708 | 23.67 | 12.0 |
| 4 | 22 | 248.99 | 0.411 | 0.764 | 25.06 | 12.0 |
| 5 | 36 | 205.88 | 0.424 | 0.804 | 25.88 | 8.0 |
| 8 | 22 | 114.89 | 0.394 | 0.760 | 28.41 | 8.0 |
| 10 | 33 | 89.50 | 0.392 | 0.749 | 29.50 | 6.0 |
| 16 | 100 | 56.46 | 0.397 | 0.801 | 31.50 | 6.0 |

Silhouette cao nhất tại K = 2 (0.523).
