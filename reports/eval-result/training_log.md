# Log huấn luyện K-Means

- Bắt đầu: 2026-11-27 02:40:29
- Thời gian chạy: 25 giây
- Trạng thái: Thành công

## Tham số của lần chạy

| Tham số | Giá trị | Ý nghĩa |
|---|---|---|
| `k` | 2, 3, 4, 5, 8, 10, 16 | Số cụm K, cũng là số màu của ảnh sau phân vùng. |
| `color_space` | rgb | Không gian màu dùng làm vector đặc trưng của điểm ảnh (rgb, hsv, lab). |
| `init` | random | Cách khởi tạo tâm: random hoặc kmeans++. |
| `max_iter` | 100 | Số vòng lặp tối đa (gán cụm rồi cập nhật tâm) cho mỗi lần chạy. |
| `tol` | 0.0001 | Ngưỡng hội tụ tương đối: dừng khi tổng bình phương dịch chuyển của các tâm nhỏ hơn tol nhân phương sai trung bình của dữ liệu. |
| `n_init` | 3 | Số lần chạy lại với khởi tạo khác nhau; giữ lần có inertia nhỏ nhất. |
| `resize_max_side` | 200 | Thu nhỏ ảnh sao cho cạnh dài nhất bằng giá trị này để chạy nhanh hơn; 0 là giữ nguyên. |
| `random_state` | 42 | Hạt giống ngẫu nhiên. |
| `apply_full_res` | True | Sau khi học tâm trên ảnh thu nhỏ, tô lại ảnh gốc độ phân giải đầy đủ. |
| `chunk_size` | 50000 | Số điểm ảnh xử lý mỗi lượt khi tính khoảng cách. |

## Nội dung

```
Ảnh: ['astronaut.png', 'chelsea.png', 'coffee.png', 'rocket.png'] | K: [2, 3, 4, 5, 8, 10, 16]
Tham số: {'color_space': 'rgb', 'init': 'random', 'max_iter': 100, 'tol': 0.0001, 'n_init': 3, 'resize_max_side': 200, 'random_state': 42, 'apply_full_res': True, 'chunk_size': 50000}

[astronaut.png] kích thước 512x512
  K=2     6 vòng, hội tụ, inertia=3516.11, silhouette=0.582, PSNR=15.33 dB, 0.09s -> astronaut_rgb_random_k2.npz
  K=3     7 vòng, hội tụ, inertia=1702.79, silhouette=0.570, PSNR=18.48 dB, 0.15s -> astronaut_rgb_random_k3.npz
  K=4    15 vòng, hội tụ, inertia=1224.05, silhouette=0.557, PSNR=19.91 dB, 0.33s -> astronaut_rgb_random_k4.npz
  K=5    42 vòng, hội tụ, inertia=873.90, silhouette=0.541, PSNR=21.38 dB, 0.50s -> astronaut_rgb_random_k5.npz
  K=8    65 vòng, hội tụ, inertia=479.93, silhouette=0.520, PSNR=23.98 dB, 0.90s -> astronaut_rgb_random_k8.npz
  K=10   66 vòng, hội tụ, inertia=357.63, silhouette=0.503, PSNR=25.26 dB, 0.87s -> astronaut_rgb_random_k10.npz
  K=16   63 vòng, hội tụ, inertia=214.86, silhouette=0.508, PSNR=27.47 dB, 1.36s -> astronaut_rgb_random_k16.npz

[chelsea.png] kích thước 451x300
  K=2    10 vòng, hội tụ, inertia=595.09, silhouette=0.492, PSNR=21.27 dB, 0.08s -> chelsea_rgb_random_k2.npz
  K=3    23 vòng, hội tụ, inertia=350.50, silhouette=0.448, PSNR=23.57 dB, 0.17s -> chelsea_rgb_random_k3.npz
  K=4    22 vòng, hội tụ, inertia=241.26, silhouette=0.427, PSNR=25.19 dB, 0.20s -> chelsea_rgb_random_k4.npz
  K=5    25 vòng, hội tụ, inertia=185.35, silhouette=0.392, PSNR=26.34 dB, 0.27s -> chelsea_rgb_random_k5.npz
  K=8    27 vòng, hội tụ, inertia=117.53, silhouette=0.339, PSNR=28.31 dB, 0.48s -> chelsea_rgb_random_k8.npz
  K=10   36 vòng, hội tụ, inertia=96.43, silhouette=0.334, PSNR=29.17 dB, 0.43s -> chelsea_rgb_random_k10.npz
  K=16   87 vòng, hội tụ, inertia=61.37, silhouette=0.330, PSNR=31.13 dB, 1.16s -> chelsea_rgb_random_k16.npz

[coffee.png] kích thước 600x400
  K=2     9 vòng, hội tụ, inertia=1830.11, silhouette=0.471, PSNR=16.40 dB, 0.09s -> coffee_rgb_random_k2.npz
  K=3     5 vòng, hội tụ, inertia=888.53, silhouette=0.547, PSNR=19.53 dB, 0.12s -> coffee_rgb_random_k3.npz
  K=4    11 vòng, hội tụ, inertia=467.00, silhouette=0.535, PSNR=22.33 dB, 0.12s -> coffee_rgb_random_k4.npz
  K=5    13 vòng, hội tụ, inertia=345.64, silhouette=0.485, PSNR=23.63 dB, 0.27s -> coffee_rgb_random_k5.npz
  K=8    18 vòng, hội tụ, inertia=175.44, silhouette=0.471, PSNR=26.58 dB, 0.32s -> coffee_rgb_random_k8.npz
  K=10   25 vòng, hội tụ, inertia=135.29, silhouette=0.470, PSNR=27.71 dB, 0.31s -> coffee_rgb_random_k10.npz
  K=16   43 vòng, hội tụ, inertia=81.49, silhouette=0.399, PSNR=29.90 dB, 0.95s -> coffee_rgb_random_k16.npz

[rocket.png] kích thước 640x427
  K=2    10 vòng, hội tụ, inertia=597.63, silhouette=0.523, PSNR=21.25 dB, 0.09s -> rocket_rgb_random_k2.npz
  K=3    21 vòng, hội tụ, inertia=342.58, silhouette=0.498, PSNR=23.67 dB, 0.17s -> rocket_rgb_random_k3.npz
  K=4    22 vòng, hội tụ, inertia=248.99, silhouette=0.411, PSNR=25.06 dB, 0.23s -> rocket_rgb_random_k4.npz
  K=5    36 vòng, hội tụ, inertia=205.88, silhouette=0.424, PSNR=25.88 dB, 0.40s -> rocket_rgb_random_k5.npz
  K=8    22 vòng, hội tụ, inertia=114.88, silhouette=0.394, PSNR=28.41 dB, 0.48s -> rocket_rgb_random_k8.npz
  K=10   33 vòng, hội tụ, inertia=89.50, silhouette=0.392, PSNR=29.50 dB, 0.58s -> rocket_rgb_random_k10.npz
  K=16  100 vòng, CHƯA hội tụ, inertia=56.46, silhouette=0.397, PSNR=31.50 dB, 1.29s -> rocket_rgb_random_k16.npz

Đã lưu mô hình vào /home/claude/lab3/model/save_models (bản sao: /home/claude/lab3/data/save_model) và ảnh phân vùng vào /home/claude/lab3/reports/eval-result/segmented

Đã đánh giá 28 mô hình. Kết quả: /home/claude/lab3/reports/eval-result/metrics.csv, /home/claude/lab3/evaluation/summary.md, /home/claude/lab3/reports/data.html
    image color_space   init  k  n_iter  inertia  silhouette  psnr_db  compression_ratio
astronaut         rgb random  2       6 3516.113      0.5817    15.33              23.97
astronaut         rgb random  3       7 1702.792      0.5698    18.48              11.99
astronaut         rgb random  4      15 1224.054      0.5568    19.91              11.99
astronaut         rgb random  5      42  873.899      0.5406    21.38               7.99
astronaut         rgb random  8      65  479.932      0.5199    23.98               7.99
astronaut         rgb random 10      66  357.625      0.5031    25.26               5.99
astronaut         rgb random 16      63  214.864      0.5078    27.47               5.99
  chelsea         rgb random  2      10  595.090      0.4923    21.27              23.96
  chelsea         rgb random  3      23  350.502      0.4479    23.57              11.98
  chelsea         rgb random  4      22  241.261      0.4271    25.19              11.98
  chelsea         rgb random  5      25  185.355      0.3922    26.34               7.99
  chelsea         rgb random  8      27  117.527      0.3394    28.31               7.98
  chelsea         rgb random 10      36   96.431      0.3345    29.17               5.99
  chelsea         rgb random 16      87   61.367      0.3301    31.13               5.98
   coffee         rgb random  2       9 1830.110      0.4710    16.40              23.96
   coffee         rgb random  3       5  888.534      0.5468    19.53              11.98
   coffee         rgb random  4      11  467.000      0.5352    22.33              11.98
   coffee         rgb random  5      13  345.637      0.4851    23.63               7.99
   coffee         rgb random  8      18  175.444      0.4705    26.58               7.98
   coffee         rgb random 10      25  135.292      0.4700    27.71               5.99
   coffee         rgb random 16      43   81.487      0.3990    29.90               5.98
   rocket         rgb random  2      10  597.627      0.5233    21.25              23.96
   rocket         rgb random  3      21  342.581      0.4980    23.67              11.98
   rocket         rgb random  4      22  248.994      0.4107    25.06              11.98
   rocket         rgb random  5      36  205.880      0.4244    25.88               7.99
   rocket         rgb random  8      22  114.885      0.3939    28.41               7.98
   rocket         rgb random 10      33   89.503      0.3916    29.50               5.99
   rocket         rgb random 16     100   56.461      0.3971    31.50               5.98
```
