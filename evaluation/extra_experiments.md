# Thí nghiệm mở rộng

Sinh ra bởi `python -m model.script.tuning`.

## 1. Chọn K (elbow và silhouette, K = 2..12, RGB)

| image | elbow_k | best_silhouette_k | best_silhouette |
|---|---|---|---|
| astronaut | 5 | 2 | 0.5817 |
| chelsea | 5 | 2 | 0.4923 |
| coffee | 4 | 3 | 0.5468 |
| rocket | 4 | 2 | 0.5233 |

Hình `k_search_<ảnh>.png` trong `reports/eval-result/`.

## 2. Khởi tạo tâm: random và kmeans++ (K = 5, 10 hạt giống, n_init = 1)

| image | init | k | so_hat_giong | inertia_mean | inertia_std | inertia_min | iter_mean | seconds_mean |
|---|---|---|---|---|---|---|---|---|
| astronaut | random | 5 | 10 | 1456.69 | 0.96 | 1454.55 | 23.1 | 0.202 |
| astronaut | kmeans++ | 5 | 10 | 1456.48 | 0.61 | 1455.76 | 23.8 | 0.225 |
| rocket | random | 5 | 10 | 616.17 | 3.3 | 612.2 | 20.6 | 0.189 |
| rocket | kmeans++ | 5 | 10 | 635.2 | 58.14 | 600.16 | 16.5 | 0.172 |

Kết quả phụ thuộc từng ảnh (xem inertia_std, inertia_min và iter_mean), không có cách khởi tạo nào luôn tốt hơn trên cả hai ảnh. Một lần chạy đơn lẻ có thể rơi vào cực tiểu cục bộ kém, nên dùng n_init > 1 để giảm rủi ro.

## 3. Không gian màu (K = 5)

| image | color_space | k | psnr_rgb_db | silhouette_own_space | n_iter |
|---|---|---|---|---|---|
| astronaut | rgb | 5 | 21.31 | 0.5406 | 42 |
| astronaut | hsv | 5 | 16.0 | 0.5962 | 17 |
| astronaut | lab | 5 | 19.98 | 0.5986 | 34 |
| chelsea | rgb | 5 | 26.27 | 0.3922 | 25 |
| chelsea | hsv | 5 | 22.56 | 0.3414 | 19 |
| chelsea | lab | 5 | 24.6 | 0.3443 | 26 |
| coffee | rgb | 5 | 23.55 | 0.4851 | 13 |
| coffee | hsv | 5 | 22.01 | 0.4697 | 13 |
| coffee | lab | 5 | 22.06 | 0.4826 | 22 |
| rocket | rgb | 5 | 25.15 | 0.4244 | 36 |
| rocket | hsv | 5 | 22.23 | 0.4258 | 18 |
| rocket | lab | 5 | 24.27 | 0.4246 | 17 |

PSNR đo trong RGB nên so sánh được giữa các không gian, nhưng thước đo này thiên về RGB vì K-Means trong RGB đang tối thiểu hoá chính sai số bình phương trong RGB. Silhouette đo trong chính không gian màu đó nên không so sánh được giữa các dòng khác nhau. HSV có hue là góc vòng tròn nhưng K-Means coi như số thực nên dễ gom sai các màu đỏ.

## 4. Kích thước thu nhỏ

| image | resize_max_side | n_pixels_train | fit_seconds | inertia_per_pixel | psnr_full_db |
|---|---|---|---|---|---|
| astronaut | 50 | 2500 | 0.026 | 0.020879 | 21.25 |
| astronaut | 100 | 10000 | 0.092 | 0.02173 | 21.3 |
| astronaut | 200 | 40000 | 0.503 | 0.021847 | 21.31 |
| astronaut | 400 | 160000 | 1.637 | 0.022101 | 21.3 |
| astronaut | gốc | 262144 | 2.619 | 0.022169 | 21.31 |

Học tâm trên ảnh nhỏ rồi tô lại ảnh gốc độ phân giải đầy đủ.

## 5. Số lần chạy lại n_init (K = 8)

| image | n_init | k | inertia | fit_seconds | inertia_cac_lan_chay |
|---|---|---|---|---|---|
| astronaut | 1 | 8 | 479.932 | 0.432 | [479.93] |
| astronaut | 3 | 8 | 479.932 | 0.927 | [479.93, 488.39, 479.93] |
| astronaut | 10 | 8 | 479.931 | 2.099 | [479.93, 488.39, 479.93, 479.93, 479.94, 482.38, 482.31, 488.37, 483.6, 482.4] |

Giữ lần chạy có inertia nhỏ nhất.

## 6. Kiểm chứng với scikit-learn

| image | init | k | inertia_tu_cai_dat | inertia_sklearn | chenh_lech_% |
|---|---|---|---|---|---|
| astronaut | random | 6 | 2222.083 | 2222.52 | -0.02 |
| astronaut | kmeans++ | 6 | 2222.779 | 2221.958 | 0.037 |

Inertia của bản tự cài đặt xấp xỉ bản scikit-learn (cùng bài toán, khác cách khởi tạo ngẫu nhiên), cho thấy cài đặt đúng.

## 7. Kiểm chứng hàm đổi không gian màu với scikit-image

| phep_doi | sai_lech_max_so_voi_skimage | sai_lech_khu_hoi |
|---|---|---|
| RGB -> HSV | 0.0 | 0.0 |
| RGB -> LAB | 0.00483 | 0.0 |

Sai lệch rất nhỏ (do khác nhau ở hằng số làm tròn của ma trận chuyển đổi); chuyển đi rồi chuyển về gần như khớp hoàn toàn.
