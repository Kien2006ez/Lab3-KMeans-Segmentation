# Giải thích thuật toán

## 1. Tổng quan

Mỗi điểm ảnh là một vector màu 3 chiều. K-Means chia $N$ điểm ảnh thành $K$ cụm sao cho các điểm trong cùng cụm gần nhau về màu, rồi thay mỗi điểm bằng màu trung bình (tâm) của cụm đó. Ảnh kết quả chỉ còn $K$ màu.

K-Means, các hàm đổi không gian màu và các chỉ số đánh giá được **tự cài đặt bằng NumPy**. Pillow chỉ dùng để đọc, thu nhỏ và lưu ảnh; scikit-learn và scikit-image chỉ dùng tuỳ chọn để kiểm chứng.

## 2. Chuẩn bị dữ liệu

1. **Đọc ảnh** bằng Pillow thành mảng RGB $(H, W, 3)$; ảnh trong suốt được ghép lên nền trắng.
2. **Thu nhỏ** sao cho cạnh dài nhất bằng `resize_max_side` (giữ tỉ lệ, nội suy Lanczos) để chạy nhanh hơn.
3. **Đổi không gian màu** (`color_space`):
   - **RGB**: R, G, B chia 255, nằm trong $[0, 1]$.
   - **HSV**: $V = \max(R,G,B)$, $S = (V - \min)/V$, $H$ là góc màu chia 360. Trong HSV, hue là góc vòng tròn nên đỏ nằm ở cả hai đầu thang.
   - **LAB** (CIE L\*a\*b\*, nguồn sáng D65): đổi sRGB sang tuyến tính, sang XYZ, rồi sang $L^*$ (0 đến 100), $a^*$, $b^*$. Khoảng cách Euclid trong LAB gần với cảm nhận khác biệt màu của mắt người hơn RGB.
4. **Trải phẳng** ảnh $(H, W, 3)$ thành ma trận $(H \cdot W, 3)$: mỗi hàng là vector đặc trưng của một điểm ảnh.

Các hàm đổi màu và đổi ngược nằm ở `model/algorithm/color_spaces.py`.

## 3. K-Means (`model/algorithm/kmeans.py`)

**Mục tiêu**: tối thiểu hoá tổng bình phương khoảng cách tới tâm cụm (inertia hay WCSS):

$$J = \sum_{i=1}^{N} \lVert x_i - \mu_{c(i)} \rVert^2$$

**Các bước** (đúng theo đề):

1. **Khởi tạo $K$ tâm** $\mu_1,\dots,\mu_K$.
2. **Gán** mỗi điểm vào tâm gần nhất theo khoảng cách Euclid: $c(i) = \arg\min_j \lVert x_i - \mu_j \rVert^2$.
3. **Cập nhật** mỗi tâm bằng trung bình các điểm được gán: $\mu_j = \dfrac{1}{|C_j|}\sum_{i \in C_j} x_i$.
4. **Lặp** bước 2 và 3 tới khi hội tụ hoặc hết `max_iter`.

Mỗi vòng lặp không làm $J$ tăng, nên thuật toán luôn dừng, nhưng chỉ tới một cực tiểu cục bộ.

### Khởi tạo tâm (`init`)

- **random**: chọn $K$ điểm ảnh ngẫu nhiên, không trùng, làm tâm (đúng mô tả của đề).
- **kmeans++**: chọn tâm đầu tiên ngẫu nhiên; mỗi tâm tiếp theo là một điểm được chọn với xác suất tỉ lệ với $D(x)^2$, trong đó $D(x)$ là khoảng cách tới tâm gần nhất đã chọn. Cách này rải các tâm ban đầu xa nhau hơn.

### Điều kiện hội tụ (`tol`, `max_iter`)

Dừng khi nhãn của mọi điểm không đổi so với vòng trước, hoặc khi

$$\sum_j \lVert \mu_j^{\text{mới}} - \mu_j^{\text{cũ}} \rVert^2 \le \text{tol} \times \operatorname{mean}\big(\operatorname{Var}(X)\big)$$

Ngưỡng nhân với phương sai trung bình của dữ liệu nên `tol` không phụ thuộc thang đo của không gian màu. Nếu hết `max_iter` mà chưa dừng thì mô hình được đánh dấu "chưa hội tụ".

### Các chi tiết cài đặt

- **Cụm rỗng**: nếu một cụm không còn điểm nào, đặt tâm của nó vào điểm đang nằm xa tâm của nó nhất.
- **Chạy lại** (`n_init`): chạy $n_{init}$ lần với các hạt giống khác nhau và giữ lần có inertia nhỏ nhất.
- **Tính khoảng cách theo khối** (`chunk_size`): dùng $\lVert x - c \rVert^2 = \lVert x \rVert^2 - 2\,x \cdot c + \lVert c \rVert^2$ và xử lý theo từng khối điểm ảnh để không phải dựng ma trận khoảng cách khổng lồ. Độ phức tạp mỗi vòng là $O(N K d)$ với $d = 3$.

### Ví dụ nhỏ để tính tay

Chạy `python -m model.algorithm.kmeans`. Dữ liệu 1 chiều $\{0, 1, 2, 8, 9, 10\}$, $K = 2$, tâm ban đầu $0$ và $10$:

- Vòng 1: nhãn $[0,0,0,1,1,1]$, inertia $= (0+1+4) + (4+1+0) = 10$, tâm mới $= (1, 9)$.
- Vòng 2: nhãn không đổi, inertia $= (1+0+1) + (1+0+1) = 4$, tâm vẫn là $(1, 9)$, hội tụ.

## 4. Tạo ảnh phân vùng (`model/algorithm/segmentation.py`)

1. Thay mỗi điểm ảnh bằng màu của tâm cụm được gán (tâm được đổi ngược về RGB nếu học trong HSV hoặc LAB).
2. Đưa mảng về kích thước ảnh $(h, w, 3)$.
3. Nếu `apply_full_res` bật, dùng các tâm đã học trên ảnh thu nhỏ để gán lại **từng điểm ảnh của ảnh gốc**, nên ảnh kết quả có kích thước đầy đủ mà không phải chạy K-Means trên toàn bộ điểm ảnh.

## 5. Các chỉ số đánh giá (`model/algorithm/metrics.py`)

- **Inertia** $J$ ở trên: càng nhỏ càng gọn, giảm khi tăng $K$.
- **Silhouette**: với điểm $i$, $a$ là khoảng cách trung bình tới các điểm cùng cụm, $b$ là khoảng cách trung bình tới cụm gần nhất khác:
  $$s(i) = \frac{b - a}{\max(a, b)} \in [-1, 1]$$
  Càng gần 1 thì cụm càng tách bạch. Vì cần $O(m^2)$ bộ nhớ nên tính trên mẫu ngẫu nhiên 2.000 điểm ảnh.
- **Davies-Bouldin**: trung bình, theo từng cụm, của tỉ số lớn nhất giữa tổng độ phân tán của hai cụm và khoảng cách giữa hai tâm; càng nhỏ càng tốt.
- **MSE và PSNR** giữa ảnh gốc và ảnh phân vùng trong RGB:
  $$\text{PSNR} = 10 \log_{10}\frac{255^2}{\text{MSE}}$$
  Càng cao thì ảnh phân vùng càng giống ảnh gốc.
- **Tỉ lệ nén**: nếu lưu ảnh dưới dạng bảng $K$ màu (24 bit mỗi màu) và chỉ số cụm của mỗi điểm ảnh ($\lceil \log_2 K \rceil$ bit):
  $$\text{tỉ lệ} = \frac{24\,n}{n \lceil \log_2 K \rceil + 24\,K}$$

Inertia và silhouette tính trong không gian màu đang dùng nên **không so sánh được giữa các không gian màu**; PSNR tính trong RGB nên so sánh được, tuy nhiên thước đo này thiên về RGB.

## 6. Chọn K (`model/script/tuning.py`)

- **Khuỷu tay**: vẽ inertia theo $K$ và chọn điểm xa nhất so với đường thẳng nối hai đầu của đường cong đã chuẩn hoá.
- **Silhouette**: chọn $K$ có silhouette cao nhất.

Hai cách thường cho kết quả khác nhau, và silhouette hay nghiêng về $K$ nhỏ. Với phân vùng ảnh, $K$ cũng nên chọn theo số màu mong muốn.

## 7. Bảng tham số

Xem mục "Tham số" trong `docs/lab-design.md` (tên, mặc định, giá trị hợp lệ, ý nghĩa, cách đặt qua dòng lệnh).

## 8. Kiểm chứng và thí nghiệm

`python -m model.script.tuning` sinh `evaluation/extra_experiments.md` gồm:

1. Chọn K bằng khuỷu tay và silhouette.
2. So sánh khởi tạo random và kmeans++ trên nhiều hạt giống.
3. So sánh ba không gian màu.
4. Ảnh hưởng của kích thước thu nhỏ.
5. Ảnh hưởng của `n_init`.
6. Đối chiếu inertia với scikit-learn (nếu đã cài).
7. Đối chiếu hàm đổi màu với scikit-image (nếu đã cài).

Số liệu cụ thể nằm trong file đó và trong `evaluation/summary.md`; các file này được sinh lại mỗi lần chạy.
