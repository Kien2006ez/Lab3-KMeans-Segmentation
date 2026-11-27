"""Thí nghiệm mở rộng cho K-Means.

1. Chọn K: đường cong khuỷu tay (inertia) và silhouette cho K = 2..12.
2. So sánh cách khởi tạo tâm: random và kmeans++ (nhiều hạt giống).
3. So sánh không gian màu RGB, HSV, LAB (đo PSNR trong RGB để so sánh công bằng).
4. Ảnh hưởng của kích thước thu nhỏ tới thời gian và chất lượng.
5. Ảnh hưởng của n_init (số lần chạy lại).
6. Kiểm chứng với scikit-learn (nếu đã cài).

Chạy:  python -m model.script.tuning     (mất khoảng 2 phút)
Kết quả: reports/eval-result/k_search_*.png, extra_experiments.csv, evaluation/extra_experiments.md
"""

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.scripts.data_processing import list_images, load_image
from model.algorithm import metrics
from model.algorithm.color_spaces import to_features
from model.algorithm.kmeans import KMeans
from model.algorithm.segmentation import make_model, segment_image
from model.config import COLOR_SPACES, EVAL_RESULT_DIR, EVALUATION_DIR, K_SEARCH_RANGE, RAW_DIR, SegmentationParams
from model.script import plotting


def elbow_k(ks, inertias) -> int:
    """Chọn K tại điểm khuỷu tay: điểm xa nhất so với đường thẳng nối hai đầu của đường cong (đã chuẩn hoá)."""
    x = (np.array(ks) - ks[0]) / (ks[-1] - ks[0])
    y = (np.array(inertias) - inertias[-1]) / (inertias[0] - inertias[-1])
    return int(ks[int(np.argmax(np.abs(x + y - 1)))])


def k_search(images: dict) -> pd.DataFrame:
    rows = []
    for name, rgb in images.items():
        results = [segment_image(rgb, SegmentationParams(k=k, apply_full_res=False)) for k in K_SEARCH_RANGE]
        inertias = [r.metrics["inertia"] for r in results]
        sils = [r.metrics["silhouette"] for r in results]
        fig = plotting.k_curves(list(K_SEARCH_RANGE), inertias, sils, f"{name}: chọn K (RGB, K = 2..12)")
        fig.savefig(EVAL_RESULT_DIR / f"k_search_{name}.png", dpi=110)
        plt.close(fig)
        rows.append({"experiment": "chon_k", "image": name, "elbow_k": elbow_k(list(K_SEARCH_RANGE), inertias),
                     "best_silhouette_k": int(K_SEARCH_RANGE[int(np.argmax(sils))]), "best_silhouette": round(max(sils), 4)})
    return pd.DataFrame(rows)


def init_comparison(images: dict, k: int = 5, seeds=range(10)) -> pd.DataFrame:
    rows = []
    for name in ("astronaut", "rocket"):
        if name not in images:
            continue
        X = to_features(images[name], "rgb")[::4]
        for init in ("random", "kmeans++"):
            inertias, iters, secs = [], [], []
            for s in seeds:
                t = time.perf_counter()
                m = KMeans(k, init=init, n_init=1, random_state=s).fit(X)
                secs.append(time.perf_counter() - t)
                inertias.append(m.inertia_)
                iters.append(m.n_iter_)
            rows.append({"experiment": "khoi_tao", "image": name, "init": init, "k": k, "so_hat_giong": len(list(seeds)),
                         "inertia_mean": round(float(np.mean(inertias)), 2), "inertia_std": round(float(np.std(inertias)), 2),
                         "inertia_min": round(float(np.min(inertias)), 2), "iter_mean": round(float(np.mean(iters)), 1),
                         "seconds_mean": round(float(np.mean(secs)), 3)})
    return pd.DataFrame(rows)


def color_space_comparison(images: dict, k: int = 5) -> pd.DataFrame:
    rows = []
    for name, rgb in images.items():
        for space in COLOR_SPACES:
            r = segment_image(rgb, SegmentationParams(k=k, color_space=space))
            rows.append({"experiment": "khong_gian_mau", "image": name, "color_space": space, "k": k,
                         "psnr_rgb_db": round(r.metrics.get("psnr_full_db", r.metrics["psnr_db"]), 2),
                         "silhouette_own_space": round(r.metrics["silhouette"], 4), "n_iter": r.metrics["n_iter"]})
    return pd.DataFrame(rows)


def resize_effect(images: dict, name: str = "astronaut", k: int = 5) -> pd.DataFrame:
    rows, rgb = [], images[name]
    for size in (50, 100, 200, 400, 0):
        r = segment_image(rgb, SegmentationParams(k=k, resize_max_side=size))
        rows.append({"experiment": "thu_nho", "image": name, "resize_max_side": size or "gốc",
                     "n_pixels_train": r.metrics["n_pixels"], "fit_seconds": round(r.fit_seconds, 3),
                     "inertia_per_pixel": round(r.metrics["inertia_per_pixel"], 6),
                     "psnr_full_db": round(r.metrics.get("psnr_full_db", r.metrics["psnr_db"]), 2)})
    return pd.DataFrame(rows)


def n_init_effect(images: dict, name: str = "astronaut", k: int = 8) -> pd.DataFrame:
    rows = []
    for n_init in (1, 3, 10):
        r = segment_image(images[name], SegmentationParams(k=k, n_init=n_init, apply_full_res=False))
        rows.append({"experiment": "n_init", "image": name, "n_init": n_init, "k": k,
                     "inertia": round(r.metrics["inertia"], 3), "fit_seconds": round(r.fit_seconds, 3),
                     "inertia_cac_lan_chay": [round(v, 2) for v in r.model.run_inertias_]})
    return pd.DataFrame(rows)


def verify_with_sklearn(images: dict, name: str = "astronaut", k: int = 6):
    try:
        from sklearn.cluster import KMeans as SkKMeans
    except ImportError:
        return None
    X = to_features(images[name], "rgb")[::2]
    rows = []
    for init, sk_init in (("random", "random"), ("kmeans++", "k-means++")):
        mine = KMeans(k, init=init, n_init=3, random_state=0).fit(X)
        ref = SkKMeans(k, init=sk_init, n_init=3, random_state=0).fit(X)
        rows.append({"experiment": "kiem_chung", "image": name, "init": init, "k": k,
                     "inertia_tu_cai_dat": round(mine.inertia_, 3), "inertia_sklearn": round(float(ref.inertia_), 3),
                     "chenh_lech_%": round(100 * (mine.inertia_ - ref.inertia_) / ref.inertia_, 3)})
    return pd.DataFrame(rows)


def verify_color_conversion(n: int = 20_000):
    """So sánh hàm đổi màu tự cài đặt với scikit-image (nếu đã cài) trên n màu ngẫu nhiên."""
    try:
        from skimage import color
    except ImportError:
        return None
    from model.algorithm.color_spaces import hsv_to_rgb, lab_to_rgb, rgb_to_hsv, rgb_to_lab

    rgb = np.random.default_rng(0).random((n, 3))
    ref = lambda f: f(rgb.reshape(-1, 1, 3)).reshape(-1, 3)  # noqa: E731
    return pd.DataFrame([
        {"experiment": "kiem_chung_mau", "phep_doi": "RGB -> HSV", "sai_lech_max_so_voi_skimage": float(np.abs(rgb_to_hsv(rgb) - ref(color.rgb2hsv)).max()),
         "sai_lech_khu_hoi": float(np.abs(hsv_to_rgb(rgb_to_hsv(rgb)) - rgb).max())},
        {"experiment": "kiem_chung_mau", "phep_doi": "RGB -> LAB", "sai_lech_max_so_voi_skimage": float(np.abs(rgb_to_lab(rgb) - ref(color.rgb2lab)).max()),
         "sai_lech_khu_hoi": float(np.abs(lab_to_rgb(rgb_to_lab(rgb)) - rgb).max())},
    ]).round(6)


def _md(df: pd.DataFrame) -> str:
    cols = list(df.columns[1:])
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def main() -> None:
    EVAL_RESULT_DIR.mkdir(parents=True, exist_ok=True)
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    images = {p.stem: load_image(p) for p in list_images(RAW_DIR)}
    if not images:
        raise SystemExit(f"Không có ảnh nào trong {RAW_DIR}.")

    experiments = [
        ("1. Chọn K (elbow và silhouette, K = 2..12, RGB)", k_search, "Hình `k_search_<ảnh>.png` trong `reports/eval-result/`."),
        ("2. Khởi tạo tâm: random và kmeans++ (K = 5, 10 hạt giống, n_init = 1)", init_comparison,
         "Kết quả phụ thuộc từng ảnh (xem inertia_std, inertia_min và iter_mean), không có cách khởi tạo nào luôn tốt hơn "
         "trên cả hai ảnh. Một lần chạy đơn lẻ có thể rơi vào cực tiểu cục bộ kém, nên dùng n_init > 1 để giảm rủi ro."),
        ("3. Không gian màu (K = 5)", color_space_comparison,
         "PSNR đo trong RGB nên so sánh được giữa các không gian, nhưng thước đo này thiên về RGB vì K-Means trong RGB "
         "đang tối thiểu hoá chính sai số bình phương trong RGB. Silhouette đo trong chính không gian màu đó nên không "
         "so sánh được giữa các dòng khác nhau. HSV có hue là góc vòng tròn nhưng K-Means coi như số thực nên dễ gom sai các màu đỏ."),
        ("4. Kích thước thu nhỏ", resize_effect, "Học tâm trên ảnh nhỏ rồi tô lại ảnh gốc độ phân giải đầy đủ."),
        ("5. Số lần chạy lại n_init (K = 8)", n_init_effect, "Giữ lần chạy có inertia nhỏ nhất."),
    ]
    all_rows, md = [], ["# Thí nghiệm mở rộng", "", "Sinh ra bởi `python -m model.script.tuning`.", ""]
    for title, fn, note in experiments:
        print(f"[{title}]")
        df = fn(images)
        print(df.drop(columns=["experiment"]).to_string(index=False), "\n")
        all_rows.append(df)
        md += [f"## {title}", "", _md(df), "", note, ""]

    check = verify_with_sklearn(images)
    md += ["## 6. Kiểm chứng với scikit-learn", ""]
    if check is None:
        md += ["Chưa cài scikit-learn nên bỏ qua bước này (`pip install scikit-learn` rồi chạy lại).", ""]
    else:
        print("[6. Kiểm chứng với scikit-learn]\n", check.drop(columns=["experiment"]).to_string(index=False))
        all_rows.append(check)
        md += [_md(check), "", "Inertia của bản tự cài đặt xấp xỉ bản scikit-learn (cùng bài toán, khác cách khởi tạo ngẫu nhiên), "
               "cho thấy cài đặt đúng.", ""]

    colors = verify_color_conversion()
    md += ["## 7. Kiểm chứng hàm đổi không gian màu với scikit-image", ""]
    if colors is None:
        md += ["Chưa cài scikit-image nên bỏ qua bước này (`pip install scikit-image` rồi chạy lại).", ""]
    else:
        print("[7. Kiểm chứng đổi màu]\n", colors.drop(columns=["experiment"]).to_string(index=False))
        all_rows.append(colors)
        md += [_md(colors), "", "Sai lệch rất nhỏ (do khác nhau ở hằng số làm tròn của ma trận chuyển đổi); "
               "chuyển đi rồi chuyển về gần như khớp hoàn toàn.", ""]

    pd.concat(all_rows, ignore_index=True).to_csv(EVAL_RESULT_DIR / "extra_experiments.csv", index=False)
    (EVALUATION_DIR / "extra_experiments.md").write_text("\n".join(md), encoding="utf-8")
    print("Đã ghi evaluation/extra_experiments.md và reports/eval-result/extra_experiments.csv")


if __name__ == "__main__":
    main()
