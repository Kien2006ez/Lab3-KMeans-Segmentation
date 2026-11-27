"""Đánh giá các mô hình đã lưu: tính chỉ số, vẽ hình so sánh, xuất báo cáo.

Chạy:  python -m model.script.eval
Kết quả: reports/eval-result/ (metrics.csv, hình), evaluation/summary.md, reports/data.html
"""

import html
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.scripts.data_processing import list_images, load_image
from model.algorithm.kmeans import KMeans
from model.algorithm.segmentation import SegmentationResult, build_result
from model.config import (
    EVAL_RESULT_DIR, EVALUATION_DIR, MODEL_DIR, RAW_DIR, REPORT_DIR, SAMPLE_IMAGES, SegmentationParams,
)
from model.script import plotting


def load_saved_models() -> list:
    """Nạp tất cả mô hình .npz trong model/save_models, trả về danh sách (đường dẫn, mô hình)."""
    return [(p, KMeans.load(p)) for p in sorted(MODEL_DIR.glob("*.npz"))]


def apply_saved_model(path, rgb: np.ndarray) -> SegmentationResult:
    """Phân vùng một ảnh bằng tâm cụm đã lưu (không học lại)."""
    model = KMeans.load(path)
    params = SegmentationParams(**model.meta_["params"])
    return build_result(rgb, model, params, model.meta_.get("fit_seconds", 0.0))


def _row(image: str, result: SegmentationResult) -> dict:
    p, m = result.params, result.metrics
    return {"image": image, "color_space": p.color_space, "init": p.init, "k": p.k, "n_iter": m["n_iter"],
            "converged": m["converged"], "inertia": round(m["inertia"], 3),
            "inertia_per_pixel": round(m["inertia_per_pixel"], 6), "silhouette": round(m["silhouette"], 4),
            "davies_bouldin": round(m["davies_bouldin"], 4), "psnr_db": round(m["psnr_db"], 2),
            "psnr_full_db": round(m.get("psnr_full_db", m["psnr_db"]), 2),
            "compression_ratio": round(m["compression_ratio"], 2), "fit_seconds": round(result.fit_seconds, 3)}


def evaluate_all() -> pd.DataFrame:
    saved = load_saved_models()
    if not saved:
        raise SystemExit("Chưa có mô hình nào trong model/save_models. Hãy chạy `python -m model.script.training` trước.")

    EVAL_RESULT_DIR.mkdir(parents=True, exist_ok=True)
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    rows, groups, images = [], {}, {}
    for path, model in saved:
        meta = model.meta_
        image_path = RAW_DIR / meta["image_file"]
        if not image_path.exists():
            print(f"Bỏ qua {path.name}: không thấy ảnh {meta['image_file']} trong {RAW_DIR}")
            continue
        image = Path(meta["image_file"]).stem
        images.setdefault(image, load_image(image_path))
        result = build_result(images[image], model, SegmentationParams(**meta["params"]), meta.get("fit_seconds", 0.0))
        rows.append(_row(image, result))
        groups.setdefault((image, result.params.color_space, result.params.init), []).append(result)

    df = pd.DataFrame(rows).sort_values(["image", "color_space", "init", "k"]).reset_index(drop=True)
    df.to_csv(EVAL_RESULT_DIR / "metrics.csv", index=False)

    figures = {}
    for (image, space, init), results in groups.items():
        results = sorted(results, key=lambda r: r.params.k)
        tag = f"{image}_{space}_{init.replace('+', 'p')}"
        fig = plotting.compare_grid(images[image], {r.params.k: r.output for r in results},
                                    f"{image}: so sánh các giá trị K (không gian màu {space.upper()}, khởi tạo {init})")
        fig.savefig(EVAL_RESULT_DIR / f"compare_{tag}.png", dpi=110)
        plt.close(fig)
        figures[tag] = [f"compare_{tag}.png"]
        if len(results) >= 3:
            fig = plotting.k_curves([r.params.k for r in results], [r.metrics["inertia"] for r in results],
                                    [r.metrics["silhouette"] for r in results], f"{image}: chọn K ({space.upper()}, {init})")
            fig.savefig(EVAL_RESULT_DIR / f"kcurve_{tag}.png", dpi=110)
            plt.close(fig)
            figures[tag].append(f"kcurve_{tag}.png")
        pick = min(results, key=lambda r: abs(r.params.k - 5))
        fig = plotting.side_by_side(images[image], pick.output, pick.palette, pick.cluster_share,
                                    f"Phân vùng K = {pick.params.k} ({space.upper()})")
        fig.savefig(EVAL_RESULT_DIR / f"sidebyside_{tag}.png", dpi=110, bbox_inches="tight")
        plt.close(fig)
        figures[tag].append(f"sidebyside_{tag}.png")

    _write_summary(df)
    _write_html(df, images, figures)
    print(f"\nĐã đánh giá {len(df)} mô hình. Kết quả: {EVAL_RESULT_DIR / 'metrics.csv'}, "
          f"{EVALUATION_DIR / 'summary.md'}, {REPORT_DIR / 'data.html'}")
    cols = ["image", "color_space", "init", "k", "n_iter", "inertia", "silhouette", "psnr_db", "compression_ratio"]
    print(df[cols].to_string(index=False))
    return df


def _write_summary(df: pd.DataFrame) -> None:
    lines = ["# Tóm tắt đánh giá K-Means", "",
             "Số liệu sinh ra bởi `python -m model.script.eval` từ `reports/eval-result/metrics.csv`.", "",
             "- **Inertia**: tổng bình phương khoảng cách tới tâm cụm, càng nhỏ càng gọn. Chỉ so sánh trong cùng một không gian màu.",
             "- **Silhouette**: từ -1 đến 1, càng cao thì các cụm càng tách bạch.",
             "- **Davies-Bouldin**: càng nhỏ càng tốt.",
             "- **PSNR (dB)**: độ giống giữa ảnh phân vùng và ảnh gốc trong RGB, càng cao càng giống.",
             "- **Tỉ lệ nén**: nếu lưu ảnh dưới dạng bảng K màu và chỉ số cụm của từng điểm ảnh.", ""]
    for (image, space, init), g in df.groupby(["image", "color_space", "init"]):
        lines += [f"## {image} ({space.upper()}, khởi tạo {init})", "",
                  "| K | Số vòng | Inertia | Silhouette | Davies-Bouldin | PSNR (dB) | Tỉ lệ nén |", "|---|---|---|---|---|---|---|"]
        for _, r in g.iterrows():
            lines.append(f"| {r.k} | {r.n_iter} | {r.inertia:,.2f} | {r.silhouette:.3f} | {r.davies_bouldin:.3f} | "
                         f"{r.psnr_db:.2f} | {r.compression_ratio:.1f} |")
        best = g.loc[g["silhouette"].idxmax()]
        lines += ["", f"Silhouette cao nhất tại K = {int(best.k)} ({best.silhouette:.3f}).", ""]
    (EVALUATION_DIR / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def _write_html(df: pd.DataFrame, images: dict, figures: dict) -> None:
    def table(g):
        cols = ["k", "n_iter", "inertia", "silhouette", "davies_bouldin", "psnr_db", "compression_ratio"]
        head = "".join(f"<th>{c}</th>" for c in cols)
        body = "".join("<tr>" + "".join(f"<td>{r[c]}</td>" for c in cols) + "</tr>" for _, r in g.iterrows())
        return f"<table><tr>{head}</tr>{body}</table>"

    stats = "".join(
        f"<tr><td>{html.escape(n)}</td><td>{img.shape[1]} x {img.shape[0]}</td>"
        f"<td>{html.escape(SAMPLE_IMAGES.get(n, 'Ảnh người dùng'))}</td>"
        f"<td>{len(np.unique(img.reshape(-1, 3), axis=0)):,}</td></tr>" for n, img in images.items())
    sections = ""
    for (image, space, init), g in df.groupby(["image", "color_space", "init"]):
        tag = f"{image}_{space}_{init.replace('+', 'p')}"
        imgs = "".join(f'<img src="eval-result/{f}" alt="{f}">' for f in figures.get(tag, []))
        sections += f"<h2>{html.escape(image)} ({space.upper()}, khởi tạo {init})</h2>{table(g)}{imgs}"

    page = f"""<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8"><title>Báo cáo phân vùng ảnh K-Means</title>
<style>body{{font-family:Arial,sans-serif;max-width:1000px;margin:24px auto;padding:0 16px;color:#222}}
table{{border-collapse:collapse;margin:8px 0}}td,th{{border:1px solid #bbb;padding:5px 10px;text-align:right}}
th{{background:#f0f0f0}}td:first-child{{text-align:left}}img{{max-width:100%;display:block;margin:12px 0}}</style></head><body>
<h1>Báo cáo phân vùng ảnh bằng K-Means</h1>
<h2>1. Ảnh đầu vào</h2><table><tr><th>Ảnh</th><th>Kích thước</th><th>Mô tả</th><th>Số màu khác nhau</th></tr>{stats}</table>
<h2>2. Kết quả</h2>{sections}</body></html>"""
    (REPORT_DIR / "data.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    evaluate_all()
