"""Chạy thử nhanh: phân vùng một ảnh với K = 4, in kết quả và lưu hình vào reports/demo.

Chạy:  python -m model.script.demol [tên_ảnh]
"""

import sys

import matplotlib.pyplot as plt

from data.scripts.data_processing import list_images, load_image
from model.algorithm.segmentation import segment_image
from model.config import DEMO_RESULT_DIR, RAW_DIR, SegmentationParams
from model.script import plotting
from model.script.data_preparation import resolve_image


def main(name: str | None = None) -> None:
    path = resolve_image(name) if name else list_images(RAW_DIR)[0]
    params = SegmentationParams(k=4)
    result = segment_image(load_image(path), params)
    m = result.metrics
    print(f"Ảnh {path.name}: K = {params.k}, {m['n_iter']} vòng, inertia = {m['inertia']:.2f}, "
          f"silhouette = {m['silhouette']:.3f}, PSNR = {m['psnr_db']:.2f} dB")
    print("Bảng màu (RGB) và tỉ lệ điểm ảnh:")
    for color, share in sorted(zip(result.palette.tolist(), result.cluster_share), key=lambda t: -t[1]):
        print(f"  {color}  {share * 100:5.1f}%")

    DEMO_RESULT_DIR.mkdir(parents=True, exist_ok=True)
    fig = plotting.side_by_side(result.original, result.output, result.palette, result.cluster_share,
                                f"Phân vùng K = {params.k}")
    out = DEMO_RESULT_DIR / f"demo_{path.stem}_k{params.k}.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"Đã lưu: {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
