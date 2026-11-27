"""Vẽ hình kết quả (bước 5 của đề: hiển thị ảnh gốc và ảnh phân vùng cạnh nhau)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def side_by_side(original: np.ndarray, segmented: np.ndarray, palette: np.ndarray, share: np.ndarray, title: str):
    """Ảnh gốc, ảnh phân vùng và thanh bảng màu (độ rộng mỗi màu theo tỉ lệ điểm ảnh)."""
    fig = plt.figure(figsize=(11, 5.4))
    grid = fig.add_gridspec(2, 2, height_ratios=[12, 1], hspace=0.12, wspace=0.05)
    ax1, ax2, ax3 = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1])
    ax1.imshow(original)
    ax1.set_title("Ảnh gốc")
    ax2.imshow(segmented)
    ax2.set_title(title)
    for ax in (ax1, ax2):
        ax.axis("off")
    order = np.argsort(-share)
    left = 0.0
    for j in order:
        ax3.barh(0, share[j], left=left, color=palette[j] / 255.0, edgecolor="none")
        left += share[j]
    ax3.set_xlim(0, 1)
    ax3.axis("off")
    return fig


def compare_grid(original: np.ndarray, segmented_by_k: dict, title: str):
    """Ảnh gốc và ảnh phân vùng với nhiều giá trị K trong cùng một hình."""
    n = len(segmented_by_k) + 1
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.2 * rows))
    axes = np.atleast_1d(axes).ravel()
    axes[0].imshow(original)
    axes[0].set_title("Ảnh gốc")
    for ax, (k, img) in zip(axes[1:], segmented_by_k.items()):
        ax.imshow(img)
        ax.set_title(f"K = {k}")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return fig


def k_curves(ks, inertias, silhouettes, title: str):
    """Đường cong inertia (phương pháp khuỷu tay) và silhouette theo K."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(ks, inertias, "o-")
    ax1.set_xlabel("K")
    ax1.set_ylabel("Inertia (WCSS)")
    ax1.set_title("Phương pháp khuỷu tay")
    ax2.plot(ks, silhouettes, "s-", color="tab:orange")
    best = int(ks[int(np.argmax(silhouettes))])
    ax2.axvline(best, color="gray", linestyle=":", label=f"Silhouette cao nhất tại K = {best}")
    ax2.set_xlabel("K")
    ax2.set_ylabel("Silhouette")
    ax2.set_title("Hệ số silhouette")
    ax2.legend()
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return fig


def convergence_curve(inertia_history, title: str = "Inertia qua các vòng lặp"):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(range(1, len(inertia_history) + 1), inertia_history, "o-")
    ax.set_xlabel("Vòng lặp")
    ax.set_ylabel("Inertia")
    ax.set_title(title)
    fig.tight_layout()
    return fig
