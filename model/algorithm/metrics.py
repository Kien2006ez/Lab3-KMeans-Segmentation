"""Các thước đo chất lượng phân vùng, tự cài đặt bằng NumPy."""

import numpy as np


def inertia(X: np.ndarray, labels: np.ndarray, centers: np.ndarray) -> float:
    """Tổng bình phương khoảng cách từ mỗi điểm tới tâm cụm của nó (WCSS). Càng nhỏ càng gọn."""
    return float(((X - centers[labels]) ** 2).sum())


def silhouette_score(X: np.ndarray, labels: np.ndarray, sample_size: int = 2000, random_state: int = 42) -> float:
    """Hệ số silhouette trung bình trong khoảng [-1, 1]; càng gần 1 thì các cụm càng tách bạch.

    Với điểm i: a = khoảng cách trung bình tới các điểm cùng cụm, b = khoảng cách trung bình tới
    cụm gần nhất khác, s = (b - a) / max(a, b). Tính trên mẫu ngẫu nhiên vì cần O(m^2) bộ nhớ.
    """
    unique = np.unique(labels)
    if len(unique) < 2:
        return 0.0
    rng = np.random.default_rng(random_state)
    if len(X) > sample_size:
        idx = rng.choice(len(X), sample_size, replace=False)
        X, labels = X[idx], labels[idx]
        unique = np.unique(labels)
        if len(unique) < 2:
            return 0.0

    dist = np.sqrt(np.maximum(
        (X ** 2).sum(1)[:, None] - 2 * X @ X.T + (X ** 2).sum(1)[None, :], 0))
    n = len(X)
    mean_to_cluster = np.stack([dist[:, labels == c].sum(axis=1) for c in unique], axis=1)
    sizes = np.array([(labels == c).sum() for c in unique])
    own = np.searchsorted(unique, labels)

    own_size = sizes[own]
    a = mean_to_cluster[np.arange(n), own] / np.maximum(own_size - 1, 1)
    other = mean_to_cluster / sizes[None, :]
    other[np.arange(n), own] = np.inf
    b = other.min(axis=1)
    s = np.where(own_size > 1, (b - a) / np.maximum(np.maximum(a, b), 1e-12), 0.0)
    return float(s.mean())


def davies_bouldin(X: np.ndarray, labels: np.ndarray, centers: np.ndarray) -> float:
    """Chỉ số Davies-Bouldin; càng nhỏ càng tốt (cụm gọn và cách xa nhau)."""
    k = len(centers)
    present = [j for j in range(k) if (labels == j).any()]
    if len(present) < 2:
        return 0.0
    scatter = {j: np.sqrt(((X[labels == j] - centers[j]) ** 2).sum(axis=1)).mean() for j in present}
    worst = []
    for i in present:
        ratios = [(scatter[i] + scatter[j]) / max(np.linalg.norm(centers[i] - centers[j]), 1e-12)
                  for j in present if j != i]
        worst.append(max(ratios))
    return float(np.mean(worst))


def mse(original: np.ndarray, segmented: np.ndarray) -> float:
    """Sai số bình phương trung bình giữa ảnh gốc và ảnh phân vùng (thang 0-255)."""
    return float(np.mean((original.astype(np.float64) - segmented.astype(np.float64)) ** 2))


def psnr(original: np.ndarray, segmented: np.ndarray) -> float:
    """PSNR (dB) giữa ảnh gốc và ảnh phân vùng; càng cao thì ảnh phân vùng càng giống ảnh gốc."""
    error = mse(original, segmented)
    return float("inf") if error == 0 else float(10 * np.log10(255.0 ** 2 / error))


def compression_ratio(n_pixels: int, k: int) -> float:
    """Tỉ lệ nén nếu lưu ảnh dưới dạng bảng K màu (24 bit mỗi màu) và chỉ số cụm (ceil(log2 K) bit mỗi điểm ảnh)."""
    bits_index = max(int(np.ceil(np.log2(max(k, 2)))), 1)
    return float(24 * n_pixels / (bits_index * n_pixels + 24 * k))
