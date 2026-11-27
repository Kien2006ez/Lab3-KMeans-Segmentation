"""Quy trình phân vùng ảnh: thu nhỏ, đổi không gian màu, K-Means, tô lại màu tâm cụm (bước 2 đến 4 của đề)."""

import time
from dataclasses import dataclass

import numpy as np

from data.scripts.data_processing import flatten_image, resize_image
from model.algorithm import metrics
from model.algorithm.color_spaces import features_to_rgb, to_features
from model.algorithm.kmeans import KMeans
from model.config import SILHOUETTE_SAMPLE_SIZE, SegmentationParams


@dataclass
class SegmentationResult:
    params: SegmentationParams
    model: KMeans
    original: np.ndarray  # ảnh gốc (H, W, 3)
    resized: np.ndarray  # ảnh đã thu nhỏ dùng để học tâm
    segmented_small: np.ndarray  # ảnh thu nhỏ sau phân vùng
    segmented_full: np.ndarray | None  # ảnh gốc độ phân giải đầy đủ sau phân vùng
    labels_small: np.ndarray  # nhãn cụm của từng điểm ảnh, dạng (h, w)
    palette: np.ndarray  # màu RGB của K tâm, dạng (K, 3) uint8
    cluster_share: np.ndarray  # tỉ lệ điểm ảnh của mỗi cụm
    metrics: dict
    fit_seconds: float

    @property
    def output(self) -> np.ndarray:
        """Ảnh phân vùng có kích thước bằng ảnh gốc (nếu apply_full_res) hoặc ảnh thu nhỏ."""
        return self.segmented_full if self.segmented_full is not None else self.segmented_small


def make_model(params: SegmentationParams) -> KMeans:
    return KMeans(n_clusters=params.k, init=params.init, max_iter=params.max_iter, tol=params.tol,
                  n_init=params.n_init, random_state=params.random_state, chunk_size=params.chunk_size)


def _recolor(palette: np.ndarray, labels: np.ndarray, shape: tuple) -> np.ndarray:
    """Bước 4: thay mỗi điểm ảnh bằng màu của tâm cụm được gán rồi đưa về kích thước ảnh."""
    return palette[labels].reshape(shape)


def build_result(rgb: np.ndarray, model: KMeans, params: SegmentationParams, fit_seconds: float = 0.0,
                 compute_silhouette: bool = True) -> SegmentationResult:
    """Dựng kết quả phân vùng từ một mô hình K-Means đã có tâm (vừa huấn luyện hoặc nạp từ file)."""
    small = resize_image(rgb, params.resize_max_side)
    X = to_features(small, params.color_space)
    labels = model.predict(X)
    centers = model.cluster_centers_
    palette = features_to_rgb(centers, params.color_space)
    segmented_small = _recolor(palette, labels, small.shape)

    segmented_full = None
    if params.apply_full_res:
        if small.shape == rgb.shape:
            segmented_full = segmented_small
        else:
            full_labels = model.predict(to_features(rgb, params.color_space))
            segmented_full = _recolor(palette, full_labels, rgb.shape)

    counts = np.bincount(labels, minlength=len(centers))
    n_pixels = len(labels)
    result_metrics = {
        "inertia": metrics.inertia(X, labels, centers),
        "inertia_per_pixel": metrics.inertia(X, labels, centers) / n_pixels,
        "davies_bouldin": metrics.davies_bouldin(X, labels, centers),
        "psnr_db": metrics.psnr(small, segmented_small),
        "mse": metrics.mse(small, segmented_small),
        "compression_ratio": metrics.compression_ratio(n_pixels, len(centers)),
        "n_pixels": n_pixels,
        "n_unique_colors_original": int(len(np.unique(flatten_image(small), axis=0))),
        "n_iter": getattr(model, "n_iter_", 0),
        "converged": bool(getattr(model, "converged_", False)),
    }
    if compute_silhouette:
        result_metrics["silhouette"] = metrics.silhouette_score(
            X, labels, SILHOUETTE_SAMPLE_SIZE, params.random_state)
    if segmented_full is not None and segmented_full is not segmented_small:
        result_metrics["psnr_full_db"] = metrics.psnr(rgb, segmented_full)

    return SegmentationResult(params=params, model=model, original=rgb, resized=small,
                              segmented_small=segmented_small, segmented_full=segmented_full,
                              labels_small=labels.reshape(small.shape[:2]), palette=palette,
                              cluster_share=counts / n_pixels, metrics=result_metrics, fit_seconds=fit_seconds)


def segment_image(rgb: np.ndarray, params: SegmentationParams, compute_silhouette: bool = True) -> SegmentationResult:
    """Phân vùng ảnh RGB (H, W, 3) thành params.k cụm màu bằng K-Means tự cài đặt."""
    params.validate()
    small = resize_image(rgb, params.resize_max_side)  # bước 2: thu nhỏ
    X = to_features(small, params.color_space)  # bước 1 và 2: đổi không gian màu rồi trải phẳng
    model = make_model(params)
    start = time.perf_counter()
    model.fit(X)  # bước 3: K-Means
    elapsed = time.perf_counter() - start
    return build_result(rgb, model, params, elapsed, compute_silhouette)
