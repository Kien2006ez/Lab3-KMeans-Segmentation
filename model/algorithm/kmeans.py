"""Thuật toán K-Means tự cài đặt bằng NumPy (không dùng scikit-learn).

Mục tiêu: chia N điểm thành K cụm sao cho tổng bình phương khoảng cách từ mỗi điểm tới tâm cụm của nó nhỏ nhất:

    J = sum_i || x_i - mu_{c(i)} ||^2        (gọi là inertia hay WCSS)

Các bước (đúng theo đề bài):
    1. Khởi tạo K tâm (random: chọn K điểm ảnh ngẫu nhiên, hoặc kmeans++).
    2. Gán mỗi điểm vào tâm gần nhất theo khoảng cách Euclid.
    3. Cập nhật mỗi tâm bằng trung bình các điểm được gán cho nó.
    4. Lặp lại bước 2 và 3 cho tới khi hội tụ hoặc hết max_iter.
Chạy n_init lần với khởi tạo khác nhau và giữ lần có inertia nhỏ nhất, vì K-Means chỉ tìm được cực tiểu cục bộ.

Chạy ví dụ nhỏ để theo dõi từng bước:  python -m model.algorithm.kmeans
"""

import json
from pathlib import Path

import numpy as np

NAME = "kmeans"
TITLE = "K-Means"


class KMeans:
    """K-Means với API giống scikit-learn: fit, predict, fit_predict."""

    def __init__(
        self,
        n_clusters: int = 5,
        init: str = "random",
        max_iter: int = 100,
        tol: float = 1e-4,
        n_init: int = 3,
        random_state: int = 42,
        chunk_size: int = 50_000,
    ):
        self.n_clusters = n_clusters
        self.init = init
        self.max_iter = max_iter
        self.tol = tol
        self.n_init = n_init
        self.random_state = random_state
        self.chunk_size = chunk_size

    # ---------- Bước 2: gán điểm vào tâm gần nhất ----------
    def _assign(self, X: np.ndarray, centers: np.ndarray):
        """Trả về (nhãn, bình phương khoảng cách tới tâm gần nhất) cho từng điểm.

        Dùng ||x - c||^2 = ||x||^2 - 2 x.c + ||c||^2 và xử lý theo từng khối để tiết kiệm bộ nhớ.
        """
        labels = np.empty(len(X), dtype=np.int64)
        min_d2 = np.empty(len(X), dtype=np.float64)
        c_sq = (centers ** 2).sum(axis=1)
        for start in range(0, len(X), self.chunk_size):
            block = X[start : start + self.chunk_size]
            d2 = (block ** 2).sum(axis=1)[:, None] - 2 * block @ centers.T + c_sq[None, :]
            np.maximum(d2, 0, out=d2)  # tránh số âm nhỏ do sai số làm tròn
            labels[start : start + self.chunk_size] = d2.argmin(axis=1)
            min_d2[start : start + self.chunk_size] = d2.min(axis=1)
        return labels, min_d2

    # ---------- Bước 1: khởi tạo tâm ----------
    def _init_centers(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n = len(X)
        if self.init == "random":
            return X[rng.choice(n, self.n_clusters, replace=False)].copy()
        if self.init == "kmeans++":
            centers = [X[rng.integers(n)]]
            d2 = ((X - centers[0]) ** 2).sum(axis=1)
            for _ in range(1, self.n_clusters):
                total = d2.sum()
                # Chọn điểm kế tiếp với xác suất tỉ lệ với bình phương khoảng cách tới tâm gần nhất
                idx = rng.choice(n, p=d2 / total) if total > 0 else rng.integers(n)
                centers.append(X[idx])
                d2 = np.minimum(d2, ((X - X[idx]) ** 2).sum(axis=1))
            return np.array(centers)
        raise ValueError("init phải là 'random' hoặc 'kmeans++'")

    # ---------- Bước 3: cập nhật tâm ----------
    def _update_centers(self, X, labels, min_d2, old_centers):
        k = self.n_clusters
        counts = np.bincount(labels, minlength=k)
        centers = np.empty_like(old_centers)
        for j in range(X.shape[1]):
            centers[:, j] = np.bincount(labels, weights=X[:, j], minlength=k)
        nonempty = counts > 0
        centers[nonempty] /= counts[nonempty, None]
        # Cụm rỗng: đặt tâm vào điểm đang nằm xa tâm của nó nhất
        empty = np.where(~nonempty)[0]
        if len(empty):
            farthest = np.argsort(min_d2)[::-1][: len(empty)]
            centers[empty] = X[farthest]
        return centers

    def _single_run(self, X: np.ndarray, rng: np.random.Generator):
        centers = self._init_centers(X, rng)
        tol_abs = self.tol * float(np.mean(np.var(X, axis=0)))
        inertia_history, shift_history = [], []
        labels = np.full(len(X), -1, dtype=np.int64)
        converged = False

        for it in range(1, self.max_iter + 1):
            new_labels, min_d2 = self._assign(X, centers)
            inertia_history.append(float(min_d2.sum()))
            new_centers = self._update_centers(X, new_labels, min_d2, centers)
            shift = float(((new_centers - centers) ** 2).sum())  # bình phương dịch chuyển của các tâm
            shift_history.append(shift)
            same_labels = np.array_equal(new_labels, labels)
            labels, centers = new_labels, new_centers
            if same_labels or shift <= tol_abs:  # hội tụ
                converged = True
                break

        labels, min_d2 = self._assign(X, centers)  # nhãn và inertia cuối cùng khớp với tâm cuối
        return {
            "centers": centers, "labels": labels, "inertia": float(min_d2.sum()),
            "n_iter": it, "converged": converged,
            "inertia_history": inertia_history, "shift_history": shift_history,
        }

    # ---------- API ----------
    def fit(self, X: np.ndarray) -> "KMeans":
        X = np.ascontiguousarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ValueError("X phải có dạng (số điểm, số đặc trưng)")
        if self.n_clusters > len(X):
            raise ValueError("n_clusters không được lớn hơn số điểm")
        seeds = np.random.default_rng(self.random_state).integers(0, 2**31 - 1, size=self.n_init)
        runs = [self._single_run(X, np.random.default_rng(int(s))) for s in seeds]
        best = min(runs, key=lambda r: r["inertia"])

        self.cluster_centers_ = best["centers"]
        self.labels_ = best["labels"]
        self.inertia_ = best["inertia"]
        self.n_iter_ = best["n_iter"]
        self.converged_ = best["converged"]
        self.inertia_history_ = best["inertia_history"]
        self.shift_history_ = best["shift_history"]
        self.run_inertias_ = [r["inertia"] for r in runs]  # inertia của từng lần chạy lại
        self.run_n_iters_ = [r["n_iter"] for r in runs]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Gán các điểm mới vào tâm gần nhất (dùng để tô lại ảnh độ phân giải đầy đủ)."""
        return self._assign(np.ascontiguousarray(X, dtype=np.float64), self.cluster_centers_)[0]

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).labels_

    # ---------- Lưu / nạp mô hình ----------
    def save(self, path, extra: dict | None = None) -> None:
        meta = {"n_clusters": self.n_clusters, "init": self.init, "max_iter": self.max_iter, "tol": self.tol,
                "n_init": self.n_init, "random_state": self.random_state, "inertia": self.inertia_,
                "n_iter": self.n_iter_, "converged": bool(self.converged_), **(extra or {})}
        np.savez(Path(path), centers=self.cluster_centers_, inertia_history=np.array(self.inertia_history_),
                 run_inertias=np.array(self.run_inertias_), meta=json.dumps(meta, ensure_ascii=False))

    @classmethod
    def load(cls, path) -> "KMeans":
        data = np.load(Path(path), allow_pickle=False)
        meta = json.loads(str(data["meta"]))
        model = cls(n_clusters=meta["n_clusters"], init=meta["init"], max_iter=meta["max_iter"], tol=meta["tol"],
                    n_init=meta["n_init"], random_state=meta["random_state"])
        model.cluster_centers_ = data["centers"]
        model.inertia_, model.n_iter_, model.converged_ = meta["inertia"], meta["n_iter"], meta["converged"]
        model.inertia_history_ = data["inertia_history"].tolist()
        model.run_inertias_ = data["run_inertias"].tolist()
        model.meta_ = meta
        return model


def build_model(**params) -> KMeans:
    return KMeans(**params)


if __name__ == "__main__":
    # Ví dụ nhỏ: 6 điểm 1 chiều, K = 2, khởi tạo tâm tại 0 và 10 để tính tay được
    X = np.array([[0.0], [1.0], [2.0], [8.0], [9.0], [10.0]])
    km = KMeans(n_clusters=2, n_init=1, random_state=0)
    centers = np.array([[0.0], [10.0]])
    print("Dữ liệu:", X.ravel(), "| tâm ban đầu:", centers.ravel())
    for it in range(1, 4):
        labels, d2 = km._assign(X, centers)
        new_centers = km._update_centers(X, labels, d2, centers)
        print(f"Vòng {it}: nhãn = {labels}, inertia = {d2.sum():.2f}, tâm mới = {new_centers.ravel()}")
        if np.allclose(new_centers, centers):
            print("Tâm không đổi -> hội tụ")
            break
        centers = new_centers
