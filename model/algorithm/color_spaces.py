"""Chuyển đổi không gian màu RGB, HSV, LAB bằng NumPy (không dùng OpenCV hay scikit-image).

Quy ước giá trị của vector đặc trưng:
    rgb : R, G, B trong [0, 1]
    hsv : H, S, V trong [0, 1]  (H = góc màu / 360)
    lab : L trong [0, 100], a và b khoảng [-128, 127]  (CIE L*a*b*, nguồn sáng D65)
"""

import numpy as np

# Ma trận sRGB (tuyến tính) -> XYZ, nguồn sáng D65
_RGB_TO_XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
])
_XYZ_TO_RGB = np.linalg.inv(_RGB_TO_XYZ)
_WHITE_D65 = np.array([0.95047, 1.0, 1.08883])
_EPS = 216 / 24389
_KAPPA = 24389 / 27


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """rgb [0,1] (..., 3) -> hsv [0,1] (..., 3)."""
    rgb = np.asarray(rgb, dtype=np.float64)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    v = rgb.max(axis=-1)
    c = v - rgb.min(axis=-1)
    s = np.where(v > 0, c / np.where(v > 0, v, 1), 0.0)
    safe_c = np.where(c > 0, c, 1)
    h = np.where(v == r, ((g - b) / safe_c) % 6,
        np.where(v == g, (b - r) / safe_c + 2, (r - g) / safe_c + 4))
    h = np.where(c > 0, h / 6.0, 0.0)
    return np.stack([h % 1.0, s, v], axis=-1)


def hsv_to_rgb(hsv: np.ndarray) -> np.ndarray:
    """hsv [0,1] (..., 3) -> rgb [0,1] (..., 3)."""
    hsv = np.asarray(hsv, dtype=np.float64)
    h, s, v = hsv[..., 0] % 1.0, hsv[..., 1], hsv[..., 2]
    i = np.floor(h * 6).astype(int)
    f = h * 6 - i
    p, q, t = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
    i = i % 6
    r = np.choose(i, [v, q, p, p, t, v])
    g = np.choose(i, [t, v, v, q, p, p])
    b = np.choose(i, [p, p, t, v, v, q])
    return np.stack([r, g, b], axis=-1)


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """rgb [0,1] (..., 3) -> CIE L*a*b* (..., 3)."""
    rgb = np.asarray(rgb, dtype=np.float64)
    linear = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    xyz = (linear @ _RGB_TO_XYZ.T) / _WHITE_D65
    f = np.where(xyz > _EPS, np.cbrt(xyz), (_KAPPA * xyz + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """CIE L*a*b* (..., 3) -> rgb [0,1] (..., 3), cắt về [0,1]."""
    lab = np.asarray(lab, dtype=np.float64)
    fy = (lab[..., 0] + 16) / 116
    fx, fz = fy + lab[..., 1] / 500, fy - lab[..., 2] / 200
    f = np.stack([fx, fy, fz], axis=-1)
    xyz = np.where(f ** 3 > _EPS, f ** 3, (116 * f - 16) / _KAPPA) * _WHITE_D65
    linear = np.clip(xyz @ _XYZ_TO_RGB.T, 0, 1)
    return np.where(linear > 0.0031308, 1.055 * linear ** (1 / 2.4) - 0.055, 12.92 * linear)


def to_features(rgb_uint8: np.ndarray, space: str) -> np.ndarray:
    """Ảnh RGB uint8 (H, W, 3) -> ma trận đặc trưng (H*W, 3) trong không gian màu `space`."""
    rgb = rgb_uint8.reshape(-1, 3).astype(np.float64) / 255.0
    if space == "rgb":
        return rgb
    if space == "hsv":
        return rgb_to_hsv(rgb)
    if space == "lab":
        return rgb_to_lab(rgb)
    raise ValueError(f"Không hỗ trợ không gian màu: {space}")


def features_to_rgb(features: np.ndarray, space: str) -> np.ndarray:
    """Ma trận đặc trưng (N, 3) trong không gian `space` -> màu RGB uint8 (N, 3)."""
    if space == "rgb":
        rgb = np.clip(features, 0, 1)
    elif space == "hsv":
        rgb = np.clip(hsv_to_rgb(features), 0, 1)
    elif space == "lab":
        rgb = lab_to_rgb(features)
    else:
        raise ValueError(f"Không hỗ trợ không gian màu: {space}")
    return np.rint(rgb * 255).astype(np.uint8)
