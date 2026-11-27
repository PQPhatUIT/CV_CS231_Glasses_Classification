"""Các phép làm khó ảnh lúc ĐÁNH GIÁ (stress test) và phép che vùng kính (ablation).

Mỗi phép là hàm f(img, idx, eye_row): img = ảnh BGR uint8 đã cắt; idx = chỉ số ảnh (để nhiễu tất định);
eye_row = hàng pixel của đường nối hai mắt trong ảnh đó. Trả ảnh cùng kích thước, uint8.
"""
import cv2
import numpy as np


def identity(img, idx, eye_row):
    return img


def resolution(s):
    """Thu nhỏ theo hệ số s rồi phóng lại về cỡ cũ: mất chi tiết như ảnh độ phân giải thấp."""
    def f(img, idx, eye_row):
        h, w = img.shape[:2]
        small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return f


def blur(sigma):
    return lambda img, idx, eye_row: cv2.GaussianBlur(img, (0, 0), sigma)


def jpeg(q):
    def f(img, idx, eye_row):
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return f


def gain(g):
    """Nhân độ sáng (g < 1: tối, g > 1: sáng), cắt về [0, 255]."""
    return lambda img, idx, eye_row: np.clip(img.astype(np.float32) * g, 0, 255).astype(np.uint8)


def noise(sigma, seed=42):
    def f(img, idx, eye_row):
        rng = np.random.default_rng(seed + idx)             # cùng ảnh luôn nhận cùng nhiễu
        return np.clip(img + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)
    return f


def mask_band(start, end, ppi, half_w=1.5):
    """Che dải ngang [start, end] IOD so với đường mắt, ngang ±half_w IOD quanh giữa ảnh.

    Vùng che được điền bằng màu trung bình của chính ảnh đó.
    """
    def f(img, idx, eye_row):
        h, w = img.shape[:2]
        r0, r1 = int(round(eye_row + start * ppi)), int(round(eye_row + end * ppi))
        c0, c1 = int(round(w / 2 - half_w * ppi)), int(round(w / 2 + half_w * ppi))
        r0, r1, c0, c1 = max(r0, 0), min(r1, h), max(c0, 0), min(c1, w)
        out = img.copy()
        out[r0:r1, c0:c1] = img.reshape(-1, 3).mean(0).astype(np.uint8)
        return out
    return f


def make_conditions(ppi, seed=42):
    """Bộ điều kiện chuẩn: tên -> (hàm, các loại ảnh áp dụng). Dùng chung cho mọi phương pháp."""
    both = ("roi", "base")
    return {
        "clean": (identity, both),
        "res_0.50": (resolution(0.50), both), "res_0.35": (resolution(0.35), both),
        "res_0.25": (resolution(0.25), both), "res_0.15": (resolution(0.15), both),
        "blur_1": (blur(1), both), "blur_2": (blur(2), both), "blur_3": (blur(3), both),
        "jpeg_30": (jpeg(30), both), "jpeg_15": (jpeg(15), both), "jpeg_5": (jpeg(5), both),
        "dark_0.4": (gain(0.4), both), "bright_1.8": (gain(1.8), both),
        "noise_10": (noise(10, seed), both), "noise_25": (noise(25, seed), both),
        "mask_eyes": (mask_band(-0.5, 1.0, ppi), both),
        "mask_lower": (mask_band(1.1, 2.4, ppi), ("base",)),      # đối chứng: chỉ ảnh toàn mặt có vùng này
    }