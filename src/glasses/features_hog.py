"""HOG (Histogram of Oriented Gradients) cài đặt thuần numpy.

Tự cài đặt thay vì dùng cv2.HOGDescriptor để không phụ thuộc phiên bản OpenCV (một số bản mới không còn lớp này)
và để thấy rõ từng bước: gradient -> histogram hướng theo cell -> chuẩn hoá theo block.
"""
from collections import namedtuple

import cv2
import numpy as np

NBINS = 9            # số bin hướng, trải trên 0-180 độ (hướng không phân biệt chiều sáng-tối)
CLIP = 0.2           # ngưỡng cắt của chuẩn hoá L2-Hys
EPS = 1e-6

HogConfig = namedtuple("HogConfig", ["size", "cell"])      # size = (rộng, cao) của ảnh xám đưa vào


def check_size(size, cell):
    """size = (rộng, cao) phải chia hết cho `cell`."""
    w, h = size
    if w % cell or h % cell:
        raise ValueError(f"kích thước {size} phải chia hết cho cell={cell}")


def descriptor_length(size, cell=16):
    """Số chiều của vector HOG: số block x (2x2 cell x 9 bin). Block 2x2 cell, bước 1 cell."""
    check_size(size, cell)
    w, h = size
    return (w // cell - 1) * (h // cell - 1) * 4 * NBINS


def make_hog(size, cell=16):
    """Cấu hình HOG cho ảnh xám cỡ `size` = (rộng, cao)."""
    check_size(size, cell)
    return HogConfig(tuple(size), cell)


def prepare(img_bgr, size):
    """Ảnh BGR -> ảnh xám uint8 đúng cỡ `size` (thu nhỏ bằng INTER_AREA)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    if (gray.shape[1], gray.shape[0]) != tuple(size):
        gray = cv2.resize(gray, tuple(size), interpolation=cv2.INTER_AREA)
    return gray


def gradients(gray):
    """Gradient theo x và y bằng sai phân trung tâm [-1, 0, 1]; biên lặp pixel."""
    p = np.pad(gray.astype(np.float32), 1, mode="edge")
    gx = p[1:-1, 2:] - p[1:-1, :-2]
    gy = p[2:, 1:-1] - p[:-2, 1:-1]
    return gx, gy


def cell_histograms(gray, cell):
    """Histogram hướng của từng cell: mảng (số cell dọc, số cell ngang, 9).

    Mỗi pixel bỏ phiếu bằng độ lớn gradient của nó; phiếu chia cho hai bin hướng gần nhất (nội suy tuyến tính).
    Hướng lấy theo modulo 180 độ: cạnh sáng->tối và tối->sáng cho cùng một kết quả.
    """
    gx, gy = gradients(gray)
    mag = np.hypot(gx, gy)
    angle = np.mod(np.arctan2(gy, gx), np.pi)                    # [0, pi)
    pos = angle / (np.pi / NBINS) - 0.5                           # tâm bin k nằm ở k + 0.5
    lo = np.floor(pos).astype(int)
    frac = pos - lo
    h, w = gray.shape
    rows, cols = np.indices((h, w))
    votes = np.zeros((h, w, NBINS), np.float32)
    votes[rows, cols, lo % NBINS] += mag * (1 - frac)
    votes[rows, cols, (lo + 1) % NBINS] += mag * frac
    return votes.reshape(h // cell, cell, w // cell, cell, NBINS).sum(axis=(1, 3))


def normalize_blocks(hist):
    """Ghép các block 2x2 cell (bước 1 cell) rồi chuẩn hoá L2-Hys: L2, cắt ở 0.2, chuẩn hoá L2 lần nữa."""
    cy, cx, _ = hist.shape
    blocks = np.stack([hist[i:cy - 1 + i, j:cx - 1 + j] for i in (0, 1) for j in (0, 1)], axis=2)
    v = blocks.reshape(cy - 1, cx - 1, 4 * NBINS)
    v = v / np.sqrt((v ** 2).sum(axis=2, keepdims=True) + EPS ** 2)
    v = np.minimum(v, CLIP)
    return v / np.sqrt((v ** 2).sum(axis=2, keepdims=True) + EPS ** 2)


def hog_features(img_bgr, hog, size=None):
    """Vector HOG 1 chiều (float32) của một ảnh BGR. `hog` lấy từ make_hog."""
    size = hog.size if size is None else size
    gray = prepare(img_bgr, size)
    return normalize_blocks(cell_histograms(gray, hog.cell)).ravel().astype(np.float32)