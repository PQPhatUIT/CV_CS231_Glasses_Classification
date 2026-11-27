"""Cắt vùng quanh hai mắt (ROI / baseline), kích thước tính theo IOD."""
import cv2
import numpy as np


def roi_crop(img, r_eye, l_eye, up, down, half_w, out_w):
    """Cắt vùng quanh hai mắt, xoay cho hai mắt nằm ngang.

    r_eye = tâm mắt bên TRÁI ảnh, l_eye = tâm mắt bên PHẢI ảnh.
    Kích thước vùng cắt tính theo IOD (khoảng cách hai tâm mắt):
      up/down  = khoảng cách từ đường nối hai mắt lên mép trên / xuống mép dưới
      half_w   = nửa chiều ngang tính từ trung điểm hai mắt
      out_w    = chiều rộng ảnh đầu ra (pixel); chiều cao suy ra từ up + down

    Trả về (crop BGR, tỉ lệ pixel của crop nằm trong ảnh gốc).
    Không zero-padding: phần ngoài ảnh lặp pixel biên, tỉ lệ nằm trong ảnh
    được trả về để lọc/báo cáo.
    """
    r_eye = np.asarray(r_eye, np.float32)
    l_eye = np.asarray(l_eye, np.float32)
    ppi = out_w / (2 * half_w)                     # pixel đầu ra trên mỗi IOD
    out_h = int(round((up + down) * ppi))
    iod = float(np.linalg.norm(l_eye - r_eye))
    k = ppi / iod                                  # pixel đầu ra / pixel nguồn

    if k < 1.0:                                    # nguồn lớn hơn đầu ra: thu nhỏ trước để tránh aliasing
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        r_eye, l_eye, iod, k = r_eye * k, l_eye * k, iod * k, 1.0

    # Hệ trục của crop: u = dọc theo đường nối hai mắt, v = vuông góc, hướng xuống
    c = (r_eye + l_eye) / 2
    u = (l_eye - r_eye) / iod
    v = np.array([-u[1], u[0]], np.float32)
    A = np.stack([u, v], axis=1) / k               # ánh xạ điểm đầu ra -> điểm nguồn
    b = c - A @ np.array([out_w / 2, up * ppi], np.float32)
    M = np.hstack([A, b[:, None]]).astype(np.float32)

    flag = cv2.WARP_INVERSE_MAP
    crop = cv2.warpAffine(img, M, (out_w, out_h), flags=cv2.INTER_CUBIC | flag,
                          borderMode=cv2.BORDER_REPLICATE)
    inside = cv2.warpAffine(np.ones(img.shape[:2], np.uint8), M, (out_w, out_h),
                            flags=cv2.INTER_NEAREST | flag,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return crop, float(inside.mean())


def box_in_bounds(h, w, r_eye, l_eye, up, down, half_w, tol=2):
    """Kiểm tra nhanh 4 góc của vùng cắt có nằm trong ảnh gốc (h x w) không."""
    r_eye = np.asarray(r_eye, np.float32)
    l_eye = np.asarray(l_eye, np.float32)
    iod = np.linalg.norm(l_eye - r_eye)
    c = (r_eye + l_eye) / 2
    u = (l_eye - r_eye) / iod
    v = np.array([-u[1], u[0]])
    for sx in (-1, 1):
        for sy in (-up, down):
            x, y = c + u * sx * half_w * iod + v * sy * iod
            if not (-tol <= x <= w + tol and -tol <= y <= h + tol):
                return False
    return True