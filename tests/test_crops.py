"""Test cho crops.py: mắt phải rơi đúng vị trí sau khi cắt, kể cả khi ảnh bị nghiêng."""
import numpy as np
import pytest

from glasses.crops import box_in_bounds, roi_crop

# Hình học ROI của V12 (tính theo IOD)
UP, DOWN, HALF_W, OUT_W = 0.8, 1.0, 1.5, 320
PPI = OUT_W / (2 * HALF_W)             # ~106.7 pixel đầu ra / IOD
OUT_H = round((UP + DOWN) * PPI)       # 192


def make_image(center, iod, angle_deg, size=(600, 600), radius=6, mouth=False):
    """Ảnh đen có hai chấm trắng ở vị trí hai mắt; đường nối hai mắt nghiêng `angle_deg`.
    mouth=True thêm chấm thứ ba cách đường nối hai mắt 0.6 IOD về phía "dưới" (để kiểm tra ảnh không bị lật)."""
    import cv2
    h, w = size
    img = np.zeros((h, w, 3), np.uint8)
    t = np.deg2rad(angle_deg)
    u = np.array([np.cos(t), np.sin(t)])           # dọc theo đường nối hai mắt
    v = np.array([-np.sin(t), np.cos(t)])          # vuông góc, hướng "xuống"
    c = np.array(center, float)
    r_eye, l_eye = c - 0.5 * iod * u, c + 0.5 * iod * u
    dots = [r_eye, l_eye] + ([c + 0.6 * iod * v] if mouth else [])
    for p in dots:
        cv2.circle(img, tuple(int(round(x)) for x in p), radius, (255, 255, 255), -1)
    return img, r_eye, l_eye


def blob_centers(crop):
    """Tâm hai chấm trắng trong crop: (chấm nửa trái, chấm nửa phải), mỗi chấm là (x, y)."""
    ys, xs = np.nonzero(crop.mean(axis=2) > 100)
    half = crop.shape[1] / 2
    left, right = xs < half, xs >= half
    return ((xs[left].mean(), ys[left].mean()),
            (xs[right].mean(), ys[right].mean()))


@pytest.mark.parametrize("iod", [150, 60])      # 150: thu nhỏ trước khi cắt; 60: phóng to
@pytest.mark.parametrize("angle", [0, 20, -35])
def test_eyes_land_at_expected_position(iod, angle):
    img, r_eye, l_eye = make_image(center=(300, 280), iod=iod, angle_deg=angle)
    crop, _ = roi_crop(img, r_eye, l_eye, UP, DOWN, HALF_W, OUT_W)

    assert crop.shape[:2] == (OUT_H, OUT_W)
    (lx, ly), (rx, ry) = blob_centers(crop)

    # Sau khi xoay, hai mắt nằm ngang (cùng y) và cách nhau đúng 1 IOD = PPI pixel
    assert lx == pytest.approx(OUT_W / 2 - PPI / 2, abs=1.5)
    assert rx == pytest.approx(OUT_W / 2 + PPI / 2, abs=1.5)
    assert ly == pytest.approx(UP * PPI, abs=1.5)
    assert ry == pytest.approx(UP * PPI, abs=1.5)


@pytest.mark.parametrize("angle", [0, 25])
def test_crop_is_not_flipped_vertically(angle):
    """Chấm 'miệng' dưới hai mắt 0.6 IOD phải nằm ở nửa dưới crop, đúng giữa theo chiều ngang."""
    img, r_eye, l_eye = make_image(center=(300, 280), iod=150, angle_deg=angle, mouth=True)
    crop, _ = roi_crop(img, r_eye, l_eye, UP, DOWN, HALF_W, OUT_W)

    eye_row = UP * PPI
    ys, xs = np.nonzero(crop.mean(axis=2) > 100)
    low = ys > eye_row + 0.3 * PPI                 # chỉ còn chấm miệng (hai mắt ở hàng eye_row)
    assert low.any(), "không thấy chấm miệng ở nửa dưới: crop có thể bị lật"
    assert ys[low].mean() == pytest.approx(eye_row + 0.6 * PPI, abs=2.0)
    assert xs[low].mean() == pytest.approx(OUT_W / 2, abs=2.0)


def test_coverage_is_full_when_box_inside_image():
    img, r_eye, l_eye = make_image(center=(300, 300), iod=100, angle_deg=0)
    _, cov = roi_crop(img, r_eye, l_eye, UP, DOWN, HALF_W, OUT_W)
    assert cov > 0.99


def test_coverage_drops_when_box_exceeds_image():
    # Mắt sát mép trên: vùng "up" 0.8 IOD nằm ngoài ảnh
    img, r_eye, l_eye = make_image(center=(300, 20), iod=120, angle_deg=0)
    _, cov = roi_crop(img, r_eye, l_eye, UP, DOWN, HALF_W, OUT_W)
    assert cov < 0.9


def test_box_in_bounds_agrees_with_coverage():
    for cy, expect in [(300, True), (20, False)]:
        img, r_eye, l_eye = make_image(center=(300, cy), iod=120, angle_deg=0)
        h, w = img.shape[:2]
        assert box_in_bounds(h, w, r_eye, l_eye, UP, DOWN, HALF_W) is expect