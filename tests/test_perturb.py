"""Test cho perturb.py: các phép làm khó giữ nguyên kích thước và làm đúng việc của nó."""
import cv2
import numpy as np
import pytest

from glasses.perturb import make_conditions, mask_band

PPI = 320 / 3.0                                          # px / IOD của dataset V12
EYE_ROW = 2.1 * PPI                                      # đường mắt trong ảnh toàn mặt 352x480


@pytest.fixture
def img():
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, (480, 352, 3), dtype=np.uint8)


def sharpness(x):
    return cv2.Laplacian(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()


def test_every_condition_keeps_shape_and_dtype(img):
    for name, (fn, kinds) in make_conditions(PPI).items():
        out = fn(img, 3, EYE_ROW)
        assert out.shape == img.shape and out.dtype == np.uint8, name


def test_clean_condition_returns_the_same_image(img):
    fn, _ = make_conditions(PPI)["clean"]
    assert np.array_equal(fn(img, 0, EYE_ROW), img)


def test_noise_is_deterministic_per_image_and_differs_between_images(img):
    fn, _ = make_conditions(PPI)["noise_25"]
    assert np.array_equal(fn(img, 5, EYE_ROW), fn(img, 5, EYE_ROW))
    assert not np.array_equal(fn(img, 5, EYE_ROW), fn(img, 6, EYE_ROW))


def test_degradations_reduce_sharpness(img):
    conds = make_conditions(PPI)
    base = sharpness(img)
    for name in ("res_0.50", "res_0.15", "blur_1", "blur_3", "jpeg_5"):
        assert sharpness(conds[name][0](img, 0, EYE_ROW)) < base, name


def test_brightness_conditions(img):
    conds = make_conditions(PPI)
    assert conds["dark_0.4"][0](img, 0, EYE_ROW).mean() < img.mean()
    bright = conds["bright_1.8"][0](np.full((10, 10, 3), 200, np.uint8), 0, 0)
    assert bright.max() == 255                           # cắt về 255, không tràn số


def test_mask_eyes_covers_the_expected_band_and_nothing_else(img):
    out = make_conditions(PPI)["mask_eyes"][0](img, 0, EYE_ROW)
    r0, r1 = int(round(EYE_ROW - 0.5 * PPI)), int(round(EYE_ROW + 1.0 * PPI))
    c0, c1 = int(round(176 - 1.5 * PPI)), int(round(176 + 1.5 * PPI))
    band = out[r0:r1, c0:c1]
    assert (band == band[0, 0]).all()                    # một màu duy nhất (màu trung bình)
    assert np.array_equal(out[:r0], img[:r0]) and np.array_equal(out[r1:], img[r1:])   # ngoài dải không đổi
    assert np.array_equal(out[r0:r1, :c0], img[r0:r1, :c0])


def test_mask_is_clipped_at_image_border(img):
    out = mask_band(1.1, 2.4, PPI)(img, 0, EYE_ROW)      # dải vượt đáy ảnh
    assert out.shape == img.shape and np.array_equal(out[:int(round(EYE_ROW + 1.1 * PPI))], img[:int(round(EYE_ROW + 1.1 * PPI))])


def test_mask_lower_only_applies_to_full_face():
    conds = make_conditions(PPI)
    assert conds["mask_lower"][1] == ("base",)
    assert conds["mask_eyes"][1] == ("roi", "base")