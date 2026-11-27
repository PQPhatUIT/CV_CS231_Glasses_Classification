"""Test cho features_hog.py: kích thước vector, từng bước của HOG và các tính chất đã biết."""
import numpy as np
import pytest

from glasses.features_hog import (cell_histograms, descriptor_length, gradients, hog_features, make_hog,
                                  normalize_blocks, prepare)

ROI_SIZE, BASE_SIZE = (160, 96), (176, 240)              # ROI 320x192 và toàn mặt 352x480, thu nhỏ một nửa


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def stripes(size, vertical, period=16):
    """Sọc đen-trắng: vertical=True là sọc dọc (cạnh dọc, gradient theo chiều ngang)."""
    w, h = size
    g = np.zeros((h, w), np.uint8)
    idx = np.arange(w if vertical else h)
    band = ((idx // (period // 2)) % 2 * 200 + 20).astype(np.uint8)
    g[:] = band[None, :] if vertical else band[:, None]
    return np.dstack([g, g, g])


# ---------- kích thước ----------
def test_descriptor_length_formula_and_actual_vector_agree():
    assert descriptor_length(ROI_SIZE) == 1620 and descriptor_length(BASE_SIZE) == 5040
    for size in (ROI_SIZE, BASE_SIZE):
        img = np.random.default_rng(0).integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)
        assert hog_features(img, make_hog(size)).shape == (descriptor_length(size),)


def test_size_must_be_multiple_of_cell():
    with pytest.raises(ValueError, match="chia hết"):
        descriptor_length((150, 96))
    with pytest.raises(ValueError, match="chia hết"):
        make_hog((160, 100))


def test_hog_features_dtype_determinism_and_resize_from_native_size():
    img = np.random.default_rng(0).integers(0, 255, (192, 320, 3), dtype=np.uint8)   # cỡ ROI gốc: được thu nhỏ
    hog = make_hog(ROI_SIZE)
    a, b = hog_features(img, hog), hog_features(img, hog)
    assert a.dtype == np.float32 and a.shape == (1620,) and np.array_equal(a, b)


def test_prepare_resizes_to_requested_size_and_is_gray():
    out = prepare(np.zeros((192, 320, 3), np.uint8), ROI_SIZE)
    assert out.shape == (96, 160) and out.ndim == 2


# ---------- histogram hướng theo cell ----------
def test_vertical_edges_vote_for_the_zero_degree_bins():
    gray = stripes(ROI_SIZE, vertical=True)[:, :, 0]
    total = cell_histograms(gray, 16).sum(axis=(0, 1))
    assert set(np.argsort(total)[-2:]) == {0, 8}              # gradient ngang: hướng 0 độ, chia cho bin 0 và bin 8
    assert total[[0, 8]].sum() > 0.95 * total.sum()


def test_horizontal_edges_vote_for_the_ninety_degree_bin():
    gray = stripes(ROI_SIZE, vertical=False)[:, :, 0]
    total = cell_histograms(gray, 16).sum(axis=(0, 1))
    assert int(np.argmax(total)) == 4 and total[4] > 0.95 * total.sum()


def test_diagonal_edges_vote_for_the_matching_bins_and_not_their_mirror():
    """Dốc tăng theo x+y có gradient 45 độ; theo x-y có gradient 135 độ (trục y hướng xuống). Hai hướng phải khác bin."""
    ys, xs = np.mgrid[0:96, 0:160]
    up = (xs + ys).astype(np.float32)                                     # gradient (1, 1): 45 độ
    down = (xs - ys + 100).astype(np.float32)                             # gradient (1, -1): -45 độ = 135 độ
    t_up = cell_histograms(up, 16).sum(axis=(0, 1))
    t_down = cell_histograms(down, 16).sum(axis=(0, 1))
    assert set(np.argsort(t_up)[-2:]) == {1, 2}                           # 45 độ rơi giữa bin 1 và bin 2
    assert set(np.argsort(t_down)[-2:]) == {6, 7}                         # 135 độ rơi giữa bin 6 và bin 7


def test_total_votes_equal_total_gradient_magnitude():
    gray = np.random.default_rng(0).integers(0, 255, (96, 160), dtype=np.uint8)
    gx, gy = gradients(gray)
    assert cell_histograms(gray, 16).sum() == pytest.approx(np.hypot(gx, gy).sum(), rel=1e-4)


def test_stronger_edges_give_larger_votes():
    weak, strong = np.full((96, 160), 100, np.uint8), np.full((96, 160), 100, np.uint8)
    weak[:, 80:], strong[:, 80:] = 120, 220
    assert cell_histograms(strong, 16).sum() > 3 * cell_histograms(weak, 16).sum()


def test_orientation_is_unsigned_light_to_dark_equals_dark_to_light():
    img = stripes(ROI_SIZE, vertical=True)
    hog = make_hog(ROI_SIZE)
    assert cosine(hog_features(img, hog), hog_features(255 - img, hog)) > 0.999


# ---------- chuẩn hoá block ----------
def test_every_textured_block_has_unit_norm():
    rng = np.random.default_rng(0)
    hist = cell_histograms(rng.integers(0, 255, (96, 160), dtype=np.uint8), 16)
    norms = np.linalg.norm(normalize_blocks(hist), axis=2)
    assert np.allclose(norms, 1.0, atol=1e-3)


def test_clipping_limits_how_much_one_bin_can_dominate():
    hist = np.ones((2, 2, 9), np.float32)                       # một block duy nhất, 36 giá trị bằng 1...
    hist[0, 0, 0] = 10.0                                        # ...trừ một bin lớn gấp 10 lần
    out = normalize_blocks(hist)
    assert out.max() < 0.5                                      # không cắt thì bin lớn chiếm ~0.86; cắt ở 0.2 rồi chuẩn hoá còn ~0.37


# ---------- tính chất tổng thể ----------
def test_constant_image_has_zero_descriptor():
    img = np.full((96, 160, 3), 128, np.uint8)
    assert not hog_features(img, make_hog(ROI_SIZE)).any()


def test_vertical_and_horizontal_edges_give_different_descriptors():
    hog = make_hog(ROI_SIZE)
    v = hog_features(stripes(ROI_SIZE, vertical=True), hog)
    h = hog_features(stripes(ROI_SIZE, vertical=False), hog)
    assert cosine(v, h) < 0.5


def test_invariant_to_brightness_offset_and_mostly_to_contrast():
    rng = np.random.default_rng(1)
    base = rng.integers(40, 160, (96, 160, 3), dtype=np.uint8)
    hog = make_hog(ROI_SIZE)
    ref = hog_features(base, hog)
    brighter = hog_features((base + 40).astype(np.uint8), hog)                     # cộng hằng số: gradient không đổi
    lower_contrast = hog_features(((base.astype(float) - 100) * 0.5 + 100).astype(np.uint8), hog)
    assert cosine(ref, brighter) > 0.999
    assert cosine(ref, lower_contrast) > 0.95


def test_grayscale_conversion_uses_every_colour_channel():
    """Cạnh chỉ nằm ở kênh đỏ (BGR: kênh 2) vẫn phải được HOG nhìn thấy sau khi đổi sang xám."""
    img = np.zeros((96, 160, 3), np.uint8)
    img[:, :, 2] = stripes(ROI_SIZE, vertical=True)[:, :, 0]
    assert hog_features(img, make_hog(ROI_SIZE)).any()