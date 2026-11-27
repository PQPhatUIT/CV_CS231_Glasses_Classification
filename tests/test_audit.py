"""Test cho audit.py: phát hiện shortcut và cân lại theo bin."""
import numpy as np
import pandas as pd
import pytest

from glasses.audit import group_auc, image_stats, match_by_bins, single_feature_auc, strip_stats


@pytest.fixture
def biased():
    """Dữ liệu có shortcut: ảnh nhãn 1 có IOD cao hơn; 'noise' không liên quan nhãn."""
    rng = np.random.default_rng(0)
    n = 4000
    label = (rng.random(n) < 0.4).astype(int)
    return pd.DataFrame({"label": label,
                         "iod": rng.normal(110, 20, n) + 15 * label,
                         "noise": rng.normal(0, 1, n)})


# ---------- image_stats ----------
def test_image_stats_sharp_vs_blurred():
    import cv2
    rng = np.random.default_rng(0)
    sharp = rng.integers(0, 255, (64, 64), dtype=np.uint8)
    blurred = cv2.GaussianBlur(sharp, (9, 9), 3)
    assert image_stats(sharp, 10)["lap_var"] > 10 * image_stats(blurred, 10)["lap_var"]


def test_image_stats_constant_image():
    s = image_stats(np.full((32, 32), 120, np.uint8), file_kb=3.5)
    assert s["bright"] == 120 and s["contrast"] == 0 and s["lap_var"] == 0 and s["file_kb"] == 3.5


# ---------- single_feature_auc ----------
def test_single_feature_auc_flags_biased_feature_and_not_noise(biased):
    r = single_feature_auc(biased, ["iod", "noise"]).set_index("feature")
    assert r.loc["iod", "auc"] > 0.65
    assert r.loc["noise", "auc"] < 0.55


def test_single_feature_auc_is_direction_free():
    df = pd.DataFrame({"label": [0, 0, 0, 1, 1, 1], "up": [1, 2, 3, 4, 5, 6], "down": [6, 5, 4, 3, 2, 1]})
    r = single_feature_auc(df, ["up", "down"]).set_index("feature")
    assert r.loc["up", "auc"] == r.loc["down", "auc"] == 1.0
    assert r.loc["up", "cao hơn ở nhãn"] == 1 and r.loc["down", "cao hơn ở nhãn"] == 0


def test_single_feature_auc_tolerates_missing_values(biased):
    biased.loc[::10, "iod"] = np.nan
    r = single_feature_auc(biased, ["iod"])
    assert 0.5 <= r.auc[0] <= 1.0


# ---------- group_auc ----------
def test_group_auc_high_for_biased_and_low_for_noise(biased):
    tr, ev = biased.iloc[:3000], biased.iloc[3000:]
    assert group_auc(["iod"], tr, {"ev": ev})["ev"] > 0.65
    assert group_auc(["noise"], tr, {"ev": ev})["ev"] < 0.57


# ---------- match_by_bins ----------
def test_match_by_bins_removes_the_shortcut(biased):
    before = single_feature_auc(biased, ["iod"]).auc[0]
    matched = match_by_bins(biased, "iod", n_bins=8, seed=1)
    after = single_feature_auc(matched, ["iod"]).auc[0]
    assert before > 0.65 and after < 0.58


def test_match_by_bins_keeps_overall_label_ratio_and_only_removes_rows(biased):
    matched = match_by_bins(biased, "iod", n_bins=8, seed=1)
    assert matched.index.isin(biased.index).all()                 # chỉ bỏ bớt dòng, không tạo dòng mới
    assert len(matched) < len(biased)
    assert matched.label.mean() == pytest.approx(biased.label.mean(), abs=0.02)


def test_match_by_bins_is_deterministic_and_does_not_modify_input(biased):
    snapshot = biased.copy()
    a = match_by_bins(biased, "iod", seed=3)
    b = match_by_bins(biased, "iod", seed=3)
    assert a.index.equals(b.index)
    pd.testing.assert_frame_equal(biased, snapshot)


# ---------- strip_stats ----------
PPI, EYE_ROW = 100.0, 200.0                      # ảnh giả 480x352: đường mắt ở hàng 200, 100 px / IOD


def banded_image():
    """Ảnh 480x352: hàng 20..80 (trán) = 200, hàng 320..400 (mặt dưới) = 50, còn lại = 128."""
    g = np.full((480, 352), 128, np.uint8)
    g[20:80, :] = 200
    g[320:400, :] = 50
    return g


def test_strip_stats_reads_the_requested_rows():
    g = banded_image()
    assert strip_stats(g, EYE_ROW, PPI, -1.8, -1.2)["bright"] == 200     # hàng 20..80
    assert strip_stats(g, EYE_ROW, PPI, 1.2, 2.0)["bright"] == 50        # hàng 320..400


def test_strip_stats_respects_width():
    g = np.full((480, 352), 255, np.uint8)
    g[:, 76:276] = 0                                                     # chỉ ±1 IOD quanh giữa ảnh (cột 76..276) là 0
    assert strip_stats(g, EYE_ROW, PPI, -1.0, 0.0, half_w=1.0)["bright"] == 0


def test_strip_stats_edges_only_where_they_are():
    rng = np.random.default_rng(0)
    g = np.full((480, 352), 128, np.uint8)
    g[180:260, :] = rng.integers(0, 255, (80, 352), dtype=np.uint8)      # "gọng kính": nhiều cạnh quanh đường mắt
    eyes = strip_stats(g, EYE_ROW, PPI, -0.2, 0.6)["lap_var"]
    forehead = strip_stats(g, EYE_ROW, PPI, -1.8, -1.2)["lap_var"]
    assert eyes > 100 and forehead == 0


def test_strip_stats_rejects_strip_outside_image():
    with pytest.raises(ValueError, match="ngoài ảnh"):
        strip_stats(banded_image(), EYE_ROW, PPI, 5.0, 6.0)