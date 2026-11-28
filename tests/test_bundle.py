"""Test cho bundle.py: ghi và nạp bộ mô hình (phần không cần torch)."""
import json

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from glasses.bundle import MANIFEST, load_predictor, save_bundle
from glasses.methods.hog_svm import HogSvm

GEO = {"up": 0.8, "down": 1.0, "half_w": 1.5, "out_w": 320}


def tiny_hog_model():
    """HogSvm đã fit trên dữ liệu ngẫu nhiên nhỏ, đủ để ghi/nạp và dự đoán."""
    rng = np.random.default_rng(0)
    m = HogSvm("/unused")
    x, y = rng.normal(size=(40, 1620)), np.array([0, 1] * 20)
    m.model = LinearSVC(dual="auto").fit(x, y)
    m.calibrator = LogisticRegression().fit(m.model.decision_function(x).reshape(-1, 1), y)
    return m


def test_save_then_load_roundtrip_gives_identical_predictions(tmp_path):
    model = tiny_hog_model()
    save_bundle(tmp_path, {"hog_svm": 0.42}, GEO, hog_model=model, meta={"dataset": "v12"})
    p = load_predictor(tmp_path, analyzer=None)
    img = np.random.default_rng(1).integers(0, 255, (192, 320, 3), dtype=np.uint8)
    assert np.allclose(model.predict_images([img]), p.models["hog_svm"].predict_images([img]))
    assert p.thresholds == {"hog_svm": 0.42} and p.geometry == GEO and p.primary == "hog_svm"


def test_manifest_records_thresholds_geometry_and_meta(tmp_path):
    save_bundle(tmp_path, {"hog_svm": 0.42}, GEO, hog_model=tiny_hog_model(), meta={"dataset": "v12"})
    info = json.load(open(tmp_path / MANIFEST, encoding="utf-8"))
    assert info["thresholds"] == {"hog_svm": 0.42} and info["geometry"] == GEO and info["meta"]["dataset"] == "v12"


def test_bundle_needs_at_least_one_model_and_a_threshold_for_each(tmp_path):
    with pytest.raises(ValueError, match="ít nhất một mô hình"):
        save_bundle(tmp_path, {}, GEO)
    with pytest.raises(ValueError, match="thiếu ngưỡng"):
        save_bundle(tmp_path, {}, GEO, hog_model=tiny_hog_model())
