"""Test cho predict.py: luồng xử lý bằng bộ phát hiện giả; cộng một bài kiểm tra từ đầu đến cuối với HOG+SVM thật."""
import os

import cv2
import numpy as np
import pandas as pd
import pytest

from glasses.crops import roi_crop
from glasses.methods.hog_svm import HogSvm
from glasses.paths import image_path
from glasses.predict import GlassesPredictor, Policy

GEO = {"up": 0.8, "down": 1.0, "half_w": 1.5, "out_w": 320}
PPI = 320 / 3.0


class FakeAnalyzer:
    """Trả về số đo định sẵn thay cho MediaPipe."""
    def __init__(self, **metrics):
        self.metrics = {"status": "ok", "n_faces": 1, "second_ratio": 0.0, "iod": 150.0, "yaw": 5.0, "pitch": 5.0,
                        "r_eye": np.array([225.0, 300.0]), "l_eye": np.array([375.0, 300.0]), **metrics}

    def analyze(self, img):
        return self.metrics


class FakeModel:
    def __init__(self, p): self.p = p
    def predict_images(self, images, kind="roi"): return np.full(len(images), self.p)


def image(h=600, w=600):
    return np.random.default_rng(0).integers(0, 255, (h, w, 3), dtype=np.uint8)


def predictor(analyzer, **kw):
    return GlassesPredictor(analyzer, {"cnn": FakeModel(0.9), "hog_svm": FakeModel(0.2)},
                            {"cnn": 0.5, "hog_svm": 0.5}, GEO, **kw)


# ---------- luồng xử lý ----------
def test_no_face_is_rejected():
    r = predictor(FakeAnalyzer(status="no_face")).predict(image())
    assert r.status == "rejected" and "khuôn mặt" in r.message and r.roi is None


def test_second_large_face_is_rejected():
    r = predictor(FakeAnalyzer(second_ratio=0.4)).predict(image())
    assert r.status == "rejected" and "nhiều khuôn mặt" in r.message


def test_ok_result_has_roi_scores_decisions_and_label_from_primary_model():
    r = predictor(FakeAnalyzer(), primary="cnn").predict(image())
    assert r.status == "ok" and r.roi.shape == (192, 320, 3)
    assert r.scores == {"cnn": 0.9, "hog_svm": 0.2}
    assert r.decisions == {"cnn": True, "hog_svm": False} and r.label == "glasses"
    assert r.warnings == []


def test_primary_model_decides_the_label():
    assert predictor(FakeAnalyzer(), primary="hog_svm").predict(image()).label == "no_glasses"


def test_decision_threshold_is_inclusive():
    p = GlassesPredictor(FakeAnalyzer(), {"cnn": FakeModel(0.5)}, {"cnn": 0.5}, GEO)
    assert p.predict(image()).label == "glasses"


def test_small_face_and_large_pose_only_warn():
    r = predictor(FakeAnalyzer(iod=60.0, yaw=40.0)).predict(image())
    assert r.status == "ok" and len(r.warnings) == 2


def test_missing_pose_gives_a_warning():
    r = predictor(FakeAnalyzer(yaw=float("nan"), pitch=float("nan"))).predict(image())
    assert any("quay" in w for w in r.warnings)


def test_eyes_near_the_border_warn_about_coverage():
    r = predictor(FakeAnalyzer(r_eye=np.array([225.0, 20.0]), l_eye=np.array([375.0, 20.0]))).predict(image())
    assert any("mép ảnh" in w for w in r.warnings)


def test_roi_crop_gets_the_left_eye_first_and_the_training_geometry(monkeypatch):
    """Ảnh mẫu giả đối xứng nên không phân biệt được ROI bị lật 180 độ: kiểm tra trực tiếp thứ tự mắt và hình học truyền cho roi_crop."""
    import glasses.predict as P
    calls = []
    real = P.roi_crop
    monkeypatch.setattr(P, "roi_crop", lambda *a, **k: calls.append(a) or real(*a, **k))
    a = FakeAnalyzer()
    predictor(a).predict(image())
    _, r_eye, l_eye, up, down, half_w, out_w = calls[0]
    assert np.array_equal(r_eye, a.metrics["r_eye"]) and np.array_equal(l_eye, a.metrics["l_eye"])
    assert r_eye[0] < l_eye[0]                                        # mắt bên TRÁI ảnh đi trước
    assert (up, down, half_w, out_w) == (0.8, 1.0, 1.5, 320)


def test_every_model_needs_a_threshold():
    with pytest.raises(ValueError, match="thiếu ngưỡng"):
        GlassesPredictor(FakeAnalyzer(), {"cnn": FakeModel(0.5)}, {}, GEO)


# ---------- từ đầu đến cuối: ảnh gốc -> ROI -> HOG+SVM thật ----------
def raw_face(glasses, rng, angle_deg=10.0):
    """Ảnh gốc 600x600 giả; hai mắt nghiêng angle_deg; nếu có kính thì vẽ hai khung chữ nhật quanh mắt."""
    img = rng.integers(90, 130, (600, 600, 3), dtype=np.uint8)
    c, t, iod = np.array([300.0, 300.0]), np.deg2rad(angle_deg), 150.0
    u, v = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)])
    r_eye, l_eye = c - 0.5 * iod * u, c + 0.5 * iod * u
    if glasses:
        for e in (r_eye, l_eye):
            box = np.array([e + sx * 55 * u + sy * 38 * v for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            cv2.polylines(img, [box.astype(np.int32)], True, (15, 15, 15), 5)
    return img, r_eye, l_eye


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("e2e")
    rng = np.random.default_rng(1)
    rows = []
    for i in range(120):
        split, label, name = ("train" if i < 80 else "val"), i % 2, f"{i:06d}.jpg"
        img, r_eye, l_eye = raw_face(bool(label), rng, angle_deg=float(rng.uniform(-15, 15)))
        roi, _ = roi_crop(img, r_eye, l_eye, **{k: GEO[k] for k in ("up", "down", "half_w")}, out_w=GEO["out_w"])
        path = image_path(str(root), "roi", split, label, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        cv2.imwrite(path, roi)
        rows.append({"name": name, "split": split, "label": label, "cluster": i})
    df = pd.DataFrame(rows)
    return HogSvm(str(root)).fit(df[df.split == "train"], df[df.split == "val"], "roi")


def test_end_to_end_distinguishes_glasses_from_no_glasses(trained):
    rng = np.random.default_rng(99)
    for glasses in (True, False):
        img, r_eye, l_eye = raw_face(glasses, rng, angle_deg=-8.0)               # góc chưa gặp lúc huấn luyện
        analyzer = FakeAnalyzer(r_eye=r_eye, l_eye=l_eye)
        p = GlassesPredictor(analyzer, {"hog_svm": trained}, {"hog_svm": 0.5}, GEO)
        res = p.predict(img)
        assert res.status == "ok" and (res.label == "glasses") == glasses, res.scores
