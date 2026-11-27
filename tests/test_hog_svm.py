"""Test cho methods/hog_svm.py bằng bộ ảnh tổng hợp: nhãn 1 có hai 'gọng kính' hình chữ nhật quanh mắt."""
import os

import cv2
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from glasses.methods.hog_svm import HogSvm
from glasses.paths import image_path

EYE_ROW = 0.8 * 320 / 3.0                                # hàng đường mắt của ROI 320x192


def make_image(label, rng):
    img = rng.integers(90, 130, (192, 320, 3), dtype=np.uint8)            # nền nhiễu nhẹ
    if label:                                                              # hai khung chữ nhật tối quanh hai mắt
        for cx in (107, 213):
            cv2.rectangle(img, (cx - 40, int(EYE_ROW) - 28), (cx + 40, int(EYE_ROW) + 28), (15, 15, 15), 4)
    return img


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    rng = np.random.default_rng(0)
    rows = []
    for i in range(160):
        split = "train" if i < 100 else ("val" if i < 130 else "test")
        label = int(i % 2)
        name = f"{i:06d}.jpg"
        path = image_path(str(root), "roi", split, label, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        cv2.imwrite(path, make_image(label, rng))
        rows.append({"name": name, "split": split, "label": label, "cluster": i})
    df = pd.DataFrame(rows)
    return str(root), df[df.split == "train"], df[df.split == "val"], df[df.split == "test"]


@pytest.fixture(scope="module")
def fitted(dataset):
    root, tr, va, te = dataset
    return HogSvm(root, eye_row={"roi": EYE_ROW}).fit(tr, va, "roi")


def test_fit_then_predict_separates_the_classes(dataset, fitted):
    _, _, _, te = dataset
    p = fitted.predict_score(te, "roi")
    assert p.shape == (len(te),) and ((p >= 0) & (p <= 1)).all()
    assert roc_auc_score(te.label, p) > 0.95


def test_val_report_lists_every_c_and_best_c_is_smallest_among_ties(fitted):
    r = fitted.val_report
    assert list(r.C) == [0.01, 0.1, 1.0, 10.0]
    top = r.val_auc.max()
    assert fitted.best_c == r[r.val_auc >= top - 1e-12].C.min()            # hoà AUC -> C nhỏ nhất (mô hình đơn giản nhất)


def test_predictions_are_deterministic(dataset):
    root, tr, va, te = dataset
    a = HogSvm(root).fit(tr, va, "roi").predict_score(te, "roi")
    b = HogSvm(root).fit(tr, va, "roi").predict_score(te, "roi")
    assert np.allclose(a, b)


def test_transform_receives_index_and_eye_row(dataset, fitted):
    _, _, _, te = dataset
    seen = []

    def spy(img, idx, eye_row):
        seen.append((idx, eye_row))
        return img

    fitted.predict_score(te, "roi", transform=spy)
    assert [i for i, _ in seen] == list(range(len(te)))
    assert all(e == EYE_ROW for _, e in seen)


def test_destroying_the_image_drops_performance_to_chance(dataset, fitted):
    _, _, _, te = dataset
    flat = lambda img, idx, eye_row: np.full_like(img, int(img.mean()))
    assert roc_auc_score(te.label, fitted.predict_score(te, "roi", transform=flat)) < 0.6


def test_transform_without_eye_row_is_rejected(dataset, fitted):
    root, _, _, te = dataset
    with pytest.raises(ValueError, match="eye_row"):
        HogSvm(root).features(te, "roi", transform=lambda img, idx, eye_row: img)


def test_predict_before_fit_fails(dataset):
    root, _, _, te = dataset
    with pytest.raises(RuntimeError, match="chưa fit"):
        HogSvm(root).predict_score(te, "roi")