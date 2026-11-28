"""Test cho methods/cnn.py: phần cần torch (dựng mạng, fit, predict). Tự bỏ qua nếu máy không có torch; chạy trên Colab."""
import os

import cv2
import numpy as np
import pandas as pd
import pytest

from glasses.methods.cnn import CnnMethod
from glasses.paths import image_path

torch = pytest.importorskip("torch")
EYE_ROW = 0.8 * 320 / 3.0


def make_image(label, rng):
    img = rng.integers(90, 130, (192, 320, 3), dtype=np.uint8)
    if label:
        for cx in (107, 213):
            cv2.rectangle(img, (cx - 40, int(EYE_ROW) - 28), (cx + 40, int(EYE_ROW) + 28), (15, 15, 15), 4)
    return img


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("cnn_data")
    rng = np.random.default_rng(0)
    rows = []
    for i in range(48):
        split = "train" if i < 32 else "val"
        label, name = i % 2, f"{i:06d}.jpg"
        path = image_path(str(root), "roi", split, label, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        cv2.imwrite(path, make_image(label, rng))
        rows.append({"name": name, "split": split, "label": label, "cluster": i})
    df = pd.DataFrame(rows)
    return str(root), df[df.split == "train"], df[df.split == "val"]


def tiny(root, **kw):
    return CnnMethod(root, pretrained=False, epochs=2, batch={"roi": 8, "base": 8}, num_workers=0,
                     device="cpu", eye_row={"roi": EYE_ROW}, **kw)


def test_build_model_has_a_single_logit_output():
    from glasses.methods.cnn import build_model
    out = build_model("resnet18", pretrained=False)(torch.zeros(2, 3, 64, 64))
    assert tuple(out.shape) == (2, 1)


def test_build_model_rejects_unknown_arch():
    from glasses.methods.cnn import build_model
    with pytest.raises(ValueError, match="arch"):
        build_model("vgg", pretrained=False)


def test_fit_predict_returns_probabilities_for_every_row(dataset):
    root, tr, va = dataset
    m = tiny(root).fit(tr, va, "roi")
    p = m.predict_score(va, "roi")
    assert p.shape == (len(va),) and ((p >= 0) & (p <= 1)).all()
    assert list(m.history.columns) == ["epoch", "train_loss", "val_loss", "val_auc"]
    assert m.best_epoch in (1, 2)


def test_transform_receives_index_and_eye_row(dataset):
    root, tr, va = dataset
    m = tiny(root).fit(tr, va, "roi")
    seen = []

    def spy(img, idx, eye_row):
        seen.append((idx, eye_row))
        return img

    m.predict_score(va, "roi", transform=spy)
    assert [i for i, _ in seen] == list(range(len(va))) and all(e == EYE_ROW for _, e in seen)


def test_transform_without_eye_row_is_rejected(dataset):
    root, tr, va = dataset
    m = tiny(root).fit(tr, va, "roi")
    m.eye_row = None
    with pytest.raises(ValueError, match="eye_row"):
        m.predict_score(va, "roi", transform=lambda img, idx, eye_row: img)


def test_from_checkpoint_and_predict_images_match_predict_score(dataset, tmp_path):
    root, tr, va = dataset
    m = tiny(root, ckpt_dir=str(tmp_path)).fit(tr, va, "roi")
    from glasses.methods.cnn import CnnMethod
    loaded = CnnMethod.from_checkpoint(str(tmp_path / "cnn_resnet18_roi.pt"), device="cpu")
    imgs = [cv2.imread(image_path(root, "roi", r.split, r.label, r.name)) for r in va.itertuples()]
    assert np.allclose(loaded.predict_images(imgs), m.predict_score(va, "roi"), atol=1e-4)
    assert loaded.predict_images([]).shape == (0,)
