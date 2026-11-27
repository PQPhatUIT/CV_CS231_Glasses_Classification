"""Test cho paths.py và giao diện Method."""
import pandas as pd
import pytest

from glasses.methods.base import Method
from glasses.paths import image_path, row_path


def test_image_path_layout():
    assert image_path("/data", "roi", "train", 1, "000007.jpg") == "/data/roi/train/1/000007.jpg"


def test_image_path_accepts_float_label_from_pandas():
    assert image_path("/data", "roi", "test", 1.0, "a.jpg") == "/data/roi/test/1/a.jpg"


def test_image_path_rejects_unknown_kind():
    with pytest.raises(ValueError, match="roi"):
        image_path("/data", "face", "train", 0, "a.jpg")


def test_row_path_matches_image_path():
    row = next(pd.DataFrame({"name": ["a.jpg"], "split": ["val"], "label": [0]}).itertuples())
    assert row_path("/d", "base", row) == image_path("/d", "base", "val", 0, "a.jpg")


def test_method_interface_must_be_implemented_by_subclasses():
    m = Method("/data")
    with pytest.raises(NotImplementedError):
        m.fit(None, None, "roi")
    with pytest.raises(NotImplementedError):
        m.predict_score(None, "roi")
    assert m.data_root == "/data"