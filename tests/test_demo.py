"""Test cho demo.py: hình học khung ROI, chú thích ảnh, văn bản kết quả."""
import numpy as np
import pytest

from glasses.demo import annotate, format_result, roi_corners
from glasses.predict import Result

GEO = {"up": 0.8, "down": 1.0, "half_w": 1.5, "out_w": 320}


def ok_result(label="glasses", scores=None, decisions=None, warnings=None):
    scores = scores or {"cnn": 0.97, "hog_svm": 0.88}
    decisions = decisions or {k: v >= 0.5 for k, v in scores.items()}
    return Result("ok", "", warnings or [], scores, decisions, label, np.zeros((192, 320, 3), np.uint8),
                  ((225.0, 300.0), (375.0, 300.0)))


def test_roi_corners_for_horizontal_eyes():
    c = roi_corners((225, 300), (375, 300), up=0.8, down=1.0, half_w=1.5)
    assert np.allclose(c, [[75, 180], [525, 180], [525, 450], [75, 450]])         # IOD = 150


def test_roi_corners_follow_the_tilt_of_the_eyes():
    c = roi_corners((0, 0), (100, 100), up=1.0, down=1.0, half_w=1.0)             # đường mắt nghiêng 45 độ
    side_a, side_b = np.linalg.norm(c[1] - c[0]), np.linalg.norm(c[3] - c[0])
    assert side_a == pytest.approx(2 * np.hypot(100, 100)) and side_b == pytest.approx(2 * np.hypot(100, 100))
    assert not np.allclose(c[0, 1], c[1, 1])                                       # cạnh trên không nằm ngang


def test_annotate_draws_on_a_copy_and_leaves_rejected_images_alone():
    img = np.zeros((600, 600, 3), np.uint8)
    out = annotate(img, ok_result(), GEO)
    assert out.shape == img.shape and out.any() and not img.any()
    assert np.array_equal(annotate(img, Result("rejected", "x"), GEO), img)


def test_format_result_shows_label_probabilities_and_models():
    md = format_result(ok_result())
    assert "Có đeo kính" in md and "97.0%" in md and "88.0%" in md and "HOG + SVM" in md


def test_format_result_flags_disagreement_and_warnings():
    md = format_result(ok_result(scores={"cnn": 0.9, "hog_svm": 0.1}, warnings=["Khuôn mặt nhỏ"]))
    assert "không đồng ý" in md and "Khuôn mặt nhỏ" in md
    assert "không đồng ý" not in format_result(ok_result())


def test_format_result_for_rejected_image_explains_why():
    md = format_result(Result("rejected", "Không tìm thấy khuôn mặt trong ảnh."))
    assert "Không đưa ra được kết luận" in md and "Không tìm thấy" in md
