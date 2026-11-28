"""Test cho landmarks.py: các phần thuần (không cần MediaPipe)."""
import math

import numpy as np
import pytest

from glasses.landmarks import (EYE_A, EYE_B, detection_scale, eye_metrics, face_width, head_pose, pick_main_face)


def face(x0, x1, n=478):
    """Mảng landmark giả có bề rộng x1 - x0."""
    pts = np.zeros((n, 2), np.float32)
    pts[:, 0] = np.linspace(x0, x1, n)
    return pts


def rotation_y(deg):
    t = math.radians(deg)
    m = np.eye(4)
    m[:3, :3] = [[math.cos(t), 0, math.sin(t)], [0, 1, 0], [-math.sin(t), 0, math.cos(t)]]
    return m


def rotation_x(deg):
    t = math.radians(deg)
    m = np.eye(4)
    m[:3, :3] = [[1, 0, 0], [0, math.cos(t), -math.sin(t)], [0, math.sin(t), math.cos(t)]]
    return m


def test_face_width():
    assert face_width(face(100, 340)) == pytest.approx(240)


def test_pick_main_face_returns_largest_and_second_ratio():
    main, second = pick_main_face([face(0, 100), face(0, 300), face(0, 150)])
    assert main == 1 and second == pytest.approx(0.5)


def test_pick_main_face_single_face_has_zero_second_ratio():
    assert pick_main_face([face(0, 200)]) == (0, 0.0)


def test_head_pose_frontal_is_zero():
    assert head_pose(np.eye(4)) == pytest.approx((0.0, 0.0), abs=1e-6)


def test_head_pose_recovers_yaw_and_pitch_regardless_of_sign():
    for sign in (1, -1):
        yaw, pitch = head_pose(rotation_y(sign * 25))
        assert yaw == pytest.approx(25, abs=1e-4) and pitch == pytest.approx(0, abs=1e-4)
        yaw, pitch = head_pose(rotation_x(sign * 15))
        assert pitch == pytest.approx(15, abs=1e-4) and yaw == pytest.approx(0, abs=1e-4)


def test_eye_metrics_distance_and_roll():
    pts = np.zeros((478, 2), np.float32)
    pts[EYE_A], pts[EYE_B] = (100, 200), (100 + 120, 200 + 120 * math.tan(math.radians(10)))
    m = eye_metrics(pts)
    assert m["iod"] == pytest.approx(120 / math.cos(math.radians(10)), rel=1e-4)
    assert m["roll"] == pytest.approx(10, abs=1e-3)
    assert tuple(m["r_eye"]) == (100, 200)                 # mắt bên TRÁI ảnh là điểm đầu


def test_detection_scale_enlarges_small_and_shrinks_huge_images():
    assert detection_scale(200, 300) == pytest.approx(256 / 200)
    assert detection_scale(3000, 4000) == pytest.approx(1280 / 4000)
    assert detection_scale(600, 800) == 1.0
