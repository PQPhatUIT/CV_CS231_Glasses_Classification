"""Test cho filtering.py: thứ tự tầng lọc và cách xử lý giá trị thiếu."""
import numpy as np
import pandas as pd

from glasses.filtering import assign_reasons

KW = dict(min_iod_px=100, max_abs_yaw_pitch=30, second_face_ratio=0.25, require_baseline_fit=True)


def row(**over):
    """Một ảnh đạt mọi điều kiện, ghi đè các trường cần thử."""
    base = dict(status="ok", second_ratio=0.0, iod=120.0, yaw=5.0, pitch=5.0, roi_in=True, base_in=True)
    base.update(over)
    return base


def reasons(rows, **kw):
    return assign_reasons(pd.DataFrame(rows), **{**KW, **kw}).tolist()


def test_good_image_passes():
    assert reasons([row()]) == ["pass"]


def test_each_condition_rejects_with_its_own_reason():
    rows = [row(status="no_face"), row(second_ratio=0.3), row(iod=80.0),
            row(yaw=45.0), row(pitch=40.0), row(base_in=False)]
    assert reasons(rows) == ["no_face", "2_mat_phu", "3_iod_thap",
                             "4_goc_yaw_pitch", "4_goc_yaw_pitch", "5_thieu_le_baseline"]


def test_only_first_failing_reason_is_counted():
    # Vừa có mặt phụ, vừa IOD thấp, vừa nghiêng: chỉ tính lý do đầu tiên
    assert reasons([row(second_ratio=0.5, iod=50.0, yaw=60.0)]) == ["2_mat_phu"]
    assert reasons([row(iod=50.0, yaw=60.0)]) == ["3_iod_thap"]


def test_missing_pose_is_rejected():
    assert reasons([row(yaw=np.nan)]) == ["4_goc_yaw_pitch"]


def test_failed_detection_rows_with_nan_fields_keep_their_status():
    r = row(status="no_face", iod=np.nan, yaw=np.nan, pitch=np.nan, second_ratio=np.nan)
    assert reasons([r]) == ["no_face"]


def test_boundaries_are_inclusive_as_in_v12():
    # IOD đúng bằng ngưỡng: đạt; yaw đúng 30: đạt; mặt phụ đúng 0.25: bị loại
    assert reasons([row(iod=100.0, yaw=30.0, pitch=30.0)]) == ["pass"]
    assert reasons([row(second_ratio=0.25)]) == ["2_mat_phu"]


def test_require_baseline_fit_switches_checked_column():
    r = row(base_in=False, roi_in=True)
    assert reasons([r], require_baseline_fit=True) == ["5_thieu_le_baseline"]
    assert reasons([r], require_baseline_fit=False) == ["pass"]