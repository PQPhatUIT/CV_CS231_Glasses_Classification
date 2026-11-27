"""Lọc ảnh theo 5 điều kiện của quy ước V12."""
import pandas as pd


def assign_reasons(lm, min_iod_px, max_abs_yaw_pitch, second_face_ratio, require_baseline_fit):
    """Gán cho mỗi ảnh một nhãn: 'pass' hoặc LÝ DO ĐẦU TIÊN khiến nó bị loại.

    Các điều kiện áp dụng lần lượt, mỗi ảnh chỉ tính một lý do (đúng thứ tự tầng của V12):
      status != ok -> 2_mat_phu -> 3_iod_thap -> 4_goc_yaw_pitch -> 5_thieu_le
    Giá trị thiếu (NaN) ở yaw/pitch bị coi là không đạt (loại).
    """
    reasons = pd.Series("pass", index=lm.index, dtype="object")
    not_ok = lm["status"] != "ok"
    reasons[not_ok] = lm.loc[not_ok, "status"]

    fit_col = "base_in" if require_baseline_fit else "roi_in"
    angle_ok = (lm["yaw"] <= max_abs_yaw_pitch) & (lm["pitch"] <= max_abs_yaw_pitch)   # NaN -> False
    checks = [
        ("2_mat_phu", lm["second_ratio"] >= second_face_ratio),
        ("3_iod_thap", lm["iod"] < min_iod_px),
        ("4_goc_yaw_pitch", ~angle_ok),
        ("5_thieu_le_" + ("baseline" if require_baseline_fit else "roi"), lm[fit_col] != True),
    ]
    for name, bad in checks:
        reasons[(reasons == "pass") & bad] = name
    return reasons