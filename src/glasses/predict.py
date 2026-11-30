"""Đường ống suy luận cho ảnh mới: tìm mắt -> kiểm tra chất lượng -> cắt ROI -> các mô hình -> kết luận."""
from dataclasses import dataclass, field

import numpy as np

from glasses.crops import roi_crop


@dataclass
class Policy:
    """Ngưỡng chất lượng. Dưới đây là mức ảnh huấn luyện đã được lọc (V12); vượt ngưỡng chỉ CẢNH BÁO, trừ mặt phụ/không có mặt."""
    min_iod_px: float = 100.0
    max_abs_yaw_pitch: float = 30.0
    max_second_face_ratio: float = 0.25
    min_coverage: float = 0.90


@dataclass
class Result:
    status: str
    message: str
    warnings: list = field(default_factory=list)
    scores: dict = field(default_factory=dict)
    decisions: dict = field(default_factory=dict)
    label: str = None
    roi: np.ndarray = None
    eyes: tuple = None
    metrics: dict = field(default_factory=dict)


class GlassesPredictor:
    """Ghép bộ phát hiện mắt, hàm cắt ROI và các mô hình đã huấn luyện."""

    def __init__(self, analyzer, models, thresholds, geometry, policy=None, primary=None):
        missing = [n for n in models if n not in thresholds]
        if missing:
            raise ValueError(f"thiếu ngưỡng cho mô hình: {missing}")
        self.analyzer, self.models, self.thresholds = analyzer, models, thresholds
        self.geometry, self.policy = geometry, policy or Policy()
        self.primary = primary or next(iter(models))

    def predict(self, img_bgr):
        m = self.analyzer.analyze(img_bgr) or {}
        if m.get("status") != "ok":
            return Result("rejected", "Không tìm thấy khuôn mặt trong ảnh.", metrics=m)
        if m.get("second_ratio", 0.0) >= self.policy.max_second_face_ratio:
            return Result("rejected", "Ảnh có nhiều khuôn mặt: hãy dùng ảnh chỉ có một người.", metrics=m)

        warnings = self._quality_warnings(m)
        g = self.geometry
        roi, coverage = roi_crop(
            img_bgr, m["r_eye"], m["l_eye"],
            g["up"], g["down"], g["half_w"], g["out_w"]
        )
        if coverage < self.policy.min_coverage:
            warnings.append(f"Vùng quanh mắt bị cắt bởi mép ảnh (chỉ {coverage:.0%} nằm trong ảnh).")

        scores = {name: float(model.predict_images([roi], "roi")[0]) for name, model in self.models.items()}
        decisions = {name: scores[name] >= self.thresholds[name] for name in scores}
        label = "glasses" if decisions[self.primary] else "no_glasses"
        metrics = {**m, "coverage": float(coverage)}
        return Result("ok", "", warnings, scores, decisions, label, roi,
                      (m.get("r_eye"), m.get("l_eye")), metrics)

    def _quality_warnings(self, m):
        p, warnings = self.policy, []
        iod = m.get("iod", float("nan"))
        if not np.isfinite(iod) or iod < p.min_iod_px:
            warnings.append(
                f"Khuôn mặt nhỏ (khoảng cách hai mắt {iod:.0f}px < {p.min_iod_px:.0f}px): kết quả kém tin cậy."
                if np.isfinite(iod) else "Không đo được khoảng cách hai mắt (IOD): kết quả kém tin cậy."
            )
        yaw = m.get("yaw", float("nan"))
        pitch = m.get("pitch", float("nan"))
        if (not np.isfinite(yaw) or not np.isfinite(pitch)
                or abs(yaw) > p.max_abs_yaw_pitch
                or abs(pitch) > p.max_abs_yaw_pitch):
            warnings.append(
                f"Đầu quay/cúi nhiều (yaw {yaw:.1f}°, pitch {pitch:.1f}°): nên chụp gần chính diện."
                if np.isfinite(yaw) and np.isfinite(pitch)
                else "Không đo được yaw/pitch: nên chụp gần chính diện."
            )
        return warnings
