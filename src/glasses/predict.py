"""Đường ống suy luận cho ảnh mới: tìm mắt -> kiểm tra chất lượng -> cắt ROI -> các mô hình -> kết luận."""
from dataclasses import dataclass, field

import numpy as np

from glasses.crops import roi_crop


@dataclass
class Policy:
    """Ngưỡng chất lượng. Dưới đây là mức ảnh huấn luyện đã được lọc (V12); vượt ngưỡng chỉ CẢNH BÁO, trừ mặt phụ/không có mặt."""
    min_iod_px: float = 100.0            # khoảng cách hai mắt tối thiểu; nhỏ hơn thì ROI phải phóng to nên mờ
    max_abs_yaw_pitch: float = 30.0      # độ; ảnh huấn luyện chỉ gồm đầu quay trong khoảng này
    max_second_face_ratio: float = 0.25  # có mặt thứ hai lớn từ mức này thì từ chối (không biết người nào cần xét)
    min_coverage: float = 0.90           # tỉ lệ vùng ROI nằm trong ảnh; thấp hơn nghĩa là vùng mắt sát mép ảnh


@dataclass
class Result:
    status: str                                   # "ok" hoặc "rejected"
    message: str
    warnings: list = field(default_factory=list)
    scores: dict = field(default_factory=dict)     # tên mô hình -> xác suất đeo kính
    decisions: dict = field(default_factory=dict)  # tên mô hình -> True nếu xác suất >= ngưỡng
    label: str = None                              # "glasses" / "no_glasses" theo mô hình chính
    roi: np.ndarray = None
    eyes: tuple = None
    metrics: dict = field(default_factory=dict)


class GlassesPredictor:
    """Ghép bộ phát hiện mắt, hàm cắt ROI và các mô hình đã huấn luyện.

    analyzer:   đối tượng có analyze(img_bgr) -> dict (xem glasses.landmarks).
    models:     {tên: mô hình có predict_images(list ảnh ROI BGR, "roi") -> mảng xác suất}.
    thresholds: {tên: ngưỡng chọn trên Val}.
    geometry:   {"up", "down", "half_w", "out_w"} của ROI, ĐÚNG như lúc huấn luyện.
    primary:    mô hình quyết định nhãn cuối cùng (mặc định mô hình đầu tiên).
    """

    def __init__(self, analyzer, models, thresholds, geometry, policy=None, primary=None):
        missing = [n for n in models if n not in thresholds]
        if missing:
            raise ValueError(f"thiếu ngưỡng cho mô hình: {missing}")
        self.analyzer, self.models, self.thresholds = analyzer, models, thresholds
        self.geometry, self.policy = geometry, policy or Policy()
        self.primary = primary or next(iter(models))

    def predict(self, img_bgr):
        m = self.analyzer.analyze(img_bgr)
        if m.get("status") != "ok":
            return Result("rejected", "Không tìm thấy khuôn mặt trong ảnh.", metrics=m)
        if m["second_ratio"] >= self.policy.max_second_face_ratio:
            return Result("rejected", "Ảnh có nhiều khuôn mặt: hãy dùng ảnh chỉ có một người.", metrics=m)

        warnings = self._quality_warnings(m)
        g = self.geometry
        roi, coverage = roi_crop(img_bgr, m["r_eye"], m["l_eye"], g["up"], g["down"], g["half_w"], g["out_w"])
        if coverage < self.policy.min_coverage:
            warnings.append(f"Vùng quanh mắt bị cắt bởi mép ảnh (chỉ {coverage:.0%} nằm trong ảnh).")

        scores = {name: float(model.predict_images([roi], "roi")[0]) for name, model in self.models.items()}
        decisions = {name: scores[name] >= self.thresholds[name] for name in scores}
        label = "glasses" if decisions[self.primary] else "no_glasses"
        m = {**m, "coverage": coverage}
        return Result("ok", "", warnings, scores, decisions, label, roi, (m["r_eye"], m["l_eye"]), m)

    def _quality_warnings(self, m):
        p, w = self.policy, []
        if m["iod"] < p.min_iod_px:
            w.append(f"Khuôn mặt nhỏ (khoảng cách hai mắt {m['iod']:.0f}px < {p.min_iod_px:.0f}px): kết quả kém tin cậy.")
        yaw, pitch = m.get("yaw", float("nan")), m.get("pitch", float("nan"))
        if not (yaw <= p.max_abs_yaw_pitch and pitch <= p.max_abs_yaw_pitch):      # NaN cũng bị cảnh báo
            w.append(f"Đầu quay nhiều (yaw {yaw:.0f}°, pitch {pitch:.0f}°): nên chụp thẳng mặt.")
        return w
