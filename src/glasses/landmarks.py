"""Tìm tâm hai mắt, tư thế đầu và mặt phụ trên ảnh gốc (MediaPipe FaceLandmarker).

Phần thuần (chọn mặt chính, tính tư thế, số đo mắt) test được không cần MediaPipe; lớp MediaPipeFaceAnalyzer
nạp mediapipe khi cần, cài đặt giống bước phân tích trong notebook 1 (đã chạy trên 47.917 ảnh).
"""
import math
import os
import urllib.request

import cv2
import numpy as np

EYE_A, EYE_B = 468, 473          # tâm mắt bên TRÁI ảnh và bên PHẢI ảnh (chỉ số landmark của MediaPipe)
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/"
             "float16/1/face_landmarker.task")


def face_width(pts):
    """Bề rộng khuôn mặt (pixel) từ mảng điểm (n, 2)."""
    return float(np.ptp(pts[:, 0]))


def pick_main_face(faces):
    """Chỉ số mặt lớn nhất và tỉ lệ bề rộng của mặt lớn thứ hai so với mặt chính (0 nếu chỉ có một mặt)."""
    widths = [face_width(f) for f in faces]
    main = int(np.argmax(widths))
    second = max([w / widths[main] for j, w in enumerate(widths) if j != main], default=0.0)
    return main, float(second)


def head_pose(matrix):
    """(yaw, pitch) theo giá trị tuyệt đối, đơn vị độ, từ ma trận biến đổi khuôn mặt 4x4 của MediaPipe."""
    r = np.array(matrix, dtype=float)[:3, :3]
    r = r / np.linalg.norm(r, axis=0)
    f = r[:, 2]                                         # vector hướng nhìn; dùng độ lớn nên không phụ thuộc quy ước dấu
    return (math.degrees(math.atan2(abs(f[0]), abs(f[2]))), math.degrees(math.atan2(abs(f[1]), abs(f[2]))))


def eye_metrics(pts):
    """Tâm hai mắt, khoảng cách hai mắt (IOD) và góc nghiêng đường nối hai mắt (độ) từ mảng landmark (478, 2)."""
    a, b = pts[EYE_A], pts[EYE_B]
    return {"r_eye": a, "l_eye": b, "iod": float(np.linalg.norm(b - a)),
            "roll": math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))}


def detection_scale(h, w, min_side=256, max_side=1280):
    """Hệ số đổi cỡ ảnh CHỈ để detect: phóng to ảnh quá nhỏ, thu nhỏ ảnh quá lớn (toạ độ chuẩn hoá nên không ảnh hưởng kết quả)."""
    if min(h, w) < min_side:
        return min_side / min(h, w)
    if max(h, w) > max_side:
        return max_side / max(h, w)
    return 1.0


class MediaPipeFaceAnalyzer:
    """Bao MediaPipe FaceLandmarker. analyze(img_bgr) trả dict có status 'no_face' hoặc 'ok' kèm số đo."""

    def __init__(self, model_path="face_landmarker.task", num_faces=3):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        if not os.path.exists(model_path):
            urllib.request.urlretrieve(MODEL_URL, model_path)
        self._mp = mp
        self._lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.IMAGE, num_faces=num_faces,       # cần >= 2 để thấy mặt phụ
            min_face_detection_confidence=0.3, min_face_presence_confidence=0.3,
            output_facial_transformation_matrixes=True))

    def analyze(self, img_bgr):
        h, w = img_bgr.shape[:2]
        sc = detection_scale(h, w)
        det = img_bgr if sc == 1.0 else cv2.resize(img_bgr, None, fx=sc, fy=sc,
                                                   interpolation=cv2.INTER_CUBIC if sc > 1 else cv2.INTER_AREA)
        rgb = np.ascontiguousarray(cv2.cvtColor(det, cv2.COLOR_BGR2RGB))
        res = self._lm.detect(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb))
        if not res.face_landmarks:
            return {"status": "no_face"}
        faces = [np.array([[p.x * w, p.y * h] for p in lms], np.float32) for lms in res.face_landmarks]
        main, second = pick_main_face(faces)
        out = {"status": "ok", "n_faces": len(faces), "second_ratio": second, "face_w": face_width(faces[main]),
               **eye_metrics(faces[main]), "yaw": float("nan"), "pitch": float("nan")}
        mats = res.facial_transformation_matrixes
        if mats is not None and len(mats) > main:
            out["yaw"], out["pitch"] = head_pose(mats[main])
        return out
