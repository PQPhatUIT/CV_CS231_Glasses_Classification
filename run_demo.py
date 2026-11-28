from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import cv2
import gradio as gr
import numpy as np

# Make the repository's src/ package importable when this file is run directly.
ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from glasses.bundle import load_predictor
from glasses.landmarks import MediaPipeFaceAnalyzer
from glasses.predict import Policy


def _to_text(value: Any) -> str:
    """Convert numpy/scalar values into readable text."""
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.3f}"
    return str(value)


def _probability(scores: Any, key: str) -> float | None:
    if not isinstance(scores, dict) or key not in scores:
        return None
    try:
        return float(scores[key])
    except (TypeError, ValueError):
        return None


def _decision_text(decisions: Any, scores: Any, key: str, threshold: float) -> str:
    if isinstance(decisions, dict) and key in decisions:
        value = decisions[key]
        if isinstance(value, (bool, np.bool_)):
            return "Có kính" if bool(value) else "Không kính"
        return str(value)
    probability = _probability(scores, key)
    if probability is None:
        return "Không có dữ liệu"
    return "Có kính" if probability >= threshold else "Không kính"


def _annotate(frame_rgb: np.ndarray, title: str, color=(40, 220, 80)) -> np.ndarray:
    image = frame_rgb.copy()
    cv2.rectangle(image, (8, 8), (min(image.shape[1] - 8, 650), 48), (20, 20, 20), -1)
    cv2.putText(image, title[:85], (18, 35), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, color, 2, cv2.LINE_AA)
    return image


def build_app(bundle_dir: Path, face_model: Path, device: str) -> gr.Blocks:
    if not bundle_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục model: {bundle_dir}")
    manifest = bundle_dir / "bundle.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"Không tìm thấy bundle.json: {manifest}")

    analyzer = MediaPipeFaceAnalyzer(model_path=str(face_model), num_faces=3)
    predictor = load_predictor(
        bundle_dir=str(bundle_dir),
        analyzer=analyzer,
        policy=Policy(),
        primary="cnn",
        device=device,
    )

    # Read thresholds from the bundle manifest so the displayed decisions match training setup.
    import json
    with manifest.open("r", encoding="utf-8") as f:
        bundle_info = json.load(f)
    thresholds = bundle_info.get("thresholds", {})
    cnn_threshold = float(thresholds.get("cnn", 0.80))
    hog_threshold = float(thresholds.get("hog_svm", 0.52))

    def infer_frame(frame: np.ndarray | None):
        if frame is None:
            return None, None, "Đang chờ hình ảnh từ webcam..."

        # Gradio webcam frames are RGB; the project predictor expects BGR.
        frame_rgb = np.asarray(frame)
        if frame_rgb.ndim != 3 or frame_rgb.shape[2] < 3:
            return frame_rgb, None, "Không đọc được khung hình webcam."
        frame_rgb = frame_rgb[:, :, :3].astype(np.uint8, copy=False)
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

        try:
            result = predictor.predict(frame_bgr)
        except Exception as exc:
            return _annotate(frame_rgb, "Lỗi dự đoán - xem terminal", (255, 80, 80)), None, (
                f"### Lỗi khi dự đoán\n`{type(exc).__name__}: {exc}`\n\n"
                "Kiểm tra terminal để xem chi tiết."
            )

        status = getattr(result, "status", "unknown")
        message = getattr(result, "message", "")
        scores = getattr(result, "scores", {}) or {}
        decisions = getattr(result, "decisions", {}) or {}
        roi = getattr(result, "roi", None)
        label = getattr(result, "label", None)

        cnn_p = _probability(scores, "cnn")
        hog_p = _probability(scores, "hog_svm")
        cnn_decision = _decision_text(decisions, scores, "cnn", cnn_threshold)
        hog_decision = _decision_text(decisions, scores, "hog_svm", hog_threshold)

        if cnn_p is not None and hog_p is not None:
            agreement = "ĐỒNG THUẬN" if cnn_decision == hog_decision else "KHÔNG ĐỒNG THUẬN"
        else:
            agreement = "CHƯA ĐỦ DỮ LIỆU"

        primary_text = str(label) if label is not None else cnn_decision
        overlay = _annotate(frame_rgb, f"CNN (ket qua chinh): {primary_text} | {agreement}")

        roi_rgb = None
        if isinstance(roi, np.ndarray) and roi.size:
            # Project ROI is expected to be BGR; convert for Gradio display.
            if roi.ndim == 3 and roi.shape[2] >= 3:
                roi_rgb = cv2.cvtColor(roi[:, :, :3], cv2.COLOR_BGR2RGB)
            else:
                roi_rgb = roi

        def fmt_prob(p):
            return "Chưa có" if p is None else f"{p:.2%}"

        details = [
            "### Kết quả nhận diện",
            f"- **Trạng thái:** `{_to_text(status)}`",
            f"- **CNN ResNet18 (kết quả chính):** **{cnn_decision}** — xác suất: **{fmt_prob(cnn_p)}** (ngưỡng {cnn_threshold:.2f})",
            f"- **HOG-SVM:** **{hog_decision}** — xác suất: **{fmt_prob(hog_p)}** (ngưỡng {hog_threshold:.2f})",
            f"- **So sánh:** **{agreement}**",
        ]
        if message:
            details.append(f"- **Thông báo:** {message}")
        warnings = getattr(result, "warnings", None)
        if warnings:
            details.append("\n**Cảnh báo:** " + "; ".join(map(str, warnings)))
        if status in ("no_face", "no-face"):
            details.append("\nĐưa khuôn mặt vào giữa khung hình và đủ sáng nhé.")
        return overlay, roi_rgb, "\n".join(details)

    with gr.Blocks(title="Glasses Classification - CNN vs HOG-SVM") as app:
        gr.Markdown(
            "# Glasses Classification — Webcam Demo\n"
            "CNN ResNet18 là kết quả chính; HOG-SVM chạy song song để đối chiếu. "
            "Hai mô hình sử dụng cùng ROI vùng mắt do pipeline của project tạo ra."
        )
        with gr.Row():
            webcam = gr.Image(sources=["webcam"], type="numpy", label="Webcam", streaming=True)
            annotated = gr.Image(type="numpy", label="Khung hình nhận diện")
        with gr.Row():
            roi_view = gr.Image(type="numpy", label="ROI vùng mắt")
            result_md = gr.Markdown("Đang chờ webcam...")
        webcam.stream(
            fn=infer_frame,
            inputs=webcam,
            outputs=[annotated, roi_view, result_md],
            stream_every=0.25,
            concurrency_limit=1,
        )
        gr.Markdown("**Lưu ý:** cho phép trình duyệt truy cập webcam khi được hỏi. Nhấn Stop trong khung webcam để dừng.")
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time glasses classification webcam demo")
    parser.add_argument("--bundle-dir", default=str(ROOT / "models" / "bundle"),
                        help="Thư mục chứa bundle.json và các model")
    parser.add_argument("--face-model", default=str(ROOT / "face_landmarker.task"),
                        help="Đường dẫn MediaPipe face_landmarker.task")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu",
                        help="Thiết bị chạy model (mặc định CPU để tương thích checkpoint)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Tạo link Gradio công khai")
    args = parser.parse_args()

    app = build_app(Path(args.bundle_dir).resolve(), Path(args.face_model).resolve(), args.device)
    app.queue().launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
