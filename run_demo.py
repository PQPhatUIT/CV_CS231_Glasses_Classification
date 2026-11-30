from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import gradio as gr
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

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


def _load_unicode_font(size: int):
    """Load a font with Vietnamese glyph support on Windows/Linux."""
    candidates = [
        ROOT / "fonts" / "DejaVuSans.ttf",
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/segoeui.ttf"),
        Path("C:/Windows/Fonts/tahoma.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"),
    ]
    for font_path in candidates:
        try:
            if font_path.is_file():
                return ImageFont.truetype(str(font_path), size=size)
        except OSError:
            pass
    # Pillow's default font is only a last-resort fallback; normal Windows
    # installations should use Arial/Segoe UI above.
    return ImageFont.load_default()


def _annotate(frame_rgb: np.ndarray, title: str,
              color=(40, 220, 80)) -> np.ndarray:
    """Draw a Vietnamese-safe status banner using Pillow instead of cv2.putText."""
    image = Image.fromarray(np.asarray(frame_rgb, dtype=np.uint8).copy()).convert("RGB")
    draw = ImageDraw.Draw(image)
    font_size = max(14, min(24, image.width // 32))
    font = _load_unicode_font(font_size)
    text = str(title)

    # Fit long status text inside the image without cutting Vietnamese accents.
    max_text_width = max(20, image.width - 32)
    while font_size > 10 and draw.textbbox((0, 0), text, font=font)[2] > max_text_width:
        font_size -= 1
        font = _load_unicode_font(font_size)

    bbox = draw.textbbox((0, 0), text, font=font)
    text_height = bbox[3] - bbox[1]
    banner_height = max(40, text_height + 18)
    banner_right = max(8, image.width - 8)
    draw.rectangle((8, 8, banner_right, min(image.height - 1, 8 + banner_height)), fill=(20, 20, 20))
    draw.text((18, 14 - bbox[1]), text, font=font, fill=tuple(map(int, color)))
    return np.asarray(image)


def _as_rgb(image: np.ndarray | None) -> np.ndarray | None:
    """Normalize a Gradio RGB image to uint8 RGB."""
    if image is None:
        return None
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return None
    arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating):
            # Gradio normally supplies uint8; handle normalized float images too.
            if arr.size and float(np.nanmax(arr)) <= 1.0:
                arr = arr * 255.0
        arr = np.nan_to_num(arr)
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _probability_chart(cnn_p, hog_p, cnn_threshold, hog_threshold):
    """Create a compact probability chart; values are probabilities of wearing glasses."""
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    names = ["CNN ResNet18", "HOG-SVM"]
    values = [cnn_p, hog_p]
    thresholds = [cnn_threshold, hog_threshold]
    x = np.arange(len(names))
    plotted = [0.0 if value is None else value * 100.0 for value in values]
    bars = ax.bar(x, plotted, width=0.52)
    for i, (bar, value, threshold) in enumerate(zip(bars, values, thresholds)):
        if value is None:
            ax.text(bar.get_x() + bar.get_width()/2, 3, "Chưa có dữ liệu", ha="center", va="bottom", fontsize=8, rotation=0)
        else:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                    f"{value:.2%}", ha="center", va="bottom", fontsize=9)
        ax.hlines(threshold * 100.0, i - 0.30, i + 0.30,
                  linestyles="--", linewidth=1.5)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Xác suất đeo kính (%)")
    ax.set_title("Xác suất dự đoán và ngưỡng phân loại")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(["Ngưỡng phân loại"], loc="upper right", frameon=False)
    fig.tight_layout()
    return fig


def _metric_text(metrics, key, unit=""):
    value = metrics.get(key) if isinstance(metrics, dict) else None
    try:
        value = float(value)
        if not np.isfinite(value):
            return "Chưa có"
        if key == "coverage":
            return f"{value:.0%}"
        return f"{value:.1f}{unit}"
    except (TypeError, ValueError):
        return "Chưa có"


def build_app(bundle_dir: Path, face_model: Path, device: str) -> gr.Blocks:
    if not bundle_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục model: {bundle_dir}")
    manifest = bundle_dir / "bundle.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"Không tìm thấy bundle.json: {manifest}")
    if not face_model.is_file():
        raise FileNotFoundError(f"Không tìm thấy MediaPipe model: {face_model}")

    analyzer = MediaPipeFaceAnalyzer(model_path=str(face_model), num_faces=3)
    predictor = load_predictor(
        bundle_dir=str(bundle_dir),
        analyzer=analyzer,
        policy=Policy(),
        primary="cnn",
        device=device,
    )

    # Use the thresholds stored with the trained models.
    with manifest.open("r", encoding="utf-8") as f:
        bundle_info = json.load(f)
    thresholds = bundle_info.get("thresholds", {})
    cnn_threshold = float(thresholds.get("cnn", 0.80))
    hog_threshold = float(thresholds.get("hog_svm", 0.52))

    def predict_rgb_image(image_rgb: np.ndarray | None, source_name: str):
        """Run the same full-frame predictor for webcam and uploaded images."""
        frame_rgb = _as_rgb(image_rgb)
        if frame_rgb is None:
            return None, None, "Vui lòng cung cấp ảnh RGB hợp lệ.", None

        # The project predictor expects a BGR full frame.
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

        try:
            result = predictor.predict(frame_bgr)
        except Exception as exc:
            return (
                _annotate(frame_rgb, "Lỗi dự đoán - xem terminal", (255, 80, 80)),
                None,
                f"### Lỗi khi dự đoán\n`{type(exc).__name__}: {exc}`\n\n"
                "Kiểm tra terminal để xem chi tiết.",
                None,
            )

        status = getattr(result, "status", "unknown")
        message = getattr(result, "message", "")
        scores = getattr(result, "scores", {}) or {}
        decisions = getattr(result, "decisions", {}) or {}
        roi = getattr(result, "roi", None)
        label = getattr(result, "label", None)
        metrics = getattr(result, "metrics", {}) or {}

        cnn_p = _probability(scores, "cnn")
        hog_p = _probability(scores, "hog_svm")
        cnn_decision = _decision_text(decisions, scores, "cnn", cnn_threshold)
        hog_decision = _decision_text(decisions, scores, "hog_svm", hog_threshold)

        if cnn_p is not None and hog_p is not None:
            agreement = (
                "ĐỒNG THUẬN"
                if cnn_decision == hog_decision
                else "KHÔNG ĐỒNG THUẬN"
            )
        else:
            agreement = "CHƯA ĐỦ DỮ LIỆU"

        primary_text = str(label) if label is not None else cnn_decision
        overlay = _annotate(
            frame_rgb,
            f"{source_name} | CNN (kết quả chính): {primary_text} | {agreement}",
        )

        roi_rgb = None
        if isinstance(roi, np.ndarray) and roi.size:
            # Predictor ROI is BGR; Gradio displays RGB.
            if roi.ndim == 3 and roi.shape[2] >= 3:
                roi_rgb = cv2.cvtColor(roi[:, :, :3], cv2.COLOR_BGR2RGB)
            else:
                roi_rgb = roi

        def fmt_prob(probability: float | None) -> str:
            return "Chưa có" if probability is None else f"{probability:.2%}"

        details = [
            "### Kết quả nhận diện",
            f"- **Nguồn ảnh:** {source_name}",
            f"- **Trạng thái:** `{_to_text(status)}`",
            f"- **CNN ResNet18 (kết quả chính):** **{cnn_decision}** — "
            f"xác suất: **{fmt_prob(cnn_p)}** (ngưỡng {cnn_threshold:.2f})",
            f"- **HOG-SVM:** **{hog_decision}** — "
            f"xác suất: **{fmt_prob(hog_p)}** (ngưỡng {hog_threshold:.2f})",
            f"- **So sánh:** **{agreement}**",
            "",
            "### Thông số khuôn mặt",
            f"- **IOD (khoảng cách hai mắt):** {_metric_text(metrics, 'iod', ' px')}",
            f"- **Yaw (quay ngang):** {_metric_text(metrics, 'yaw', '°')}",
            f"- **Pitch (cúi/ngẩng):** {_metric_text(metrics, 'pitch', '°')}",
            f"- **ROI coverage:** {_metric_text(metrics, 'coverage', '')}",
        ]
        if message:
            details.append(f"- **Thông báo:** {message}")
        warnings = getattr(result, "warnings", None)
        if warnings:
            details.append("\n**Cảnh báo:** " + "; ".join(map(str, warnings)))
        if status in ("no_face", "no-face"):
            details.append(
                "\nKhông phát hiện được khuôn mặt. Hãy chọn ảnh thấy rõ mặt, "
                "không bị che khuất và đủ sáng."
            )
        chart = _probability_chart(cnn_p, hog_p, cnn_threshold, hog_threshold)
        return overlay, roi_rgb, "\n".join(details), chart

    def infer_webcam(frame: np.ndarray | None):
        if frame is None:
            return None, None, "Đang chờ hình ảnh từ webcam...", None
        return predict_rgb_image(frame, "Webcam")

    def infer_upload(image: np.ndarray | None):
        if image is None:
            return None, None, "Hãy tải ảnh lên rồi nhấn **Dự đoán**.", None
        return predict_rgb_image(image, "Ảnh tải lên")

    with gr.Blocks(title="Glasses Classification - CNN vs HOG-SVM") as app:
        gr.Markdown(
            "# Glasses Classification\n"
            "So sánh CNN ResNet18 (kết quả chính) và HOG-SVM. "
            "Hai mô hình sử dụng cùng pipeline phát hiện khuôn mặt và trích xuất ROI vùng mắt."
        )

        with gr.Tabs():
            with gr.Tab("Webcam"):
                gr.Markdown(
                    "Bật webcam, cho phép trình duyệt truy cập camera và nhìn về phía camera."
                )
                with gr.Row():
                    webcam = gr.Image(
                        sources=["webcam"], type="numpy",
                        label="Webcam", streaming=True
                    )
                    webcam_annotated = gr.Image(
                        type="numpy", label="Khung hình nhận diện"
                    )
                with gr.Row():
                    webcam_roi = gr.Image(type="numpy", label="ROI vùng mắt")
                    webcam_result = gr.Markdown("Đang chờ webcam...")
                webcam_chart = gr.Plot(label="Biểu đồ xác suất")
                webcam.stream(
                    fn=infer_webcam,
                    inputs=webcam,
                    outputs=[webcam_annotated, webcam_roi, webcam_result, webcam_chart],
                    stream_every=0.25,
                    concurrency_limit=1,
                )
                gr.Markdown(
                    "**Lưu ý:** Nhấn Stop trong khung webcam để dừng nhận diện."
                )

            with gr.Tab("Upload ảnh"):
                gr.Markdown(
                    "Chọn ảnh có khuôn mặt nhìn thấy rõ. Hệ thống sẽ xử lý ảnh "
                    "bằng cùng pipeline với chế độ webcam."
                )
                with gr.Row():
                    upload = gr.Image(
                        sources=["upload"],
                        type="numpy",
                        image_mode="RGB",
                        label="Chọn ảnh (JPG, JPEG, PNG)",
                    )
                    upload_annotated = gr.Image(
                        type="numpy", label="Ảnh sau khi nhận diện"
                    )
                run_upload = gr.Button("Dự đoán", variant="primary")
                with gr.Row():
                    upload_roi = gr.Image(type="numpy", label="ROI vùng mắt")
                    upload_result = gr.Markdown(
                        "Tải ảnh lên rồi nhấn **Dự đoán**."
                    )
                upload_chart = gr.Plot(label="Biểu đồ xác suất")
                run_upload.click(
                    fn=infer_upload,
                    inputs=upload,
                    outputs=[upload_annotated, upload_roi, upload_result, upload_chart],
                    concurrency_limit=1,
                )
                gr.Markdown(
                    "**Gợi ý:** Dùng ảnh rõ mặt, đủ sáng và không bị che vùng mắt. "
                    "Nếu ảnh không có khuôn mặt hoặc MediaPipe không tìm được "
                    "landmark phù hợp, hệ thống có thể không đưa ra dự đoán."
                )

        gr.Markdown(
            "---\n"
            "**Lưu ý:** Kết quả phụ thuộc vào chất lượng ảnh, góc mặt, ánh sáng "
            "và khả năng phát hiện ROI. Confidence không đồng nghĩa với độ chính xác "
            "được đảm bảo."
        )

    return app


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Glasses classification demo: webcam and uploaded image"
    )
    parser.add_argument(
        "--bundle-dir",
        default=str(ROOT / "models" / "bundle"),
        help="Thư mục chứa bundle.json và các model",
    )
    parser.add_argument(
        "--face-model",
        default=str(ROOT / "face_landmarker.task"),
        help="Đường dẫn MediaPipe face_landmarker.task",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="cpu",
        help="Thiết bị chạy model (mặc định CPU để tương thích checkpoint)",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument(
        "--share", action="store_true",
        help="Tạo link Gradio công khai",
    )
    args = parser.parse_args()

    app = build_app(
        Path(args.bundle_dir).resolve(),
        Path(args.face_model).resolve(),
        args.device,
    )
    app.queue().launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
    )


if __name__ == "__main__":
    main()
