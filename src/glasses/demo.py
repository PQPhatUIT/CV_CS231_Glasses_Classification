"""Phần hiển thị của demo: vẽ chú thích lên ảnh, soạn văn bản kết quả, dựng giao diện Gradio."""
import cv2
import numpy as np

NAMES = {"cnn": "CNN (ResNet18)", "hog_svm": "HOG + SVM"}


def roi_corners(r_eye, l_eye, up, down, half_w):
    """Bốn góc của vùng ROI trên ảnh gốc (thứ tự: trên-trái, trên-phải, dưới-phải, dưới-trái), khớp với roi_crop."""
    r_eye, l_eye = np.asarray(r_eye, float), np.asarray(l_eye, float)
    iod = np.linalg.norm(l_eye - r_eye)
    c, u = (r_eye + l_eye) / 2, (l_eye - r_eye) / iod
    v = np.array([-u[1], u[0]])
    return np.array([c + u * sx * half_w * iod + v * sy * iod for sx, sy in ((-1, -up), (1, -up), (1, down), (-1, down))])


def annotate(img_bgr, result, geometry):
    """Vẽ hai tâm mắt và khung ROI lên bản sao của ảnh. Nếu bị từ chối thì trả ảnh gốc."""
    out = img_bgr.copy()
    if result.status != "ok":
        return out
    r_eye, l_eye = result.eyes
    thick = max(2, round(max(out.shape[:2]) / 300))
    color = (0, 200, 0) if result.label == "no_glasses" else (0, 120, 255)
    poly = roi_corners(r_eye, l_eye, geometry["up"], geometry["down"], geometry["half_w"]).astype(np.int32)
    cv2.polylines(out, [poly], True, color, thick)
    for p in (r_eye, l_eye):
        cv2.circle(out, (int(p[0]), int(p[1])), thick * 2, (255, 0, 0), -1)
    return out


def format_result(result):
    """Văn bản Markdown mô tả kết quả (từ chối, kết luận, xác suất từng mô hình, cảnh báo)."""
    if result.status != "ok":
        return f"### Không đưa ra được kết luận\n{result.message}"
    head = "### Có đeo kính" if result.label == "glasses" else "### Không đeo kính"
    lines = [head, "", "| Mô hình | Xác suất đeo kính | Kết luận |", "|---|---|---|"]
    for name, p in result.scores.items():
        lines.append(f"| {NAMES.get(name, name)} | {p:.1%} | {'đeo kính' if result.decisions[name] else 'không đeo kính'} |")
    if len(set(result.decisions.values())) > 1:
        lines += ["", "⚠️ Hai mô hình **không đồng ý** với nhau: nên xem lại ảnh."]
    if result.warnings:
        lines += ["", "**Lưu ý chất lượng ảnh:**"] + [f"- {w}" for w in result.warnings]
    return "\n".join(lines)


def build_app(predictor):
    """Dựng giao diện Gradio (tải ảnh hoặc dùng webcam). Cần cài gradio."""
    import gradio as gr

    def run(image_rgb):
        if image_rgb is None:
            return None, None, "Hãy tải một ảnh chân dung lên."
        bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        res = predictor.predict(bgr)
        shown = cv2.cvtColor(annotate(bgr, res, predictor.geometry), cv2.COLOR_BGR2RGB)
        roi = None if res.roi is None else cv2.cvtColor(res.roi, cv2.COLOR_BGR2RGB)
        return shown, roi, format_result(res)

    with gr.Blocks(title="Nhận diện đeo kính") as app:
        gr.Markdown("# Nhận diện ảnh chân dung đeo kính / không đeo kính\nTải một ảnh có **một** khuôn mặt nhìn thẳng.")
        with gr.Row():
            inp = gr.Image(label="Ảnh đầu vào", sources=["upload", "webcam"], type="numpy")
            with gr.Column():
                out_img = gr.Image(label="Khuôn mặt và vùng phân tích")
                out_roi = gr.Image(label="Vùng quanh mắt (đầu vào của mô hình)")
        out_txt = gr.Markdown()
        inp.change(run, inp, [out_img, out_roi, out_txt])
    return app
