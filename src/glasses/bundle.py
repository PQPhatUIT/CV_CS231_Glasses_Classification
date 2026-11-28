"""Đóng gói / nạp bộ mô hình dùng cho demo: trọng số, ngưỡng và hình học cắt ROI nằm cùng một thư mục."""
import json
import os
import shutil

import joblib

from glasses.predict import GlassesPredictor

HOG_FILE, CNN_FILE, MANIFEST = "hog_svm_roi.joblib", "cnn_resnet18_roi.pt", "bundle.json"


def save_bundle(out_dir, thresholds, geometry, hog_model=None, cnn_ckpt=None, cnn_arch="resnet18", meta=None):
    """Ghi bộ mô hình. thresholds: {"hog_svm": ..., "cnn": ...}; geometry: {"up","down","half_w","out_w"} của ROI."""
    os.makedirs(out_dir, exist_ok=True)
    files = {}
    if hog_model is not None:
        joblib.dump(hog_model, os.path.join(out_dir, HOG_FILE))
        files["hog_svm"] = HOG_FILE
    if cnn_ckpt is not None:
        shutil.copy(cnn_ckpt, os.path.join(out_dir, CNN_FILE))
        files["cnn"] = CNN_FILE
    if not files:
        raise ValueError("cần ít nhất một mô hình")
    missing = [n for n in files if n not in thresholds]
    if missing:
        raise ValueError(f"thiếu ngưỡng cho: {missing}")
    info = {"files": files, "thresholds": {n: float(thresholds[n]) for n in files}, "geometry": dict(geometry),
            "cnn_arch": cnn_arch, "meta": meta or {}}
    with open(os.path.join(out_dir, MANIFEST), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    return info


def load_predictor(bundle_dir, analyzer, policy=None, primary=None, device=None):
    """Nạp bộ mô hình thành GlassesPredictor. CNN (nếu có) cần torch."""
    with open(os.path.join(bundle_dir, MANIFEST), encoding="utf-8") as f:
        info = json.load(f)
    models = {}
    if "hog_svm" in info["files"]:
        models["hog_svm"] = joblib.load(os.path.join(bundle_dir, info["files"]["hog_svm"]))
    if "cnn" in info["files"]:
        from glasses.methods.cnn import CnnMethod
        models["cnn"] = CnnMethod.from_checkpoint(os.path.join(bundle_dir, info["files"]["cnn"]),
                                                  arch=info["cnn_arch"], device=device)
    if primary is None and "cnn" in models:
        primary = "cnn"                                   # CNN có macro-F1 cao nhất ở bước so sánh
    return GlassesPredictor(analyzer, models, info["thresholds"], info["geometry"], policy, primary)
