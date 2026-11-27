"""Audit shortcut: hai lớp ảnh có khác nhau ở thứ KHÔNG liên quan đến kính không?"""
import cv2
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

# Đặc trưng "không liên quan kính": cỡ mặt/ảnh gốc, tư thế, thống kê ảnh đã cắt
FEATS = ["iod", "w", "h", "face_w", "yaw", "pitch", "roll_abs",
         "lap_var", "bright", "contrast", "file_kb"]


def image_stats(gray, file_kb):
    """Độ nét (phương sai Laplacian), độ sáng, độ tương phản của ảnh xám + dung lượng file."""
    return {"lap_var": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
            "bright": float(gray.mean()), "contrast": float(gray.std()), "file_kb": float(file_kb)}


def single_feature_auc(df, feats=FEATS):
    """AUC của từng đặc trưng đứng một mình, lấy max(auc, 1-auc) để không phụ thuộc chiều.

    0.5 = đặc trưng không phân biệt được hai lớp; càng gần 1 càng nguy cơ shortcut.
    """
    rows = []
    for f in feats:
        a = roc_auc_score(df["label"], df[f].fillna(df[f].median()))
        rows.append({"feature": f, "auc": max(a, 1 - a), "cao hơn ở nhãn": 1 if a > 0.5 else 0})
    return pd.DataFrame(rows).sort_values("auc", ascending=False).reset_index(drop=True)


def group_auc(cols, train, evals, seed=42):
    """Học trên Train chỉ với các cột `cols`, trả AUC trên từng tập trong `evals` (dict tên -> DataFrame)."""
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=seed)
    clf.fit(train[cols], train["label"])
    return {k: roc_auc_score(d["label"], clf.predict_proba(d[cols])[:, 1]) for k, d in evals.items()}


def match_by_bins(df, col="iod", n_bins=8, seed=42):
    """Cân Train: trong mỗi bin của `col`, giữ tỉ lệ nhãn bằng tỉ lệ nhãn chung.

    Nhờ vậy `col` (vd IOD) không còn dự đoán được nhãn. Đổi lại bỏ bớt ảnh của lớp đông hơn
    trong mỗi bin. Chỉ nên áp dụng cho Train.
    """
    p = df["label"].mean()
    bins = pd.qcut(df[col], n_bins, duplicates="drop")
    keep = []
    for _, g in df.groupby(bins, observed=True):
        g1, g0 = g[g["label"] == 1], g[g["label"] == 0]
        n1 = int(min(len(g1), len(g0) * p / (1 - p)))
        n0 = int(min(len(g0), len(g1) * (1 - p) / p))
        keep += [g1.sample(n1, random_state=seed), g0.sample(n0, random_state=seed)]
    return pd.concat(keep).sort_index()