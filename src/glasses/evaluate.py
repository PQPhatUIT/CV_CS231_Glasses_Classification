"""Metric, ngưỡng và bootstrap CI dùng chung cho MỌI phương pháp (HOG+SVM, CNN...)."""
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

METRIC_KEYS = ["auc", "macro_f1", "f1_pos", "precision", "recall"]


def metrics_at(y, p, thr):
    """Các metric tại ngưỡng `thr` (AUC không phụ thuộc ngưỡng). `p` là điểm số/xác suất nhãn 1."""
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) >= thr).astype(int)
    return {"auc": roc_auc_score(y, p),
            "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
            "f1_pos": f1_score(y, pred, zero_division=0),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0)}


def best_threshold(y, p, grid=None):
    """Ngưỡng tối đa hoá macro-F1 (lấy ngưỡng ĐẦU TIÊN đạt tối đa). Chỉ gọi trên Val, không bao giờ trên Test."""
    grid = np.arange(0.05, 0.951, 0.01) if grid is None else np.asarray(grid)
    scores = [metrics_at(y, p, t)["macro_f1"] for t in grid]
    return float(grid[int(np.argmax(scores))])


def random_guess(y):
    """Đối chứng 'đoán bừa': AUC = 0.5; F1/Accuracy khi luôn đoán lớp đông nhất."""
    y = np.asarray(y).astype(int)
    pred = np.full_like(y, int(y.mean() >= 0.5))
    return {"auc": 0.5, "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
            "f1_pos": f1_score(y, pred, zero_division=0), "accuracy": float((pred == y).mean())}


def cluster_bootstrap_indices(clusters, y, n_boot, seed):
    """Các lần resample THEO CỤM: chọn lại ngẫu nhiên (có hoàn lại) các cụm người, giữ nguyên cả cụm.

    Trả về danh sách mảng chỉ số. Dùng chung danh sách này cho mọi phương pháp / điều kiện để hiệu có cặp
    (ΔAUC) là hiệu có cặp thật sự. Bỏ các lần resample chỉ có một lớp (không tính được AUC).
    """
    y = np.asarray(y)
    clusters = np.asarray(clusters)
    order = np.argsort(clusters, kind="stable")
    cuts = np.flatnonzero(clusters[order][1:] != clusters[order][:-1]) + 1
    groups = np.split(order, cuts)
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n_boot:
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[k] for k in pick])
        if len(np.unique(y[idx])) == 2:
            out.append(idx)
    return out


def bootstrap_auc(y, p, boot_idx):
    """AUC trên từng lần resample."""
    y, p = np.asarray(y), np.asarray(p)
    return np.array([roc_auc_score(y[i], p[i]) for i in boot_idx])


def percentile_ci(samples, level=0.95):
    """Khoảng tin cậy bách phân vị (mặc định 95%)."""
    a = (1 - level) / 2 * 100
    lo, hi = np.nanpercentile(samples, [a, 100 - a])
    return float(lo), float(hi)


def paired_delta_auc(y, p_a, p_b, boot_idx):
    """ΔAUC có cặp (a trừ b): điểm ước lượng, CI 95%. Cả hai dùng CÙNG các lần resample."""
    point = roc_auc_score(y, p_a) - roc_auc_score(y, p_b)
    boots = bootstrap_auc(y, p_a, boot_idx) - bootstrap_auc(y, p_b, boot_idx)
    lo, hi = percentile_ci(boots)
    return point, lo, hi


def retained_signal(auc_clean, auc_masked, floor=0.05):
    """Phần tín hiệu còn lại sau khi che: (AUC che − 0.5) / (AUC sạch − 0.5). Nhận số hoặc mảng bootstrap.

    Trả về NaN nếu AUC sạch quá gần đoán bừa (chia cho ~0 vô nghĩa).
    """
    c = np.asarray(auc_clean, dtype=float) - 0.5
    m = np.asarray(auc_masked, dtype=float) - 0.5
    return np.where(c > floor, m / np.where(c > floor, c, 1.0), np.nan)