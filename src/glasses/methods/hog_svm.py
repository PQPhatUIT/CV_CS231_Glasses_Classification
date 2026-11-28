"""Phương pháp A: HOG + SVM tuyến tính (đặc trưng thủ công)."""
import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.svm import LinearSVC

from glasses.features_hog import hog_features, make_hog
from glasses.methods.base import Method
from glasses.paths import row_path


class HogSvm(Method):
    """HOG trên ảnh xám đã thu nhỏ + LinearSVC; chọn C bằng AUC trên Val; hiệu chỉnh xác suất (Platt) trên Val.

    scale:   hệ số thu nhỏ ảnh đã cắt trước khi lấy HOG (0.5: ROI 320x192 -> 160x96, toàn mặt 352x480 -> 176x240).
    cell:    kích thước cell HOG (pixel); block = 2x2 cell, bước 1 cell.
    eye_row: {"roi": hàng pixel đường mắt, "base": ...} trong ảnh đã cắt; chỉ cần khi dùng `transform`.
    """

    name = "hog_svm"

    def __init__(self, data_root, scale=0.5, cell=16, c_grid=(0.01, 0.1, 1.0, 10.0), eye_row=None, seed=42):
        super().__init__(data_root)
        self.scale, self.cell, self.c_grid, self.eye_row, self.seed = scale, cell, tuple(c_grid), eye_row, seed
        self.model = None
        self.calibrator = None
        self.best_c = None
        self.val_report = None
        self._hog = {}

    # ---- trích đặc trưng ----
    def _size(self, native_size):
        w, h = native_size
        return (int(round(w * self.scale)), int(round(h * self.scale)))

    def _hog_for(self, kind, native_size):
        size = self._size(native_size)
        if kind not in self._hog:
            self._hog[kind] = (make_hog(size, self.cell), size)
        return self._hog[kind]

    def _feature(self, img, kind):
        """Vector HOG của một ảnh BGR đã cắt."""
        hog, size = self._hog_for(kind, (img.shape[1], img.shape[0]))
        return hog_features(img, hog, size)

    def features(self, df, kind, transform=None):
        """Ma trận (n, d) float32: mỗi hàng là HOG của một ảnh của df, đúng thứ tự."""
        if transform is not None and (self.eye_row is None or kind not in self.eye_row):
            raise ValueError("cần truyền eye_row (hàng đường mắt) khi dùng transform")
        rows = []
        for i, r in enumerate(df.itertuples()):
            img = cv2.imread(row_path(self.data_root, kind, r))
            if img is None:
                raise FileNotFoundError(row_path(self.data_root, kind, r))
            if transform is not None:
                img = transform(img, i, self.eye_row[kind])
            rows.append(self._feature(img, kind))
        return np.stack(rows)

    # ---- huấn luyện ----
    def fit(self, train_df, val_df, kind):
        """Huấn luyện LinearSVC với từng C, chọn C có AUC Val cao nhất (hoà thì lấy C nhỏ nhất), rồi Platt trên Val."""
        x_tr, y_tr = self.features(train_df, kind), train_df["label"].to_numpy().astype(int)
        x_va, y_va = self.features(val_df, kind), val_df["label"].to_numpy().astype(int)

        report, best = [], None
        for c in sorted(self.c_grid):                                  # C tăng dần: hoà AUC thì giữ C nhỏ hơn
            m = LinearSVC(C=c, class_weight="balanced", dual="auto", max_iter=10000, random_state=self.seed)
            m.fit(x_tr, y_tr)
            auc = roc_auc_score(y_va, m.decision_function(x_va))
            report.append({"C": c, "val_auc": auc})
            if best is None or auc > best[0] + 1e-12:
                best = (auc, c, m)
        self.val_report = pd.DataFrame(report)
        _, self.best_c, self.model = best

        # Platt: ánh xạ điểm SVM -> xác suất bằng hồi quy logistic 1 chiều trên Val (để dùng chung quy tắc ngưỡng với CNN)
        s_va = self.model.decision_function(x_va).reshape(-1, 1)
        self.calibrator = LogisticRegression(C=10.0, max_iter=1000).fit(s_va, y_va)
        return self

    def predict_score(self, df, kind, transform=None):
        """Xác suất (đã hiệu chỉnh) nhãn 1 cho từng dòng của df."""
        if self.model is None:
            raise RuntimeError("chưa fit")
        s = self.model.decision_function(self.features(df, kind, transform)).reshape(-1, 1)
        return self.calibrator.predict_proba(s)[:, 1]

    def predict_images(self, images, kind="roi"):
        """Xác suất nhãn 1 cho danh sách ảnh BGR ĐÃ CẮT (dùng cho demo, không cần manifest)."""
        if self.model is None:
            raise RuntimeError("chưa fit")
        if len(images) == 0:
            return np.zeros(0)
        s = self.model.decision_function(np.stack([self._feature(im, kind) for im in images])).reshape(-1, 1)
        return self.calibrator.predict_proba(s)[:, 1]
