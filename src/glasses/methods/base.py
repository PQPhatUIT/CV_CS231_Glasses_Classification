"""Giao diện chung của mọi phương pháp (HOG+SVM, CNN...).

Mỗi nhánh git cài một lớp con. Nhờ giao diện này, notebook stress test và ablation chạy được cho mọi phương pháp
mà không cần biết bên trong là gì.
"""


class Method:
    """Một phương pháp phân loại đeo kính.

    name:    tên ngắn, dùng đặt tên file kết quả (vd 'hog_svm', 'resnet18').
    data_root: thư mục chứa ảnh đã giải nén (có roi/ và base/), xem glasses.paths.
    """

    name = "base"

    def __init__(self, data_root):
        self.data_root = data_root

    def fit(self, train_df, val_df, kind):
        """Huấn luyện trên train_df, chọn siêu tham số/epoch CHỈ bằng val_df. kind = 'roi' hoặc 'base'.

        train_df/val_df là các dòng manifest (cột name, split, label, cluster...). Không được đụng tới Test.
        """
        raise NotImplementedError

    def predict_score(self, df, kind, transform=None):
        """Điểm càng cao càng có khả năng đeo kính, một số cho mỗi dòng của df, đúng thứ tự.

        transform: None hoặc hàm f(img, idx, eye_row) trong glasses.perturb, áp dụng lên ảnh BGR
        TRƯỚC khi trích đặc trưng (dùng cho stress test và ablation).
        """
        raise NotImplementedError