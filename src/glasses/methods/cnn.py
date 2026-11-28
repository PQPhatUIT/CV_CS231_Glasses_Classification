"""Phương pháp B: CNN fine-tune (ResNet18 / EfficientNet-B0) trên ảnh ROI hoặc toàn mặt.

Logic huấn luyện giống notebook 2. Torch/torchvision chỉ được nạp khi thật sự cần (fit / predict_score),
nên import module này không đòi hỏi torch và các hàm thuần (EarlyStopper, pos_weight_from_labels) test được ở bất kỳ đâu.
"""
import copy
import random

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from glasses.methods.base import Method
from glasses.paths import row_path

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)        # chuẩn hoá theo ImageNet (backbone pretrained)


def pos_weight_from_labels(labels):
    """Hệ số bù lớp cho BCEWithLogitsLoss: số nhãn 0 chia số nhãn 1 (tính trên Train)."""
    labels = np.asarray(labels).astype(int)
    n_pos = int(labels.sum())
    if n_pos == 0 or n_pos == len(labels):
        raise ValueError("cần cả hai lớp trong Train để tính pos_weight")
    return (len(labels) - n_pos) / n_pos


class EarlyStopper:
    """Chọn epoch tốt nhất và quyết định dừng sớm.

    rule = 'val_loss': epoch có log-loss Val NHỎ nhất (tiêu chí liên tục, vẫn phân biệt được khi AUC đã bão hoà ở 1.0).
    rule = 'val_auc' : epoch có AUC Val LỚN nhất (như notebook 2; khi hoà thì giữ epoch sớm hơn).
    Dừng khi không cải thiện sau `patience` epoch liên tiếp.
    """

    def __init__(self, rule="val_loss", patience=4, min_delta=0.0):
        if rule not in ("val_loss", "val_auc"):
            raise ValueError(f"rule phải là 'val_loss' hoặc 'val_auc', nhận được {rule!r}")
        self.rule, self.patience, self.min_delta = rule, patience, min_delta
        self.best_score, self.best_epoch, self.bad_epochs = -np.inf, None, 0

    def update(self, epoch, val_loss, val_auc):
        """Ghi nhận một epoch. Trả về True nếu đây là epoch tốt nhất cho đến nay."""
        score = -val_loss if self.rule == "val_loss" else val_auc
        if score > self.best_score + self.min_delta:
            self.best_score, self.best_epoch, self.bad_epochs = score, epoch, 0
            return True
        self.bad_epochs += 1
        return False

    @property
    def should_stop(self):
        return self.bad_epochs >= self.patience


def _set_seed(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(arch, pretrained=True):
    """Dựng mạng với một đầu ra (logit nhãn 1)."""
    import torch.nn as nn
    from torchvision import models
    if arch == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, 1)
    elif arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 1)
    else:
        raise ValueError(f"arch không hỗ trợ: {arch!r}")
    return m


class CnnMethod(Method):
    """CNN fine-tune; chọn epoch bằng Val (mặc định log-loss); xác suất = sigmoid(logit).

    eye_row: {"roi": hàng đường mắt, "base": ...} trong ảnh đã cắt; chỉ cần khi dùng `transform`.
    ckpt_dir: nếu có, lưu checkpoint tốt nhất vào <ckpt_dir>/<name>_<arch>_<kind>.pt.
    """

    name = "cnn"

    def __init__(self, data_root, arch="resnet18", pretrained=True, epochs=12, lr=3e-4, weight_decay=1e-4,
                 patience=4, batch=None, select_by="val_loss", ckpt_dir=None, eye_row=None, num_workers=2,
                 seed=42, device=None):
        super().__init__(data_root)
        self.arch, self.pretrained, self.epochs = arch, pretrained, epochs
        self.lr, self.weight_decay, self.patience = lr, weight_decay, patience
        self.batch = batch or {"roi": 64, "base": 32}
        self.select_by, self.ckpt_dir, self.eye_row = select_by, ckpt_dir, eye_row
        self.num_workers, self.seed, self.device = num_workers, seed, device
        self.model = None
        self.history = None
        self.best_epoch = None

    # ---- dữ liệu ----
    def _dev(self):
        import torch
        return self.device or ("cuda" if torch.cuda.is_available() else "cpu")

    def _dataset(self, df, kind, train, transform=None):
        """Dataset đọc ảnh theo manifest. train=True: augmentation nhẹ (lật, xoay/dịch nhỏ, màu, blur)."""
        import torch
        from PIL import Image
        from torchvision import transforms as T

        paths = [row_path(self.data_root, kind, r) for r in df.itertuples()]
        labels = df["label"].to_numpy(np.float32)
        eye_row = None if self.eye_row is None else self.eye_row.get(kind)
        eval_tf = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])
        train_tf = T.Compose([
            T.RandomHorizontalFlip(),
            T.RandomAffine(degrees=3, translate=(0.02, 0.02), scale=(0.95, 1.05)),
            T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15),
            T.RandomApply([T.GaussianBlur(3, sigma=(0.1, 1.0))], p=0.2),
            T.ToTensor(), T.Normalize(MEAN, STD)])
        if transform is not None and eye_row is None:
            raise ValueError("cần truyền eye_row (hàng đường mắt) khi dùng transform")

        class DS(torch.utils.data.Dataset):
            def __len__(self):
                return len(paths)

            def __getitem__(self, i):
                if train:
                    img = Image.open(paths[i]).convert("RGB")
                    return train_tf(img), labels[i]
                bgr = cv2.imread(paths[i])
                if bgr is None:
                    raise FileNotFoundError(paths[i])
                if transform is not None:
                    bgr = transform(bgr, i, eye_row)
                return eval_tf(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))), labels[i]

        return DS()

    def _loader(self, df, kind, train, transform=None):
        import torch
        from torch.utils.data import DataLoader
        g = torch.Generator()
        g.manual_seed(self.seed)
        ds = self._dataset(df, kind, train, transform)
        return DataLoader(ds, batch_size=self.batch[kind], shuffle=train, drop_last=train,
                          num_workers=self.num_workers, generator=g,
                          pin_memory=(self._dev() == "cuda"), persistent_workers=self.num_workers > 0)

    # ---- huấn luyện ----
    def fit(self, train_df, val_df, kind):
        """Huấn luyện; chọn epoch theo Val (không đụng Test); nạp lại trọng số của epoch tốt nhất."""
        import torch
        import torch.nn as nn

        _set_seed(self.seed)
        dev = self._dev()
        train_loader = self._loader(train_df, kind, train=True)
        val_loader = self._loader(val_df, kind, train=False)
        y_val = val_df["label"].to_numpy().astype(int)

        model = build_model(self.arch, self.pretrained).to(dev)
        pw = pos_weight_from_labels(train_df["label"])
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, device=dev))
        opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))

        stopper, best_state, hist = EarlyStopper(self.select_by, self.patience), None, []
        for epoch in range(1, self.epochs + 1):
            model.train()
            total, n = 0.0, 0
            for x, y in train_loader:
                x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=dev, dtype=torch.float16, enabled=(dev == "cuda")):
                    loss = loss_fn(model(x).squeeze(1), y)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                total += loss.item() * len(y)
                n += len(y)
            sched.step()

            p_val = self._predict_loader(model, val_loader, dev)
            val_auc = roc_auc_score(y_val, p_val)
            val_loss = log_loss(y_val, np.clip(p_val, 1e-7, 1 - 1e-7), labels=[0, 1])
            hist.append({"epoch": epoch, "train_loss": total / n, "val_loss": val_loss, "val_auc": val_auc})
            if stopper.update(epoch, val_loss, val_auc):
                best_state = copy.deepcopy(model.state_dict())
                if self.ckpt_dir:
                    import os
                    os.makedirs(self.ckpt_dir, exist_ok=True)
                    torch.save(best_state, f"{self.ckpt_dir}/{self.name}_{self.arch}_{kind}.pt")
            if stopper.should_stop:
                break

        model.load_state_dict(best_state)                            # quay về epoch tốt nhất theo Val
        self.model, self.best_epoch = model.eval(), stopper.best_epoch
        self.history = pd.DataFrame(hist)
        return self

    # ---- dự đoán ----
    @staticmethod
    def _predict_loader(model, loader, dev):
        import torch
        model.eval()
        out = []
        with torch.no_grad():
            for x, _ in loader:
                with torch.autocast(device_type=dev, dtype=torch.float16, enabled=(dev == "cuda")):
                    out.append(torch.sigmoid(model(x.to(dev, non_blocking=True)).float().squeeze(1)).cpu())
        return torch.cat(out).numpy()

    def predict_score(self, df, kind, transform=None):
        """Xác suất nhãn 1 cho từng dòng của df, đúng thứ tự (có thể áp dụng `transform` lúc đánh giá)."""
        if self.model is None:
            raise RuntimeError("chưa fit")
        loader = self._loader(df, kind, train=False, transform=transform)
        return self._predict_loader(self.model, loader, self._dev())

    @classmethod
    def from_checkpoint(cls, ckpt_path, arch="resnet18", device=None):
        """Dựng lại mô hình đã huấn luyện từ file trọng số (dùng cho demo, không cần dữ liệu huấn luyện)."""
        import torch
        m = cls(None, arch=arch, pretrained=False, device=device)
        dev = m._dev()
        model = build_model(arch, pretrained=False)
        model.load_state_dict(torch.load(ckpt_path, map_location=dev))
        m.model = model.to(dev).eval()
        return m

    def predict_images(self, images, kind="roi", batch_size=32):
        """Xác suất nhãn 1 cho danh sách ảnh BGR ĐÃ CẮT (dùng cho demo, không cần manifest)."""
        import torch
        from PIL import Image
        from torchvision import transforms as T
        if self.model is None:
            raise RuntimeError("chưa fit")
        if len(images) == 0:
            return np.zeros(0)
        tf = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])
        dev, out = self._dev(), []
        with torch.no_grad():
            for i in range(0, len(images), batch_size):
                x = torch.stack([tf(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))) for im in images[i:i + batch_size]]).to(dev)
                with torch.autocast(device_type=dev, dtype=torch.float16, enabled=(dev == "cuda")):
                    out.append(torch.sigmoid(self.model(x).float().squeeze(1)).cpu())
        return torch.cat(out).numpy()
