"""Đọc tên file và nhãn của MeGlass."""
import os
import re

import pandas as pd

# Tên file: <flickr_user>_identity_<n>@<photo_id>_<chỉ số mặt trong ảnh>.jpg
# Lưu ý: hậu tố cuối cùng KHÔNG phải nhãn (nhãn nằm trong meta.txt).
NAME_RE = re.compile(r"^(?P<user>.+?)_(?P<ident>identity_\d+)@(?P<photo>\d+)_(?P<k>\d+)$")


def parse_name(filename):
    """Tách tên file thành danh tính, ID ảnh gốc, chỉ số mặt. Trả None nếu tên không khớp mẫu.

    Danh tính = user + identity (KHÔNG chỉ user: một user có thể đăng ảnh của nhiều người).
    ID ảnh gốc dùng để gom các mặt cùng một tấm ảnh về cùng một tập.
    """
    m = NAME_RE.match(os.path.splitext(os.path.basename(filename))[0])
    if m is None:
        return None
    return {"identity": f"{m['user']}_{m['ident']}", "photo": m["photo"], "face_idx": int(m["k"])}


def load_labels(meta_path):
    """Đọc meta.txt (mỗi dòng: <tên file> <nhãn 0/1>) thành dict {tên file: nhãn}."""
    labels = {}
    with open(meta_path, encoding="utf-8") as f:
        for line in f:
            name, y = line.split()
            if y not in ("0", "1"):
                raise ValueError(f"Nhãn không phải 0/1 ở dòng: {line.strip()!r}")
            labels[name] = int(y)
    return labels


def build_meta(paths, labels):
    """Bảng meta (path, label, identity, photo). Báo lỗi rõ ràng nếu thiếu nhãn hoặc tên file lạ."""
    rows, no_label, bad_name = [], [], []
    for p in paths:
        base = os.path.basename(p)
        info = parse_name(base)
        if base not in labels:
            no_label.append(base)
        if info is None:
            bad_name.append(base)
        if base in labels and info is not None:
            rows.append({"path": p, "label": labels[base],
                         "identity": info["identity"], "photo": info["photo"]})
    if no_label:
        raise ValueError(f"{len(no_label)} ảnh không có trong meta.txt, ví dụ: {no_label[:3]}")
    if bad_name:
        raise ValueError(f"{len(bad_name)} tên file không khớp mẫu, ví dụ: {bad_name[:3]}")
    return pd.DataFrame(rows)