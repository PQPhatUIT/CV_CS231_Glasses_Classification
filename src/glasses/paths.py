"""Quy ước đường dẫn ảnh đã cắt của dataset (giải nén từ roi.zip / base.zip)."""


def image_path(root, kind, split, label, name):
    """Đường dẫn ảnh: <root>/<kind>/<split>/<label>/<name>, với kind = 'roi' hoặc 'base'."""
    if kind not in ("roi", "base"):
        raise ValueError(f"kind phải là 'roi' hoặc 'base', nhận được {kind!r}")
    return f"{root}/{kind}/{split}/{int(label)}/{name}"


def row_path(root, kind, row):
    """Như image_path nhưng nhận một dòng của manifest (có cột split, label, name)."""
    return image_path(root, kind, row.split, row.label, row.name)