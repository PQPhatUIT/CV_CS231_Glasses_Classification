"""Đọc file YAML thành đối tượng cấu hình, tính sẵn các giá trị dẫn xuất."""
from pathlib import Path
from types import SimpleNamespace

import yaml


def _to_namespace(d):
    """Đổi dict lồng nhau thành đối tượng để gọi cfg.crop.roi.up thay vì cfg["crop"]["roi"]["up"]."""
    return SimpleNamespace(**{k: _to_namespace(v) if isinstance(v, dict) else v
                              for k, v in d.items()})


def load_config(path="configs/default.yaml"):
    with open(Path(path), encoding="utf-8") as f:
        cfg = _to_namespace(yaml.safe_load(f))

    # Dẫn xuất: baseline dùng CÙNG số pixel/IOD với ROI để so sánh công bằng
    crop = cfg.crop
    crop.px_per_iod = crop.roi.out_w / (2 * crop.roi.half_w)
    crop.base.out_w = int(round(2 * crop.base.half_w * crop.px_per_iod))
    return cfg