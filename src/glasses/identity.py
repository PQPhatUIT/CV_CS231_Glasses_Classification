"""Gom ảnh cùng một người thành cụm và bỏ ảnh gần như trùng, dựa trên embedding (đã L2-chuẩn hoá)."""
import numpy as np

from glasses.splits import UnionFind


def l2_normalize(x):
    """Chuẩn hoá từng hàng về độ dài 1 để tích vô hướng = cosine."""
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _union_same_key(uf, keys):
    """Gộp mọi phần tử có cùng giá trị `keys` (vd cùng danh tính, cùng ảnh gốc) vào một cụm."""
    for idxs in _groups(keys):
        for j in idxs[1:]:
            uf.union(idxs[0], j)


def _groups(keys):
    """Danh sách các mảng chỉ số, mỗi mảng ứng với một giá trị khác nhau của `keys`."""
    order = np.argsort(keys, kind="stable")
    sorted_keys = np.asarray(keys)[order]
    cuts = np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1]) + 1
    return np.split(order, cuts)


def cluster_images(emb, identity, photo, t_same, t_dup, block=2048):
    """Trả về (cluster_id, is_dup) cho từng ảnh.

    Hai ảnh vào CÙNG CỤM nếu: cùng `identity`, hoặc cùng `photo` (một tấm ảnh gốc),
    hoặc cosine(embedding) >= t_same. Cụm được lan truyền: A~B và B~C thì A, B, C cùng cụm.
    Ảnh bị coi là trùng (is_dup) nếu có ảnh đứng TRƯỚC nó với cosine >= t_dup: ảnh sau bị bỏ.

    Gom thừa (gộp nhầm người) an toàn hơn gom thiếu (một người nằm ở hai tập).
    """
    emb = np.asarray(emb, dtype=np.float32)
    if not np.allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-3):
        raise ValueError("embedding chưa được L2-chuẩn hoá: gọi l2_normalize trước")

    n = len(emb)
    uf = UnionFind(n)
    _union_same_key(uf, np.asarray(identity))
    _union_same_key(uf, np.asarray(photo))

    is_dup = np.zeros(n, bool)
    for start in range(0, n, block):                       # so khớp theo khối để tiết kiệm RAM
        sim = emb[start:start + block] @ emb.T
        rows, cols = np.where(sim >= t_same)
        for a, b in zip(rows + start, cols):
            if a < b:
                uf.union(a, b)
                if sim[a - start, b] >= t_dup:
                    is_dup[b] = True                       # ảnh sau gần như trùng ảnh trước
    cluster_id = np.array([uf.find(i) for i in range(n)])
    return cluster_id, is_dup