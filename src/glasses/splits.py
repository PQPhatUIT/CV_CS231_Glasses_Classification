"""Lấy mẫu theo nhóm, gom cụm (union-find) và chia tập theo nhóm người."""
import numpy as np
import pandas as pd


def cap_sample(df, group_cols, target_n, seed):
    """Giới hạn số ảnh mỗi nhóm bằng cap nhỏ nhất mà tổng vẫn >= target_n.

    Cap nhỏ nhất giữ được nhiều nhóm nhất có thể: không để vài người đông ảnh
    chi phối bộ dữ liệu. Nếu df đã nhỏ hơn target_n thì giữ nguyên.
    """
    if len(df) <= target_n:
        return df.copy()
    sizes = df.groupby(group_cols).size().values
    max_size = int(sizes.max())
    cap = next((c for c in range(1, max_size + 1) if np.minimum(sizes, c).sum() >= target_n),
               max_size)
    shuffled = df.sample(frac=1, random_state=seed)        # xáo trước để chọn ảnh ngẫu nhiên trong nhóm
    return shuffled.groupby(group_cols).head(cap)


class UnionFind:
    """Gộp các phần tử có liên hệ (cùng người, cùng ảnh gốc, embedding gần nhau) thành cụm."""

    def __init__(self, n):
        self.parent = np.arange(n)

    def find(self, x):
        p = self.parent
        while p[x] != x:
            p[x] = p[p[x]]          # nén đường đi để lần sau tìm nhanh hơn
            x = p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)         # gốc của cụm luôn là chỉ số nhỏ nhất


def assign_splits(df, group_col, props, seed):
    """Gán NGUYÊN nhóm (cụm người) vào train/val/test, bám tỉ lệ `props` theo số ảnh.

    Tham lam: duyệt các nhóm theo thứ tự ngẫu nhiên, mỗi nhóm vào tập đang
    thiếu nhiều nhất so với mục tiêu.
    """
    rng = np.random.default_rng(seed)
    sizes = df.groupby(group_col).size()
    groups = sizes.index.to_numpy().copy()
    rng.shuffle(groups)

    target = np.array(props) * len(df)
    got = np.zeros(3)
    mapping = {}
    for g in groups:
        s = int(np.argmax(target - got))
        mapping[g] = s
        got[s] += sizes[g]
    return df[group_col].map(mapping).map({0: "train", 1: "val", 2: "test"})


def cap_eval(df, cap, seed, group_cols=("cluster", "label"), split_col="split"):
    """Val/Test: giữ tối đa `cap` ảnh mỗi (cụm, nhãn); Train giữ nguyên.

    Để một vài người nhiều ảnh không chi phối điểm đánh giá.
    """
    is_train = df[split_col] == "train"
    ev = df[~is_train].sample(frac=1, random_state=seed).groupby(list(group_cols)).head(cap)
    return pd.concat([df[is_train], ev]).sample(frac=1, random_state=seed).reset_index(drop=True)


def assert_no_leakage(df, group_col="cluster", split_col="split"):
    """Báo lỗi nếu có nhóm (người) xuất hiện ở hơn một tập: dữ liệu bị rò rỉ."""
    n_splits = df.groupby(group_col)[split_col].nunique()
    bad = n_splits[n_splits > 1]
    if len(bad):
        raise ValueError(f"{len(bad)} nhóm nằm ở nhiều tập, ví dụ: {list(bad.index[:5])}")