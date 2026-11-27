"""Test cho splits.py. Quan trọng nhất: không nhóm người nào nằm ở hai tập (rò rỉ)."""
import numpy as np
import pandas as pd
import pytest

from glasses.splits import UnionFind, assert_no_leakage, assign_splits, cap_eval, cap_sample

PROPS = (0.8, 0.1, 0.1)


@pytest.fixture
def pool():
    """300 cụm với số ảnh 1..20 mỗi cụm, nhãn ngẫu nhiên: giống dữ liệu thật (người ít ảnh lẫn người nhiều ảnh)."""
    rng = np.random.default_rng(0)
    rows = []
    for c in range(300):
        for _ in range(int(rng.integers(1, 21))):
            rows.append({"cluster": c, "label": int(rng.random() < 0.4)})
    return pd.DataFrame(rows)


# ---------- cap_sample ----------
def test_cap_sample_keeps_everything_when_small(pool):
    out = cap_sample(pool, ["cluster", "label"], target_n=len(pool) + 10, seed=1)
    assert len(out) == len(pool)


def test_cap_sample_uses_smallest_cap_reaching_target(pool):
    target = 1500
    out = cap_sample(pool, ["cluster", "label"], target_n=target, seed=1)
    sizes = pool.groupby(["cluster", "label"]).size().values
    cap = out.groupby(["cluster", "label"]).size().max()

    assert len(out) >= target                           # đủ số ảnh
    assert np.minimum(sizes, cap - 1).sum() < target    # cap nhỏ hơn 1 thì không đủ -> cap là nhỏ nhất


def test_cap_sample_is_deterministic(pool):
    a = cap_sample(pool, ["cluster", "label"], 1500, seed=7)
    b = cap_sample(pool, ["cluster", "label"], 1500, seed=7)
    assert a.index.equals(b.index)


# ---------- UnionFind ----------
def test_union_find_is_transitive_and_root_is_smallest():
    uf = UnionFind(6)
    uf.union(4, 2); uf.union(2, 5)                      # 4-2-5 cùng cụm
    assert uf.find(4) == uf.find(5) == uf.find(2) == 2
    assert uf.find(0) != uf.find(2) and uf.find(1) != uf.find(3)


# ---------- assign_splits ----------
def test_assign_splits_never_splits_a_cluster(pool):
    pool["split"] = assign_splits(pool, "cluster", PROPS, seed=42)
    assert_no_leakage(pool)                             # không ném lỗi = không rò rỉ
    assert pool.split.isin(["train", "val", "test"]).all()


def test_assign_splits_follows_proportions(pool):
    pool["split"] = assign_splits(pool, "cluster", PROPS, seed=42)
    frac = pool.split.value_counts(normalize=True)
    for name, p in zip(["train", "val", "test"], PROPS):
        assert frac[name] == pytest.approx(p, abs=0.02)


def test_assign_splits_is_deterministic(pool):
    a = assign_splits(pool, "cluster", PROPS, seed=42)
    b = assign_splits(pool, "cluster", PROPS, seed=42)
    assert a.equals(b)


# ---------- cap_eval ----------
def test_cap_eval_only_trims_val_and_test(pool):
    pool["split"] = assign_splits(pool, "cluster", PROPS, seed=42)
    n_train_before = (pool.split == "train").sum()
    out = cap_eval(pool, cap=3, seed=42)

    assert (out.split == "train").sum() == n_train_before            # Train không bị đụng
    ev = out[out.split != "train"]
    assert ev.groupby(["cluster", "label"]).size().max() <= 3        # Val/Test đã bị chặn
    assert_no_leakage(out)


# ---------- chính hàm kiểm tra rò rỉ ----------
def test_assert_no_leakage_catches_per_row_split(pool):
    """Chia từng ảnh (sai cách) làm một người nằm ở nhiều tập: hàm kiểm tra phải bắt được."""
    rng = np.random.default_rng(0)
    pool["split"] = rng.choice(["train", "val", "test"], size=len(pool), p=PROPS)
    with pytest.raises(ValueError, match="nhiều tập"):
        assert_no_leakage(pool)