"""Test cho evaluate.py: metric, ngưỡng, bootstrap theo cụm, ΔAUC có cặp."""
import numpy as np
import pytest

from glasses.evaluate import (best_threshold, bootstrap_auc, cluster_bootstrap_indices, metrics_at,
                              paired_delta_auc, percentile_ci, random_guess, retained_signal)


def toy(n=400, strength=3.0, seed=0):
    """Nhãn ngẫu nhiên (40% nhãn 1), điểm số = nhãn * strength + nhiễu, qua sigmoid; cụm gồm 4 ảnh."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.4).astype(int)
    p = 1 / (1 + np.exp(-((y * 2 - 1) * strength + rng.normal(0, 1, n))))
    return y, p, np.arange(n) // 4


# ---------- metrics_at / best_threshold / random_guess ----------
def test_metrics_perfect_and_inverted():
    y = np.array([0, 0, 1, 1])
    good = metrics_at(y, np.array([0.1, 0.2, 0.8, 0.9]), 0.5)
    assert all(good[k] == 1.0 for k in good)
    bad = metrics_at(y, np.array([0.9, 0.8, 0.2, 0.1]), 0.5)
    assert bad["auc"] == 0.0 and bad["macro_f1"] == 0.0


def test_best_threshold_separates_and_is_deterministic():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.8])
    t = best_threshold(y, p)
    assert 0.3 < t <= 0.6
    assert t == best_threshold(y, p)
    assert metrics_at(y, p, t)["macro_f1"] == 1.0


def test_random_guess_uses_majority_class():
    y = np.array([0] * 70 + [1] * 30)
    g = random_guess(y)
    assert g["auc"] == 0.5 and g["accuracy"] == pytest.approx(0.7) and g["f1_pos"] == 0.0


# ---------- cluster_bootstrap_indices ----------
def test_bootstrap_resamples_whole_clusters_only():
    y, p, clusters = toy()
    sizes = np.bincount(clusters)
    for idx in cluster_bootstrap_indices(clusters, y, n_boot=20, seed=1):
        counts = np.bincount(clusters[idx], minlength=len(sizes))
        assert (counts % sizes == 0).all()              # mỗi cụm xuất hiện nguyên khối (bội của cỡ cụm)


def test_bootstrap_has_requested_count_and_both_classes():
    y, p, clusters = toy()
    boots = cluster_bootstrap_indices(clusters, y, n_boot=50, seed=1)
    assert len(boots) == 50
    assert all(len(np.unique(y[i])) == 2 for i in boots)


def test_bootstrap_is_deterministic():
    y, p, clusters = toy()
    a = cluster_bootstrap_indices(clusters, y, 10, seed=3)
    b = cluster_bootstrap_indices(clusters, y, 10, seed=3)
    assert all(np.array_equal(x, z) for x, z in zip(a, b))


# ---------- bootstrap_auc / percentile_ci ----------
def test_ci_contains_point_estimate_for_noisy_scores():
    from sklearn.metrics import roc_auc_score
    y, p, clusters = toy(n=600, strength=0.6)
    boots = cluster_bootstrap_indices(clusters, y, 300, seed=1)
    lo, hi = percentile_ci(bootstrap_auc(y, p, boots))
    assert lo < roc_auc_score(y, p) < hi and hi - lo > 0.01


def test_ci_is_tight_for_perfect_scores():
    y, _, clusters = toy()
    boots = cluster_bootstrap_indices(clusters, y, 100, seed=1)
    lo, hi = percentile_ci(bootstrap_auc(y, y.astype(float), boots))
    assert lo == hi == 1.0


# ---------- paired_delta_auc ----------
def test_paired_delta_is_zero_for_identical_scores():
    y, p, clusters = toy()
    boots = cluster_bootstrap_indices(clusters, y, 100, seed=1)
    d, lo, hi = paired_delta_auc(y, p, p, boots)
    assert d == 0 and lo == hi == 0


def test_paired_delta_detects_a_real_difference():
    y, p_good, clusters = toy(n=800, strength=1.5, seed=0)
    _, p_bad, _ = toy(n=800, strength=0.3, seed=0)
    boots = cluster_bootstrap_indices(clusters, y, 300, seed=1)
    d, lo, hi = paired_delta_auc(y, p_good, p_bad, boots)
    assert d > 0.1 and lo > 0                           # CI không chứa 0


# ---------- retained_signal ----------
def test_retained_signal_values():
    assert retained_signal(1.0, 0.5) == pytest.approx(0.0)
    assert retained_signal(1.0, 1.0) == pytest.approx(1.0)
    assert retained_signal(1.0, 0.75) == pytest.approx(0.5)


def test_retained_signal_is_nan_when_clean_auc_is_near_chance():
    assert np.isnan(retained_signal(0.52, 0.5))
    out = retained_signal(np.array([1.0, 0.52]), np.array([0.5, 0.5]))
    assert out[0] == pytest.approx(0.0) and np.isnan(out[1])