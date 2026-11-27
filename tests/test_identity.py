"""Test cho identity.py: gom cụm theo danh tính / ảnh gốc / độ giống, và bỏ ảnh trùng."""
import numpy as np
import pytest

from glasses.identity import cluster_images, l2_normalize

T_SAME, T_DUP = 0.45, 0.95
DIM = 8


def axis(i):
    """Vector đơn vị trục i: hai trục khác nhau có cosine 0 (hai người hoàn toàn khác nhau)."""
    v = np.zeros(DIM, np.float32); v[i] = 1.0
    return v


def with_cosine(i, j, c):
    """Vector có cosine đúng bằng `c` với trục i (lệch về phía trục j)."""
    return c * axis(i) + np.sqrt(1 - c * c) * axis(j)


def run(vectors, identity=None, photo=None, **kw):
    n = len(vectors)
    identity = identity if identity is not None else [f"id{k}" for k in range(n)]
    photo = photo if photo is not None else [f"ph{k}" for k in range(n)]
    return cluster_images(l2_normalize(np.array(vectors)), identity, photo, T_SAME, T_DUP, **kw)


def test_dissimilar_unrelated_images_stay_separate():
    cl, dup = run([axis(0), axis(1), axis(2)])
    assert len(set(cl)) == 3 and not dup.any()


def test_same_identity_merges_even_if_embeddings_differ():
    cl, _ = run([axis(0), axis(1)], identity=["alice", "alice"])
    assert cl[0] == cl[1]


def test_same_photo_merges_even_if_embeddings_differ():
    cl, _ = run([axis(0), axis(1), axis(2)], photo=["p1", "p1", "p2"])
    assert cl[0] == cl[1] != cl[2]


def test_similar_embeddings_merge_across_different_identities():
    cl, _ = run([axis(0), with_cosine(0, 1, 0.6)])          # cosine 0.6 >= T_SAME
    assert cl[0] == cl[1]


def test_merging_propagates_transitively():
    # a~b (0.6), b~c (0.6) nhưng a và c giống nhau ít: vẫn cùng một cụm
    a, b = axis(0), with_cosine(0, 1, 0.6)
    c = 0.6 * b + np.sqrt(1 - 0.36) * axis(2)
    assert float(a @ c) < T_SAME
    cl, _ = run([a, b, c])
    assert cl[0] == cl[1] == cl[2]


def test_below_threshold_does_not_merge():
    cl, _ = run([axis(0), with_cosine(0, 1, 0.3)])          # 0.3 < T_SAME
    assert cl[0] != cl[1]


def test_near_identical_later_image_is_flagged_duplicate():
    cl, dup = run([axis(0), with_cosine(0, 1, 0.97), axis(3)])
    assert dup.tolist() == [False, True, False]             # chỉ ảnh sau bị bỏ, ảnh đầu được giữ
    assert cl[0] == cl[1]


def test_similar_but_not_duplicate_is_merged_but_kept():
    _, dup = run([axis(0), with_cosine(0, 1, 0.7)])         # T_SAME <= 0.7 < T_DUP
    assert not dup.any()


@pytest.mark.parametrize("block", [1, 2, 3, 1000])
def test_result_does_not_depend_on_block_size(block):
    rng = np.random.default_rng(0)
    vecs = l2_normalize(rng.normal(size=(40, DIM)) + 3 * np.eye(DIM)[rng.integers(0, 4, 40)])
    ref = cluster_images(vecs, [f"i{k}" for k in range(40)], [f"p{k}" for k in range(40)], T_SAME, T_DUP, block=1000)
    got = cluster_images(vecs, [f"i{k}" for k in range(40)], [f"p{k}" for k in range(40)], T_SAME, T_DUP, block=block)
    assert np.array_equal(ref[0], got[0]) and np.array_equal(ref[1], got[1])


def test_rejects_unnormalized_embeddings():
    with pytest.raises(ValueError, match="L2"):
        cluster_images(np.array([[2.0, 0, 0], [0, 3.0, 0]]), ["a", "b"], ["p", "q"], T_SAME, T_DUP)