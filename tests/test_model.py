"""Kiểm thử cài đặt FINCH của nhóm.

Chạy: ``pytest -q`` từ thư mục gốc của repo.
"""

import numpy as np
import pytest
from scipy.sparse.csgraph import connected_components
from sklearn.datasets import load_digits, load_iris, load_wine, make_blobs

from src.metrics import ari, cluster_acc
from src.model import adjacency_matrix, finch, first_neighbors, partition_from_neighbors, required_clusters


def same_partition(a, b) -> bool:
    """Hai phân hoạch trùng nhau sau khi đổi tên nhãn."""
    a, b = np.asarray(a), np.asarray(b)
    pairs = set(zip(a.tolist(), b.tolist()))
    return len(pairs) == len(set(a.tolist())) == len(set(b.tolist()))


def random_dataset(seed):
    rng = np.random.default_rng(seed)
    n, d = int(rng.integers(5, 400)), int(rng.integers(2, 40))
    return rng.normal(size=(n, d)) * rng.uniform(0.1, 3) + rng.integers(0, 4, size=(n, 1))


# --- Ví dụ chạy tay trong ghi chú đọc hiểu -----------------------------------
def test_hand_example_1d():
    x = np.array([0, 1, 3, 10, 11, 13, 30], dtype=float)[:, None]
    kappa, _ = first_neighbors(x)
    assert kappa.tolist() == [1, 0, 1, 4, 3, 4, 5]  # a->b, b->a, c->b, d->e, e->d, f->e, g->f
    res = finch(x)
    assert res.n_clusters == [2]
    assert same_partition(res.partitions[0], [0, 0, 0, 1, 1, 1, 1])
    assert res.stop_reason == "mức mới chỉ còn 1 cụm"


def test_equation1_matches_definition_on_small_case():
    kappa = np.array([1, 0, 1, 4, 3, 4, 5])
    A = adjacency_matrix(kappa, mode="eq1").toarray()
    n = len(kappa)
    expected = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in range(n):
            if i != j and (j == kappa[i] or kappa[j] == i or kappa[i] == kappa[j]):
                expected[i, j] = 1
    assert np.array_equal(A, expected)


# --- Tính chất 1-3 ----------------------------------------------------------
@pytest.mark.parametrize("seed", range(50))
def test_property1_condition3_is_redundant(seed):
    X = random_dataset(seed)
    kappa, _ = first_neighbors(X)
    l_eq1, c_eq1 = partition_from_neighbors(kappa, mode="eq1")
    l_1nn, c_1nn = partition_from_neighbors(kappa, mode="1nn")
    assert c_eq1 == c_1nn and same_partition(l_eq1, l_1nn)


@pytest.mark.parametrize("seed", range(50))
def test_property2_one_mutual_pair_per_cluster(seed):
    X = random_dataset(seed)
    kappa, _ = first_neighbors(X)
    labels, c = partition_from_neighbors(kappa)
    i = np.arange(len(kappa))
    mutual = (kappa[kappa] == i) & (i < kappa)
    assert mutual.sum() == c
    assert np.array_equal(np.bincount(labels[i[mutual]], minlength=c), np.ones(c))
    assert np.bincount(labels).min() >= 2  # không có singleton


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_property3_levels_at_least_halve(metric):
    X, _ = load_digits(return_X_y=True)
    res = finch(X, metric=metric)
    n = X.shape[0]
    assert res.n_clusters[0] <= n // 2
    for a, b in zip(res.n_clusters, res.n_clusters[1:]):
        assert b <= a // 2
    assert res.n_levels <= int(np.log2(n))


# --- Tìm láng giềng ----------------------------------------------------------
@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
@pytest.mark.parametrize("method", ["kd_tree", "ball_tree"])
def test_tree_neighbors_match_brute(metric, method):
    X, _ = load_digits(return_X_y=True)
    X = X + np.random.default_rng(0).normal(scale=1e-3, size=X.shape)  # tránh khoảng cách bằng nhau
    k_brute, d_brute = first_neighbors(X, metric=metric, method="brute", chunk_size=300)
    k_tree, d_tree = first_neighbors(X, metric=metric, method=method)
    assert np.array_equal(k_brute, k_tree)
    assert np.allclose(d_brute, d_tree, atol=1e-6)


def test_chunk_size_does_not_change_result():
    X, _ = load_digits(return_X_y=True)
    a, _ = first_neighbors(X, chunk_size=100)
    b, _ = first_neighbors(X, chunk_size=5000)
    assert np.array_equal(a, b)


def test_duplicates_handled():
    X = np.array([[0.0], [0.0], [0.0], [5.0], [5.1]])
    kappa, dist = first_neighbors(X, method="kd_tree")
    assert all(kappa[i] != i for i in range(len(X)))
    res = finch(X)
    assert res.n_clusters[0] == 2


# --- Thuật toán 2 ------------------------------------------------------------
@pytest.mark.parametrize("k", [2, 3, 5, 7, 10, 25])
def test_required_clusters_gives_exactly_k(k):
    X, _ = load_digits(return_X_y=True)
    res = finch(X)
    labels, level = required_clusters(X, res, k)
    assert np.unique(labels).shape[0] == k
    # Phân hoạch mới phải là phân hoạch thô hơn của mức xuất phát.
    start = res.partitions[level]
    for c in np.unique(start):
        assert np.unique(labels[start == c]).shape[0] == 1


def test_required_clusters_rejects_k_above_first_level():
    X, _ = make_blobs(n_samples=50, centers=3, random_state=0)
    res = finch(X)
    with pytest.raises(ValueError):
        required_clusters(X, res, res.n_clusters[0] + 1)


# --- Chất lượng tối thiểu -----------------------------------------------------
def test_well_separated_blobs_recovered():
    X, y = make_blobs(n_samples=600, centers=4, cluster_std=0.5, random_state=0)
    res = finch(X)
    labels, _ = required_clusters(X, res, 4)
    assert ari(y, labels) > 0.99
    assert cluster_acc(y, labels) > 0.99


def test_single_linkage_first_level_identical():
    X, _ = load_iris(return_X_y=True)
    X = X + np.random.default_rng(1).normal(scale=1e-6, size=X.shape)
    a = finch(X, linkage="centroid")
    b = finch(X, linkage="single")
    assert same_partition(a.partitions[0], b.partitions[0])


def test_early_exit_never_merges_more():
    X, _ = load_wine(return_X_y=True)
    plain = finch(X)
    gated = finch(X, early_exit=True)
    for a, b in zip(plain.n_clusters, gated.n_clusters):
        assert b >= a
