"""Kiểm thử các độ đo."""

import numpy as np

from src.metrics import cluster_acc, evaluate


def test_acc_is_permutation_invariant():
    y = np.array([0, 0, 1, 1, 2, 2])
    assert cluster_acc(y, np.array([2, 2, 0, 0, 1, 1])) == 1.0


def test_acc_with_more_clusters_than_classes():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0, 0, 1, 2, 2, 2])  # cụm 1 thừa, không được ghép
    assert abs(cluster_acc(y, p) - 5 / 6) < 1e-12


def test_evaluate_internal_nan_for_single_cluster():
    X = np.random.default_rng(0).normal(size=(20, 3))
    out = evaluate(np.zeros(20, dtype=int), X=X, internal=True)
    assert np.isnan(out["Silhouette"]) and out["n_clusters"] == 1
