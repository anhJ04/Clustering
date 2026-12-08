
import numpy as np
import pytest

from src.distances import (
    pairwise_distances,
    validate_distance_matrix,
    load_distance_matrix,
    save_distance_matrix,
)


def test_euclidean_distance():
    X = np.array([
        [0, 0],
        [3, 4],
        [0, 4]
    ])

    D = pairwise_distances(X)

    assert D.shape == (3, 3)
    assert np.allclose(D[0, 1], 5.0)
    assert np.allclose(D[0, 2], 4.0)
    assert np.allclose(D[1, 2], 3.0)


def test_distance_matrix_properties():
    X = np.array([
        [1, 2],
        [3, 4],
        [5, 6]
    ])

    D = pairwise_distances(X)

    assert np.allclose(D, D.T)
    assert np.allclose(np.diag(D), 0)
    assert np.all(D >= 0)


def test_manhattan_distance():
    X = np.array([
        [0, 0],
        [3, 4]
    ])

    D = pairwise_distances(X, metric="manhattan")

    assert np.allclose(D[0, 1], 7.0)


def test_chebyshev_distance():
    X = np.array([
        [0, 0],
        [3, 4]
    ])

    D = pairwise_distances(X, metric="chebyshev")

    assert np.allclose(D[0, 1], 4.0)


def test_save_and_load(tmp_path):
    D = np.array([
        [0, 2, 3],
        [2, 0, 1],
        [3, 1, 0]
    ], dtype=float)

    filepath = tmp_path / "distances.dat"

    save_distance_matrix(D, filepath)
    loaded = load_distance_matrix(filepath)

    assert np.allclose(D, loaded)


def test_invalid_matrix():
    D = np.array([
        [0, 1],
        [2, 0]
    ])

    with pytest.raises(ValueError):
        validate_distance_matrix(D)
