
"""
Distance utilities for Density Peak Clustering (DPC).

Supported input:
- Feature matrix X: shape (n_samples, n_features).
- Precomputed distance matrix D: shape (n_samples, n_samples).

The implementation uses NumPy only.
"""

from pathlib import Path

import numpy as np


SUPPORTED_METRICS = {"euclidean", "manhattan", "chebyshev"}


def _validate_feature_matrix(X):
    """
    Validate a feature matrix.

    Parameters
    ----------
    X : array-like, shape (n_samples, n_features)

    Returns
    -------
    np.ndarray
        Validated float64 feature matrix.
    """
    X = np.asarray(X, dtype=np.float64)

    if X.ndim != 2:
        raise ValueError(
            f"X must be a 2D array, received shape {X.shape}."
        )

    if X.shape[0] == 0:
        raise ValueError("X must contain at least one sample.")

    if X.shape[1] == 0:
        raise ValueError("X must contain at least one feature.")

    if not np.all(np.isfinite(X)):
        raise ValueError("X contains NaN or infinite values.")

    return X


def validate_distance_matrix(D, atol=1e-8):
    """
    Validate a precomputed distance matrix.

    A valid distance matrix must:
    - Be square.
    - Contain only finite values.
    - Be non-negative.
    - Be symmetric.
    - Have a zero diagonal.

    Small floating-point errors are corrected.

    Parameters
    ----------
    D : array-like, shape (n_samples, n_samples)
    atol : float, default=1e-8
        Numerical tolerance.

    Returns
    -------
    np.ndarray
        Validated distance matrix.
    """
    D = np.asarray(D, dtype=np.float64)

    if D.ndim != 2:
        raise ValueError("Distance matrix must be a 2D array.")

    if D.shape[0] != D.shape[1]:
        raise ValueError(
            f"Distance matrix must be square, received shape {D.shape}."
        )

    if D.shape[0] == 0:
        raise ValueError("Distance matrix must not be empty.")

    if not np.all(np.isfinite(D)):
        raise ValueError("Distance matrix contains NaN or infinite values.")

    if np.any(D < -atol):
        raise ValueError("Distance matrix contains negative distances.")

    if not np.allclose(D, D.T, atol=atol, rtol=0):
        raise ValueError("Distance matrix must be symmetric.")

    if not np.allclose(np.diag(D), 0.0, atol=atol, rtol=0):
        raise ValueError("Distance matrix must have a zero diagonal.")

    # Correct small floating-point differences.
    D = (D + D.T) / 2.0
    D[D < 0] = 0.0
    np.fill_diagonal(D, 0.0)

    return D


def pairwise_distances(X, metric="euclidean"):
    """
    Compute pairwise distances between samples.

    Parameters
    ----------
    X : array-like, shape (n_samples, n_features)
        Input feature matrix.
    metric : str, default="euclidean"
        Distance metric:
        - "euclidean": Euclidean distance.
        - "manhattan": Manhattan distance.
        - "chebyshev": Chebyshev distance.

    Returns
    -------
    np.ndarray
        Distance matrix of shape (n_samples, n_samples).
    """
    X = _validate_feature_matrix(X)

    if metric not in SUPPORTED_METRICS:
        raise ValueError(
            f"Unsupported metric '{metric}'. "
            f"Choose from {sorted(SUPPORTED_METRICS)}."
        )

    n_samples = X.shape[0]

    if metric == "euclidean":
        # ||x_i - x_j||^2 = ||x_i||^2 + ||x_j||^2 - 2*x_i*x_j
        squared_norms = np.sum(X ** 2, axis=1)

        squared_distances = (
            squared_norms[:, None]
            + squared_norms[None, :]
            - 2.0 * (X @ X.T)
        )

        # Avoid negative values caused by floating-point errors.
        squared_distances = np.maximum(squared_distances, 0.0)

        D = np.sqrt(squared_distances)

    else:
        # Compute distances row by row to avoid creating
        # a large (n_samples, n_samples, n_features) array.
        D = np.zeros((n_samples, n_samples), dtype=np.float64)

        for i in range(n_samples):
            differences = np.abs(X - X[i])

            if metric == "manhattan":
                D[i] = np.sum(differences, axis=1)

            elif metric == "chebyshev":
                D[i] = np.max(differences, axis=1)
    np.fill_diagonal(D, 0.0)
    return validate_distance_matrix(D)


def load_distance_matrix(
    filepath,
    delimiter=None,
    skiprows=0,
    validate=True
):
    """
    Load a precomputed distance matrix from a file.

    Supported formats:
    - .npy
    - .dat
    - .txt
    - .csv

    Text files are loaded using numpy.loadtxt.

    Parameters
    ----------
    filepath : str or Path
        Path to the distance matrix file.
    delimiter : str or None, default=None
        Column delimiter. None means whitespace-separated.
    skiprows : int, default=0
        Number of header rows to skip.
    validate : bool, default=True
        Whether to validate the loaded matrix.

    Returns
    -------
    np.ndarray
        Distance matrix.
    """
    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(
            f"Distance matrix file not found: {filepath}"
        )

    suffix = filepath.suffix.lower()

    if suffix == ".npy":
        D = np.load(filepath)

    elif suffix in {".dat", ".txt", ".csv"}:
        D = np.loadtxt(
            filepath,
            delimiter=delimiter,
            skiprows=skiprows,
            dtype=np.float64
        )

    else:
        raise ValueError(
            f"Unsupported file format '{suffix}'. "
            "Supported formats: .npy, .dat, .txt, .csv."
        )

    if validate:
        D = validate_distance_matrix(D)

    return D


def save_distance_matrix(D, filepath):
    """
    Save a distance matrix to a file.

    Supported formats:
    - .npy
    - .dat
    - .txt
    - .csv
    """
    D = validate_distance_matrix(D)
    filepath = Path(filepath)

    filepath.parent.mkdir(parents=True, exist_ok=True)

    suffix = filepath.suffix.lower()

    if suffix == ".npy":
        np.save(filepath, D)

    elif suffix in {".dat", ".txt", ".csv"}:
        delimiter = "," if suffix == ".csv" else " "
        np.savetxt(filepath, D, delimiter=delimiter, fmt="%.10f")

    else:
        raise ValueError(
            f"Unsupported file format '{suffix}'."
        )


def compute_distance_matrix(X, metric="euclidean"):
    """
    Alias for pairwise_distances().
    """
    return pairwise_distances(X, metric=metric)


def load_distance_matrix_from_edges(filepath, n_samples=None):
    """
    Load a distance matrix stored as an edge list.

    Each row contains:
        sample_i sample_j distance_ij

    Indices in the file are assumed to start from 1.

    Parameters
    ----------
    filepath : str or Path
        Path to the edge-list file.
    n_samples : int or None
        Number of samples. If None, infer from maximum index.

    Returns
    -------
    np.ndarray
        Symmetric distance matrix.
    """
    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(filepath)

    edges = np.loadtxt(filepath, dtype=np.float64)

    if edges.ndim != 2 or edges.shape[1] != 3:
        raise ValueError(
            f"Expected 3 columns (i, j, distance), "
            f"received shape {edges.shape}."
        )

    indices = edges[:, :2]

    if not np.all(np.isfinite(edges)):
        raise ValueError("Edge list contains NaN or infinite values.")

    if not np.all(indices == np.floor(indices)):
        raise ValueError("Sample indices must be integers.")

    if np.any(indices < 1):
        raise ValueError("Sample indices must start from 1.")

    if np.any(edges[:, 2] < 0):
        raise ValueError("Distances must be non-negative.")

    indices = indices.astype(int)

    if n_samples is None:
        n_samples = int(indices.max())

    if np.any(indices > n_samples):
        raise ValueError("Sample index exceeds n_samples.")

    D = np.full(
        (n_samples, n_samples),
        np.nan,
        dtype=np.float64
    )

    for i, j, distance in edges:
        i, j = int(i) - 1, int(j) - 1

        if np.isfinite(D[i, j]):
            if not np.isclose(D[i, j], distance):
                raise ValueError(
                    f"Conflicting distances for pair ({i + 1}, {j + 1})."
                )
        else:
            D[i, j] = distance

        if np.isfinite(D[j, i]):
            if not np.isclose(D[j, i], distance):
                raise ValueError(
                    f"Conflicting distances for pair ({j + 1}, {i + 1})."
                )
        else:
            D[j, i] = distance

    if np.any(np.isnan(D)):
        missing = np.argwhere(np.isnan(D))
        raise ValueError(
            f"Distance matrix is incomplete. "
            f"Missing {len(missing)} entries."
        )

    return validate_distance_matrix(D)
