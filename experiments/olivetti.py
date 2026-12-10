
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.dpc import DensityPeakClustering
from src.distances import validate_distance_matrix


ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data" / "raw" / "olivetti_face" / "distances_olivetti.dat"
FIGURE_DIR = ROOT / "results" / "figures"
RESULT_DIR = ROOT / "results" / "data"


def load_olivetti_distance_matrix(filepath):
    """
    Load Olivetti distance data.

    Supported formats:
    1. Dense N x N distance matrix.
    2. Three columns: row_index, column_index, distance.
       Both 0-based and 1-based indices are supported.
    """
    raw = np.loadtxt(filepath)

    # Case 1: dense distance matrix
    if raw.ndim == 2 and raw.shape[0] == raw.shape[1]:
        D = raw.astype(float)

    # Case 2: row, column, distance
    elif raw.ndim == 2 and raw.shape[1] == 3:
        indices = raw[:, :2].astype(int)
        values = raw[:, 2].astype(float)

        min_index = indices.min()
        max_index = indices.max()

        if min_index >= 1:
            indices = indices - 1

        n_samples = int(indices.max()) + 1

        D = np.full((n_samples, n_samples), np.nan, dtype=float)

        for (i, j), value in zip(indices, values):
            D[i, j] = value

        # Fill missing symmetric entries if the file stores
        # only one triangle of the matrix.
        missing = np.isnan(D)
        D[missing] = D.T[missing]

        if np.isnan(D).any():
            raise ValueError(
                "Distance file contains missing matrix entries."
            )

    else:
        raise ValueError(
            f"Unsupported distance file shape: {raw.shape}"
        )

    # Remove tiny numerical asymmetry.
    if not np.allclose(D, D.T, atol=1e-6):
        raise ValueError(
            "Distance matrix is not symmetric. "
            "Please inspect the original distance file."
        )

    D = (D + D.T) / 2.0
    np.fill_diagonal(D, 0.0)

    return validate_distance_matrix(D)


def classical_mds(D, n_components=2):
    """
    Classical Multidimensional Scaling.
    Converts a distance matrix into low-dimensional coordinates.
    """
    n = D.shape[0]

    D_squared = D ** 2

    J = np.eye(n) - np.ones((n, n)) / n

    B = -0.5 * J @ D_squared @ J

    eigenvalues, eigenvectors = np.linalg.eigh(B)

    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    eigenvalues = np.maximum(eigenvalues[:n_components], 0)

    coordinates = (
        eigenvectors[:, :n_components]
        * np.sqrt(eigenvalues)
    )

    return coordinates


def plot_distance_matrix(D, output_path):
    plt.figure(figsize=(8, 7))

    plt.imshow(
        D,
        cmap="viridis",
        interpolation="nearest",
        aspect="auto"
    )

    plt.colorbar(label="Distance")
    plt.title("Olivetti Face - Distance Matrix")
    plt.xlabel("Sample index")
    plt.ylabel("Sample index")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_decision_graph(model, output_path):
    rho = model.rho_
    delta = model.delta_
    centers = model.centers_

    plt.figure(figsize=(8, 6))

    plt.scatter(
        rho,
        delta,
        s=20,
        alpha=0.65,
        label="Data points"
    )

    plt.scatter(
        rho[centers],
        delta[centers],
        color="red",
        marker="*",
        s=180,
        label="Cluster centers"
    )

    for center in centers:
        plt.annotate(
            str(center + 1),
            (rho[center], delta[center]),
            xytext=(5, 5),
            textcoords="offset points"
        )

    plt.xlabel("Local density (rho)")
    plt.ylabel("Distance to nearest higher-density point (delta)")
    plt.title("Olivetti Face - Decision Graph")
    plt.legend()
    plt.grid(alpha=0.2)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_mds_clusters(D, model, output_path):
    coordinates = classical_mds(D)

    labels = model.labels_
    centers = model.centers_
    halo = model.halo_

    plt.figure(figsize=(9, 7))

    for cluster_id in np.unique(labels):
        cluster_mask = labels == cluster_id
        core_mask = cluster_mask & ~halo

        plt.scatter(
            coordinates[core_mask, 0],
            coordinates[core_mask, 1],
            s=25,
            alpha=0.75,
            label=f"Cluster {cluster_id}"
        )

    # Halo points are displayed in black.
    if np.any(halo):
        plt.scatter(
            coordinates[halo, 0],
            coordinates[halo, 1],
            color="black",
            s=22,
            marker="x",
            label="Halo"
        )

    # Cluster centers are displayed as red stars.
    plt.scatter(
        coordinates[centers, 0],
        coordinates[centers, 1],
        color="red",
        marker="*",
        s=220,
        edgecolors="black",
        linewidths=0.5,
        label="Centers"
    )

    plt.xlabel("MDS dimension 1")
    plt.ylabel("MDS dimension 2")
    plt.title("Olivetti Face - DPC Clustering (MDS)")
    plt.legend(
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        fontsize=8
    )
    plt.grid(alpha=0.2)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def save_results(model, output_csv, centers_csv):
    n_samples = len(model.labels_)

    results = pd.DataFrame({
        "sample_id": np.arange(1, n_samples + 1),
        "cluster": model.labels_,
        "rho": model.rho_,
        "delta": model.delta_,
        "gamma": model.gamma_,
        "is_halo": model.halo_,
        "is_core": model.core_mask_
    })

    results.to_csv(output_csv, index=False)

    centers = pd.DataFrame({
        "center_id": np.arange(1, len(model.centers_) + 1),
        "sample_id": model.centers_ + 1,
        "rho": model.rho_[model.centers_],
        "delta": model.delta_[model.centers_],
        "gamma": model.gamma_[model.centers_]
    })

    centers.to_csv(centers_csv, index=False)


def run_experiment(n_clusters=40, kernel="cutoff", neighbor_percent=2.0):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 55)
    print("Dataset: Olivetti Face")
    print("=" * 55)

    print("Loading distance matrix...")
    D = load_olivetti_distance_matrix(DATA_FILE)

    n_samples = D.shape[0]

    print("Distance matrix shape:", D.shape)
    print("Number of samples:", n_samples)
    print("Minimum distance:", D.min())
    print("Maximum distance:", D.max())

    print("\nRunning Density Peak Clustering...")

    model = DensityPeakClustering()

    model.fit(
        D,
        kernel=kernel,
        neighbor_percent=neighbor_percent,
        n_clusters=n_clusters
    )
    print("\n--- LABEL DIAGNOSTICS ---")
    print("Number of centers:", len(model.centers_))
    print("Unique labels:", np.unique(model.labels_))
    print("Minimum label:", model.labels_.min())
    print("Maximum label:", model.labels_.max())
    print("Number of unique labels:", len(np.unique(model.labels_)))

    print("\n--- Clustering Summary ---")
    print("Kernel:", kernel)
    print("dc:", model.dc_)
    print("Number of clusters:", len(model.centers_))
    print("Center indices (1-based):", model.centers_ + 1)
    print("Core points:", np.sum(model.core_mask_))
    print("Halo points:", np.sum(model.halo_))

    for cluster_id in np.unique(model.labels_):
        cluster_size = np.sum(model.labels_ == cluster_id)
        print(
            f"Cluster {cluster_id}: "
            f"{cluster_size} samples"
        )

    # Save figures
    plot_distance_matrix(
        D,
        FIGURE_DIR / "olivetti_distance_matrix.png"
    )

    plot_decision_graph(
        model,
        FIGURE_DIR / "olivetti_decision_graph.png"
    )

    plot_mds_clusters(
        D,
        model,
        FIGURE_DIR / "olivetti_mds_clusters.png"
    )

    # Save CSV results
    save_results(
        model,
        RESULT_DIR / "olivetti_results.csv",
        RESULT_DIR / "olivetti_centers.csv"
    )

    print("\nSaved figures:")
    print(FIGURE_DIR / "olivetti_distance_matrix.png")
    print(FIGURE_DIR / "olivetti_decision_graph.png")
    print(FIGURE_DIR / "olivetti_mds_clusters.png")

    print("\nSaved data:")
    print(RESULT_DIR / "olivetti_results.csv")
    print(RESULT_DIR / "olivetti_centers.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run DPC on Olivetti Face distance matrix"
    )

    parser.add_argument(
        "--clusters",
        type=int,
        default=40
    )

    parser.add_argument(
        "--kernel",
        choices=["cutoff", "gaussian"],
        default="cutoff"
    )

    parser.add_argument(
        "--neighbor-percent",
        type=float,
        default=2.0
    )

    args = parser.parse_args()

    run_experiment(
        n_clusters=args.clusters,
        kernel=args.kernel,
        neighbor_percent=args.neighbor_percent
    )
