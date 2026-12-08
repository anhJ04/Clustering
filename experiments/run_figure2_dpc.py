
from pathlib import Path

import argparse
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.distances import pairwise_distances
from src.dpc import DensityPeakClustering


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "raw" / "figure2"
FIGURE_DIR = ROOT / "results" / "figures"
RESULT_DIR = ROOT / "results" / "data"

DATASETS = {
    "fig2B": DATA_DIR / "fig2_panelB.dat",
    "fig2C": DATA_DIR / "fig2_panelC.dat",
}

# Số cụm tạm thời để chạy thử.
# Sau khi xem decision graph, điều chỉnh theo số tâm cụm
# được xác định từ thực nghiệm trong bài báo.
DEFAULT_CLUSTERS = 4

KERNEL = "gaussian"
NEIGHBOR_PERCENT = 2.0


def load_dataset(filepath):
    X = np.loadtxt(filepath, dtype=np.float64)

    if X.ndim != 2 or X.shape[1] != 2:
        raise ValueError(
            f"Expected a 2D dataset with 2 columns, got {X.shape}"
        )

    if not np.all(np.isfinite(X)):
        raise ValueError("Dataset contains NaN or infinite values.")

    return X


def plot_clusters(X, model, dataset_name):
    labels = model.labels_
    centers = model.centers_

    fig, ax = plt.subplots(figsize=(8, 7))

    scatter = ax.scatter(
        X[:, 0],
        X[:, 1],
        c=labels,
        cmap="tab20",
        s=12,
        alpha=0.8
    )

    ax.scatter(
        X[centers, 0],
        X[centers, 1],
        marker="*",
        s=250,
        c="red",
        edgecolors="black",
        linewidths=0.8,
        label="Cluster centers"
    )

    ax.set_title(f"{dataset_name} - DPC Clustering")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.legend()

    fig.colorbar(scatter, ax=ax, label="Cluster")

    fig.tight_layout()

    output = FIGURE_DIR / f"{dataset_name}_clusters.png"
    fig.savefig(output, dpi=300)
    plt.close(fig)

    print("Saved:", output)


def plot_decision_graph(model, dataset_name):
    rho, delta = model.get_decision_graph_data()
    centers = model.centers_

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.scatter(
        rho,
        delta,
        s=18,
        alpha=0.65,
        label="Data points"
    )

    ax.scatter(
        rho[centers],
        delta[centers],
        s=100,
        c="red",
        marker="*",
        edgecolors="black",
        label="Selected centers"
    )

    ax.set_title(f"{dataset_name} - Decision Graph")
    ax.set_xlabel("Local density (rho)")
    ax.set_ylabel("Distance (delta)")
    ax.legend()

    fig.tight_layout()

    output = FIGURE_DIR / f"{dataset_name}_decision_graph.png"
    fig.savefig(output, dpi=300)
    plt.close(fig)

    print("Saved:", output)


def save_results(model, dataset_name):
    result = pd.DataFrame({
        "sample_id": np.arange(1, len(model.labels_) + 1),
        "cluster": model.labels_,
        "rho": model.rho_,
        "delta": model.delta_,
        "gamma": model.gamma_,
    })

    output = RESULT_DIR / f"{dataset_name}_results.csv"
    result.to_csv(output, index=False)

    centers_output = RESULT_DIR / f"{dataset_name}_centers.csv"

    pd.DataFrame({
        "center_index": model.centers_ + 1,
        "cluster": np.arange(1, len(model.centers_) + 1),
    }).to_csv(centers_output, index=False)

    print("Saved:", output)
    print("Saved:", centers_output)


def run_dataset(dataset_name, filepath, n_clusters):
    print("\n" + "=" * 55)
    print(f"Dataset: {dataset_name}")
    print("=" * 55)

    if not filepath.exists():
        raise FileNotFoundError(filepath)

    X = load_dataset(filepath)

    print("Number of samples:", X.shape[0])
    print("Number of features:", X.shape[1])

    print("\nComputing pairwise distances...")
    D = pairwise_distances(X, metric="euclidean")

    print("Distance matrix shape:", D.shape)

    print("\nRunning Density Peak Clustering...")

    model = DensityPeakClustering()

    model.fit(
        D,
        kernel=KERNEL,
        neighbor_percent=NEIGHBOR_PERCENT,
        n_clusters=n_clusters,
    )

    print("\nClustering summary:")
    print("Kernel:", model.kernel_)
    print("dc:", model.dc_)
    print("Number of clusters:", len(model.centers_))
    print("Center indices (1-based):", model.centers_ + 1)

    unique_labels, counts = np.unique(
        model.labels_,
        return_counts=True
    )

    for label, count in zip(unique_labels, counts):
        print(f"Cluster {label}: {count} samples")

    plot_clusters(X, model, dataset_name)
    plot_decision_graph(model, dataset_name)
    save_results(model, dataset_name)


def main():
    parser = argparse.ArgumentParser(
        description="Run DPC on Figure 2 datasets."
    )

    parser.add_argument(
        "--clusters",
        type=int,
        default=DEFAULT_CLUSTERS,
        help="Number of cluster centers to select."
    )

    args = parser.parse_args()

    if args.clusters < 1:
        parser.error("--clusters must be positive.")

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    for dataset_name, filepath in DATASETS.items():
        run_dataset(
            dataset_name,
            filepath,
            args.clusters
        )


if __name__ == "__main__":
    main()
