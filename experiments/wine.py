
from pathlib import Path

import argparse
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)

from src.distances import pairwise_distances
from src.dpc import DensityPeakClustering


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "raw" / "wine"
FIGURE_DIR = ROOT / "results" / "figures"
RESULT_DIR = ROOT / "results" / "data"

DATA_FILE = DATA_DIR / "wine.csv"


# ============================================================
# 2. LOAD DATASET
# ============================================================

def load_wine_dataset():
    """
    Load Wine Dataset from scikit-learn.
    Save the original feature values and reference labels to CSV.
    """

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    dataset = load_wine(as_frame=True)

    X = dataset.data.to_numpy(dtype=float)
    y = dataset.target.to_numpy(dtype=int)

    df = dataset.frame.copy()
    df.to_csv(DATA_FILE, index=False)

    print("\n========== WINE DATASET ==========")
    print(f"Number of samples: {X.shape[0]}")
    print(f"Number of features: {X.shape[1]}")
    print(f"Number of reference classes: {len(np.unique(y))}")
    print(f"Dataset saved to: {DATA_FILE}")

    return X, y, dataset.feature_names


# ============================================================
# 3. PREPROCESSING AND DISTANCE MATRIX
# ============================================================

def prepare_data(X):
    """
    Standardize features and calculate Euclidean distances.

    The reference labels are NOT used in this process.
    """

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    D = pairwise_distances(X_scaled, metric="euclidean")

    print("\n========== PREPROCESSING ==========")
    print(f"Distance matrix shape: {D.shape}")
    print(f"Minimum distance: {D.min():.6f}")
    print(f"Maximum distance: {D.max():.6f}")

    return X_scaled, D


# ============================================================
# 4. VISUALIZATION
# ============================================================

def plot_clusters(X_scaled, model, kernel):
    """
    Use PCA only to visualize the clustering result.
    DPC itself operates on the original distance matrix.
    """

    pca = PCA(n_components=2)
    X_2d = pca.fit_transform(X_scaled)

    labels = model.labels_
    centers = model.centers_

    plt.figure(figsize=(9, 7))

    scatter = plt.scatter(
        X_2d[:, 0],
        X_2d[:, 1],
        c=labels,
        cmap="tab10",
        s=45,
        alpha=0.8,
    )

    plt.scatter(
        X_2d[centers, 0],
        X_2d[centers, 1],
        marker="*",
        s=250,
        c="red",
        edgecolors="black",
        label="Cluster centers",
    )

    plt.title(f"Wine Dataset - DPC ({kernel})")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.legend()
    plt.colorbar(scatter, label="Cluster")
    plt.tight_layout()

    output = FIGURE_DIR / f"wine_clusters_{kernel}.png"
    plt.savefig(output, dpi=300)
    plt.close()

    print(f"Cluster visualization saved: {output}")


def plot_decision_graph(model, kernel):
    """
    Plot the decision graph using rho and delta.
    """

    plt.figure(figsize=(8, 6))

    plt.scatter(
        model.rho_,
        model.delta_,
        s=35,
        alpha=0.7,
        label="Data points",
    )

    plt.scatter(
        model.rho_[model.centers_],
        model.delta_[model.centers_],
        s=150,
        marker="*",
        c="red",
        edgecolors="black",
        label="Cluster centers",
    )

    plt.xlabel("Local density (rho)")
    plt.ylabel("Distance to nearest higher-density point (delta)")
    plt.title(f"Decision Graph - Wine Dataset ({kernel})")
    plt.legend()
    plt.tight_layout()

    output = FIGURE_DIR / f"wine_decision_{kernel}.png"
    plt.savefig(output, dpi=300)
    plt.close()

    print(f"Decision graph saved: {output}")


# ============================================================
# 5. EVALUATION
# ============================================================

def evaluate_clustering(D, true_labels, predicted_labels):
    """
    Evaluate clustering using three metrics.

    Silhouette: internal clustering quality.
    ARI: agreement with reference labels.
    NMI: normalized mutual information with reference labels.
    """

    silhouette = silhouette_score(
        D,
        predicted_labels,
        metric="precomputed",
    )

    ari = adjusted_rand_score(
        true_labels,
        predicted_labels,
    )

    nmi = normalized_mutual_info_score(
        true_labels,
        predicted_labels,
    )

    return silhouette, ari, nmi


# ============================================================
# 6. SAVE SAMPLE-LEVEL RESULTS
# ============================================================

def save_sample_results(model, true_labels, kernel):
    """
    Save predicted cluster labels and DPC information for each sample.
    """

    df = pd.DataFrame({
        "sample_id": np.arange(1, len(true_labels) + 1),
        "true_class": true_labels,
        "predicted_cluster": model.labels_,
        "rho": model.rho_,
        "delta": model.delta_,
        "gamma": model.gamma_,
        "is_core": model.core_mask_,
    })

    output = RESULT_DIR / f"wine_results_{kernel}.csv"
    df.to_csv(output, index=False)

    print(f"Sample results saved: {output}")


# ============================================================
# 7. RUN ONE EXPERIMENT
# ============================================================

def run_experiment(X_scaled, D, true_labels, kernel, clusters, neighbor_percent):
    print(f"\n========== DPC: {kernel.upper()} ==========")

    model = DensityPeakClustering()

    model.fit(
        D,
        kernel=kernel,
        n_clusters=clusters,
        neighbor_percent=neighbor_percent,
    )

    predicted_labels = model.labels_

    silhouette, ari, nmi = evaluate_clustering(
        D,
        true_labels,
        predicted_labels,
    )

    core_count = int(np.sum(model.core_mask_))
    halo_count = len(true_labels) - core_count

    print(f"Kernel: {kernel}")
    print(f"Cutoff distance (dc): {model.dc_:.6f}")
    print(f"Number of clusters: {len(np.unique(predicted_labels))}")
    print(f"Number of core points: {core_count}")
    print(f"Number of halo points: {halo_count}")
    print(f"Silhouette: {silhouette:.6f}")
    print(f"ARI: {ari:.6f}")
    print(f"NMI: {nmi:.6f}")

    plot_clusters(X_scaled, model, kernel)
    plot_decision_graph(model, kernel)
    save_sample_results(model, true_labels, kernel)

    return {
        "dataset": "Wine",
        "kernel": kernel,
        "dc": model.dc_,
        "neighbor_percent": neighbor_percent,
        "number_of_clusters": len(np.unique(predicted_labels)),
        "core_count": core_count,
        "halo_count": halo_count,
        "silhouette": silhouette,
        "ARI": ari,
        "NMI": nmi,
    }


# ============================================================
# 8. MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="DPC experiments on Wine Dataset"
    )

    parser.add_argument(
        "--clusters",
        type=int,
        default=3,
        help="Number of clusters",
    )

    parser.add_argument(
        "--neighbor-percent",
        type=float,
        default=2.0,
        help="Percentage used to estimate dc",
    )

    args = parser.parse_args()

    if args.clusters < 2:
        raise ValueError("Number of clusters must be at least 2.")

    if args.neighbor_percent <= 0 or args.neighbor_percent >= 100:
        raise ValueError("neighbor-percent must be between 0 and 100.")

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    # Load data
    X, y, feature_names = load_wine_dataset()

    # Preprocessing
    X_scaled, D = prepare_data(X)

    # Run both density kernels
    results = []

    for kernel in ["cutoff", "gaussian"]:
        result = run_experiment(
            X_scaled=X_scaled,
            D=D,
            true_labels=y,
            kernel=kernel,
            clusters=args.clusters,
            neighbor_percent=args.neighbor_percent,
        )

        results.append(result)

    # Save comparison table
    results_df = pd.DataFrame(results)

    output = RESULT_DIR / "wine_metrics.csv"
    results_df.to_csv(output, index=False)

    print("\n========== FINAL COMPARISON ==========")
    print(results_df.to_string(index=False))
    print(f"\nComparison table saved: {output}")


if __name__ == "__main__":
    main()
