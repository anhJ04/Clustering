
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.distances import load_distance_matrix_from_edges


ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    ROOT
    / "data"
    / "raw"
    / "olivetti_face"
    / "distances_olivetti.dat"
)

OUTPUT_DIR = ROOT / "results" / "figures"


def plot_distance_matrix(D):
    fig, ax = plt.subplots(figsize=(8, 7))

    image = ax.imshow(D, cmap="viridis", aspect="auto")
    fig.colorbar(image, ax=ax, label="Distance")

    ax.set_title("Olivetti Face - Pairwise Distance Matrix")
    ax.set_xlabel("Sample index")
    ax.set_ylabel("Sample index")

    fig.tight_layout()

    output_path = OUTPUT_DIR / "olivetti_distance_matrix.png"
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    print("Saved:", output_path)


def plot_distance_distribution(D):
    distances = D[np.triu_indices_from(D, k=1)]

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(distances, bins=40, edgecolor="black")

    ax.set_title("Olivetti Face - Distance Distribution")
    ax.set_xlabel("Distance")
    ax.set_ylabel("Frequency")

    fig.tight_layout()

    output_path = OUTPUT_DIR / "olivetti_distance_distribution.png"
    fig.savefig(output_path, dpi=300)
    plt.close(fig)

    print("Saved:", output_path)


def run():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    D = load_distance_matrix_from_edges(
        DATA_FILE,
        n_samples=400
    )

    print("Dataset: Olivetti Face")
    print("File:", DATA_FILE.name)
    print("Distance matrix shape:", D.shape)
    print("Number of samples:", D.shape[0])
    print("Minimum distance:", D.min())
    print("Maximum distance:", D.max())

    print("\nFirst 5x5 distances:")
    print(D[:5, :5])

    plot_distance_matrix(D)
    plot_distance_distribution(D)


if __name__ == "__main__":
    run()
