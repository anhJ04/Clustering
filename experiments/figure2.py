from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")  # Use non-GUI backend

import matplotlib.pyplot as plt

from src.distances import pairwise_distances

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw" / "figure2"
RESULT_DIR = ROOT / "results" / "figures"

RESULT_DIR.mkdir(parents=True, exist_ok=True)


def load_figure2_data(filename):
    filepath = DATA_DIR / filename

    if not filepath.exists():
        raise FileNotFoundError(filepath)

    return np.loadtxt(filepath)


def run():
    filenames = [
        "fig2_panelB.dat",
        "fig2_panelC.dat"
    ]

    for filename in filenames:
        X = load_figure2_data(filename)

        D = pairwise_distances(X, metric="euclidean")

        print(f"\nDataset: {filename}")
        print("Number of samples:", len(X))
        print("Number of features:", X.shape[1])
        print("Distance matrix shape:", D.shape)

        # Plot original data
        plt.figure(figsize=(6, 5))
        plt.scatter(X[:, 0], X[:, 1], s=5)
        plt.title(filename)
        plt.xlabel("X")
        plt.ylabel("Y")
        plt.tight_layout()

        output_path = RESULT_DIR / f"{filename[:-4]}_input.png"
        plt.savefig(output_path, dpi=300)
        plt.close()

        print("Saved:", output_path)


if __name__ == "__main__":
    run()
