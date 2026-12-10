
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score

from src.dpc import DensityPeakClustering
from experiments.olivetti import load_olivetti_distance_matrix


ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    ROOT / "data" / "raw" / "olivetti_face"
    / "distances_olivetti.dat"
)

RESULT_DIR = ROOT / "results" / "data"


def evaluate_ablation():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    D = load_olivetti_distance_matrix(DATA_FILE)

    records = []

    for percent in [1.0, 2.0, 3.0]:

        cutoff = DensityPeakClustering()
        cutoff.fit(
            D,
            kernel="cutoff",
            neighbor_percent=percent,
            n_clusters=40
        )

        gaussian = DensityPeakClustering()
        gaussian.fit(
            D,
            dc=cutoff.dc_,
            kernel="gaussian",
            center_indices=cutoff.centers_
        )

        for kernel_name, model in [
            ("cutoff", cutoff),
            ("gaussian", gaussian)
        ]:

            score = silhouette_score(
                D,
                model.labels_,
                metric="precomputed"
            )

            records.append({
                "neighbor_percent": percent,
                "kernel": kernel_name,
                "dc": model.dc_,
                "silhouette": score,
                "core": int(np.sum(model.core_mask_)),
                "halo": int(np.sum(model.halo_)),
                "clusters": len(np.unique(model.labels_))
            })

            print(
                f"{percent}% | {kernel_name} | "
                f"Silhouette: {score:.6f} | "
                f"Core: {np.sum(model.core_mask_)} | "
                f"Halo: {np.sum(model.halo_)}"
            )

    result = pd.DataFrame(records)

    output_file = RESULT_DIR / "olivetti_ablation_metrics.csv"
    result.to_csv(output_file, index=False)

    print("\n========== EVALUATION SUMMARY ==========")
    print(result.to_string(index=False))
    print("\nSaved:", output_file)


if __name__ == "__main__":
    evaluate_ablation()
