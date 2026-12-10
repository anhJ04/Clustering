
from pathlib import Path

import numpy as np
import pandas as pd

from src.dpc import DensityPeakClustering
from experiments.olivetti import load_olivetti_distance_matrix


ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    ROOT / "data" / "raw" / "olivetti_face"
    / "distances_olivetti.dat"
)

RESULT_DIR = ROOT / "results" / "data"


def run_ablation():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    D = load_olivetti_distance_matrix(DATA_FILE)

    records = []

    for percent in [1.0, 2.0, 3.0]:
        print("\n" + "=" * 55)
        print(f"Neighbor percent: {percent}%")
        print("=" * 55)

        # Run Cutoff first to determine dc and centers.
        cutoff = DensityPeakClustering()

        cutoff.fit(
            D,
            kernel="cutoff",
            neighbor_percent=percent,
            n_clusters=40
        )

        # Run Gaussian with the SAME dc and centers.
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
            core_count = int(np.sum(model.core_mask_))
            halo_count = int(np.sum(model.halo_))

            print(f"\nKernel: {kernel_name}")
            print("dc:", model.dc_)
            print("Number of centers:", len(model.centers_))
            print("Core:", core_count)
            print("Halo:", halo_count)

            print(
                "Centers:",
                model.centers_ + 1
            )

            records.append({
                "neighbor_percent": percent,
                "kernel": kernel_name,
                "dc": model.dc_,
                "core": core_count,
                "halo": halo_count,
                "core_ratio": core_count / len(model.labels_),
                "halo_ratio": halo_count / len(model.labels_),
                "cluster_count": len(np.unique(model.labels_))
            })

        same_centers = np.array_equal(
            cutoff.centers_,
            gaussian.centers_
        )

        print("\nSame centers:", same_centers)

    result = pd.DataFrame(records)

    output = RESULT_DIR / "olivetti_ablation.csv"
    result.to_csv(output, index=False)

    print("\n" + "=" * 55)
    print("ABLATION SUMMARY")
    print("=" * 55)
    print(result.to_string(index=False))

    print("\nSaved:", output)


if __name__ == "__main__":
    run_ablation()
