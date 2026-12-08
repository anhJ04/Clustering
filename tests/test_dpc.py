
import numpy as np

from src.dpc import DensityPeakClustering
from src.distances import pairwise_distances


def test_dpc():
    # Small dataset containing three visible groups
    X = np.array([
        [0.0, 0.0],
        [0.1, 0.0],
        [0.0, 0.1],
        [5.0, 5.0],
        [5.1, 5.0],
        [5.0, 5.1],
        [10.0, 0.0],
        [10.1, 0.0],
        [10.0, 0.1],
    ])

    D = pairwise_distances(X)

    for kernel in ("cutoff", "gaussian"):
        model = DensityPeakClustering()

        labels = model.fit_predict(
            D,
            kernel=kernel,
            dc=0.5,
            n_clusters=3
        )

        assert labels.shape == (9,)
        assert len(np.unique(labels)) == 3
        assert model.rho_.shape == (9,)
        assert model.delta_.shape == (9,)
        assert model.gamma_.shape == (9,)
        assert len(model.centers_) == 3

        print(f"\nKernel: {kernel}")
        print("Centers:", model.centers_)
        print("Labels:", labels)
        print("rho:", model.rho_)
        print("delta:", model.delta_)

    print("\nDPC tests passed!")


if __name__ == "__main__":
    test_dpc()
