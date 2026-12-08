
import numpy as np

from src.distances import validate_distance_matrix


class DensityPeakClustering:
    """
    Density Peak Clustering (DPC)
    Based on Rodriguez and Laio (2014).

    Input:
        A square pairwise distance matrix.

    Density kernels:
        - cutoff
        - gaussian

    Center selection:
        - Explicit center_indices
        - Top n_clusters points ranked by gamma = rho * delta
    """

    def __init__(self):
        self.distance_matrix_ = None
        self.dc_ = None
        self.rho_ = None
        self.delta_ = None
        self.nearest_higher_density_ = None
        self.gamma_ = None
        self.order_ = None
        self.centers_ = None
        self.labels_ = None
        self.kernel_ = None

    @staticmethod
    def _estimate_dc(D, neighbor_percent=2.0):
        """
        Estimate dc using a percentile of pairwise distances.

        The default aims for a neighborhood size of approximately
        2% of the dataset, following the paper's guideline.
        """
        if not 0 < neighbor_percent < 100:
            raise ValueError("neighbor_percent must be between 0 and 100.")

        distances = D[np.triu_indices_from(D, k=1)]
        positive_distances = distances[distances > 0]

        if positive_distances.size == 0:
            raise ValueError("All pairwise distances are zero.")

        dc = np.percentile(positive_distances, neighbor_percent)

        if dc <= 0:
            raise ValueError("Estimated dc must be positive.")

        return float(dc)

    @staticmethod
    def _compute_density(D, dc, kernel):
        """
        Compute local density rho for every sample.
        The diagonal is excluded.
        """
        if kernel == "cutoff":
            rho = np.sum(D < dc, axis=1) - 1

        elif kernel == "gaussian":
            density_values = np.exp(-((D / dc) ** 2))
            rho = np.sum(density_values, axis=1) - 1.0

        else:
            raise ValueError(
                "kernel must be either 'cutoff' or 'gaussian'."
            )

        return rho.astype(np.float64)

    @staticmethod
    def _compute_delta(D, rho, order):
        """
        Compute delta and nearest higher-density neighbor.

        For the point with highest density, delta is its maximum
        distance to any other point.

        For other points, delta is the minimum distance to a point
        appearing earlier in the stable descending-density order.

        Equal-density ties are resolved deterministically by order.
        """
        n_samples = D.shape[0]

        delta = np.zeros(n_samples, dtype=np.float64)
        nearest_higher = np.full(n_samples, -1, dtype=int)

        highest_density_point = order[0]

        delta[highest_density_point] = np.max(
            D[highest_density_point]
        )

        for position in range(1, n_samples):
            current = order[position]
            previous_points = order[:position]

            distances = D[current, previous_points]

            nearest_position = np.argmin(distances)
            nearest_point = previous_points[nearest_position]

            delta[current] = distances[nearest_position]
            nearest_higher[current] = nearest_point

        return delta, nearest_higher

    def fit(
        self,
        D,
        dc=None,
        kernel="gaussian",
        neighbor_percent=2.0,
        n_clusters=None,
        center_indices=None,
    ):
        """
        Fit DPC using a pairwise distance matrix.

        Parameters
        ----------
        D : array-like
            Square pairwise distance matrix.

        dc : float or None
            Cutoff distance. If None, estimate automatically.

        kernel : str
            'cutoff' or 'gaussian'.

        neighbor_percent : float
            Percentile used to estimate dc.

        n_clusters : int or None
            Automatically select this number of centers using gamma.

        center_indices : list or array or None
            Explicit center indices, using Python's 0-based indexing.
            If provided, takes priority over automatic selection.
        """
        D = validate_distance_matrix(
            np.asarray(D, dtype=np.float64)
        )

        n_samples = D.shape[0]

        if n_samples < 2:
            raise ValueError("DPC requires at least two samples.")

        if kernel not in ("cutoff", "gaussian"):
            raise ValueError(
                "kernel must be either 'cutoff' or 'gaussian'."
            )

        if dc is None:
            dc = self._estimate_dc(
                D,
                neighbor_percent=neighbor_percent
            )

        if not np.isfinite(dc) or dc <= 0:
            raise ValueError("dc must be a positive finite number.")

        # Step 1: Compute local density
        rho = self._compute_density(D, dc, kernel)

        # Step 2: Sort samples by descending density
        order = np.argsort(-rho, kind="stable")

        # Step 3: Compute delta and nearest higher-density neighbor
        delta, nearest_higher = self._compute_delta(
            D,
            rho,
            order
        )

        # Step 4: Compute gamma for decision graph
        gamma = rho * delta

        # Step 5: Select cluster centers
        if center_indices is not None:
            centers = np.asarray(
                center_indices,
                dtype=int
            )

            if centers.ndim != 1 or centers.size == 0:
                raise ValueError(
                    "center_indices must be a non-empty 1D sequence."
                )

            if np.any(centers < 0) or np.any(centers >= n_samples):
                raise ValueError("Center index is out of range.")

            if np.unique(centers).size != centers.size:
                raise ValueError("Center indices must be unique.")

        elif n_clusters is not None:
            if not isinstance(n_clusters, (int, np.integer)):
                raise TypeError("n_clusters must be an integer.")

            if not 1 <= n_clusters <= n_samples:
                raise ValueError(
                    "n_clusters must be between 1 and n_samples."
                )

            centers = np.argsort(
                -gamma,
                kind="stable"
            )[:n_clusters]

        else:
            raise ValueError(
                "Provide either n_clusters or center_indices."
            )

        # Step 6: Assign cluster labels to centers
        labels = np.zeros(n_samples, dtype=int)

        for cluster_id, center in enumerate(centers, start=1):
            labels[center] = cluster_id

        # Step 7: Assign remaining points to their nearest
        # higher-density neighbor's cluster
        for point in order:
            if labels[point] == 0:
                parent = nearest_higher[point]

                if parent < 0:
                    raise RuntimeError(
                        "Could not find a higher-density parent."
                    )

                labels[point] = labels[parent]

        # Save results
        self.distance_matrix_ = D
        self.dc_ = float(dc)
        self.rho_ = rho
        self.delta_ = delta
        self.nearest_higher_density_ = nearest_higher
        self.gamma_ = gamma
        self.order_ = order
        self.centers_ = centers
        self.labels_ = labels
        self.kernel_ = kernel

        return self

    def fit_predict(self, D, **kwargs):
        """Fit DPC and return cluster labels."""
        self.fit(D, **kwargs)
        return self.labels_

    def get_decision_graph_data(self):
        """Return rho and delta for plotting the decision graph."""
        if self.rho_ is None:
            raise RuntimeError("Call fit() before requesting results.")

        return self.rho_.copy(), self.delta_.copy()
