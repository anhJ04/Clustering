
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
        self.halo_ = None
        self.core_mask_ = None
        self.rho_border_ = {}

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
        n = len(rho)

        delta = np.zeros(n, dtype=float)
        nearest_higher = np.full(n, -1, dtype=int)

        first = order[0]
        delta[first] = np.max(D[first, :])

        for i in range(1, n):
            current = order[i]
            previous = order[:i]

            distances = D[current, previous]
            nearest_position = np.argmin(distances)

            delta[current] = distances[nearest_position]
            nearest_higher[current] = previous[nearest_position]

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
        delta, nearest_higher = self._compute_delta(D, rho, order)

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
        highest_density_point = order[0]

        if highest_density_point not in centers:
            centers = centers.copy()
            centers[-1] = highest_density_point

        print("Highest density point:", order[0])
        print("Is highest density point a center:",
              order[0] in centers)
        print("Number of centers:", len(centers))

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
        # Step 8: Detect cluster halos
        halo, core_mask, rho_border = self._detect_halo(
            D,
            rho,
            labels,
            dc
        )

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

        self.halo_ = halo
        self.core_mask_ = core_mask
        self.rho_border_ = rho_border

        return self

    def fit_predict(self, D, **kwargs):
        """Fit DPC and return cluster labels."""
        self.fit(D, **kwargs)
        return self.labels_

    
    @staticmethod
    def _detect_halo(D, rho, labels, dc):
        cluster_ids = np.unique(labels)

        different_cluster = (
            labels[:, None] != labels[None, :]
        )

        close_points = D < dc

        # Identify border points
        border_mask = np.any(
            different_cluster & close_points,
            axis=1
        )

        halo = np.zeros(len(labels), dtype=bool)
        rho_border = {}

        print("\n--- HALO DETECTION DETAILS ---")
        print("dc:", dc)
        print("Total border points:", np.sum(border_mask))

        for cluster_id in cluster_ids:
            cluster_mask = labels == cluster_id
            cluster_border = cluster_mask & border_mask

            border_count = int(np.sum(cluster_border))

            print(f"\nCluster {cluster_id}:")
            print("Border points:", border_count)

            if border_count == 0:
                rho_border[int(cluster_id)] = None
                print("No border points.")
                print("All points are classified as Core.")
                print("Halo points: 0")
                print("Core points:", int(np.sum(cluster_mask)))
                continue

            # Maximum density among border points
            rb = float(np.max(rho[cluster_border]))
            rho_border[int(cluster_id)] = rb

            # Halo points have density <= rho_border
            cluster_halo = cluster_mask & (rho <= rb)
            halo[cluster_halo] = True

            cluster_core = cluster_mask & ~cluster_halo

            print("rho_border:", rb)
            print("Halo points:", int(np.sum(cluster_halo)))
            print("Core points:", int(np.sum(cluster_core)))

        core_mask = ~halo

        print("\n--- HALO SUMMARY ---")
        print("Total Core points:", int(np.sum(core_mask)))
        print("Total Halo points:", int(np.sum(halo)))
        return halo, core_mask, rho_border



    def get_decision_graph_data(self):
        """Return rho and delta for plotting the decision graph."""
        if self.rho_ is None:
            raise RuntimeError("Call fit() before requesting results.")

        return self.rho_.copy(), self.delta_.copy()
