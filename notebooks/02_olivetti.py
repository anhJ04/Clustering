import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    #1
    import marimo as mo
    import sys
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    ROOT = Path.cwd()
    if not (ROOT / "src").exists():
        ROOT = Path(__file__).resolve().parents[1]

    ROOT_STR = str(ROOT)
    if ROOT_STR not in sys.path:
        sys.path.insert(0, ROOT_STR)

    from src.dpc import DensityPeakClustering

    DATA_FILE = ROOT / "data" / "raw" / "olivetti_face" / "distances_olivetti.dat"
    RESULT_DIR = ROOT / "results" / "data"
    FIGURE_DIR = ROOT / "results" / "figures"

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    print("Project root:", ROOT)
    print("Dataset exists:", DATA_FILE.exists())
    return (
        DATA_FILE,
        DensityPeakClustering,
        FIGURE_DIR,
        RESULT_DIR,
        mo,
        np,
        pd,
        plt,
    )


@app.cell
def _():
    #2
    KERNEL = "cutoff"
    NEIGHBOR_PERCENT = 2.0
    N_CLUSTERS = 40
    RANDOM_STATE = 42
    return KERNEL, NEIGHBOR_PERCENT, N_CLUSTERS, RANDOM_STATE


@app.cell
def _(DATA_FILE, np):
    #3
    def load_olivetti_distances(file_path):
        raw_data = np.loadtxt(file_path)

        if raw_data.ndim == 2 and raw_data.shape[0] == raw_data.shape[1]:
            distance_matrix = raw_data

        elif raw_data.ndim == 2 and raw_data.shape[1] == 3:
            indices = raw_data[:, :2].astype(int)
            distances = raw_data[:, 2]

            min_index = int(indices.min())
            max_index = int(indices.max())

            if min_index == 1:
                indices = indices - 1

            n_samples = int(indices.max()) + 1
            distance_matrix = np.zeros((n_samples, n_samples))

            distance_matrix[indices[:, 0], indices[:, 1]] = distances
            distance_matrix[indices[:, 1], indices[:, 0]] = distances

        else:
            raise ValueError(
                f"Unsupported distance file shape: {raw_data.shape}"
            )

        if not np.allclose(distance_matrix, distance_matrix.T):
            raise ValueError("Distance matrix is not symmetric.")

        if not np.allclose(np.diag(distance_matrix), 0):
            raise ValueError("Distance matrix diagonal must be zero.")

        return distance_matrix


    distance_matrix = load_olivetti_distances(DATA_FILE)

    print("Distance matrix shape:", distance_matrix.shape)
    print("Number of samples:", distance_matrix.shape[0])
    print("Minimum distance:", distance_matrix.min())
    print("Maximum distance:", distance_matrix.max())
    return (distance_matrix,)


@app.cell
def _(
    DensityPeakClustering,
    KERNEL,
    NEIGHBOR_PERCENT,
    N_CLUSTERS,
    distance_matrix,
    np,
    pd,
):
    #4
    def run_olivetti_dpc(distance_matrix):
        dpc_model = DensityPeakClustering()

        dpc_model.fit(
            distance_matrix,
            kernel=KERNEL,
            n_clusters=N_CLUSTERS,
            neighbor_percent=NEIGHBOR_PERCENT,
        )

        result = {
            "dataset": "Olivetti Face",
            "kernel": KERNEL,
            "samples": len(dpc_model.labels_),
            "dc": dpc_model.dc_,
            "neighbor_percent": NEIGHBOR_PERCENT,
            "clusters": len(np.unique(dpc_model.labels_)),
            "core": int(np.sum(dpc_model.core_mask_)),
            "halo": int(np.sum(dpc_model.halo_)),
        }

        return dpc_model, result


    olivetti_model, olivetti_result = run_olivetti_dpc(distance_matrix)

    print("\nOlivetti Face - DPC Results")
    print(pd.Series(olivetti_result))
    return olivetti_model, olivetti_result


@app.cell
def _(FIGURE_DIR, RANDOM_STATE, distance_matrix, olivetti_model, plt):
    #5
    from sklearn.manifold import MDS

    def visualize_olivetti(model, distance_matrix):
        mds = MDS(
            n_components=2,
            dissimilarity="precomputed",
            random_state=RANDOM_STATE,
        )

        embedding = mds.fit_transform(distance_matrix)

        plt.figure(figsize=(10, 8))

        plt.scatter(
            embedding[:, 0],
            embedding[:, 1],
            c=model.labels_,
            cmap="tab20",
            s=35,
            alpha=0.8,
        )

        plt.scatter(
            embedding[model.centers_, 0],
            embedding[model.centers_, 1],
            marker="*",
            s=180,
            c="red",
            edgecolors="black",
            label="Centers",
        )

        plt.title("Olivetti Face - DPC Clustering")
        plt.xlabel("MDS Dimension 1")
        plt.ylabel("MDS Dimension 2")
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            FIGURE_DIR / "olivetti_notebook.png",
            dpi=300,
        )

        plt.show()
        plt.close()

        return embedding


    olivetti_embedding = visualize_olivetti(
        olivetti_model,
        distance_matrix,
    )


@app.cell
def _(FIGURE_DIR, olivetti_model, plt):
    #6
    def plot_olivetti_decision_graph(model):
        plt.figure(figsize=(8, 6))

        plt.scatter(
            model.rho_,
            model.delta_,
            s=15,
            alpha=0.7,
        )

        plt.scatter(
            model.rho_[model.centers_],
            model.delta_[model.centers_],
            marker="*",
            s=180,
            c="red",
            edgecolors="black",
            label="Centers",
        )

        plt.xlabel("Local density (rho)")
        plt.ylabel("Delta")
        plt.title("Olivetti Face - Decision Graph")
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            FIGURE_DIR / "olivetti_decision_graph_notebook.png",
            dpi=300,
        )

        plt.show()
        plt.close()


    plot_olivetti_decision_graph(olivetti_model)


@app.cell
def _(RESULT_DIR, mo, olivetti_result, pd):
    #7
    olivetti_summary = pd.DataFrame([olivetti_result])

    olivetti_summary.to_csv(
        RESULT_DIR / "olivetti_notebook_summary.csv",
        index=False,
    )

    mo.ui.table(olivetti_summary)
    return (olivetti_summary,)


@app.cell
def _(FIGURE_DIR, N_CLUSTERS, olivetti_summary):
    #8 Ghi kết quả lên W&B (đặt WANDB_MODE=disabled để bỏ qua)
    from src.tracking import log_results

    olivetti_wandb_urls = log_results(
        olivetti_summary,
        group="02-olivetti",
        run_name=lambda row: f"olivetti-{row['kernel']}",
        config_columns=["dataset", "kernel", "neighbor_percent", "dc", "samples"],
        metric_columns=["clusters", "core", "halo"],
        run_figures=lambda row: {
            "clusters_mds": FIGURE_DIR / "olivetti_notebook.png",
            "decision_graph": FIGURE_DIR / "olivetti_decision_graph_notebook.png",
        },
        extra_config={"notebook": "02_olivetti", "n_clusters": N_CLUSTERS},
        tags=["reproduction", "olivetti", "figure-4"],
    )
    return


if __name__ == "__main__":
    app.run()
