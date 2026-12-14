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

    # Locate project root
    ROOT = Path.cwd()

    if not (ROOT / "src").exists():
        ROOT = Path(__file__).resolve().parents[1]

    # Add project root to Python module search path
    ROOT_STR = str(ROOT)

    if ROOT_STR not in sys.path:
        sys.path.insert(0, ROOT_STR)

    # Import project modules
    from src.distances import pairwise_distances
    from src.dpc import DensityPeakClustering

    # Project directories
    DATA_DIR = ROOT / "data" / "raw" / "figure2"
    RESULT_DIR = ROOT / "results" / "data"
    FIGURE_DIR = ROOT / "results" / "figures"

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    print("Project root:", ROOT)
    print("Source directory exists:", (ROOT / "src").exists())
    print("Figure 2 data directory exists:", DATA_DIR.exists())

    return (
        DATA_DIR,
        DensityPeakClustering,
        FIGURE_DIR,
        RESULT_DIR,
        mo,
        np,
        pairwise_distances,
        pd,
        plt,
    )


@app.cell
def _(DATA_DIR):
    #2
    KERNEL = "cutoff"
    NEIGHBOR_PERCENT = 2.0
    N_CLUSTERS = 5

    DATASETS = {
        "Figure 2B": DATA_DIR / "fig2_panelB.dat",
        "Figure 2C": DATA_DIR / "fig2_panelC.dat",
    }
    return DATASETS, KERNEL, NEIGHBOR_PERCENT, N_CLUSTERS


@app.cell
def _(
    DensityPeakClustering,
    KERNEL,
    NEIGHBOR_PERCENT,
    N_CLUSTERS,
    np,
    pairwise_distances,
):
    #3
    def run_dpc_experiment(dataset_label, file_path):
        data = np.loadtxt(file_path)
        distance_matrix = pairwise_distances(data, metric="euclidean")

        dpc_model = DensityPeakClustering()
        dpc_model.fit(
            distance_matrix,
            kernel=KERNEL,
            n_clusters=N_CLUSTERS,
            neighbor_percent=NEIGHBOR_PERCENT,
        )

        result = {
            "dataset": dataset_label,
            "samples": len(data),
            "features": data.shape[1],
            "dc": dpc_model.dc_,
            "clusters": len(np.unique(dpc_model.labels_)),
            "core": int(np.sum(dpc_model.core_mask_)),
            "halo": int(np.sum(dpc_model.halo_)),
        }

        return {
            "X": data,
            "D": distance_matrix,
            "model": dpc_model,
            "result": result,
        }

    return (run_dpc_experiment,)


@app.cell
def _(DATASETS, pd, run_dpc_experiment):
    #4
    def build_all_experiments():
        all_results = {}

        for dataset_label, file_path in DATASETS.items():
            current_result = run_dpc_experiment(
                dataset_label, file_path
            )

            all_results[dataset_label] = current_result

            print(f"\n{dataset_label}")
            print(pd.Series(current_result["result"]))

        return all_results


    experiments = build_all_experiments()
    return (experiments,)


@app.cell
def _(FIGURE_DIR, KERNEL, experiments, plt):
    #5
    def plot_cluster_results(all_results):
        for dataset_label, current_result in all_results.items():
            plot_data = current_result["X"]
            plot_model = current_result["model"]

            plt.figure(figsize=(9, 6))

            plt.scatter(
                plot_data[:, 0],
                plot_data[:, 1],
                c=plot_model.labels_,
                cmap="tab10",
                s=8,
                alpha=0.8,
            )

            plt.scatter(
                plot_data[plot_model.centers_, 0],
                plot_data[plot_model.centers_, 1],
                marker="*",
                s=220,
                c="red",
                edgecolors="black",
                label="Centers",
            )

            plt.title(f"{dataset_label} - DPC ({KERNEL})")
            plt.xlabel("X1")
            plt.ylabel("X2")
            plt.legend()
            plt.tight_layout()

            filename = dataset_label.lower().replace(" ", "_")
            output = FIGURE_DIR / f"{filename}_notebook.png"

            plt.savefig(output, dpi=300)
            plt.show()
            plt.close()


    plot_cluster_results(experiments)


@app.cell
def _(FIGURE_DIR, experiments, plt):
    #6
    def plot_decision_graphs(all_results):
        for dataset_label, current_result in all_results.items():
            decision_model = current_result["model"]

            plt.figure(figsize=(8, 6))

            plt.scatter(
                decision_model.rho_,
                decision_model.delta_,
                s=12,
                alpha=0.7,
            )

            plt.scatter(
                decision_model.rho_[decision_model.centers_],
                decision_model.delta_[decision_model.centers_],
                marker="*",
                s=180,
                c="red",
                edgecolors="black",
                label="Centers",
            )

            plt.xlabel("Local density (rho)")
            plt.ylabel("Delta")
            plt.title(f"{dataset_label} - Decision Graph")
            plt.legend()
            plt.tight_layout()

            decision_name = dataset_label.lower().replace(" ", "_")
            plt.savefig(
                FIGURE_DIR / f"{decision_name}_decision_notebook.png",
                dpi=300,
            )

            plt.show()
            plt.close()


    plot_decision_graphs(experiments)


@app.cell
def _(RESULT_DIR, experiments, mo, pd):
    #7
    summary = pd.DataFrame(
        [
            current_result["result"]
            for current_result in experiments.values()
        ]
    )

    summary.to_csv(
        RESULT_DIR / "figure2_notebook_summary.csv",
        index=False,
    )

    mo.ui.table(summary)
    return (summary,)


@app.cell
def _(FIGURE_DIR, KERNEL, NEIGHBOR_PERCENT, N_CLUSTERS, summary):
    #8 Ghi kết quả lên W&B (đặt WANDB_MODE=disabled để bỏ qua)
    from src.tracking import log_results

    def _figure_name(row):
        return row["dataset"].lower().replace(" ", "_")

    figure2_wandb_urls = log_results(
        summary,
        group="01-figure2",
        run_name=lambda row: _figure_name(row).replace("figure_", "fig"),
        config_columns=["dataset", "samples", "features", "dc"],
        metric_columns=["clusters", "core", "halo"],
        run_figures=lambda row: {
            "clusters": FIGURE_DIR / f"{_figure_name(row)}_notebook.png",
            "decision_graph": FIGURE_DIR / f"{_figure_name(row)}_decision_notebook.png",
        },
        extra_config={
            "notebook": "01_figure2",
            "kernel": KERNEL,
            "neighbor_percent": NEIGHBOR_PERCENT,
            "n_clusters": N_CLUSTERS,
            "distance": "euclidean",
        },
        tags=["reproduction", "figure-2"],
    )
    return


if __name__ == "__main__":
    app.run()
