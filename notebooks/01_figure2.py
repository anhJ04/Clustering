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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Đánh giá thống kê Cluster & Halo Detection (Figure 2B & 2C)

    - **Figure 2B ($N = 4,000, d_c \approx 0.0333$):**
      - Thuật toán xác định đúng **5 tâm cụm**, trong đó điểm có mật độ cao nhất (index `5`) là một tâm cụm (`Is highest density point a center: True`).
      - Phát hiện **96 border points**, giúp phân tách **2,942 điểm Core (73.55%)** và **1,058 điểm Halo (26.45%)**. Tỷ lệ Halo này phù hợp với cấu trúc dữ liệu gốc gồm 20% nhiễu nền đều cộng thêm các điểm rìa mật độ thấp giữa các cụm chồng lấn.
      - Phân bố giữa các cụm có độ lệch mật độ rõ rệt: **Cluster 1** lớn nhất (1,724 điểm, $\rho_{\text{border}} = 24.0$, Core chiếm 85.61%), trong khi **Cluster 3** nhỏ và thưa nhất (227 điểm, $\rho_{\text{border}} = 7.0$, Core chiếm 68.28%). Nhờ không dùng ngưỡng mật độ toàn cục, DPC vẫn giữ được cụm mật độ thấp mà không gán nhầm thành nhiễu.

    - **Figure 2C ($N = 1,000, d_c \approx 0.0321$):**
      - Vẫn nhận diện đúng **5 tâm cụm** và điểm mật độ cao nhất (index `21`) nằm trong nhóm tâm cụm (`True`).
      - **Bất thường tại bước Halo Detection:** Tổng số điểm biên bằng **0** (`Total border points: 0`), dẫn đến toàn bộ **1,000 điểm bị phân loại là Core** và **0 điểm Halo** trên cả 5 cụm (439, 195, 49, 145, và 172 điểm).
      - **Nguyên nhân:** Khi giảm mẫu 4 lần trên cùng miền không gian 2D, khoảng cách trung bình giữa các điểm tăng lên khoảng $\sqrt{4} = 2$ lần, nhưng $d_c \approx 0.0321$ lại gần như không đổi (thậm chí nhỏ hơn 2B). Do $d_c$ quá nhỏ so với độ thưa của mẫu, không có cặp điểm khác cụm nào nằm trong bán kính $d_c$ của nhau nên tập biên rỗng và cơ chế tách Halo không được kích hoạt.
    """)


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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Đánh giá biểu đồ phân cụm DPC (cutoff) — Figure 2B & 2C

    - **Nhận diện hình dạng cụm phi cầu và chồng lấn:** Trên cả hai biểu đồ (`Figure 2B` và `Figure 2C`), thuật toán đều đặt chính xác **5 tâm cụm** (ngôi sao đỏ) tại 5 vùng mật độ cực đại và phân tách tốt các cụm có hình dạng thuôn dài, bất đối xứng (như cụm trung tâm màu xanh dương, cụm phía trên màu nâu, và các cụm xung quanh).
    - **Tính ổn định khi giảm kích thước mẫu:** Dù mật độ điểm ở **Figure 2C** ($N = 1,000$) thưa hơn đáng kể so với **Figure 2B** ($N = 4,000$), cấu trúc 5 cụm và vị trí các tâm cụm vẫn được bảo toàn nhất quán, khớp với nhận xét trong bài báo gốc rằng sai số phân cụm vẫn duy trì rất thấp ngay cả khi giảm mẫu xuống 1,000 điểm.
    - **Quan sát vùng nhiễu nền:** Trên biểu đồ scatter của cả 2B và 2C đều thấy rõ các điểm nhiễu phân bố rải rác ở vùng rìa ngoài 5 cụm. Tuy nhiên, do bước vẽ hiện tại tô màu toàn bộ điểm theo cụm được gán (chưa tách màu riêng cho Halo), và riêng ở 2C có `Halo = 0`, các điểm nhiễu nền ở 2C vẫn đang mang nhãn Core của cụm gần nhất.
    """)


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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Đánh giá Decision Graph ($\rho$ vs. $\delta$) — Figure 2B & 2C

    - **Figure 2B ($N = 4,000$):**
      - Khoảng cách tách biệt giữa 5 tâm cụm và phần còn lại rất rõ nét: có **1 đỉnh mật độ cao nhất** nằm ở góc trên bên phải ($\rho \approx 280, \delta \approx 0.73$) và **4 đỉnh cục bộ** ở vùng $\rho \in [75, 134], \delta \in [0.21, 0.31]$.
      - Toàn bộ các điểm không phải tâm cụm tạo thành dải ngang sát trục $\delta \approx 0$ (ngoại trừ vài điểm cô lập mật độ thấp $\rho < 10$ có $\delta \le 0.17$ và một điểm ở $\rho \approx 71, \delta \approx 0.095$), tạo khoảng trống rõ ràng để chọn đúng 5 tâm cụm.

    - **Figure 2C ($N = 1,000$):**
      - Do số mẫu giảm 4 lần, giá trị mật độ $\rho$ thu hẹp về khoảng $[0, 80]$. Tuy nhiên, **5 tâm cụm** vẫn nổi bật ở vùng giá trị cao: 1 tâm chính tại $\rho \approx 79, \delta \approx 0.73$ và 4 tâm còn lại tại $\rho \in [21, 27], \delta \in [0.23, 0.31]$.
      - Khoảng cách phân tách với nhóm không phải tâm hẹp hơn một chút so với 2B: xuất hiện một điểm tiệm cận ở $\rho \approx 21, \delta \approx 0.16$ và một số điểm nhiễu cô lập ở $\rho \le 3$ có $\delta$ lên tới $\sim 0.23$. Nhờ có $\rho$ rất nhỏ, các điểm nhiễu ở $\rho \le 3$ không bị chọn nhầm làm tâm cụm.
    """)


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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Tổng kết từ bảng Summary (Figure 2B vs. Figure 2C)

    | Chỉ tiêu so sánh | Figure 2B | Figure 2C | Nhận xét |
    | :--- | :---: | :---: | :--- |
    | **Samples / Features** | 4,000 / 2 | 1,000 / 2 | Giảm 4 lần kích thước mẫu trên cùng không gian 2D |
    | **Cutoff distance ($d_c$)** | 0.033262 | 0.032148 | Gần như không đổi dù mật độ không gian giảm 4 lần |
    | **Clusters** | 5 | 5 | Tìm đúng số cụm ở cả hai mức kích thước mẫu |
    | **Core / Halo** | 2,942 / 1,058 | 1,000 / 0 | 2B tách được 26.45% Halo; 2C mất khả năng tách Halo do $d_c$ quá nhỏ so với độ thưa mẫu |

    **Kết luận ngắn:** Thuật toán DPC cho thấy **độ bền vững cao trong việc xác định tâm cụm** khi giảm kích thước mẫu từ 4,000 xuống 1,000 điểm, nhưng **bước phát hiện Halo lại rất nhạy với $d_c$** — nếu $d_c$ không được điều chỉnh tăng tương ứng khi dữ liệu thưa đi, tập điểm biên sẽ bị rỗng và toàn bộ nhiễu nền sẽ bị gộp vào Core.
    """)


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


if __name__ == "__main__":
    app.run()
