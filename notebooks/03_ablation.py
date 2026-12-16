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
    return DATA_FILE, DensityPeakClustering, FIGURE_DIR, mo, np, pd, plt


@app.cell
def _(DATA_FILE, np):
    #2
    def load_distance_matrix(file_path):
        raw_data = np.loadtxt(file_path)

        if raw_data.ndim == 2 and raw_data.shape[0] == raw_data.shape[1]:
            distance_matrix = raw_data

        elif raw_data.ndim == 2 and raw_data.shape[1] == 3:
            indices = raw_data[:, :2].astype(int)
            distances = raw_data[:, 2]

            if indices.min() == 1:
                indices -= 1

            n_samples = int(indices.max()) + 1
            distance_matrix = np.zeros((n_samples, n_samples))

            distance_matrix[indices[:, 0], indices[:, 1]] = distances
            distance_matrix[indices[:, 1], indices[:, 0]] = distances

        else:
            raise ValueError(f"Unsupported shape: {raw_data.shape}")

        if not np.allclose(distance_matrix, distance_matrix.T):
            raise ValueError("Distance matrix is not symmetric.")

        if not np.allclose(np.diag(distance_matrix), 0):
            raise ValueError("Distance matrix diagonal must be zero.")

        return distance_matrix


    distance_matrix = load_distance_matrix(DATA_FILE)

    print("Distance matrix:", distance_matrix.shape)
    return (distance_matrix,)


@app.cell
def _():
    #3
    NEIGHBOR_PERCENTAGES = [1.0, 2.0, 3.0]
    N_CLUSTERS = 40
    KERNELS = ["cutoff", "gaussian"]
    return NEIGHBOR_PERCENTAGES, N_CLUSTERS


@app.cell
def _(
    DensityPeakClustering,
    NEIGHBOR_PERCENTAGES,
    N_CLUSTERS,
    distance_matrix,
    mo,
    np,
    pd,
):
    #4
    def run_ablation(distance_matrix):
        all_results = []
        all_models = {}

        for neighbor_percent in NEIGHBOR_PERCENTAGES:
            cutoff_model = DensityPeakClustering()

            cutoff_model.fit(
                distance_matrix,
                kernel="cutoff",
                n_clusters=N_CLUSTERS,
                neighbor_percent=neighbor_percent,
            )

            selected_centers = cutoff_model.centers_.copy()

            gaussian_model = DensityPeakClustering()

            gaussian_model.fit(
                distance_matrix,
                kernel="gaussian",
                n_clusters=N_CLUSTERS,
                neighbor_percent=neighbor_percent,
                center_indices=selected_centers,
            )

            for kernel_name, current_model in [
                ("cutoff", cutoff_model),
                ("gaussian", gaussian_model),
            ]:
                all_models[(neighbor_percent, kernel_name)] = current_model

                all_results.append({
                    "dataset": "Olivetti Face",
                    "kernel": kernel_name,
                    "neighbor_percent": neighbor_percent,
                    "dc": current_model.dc_,
                    "clusters": len(np.unique(current_model.labels_)),
                    "core": int(np.sum(current_model.core_mask_)),
                    "halo": int(np.sum(current_model.halo_)),
                })

        return pd.DataFrame(all_results), all_models


    ablation_results, ablation_models = run_ablation(distance_matrix)

    mo.ui.table(ablation_results)
    return ablation_models, ablation_results


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Đánh giá chi tiết Halo Detection qua 6 cấu hình (Ablation Study)

    - **Ảnh hưởng của `neighbor_percent` ($d_c$ tăng từ $0.1499 \to 0.1968 \to 0.2202$):**
      - Khi $d_c$ tăng, bán kính vùng lân cận mở rộng khiến số lượng **border points tăng liên tục** ở cả hai kernel:
        - **`cutoff`:** `88` (1%) $\to$ `217` (2%) $\to$ `254` (3%).
        - **`gaussian`:** `181` (1%) $\to$ `265` (2%) $\to$ `287` (3%).
      - Hệ quả trực tiếp là số điểm **Core sụt giảm mạnh** và **Halo tăng lên**: với `cutoff`, Core giảm từ `130` $\to$ `46` $\to$ `30`; với `gaussian`, Core giảm từ `29` (1%) xuống **0 điểm** ở mức 2% và 3% (toàn bộ 400 điểm bị gán thành Halo).
    - **So sánh giữa `cutoff` và `gaussian` ở cùng mức $d_c$:**
      - Với `cutoff` ở mức **1% ($d_c = 0.1499$)**, có **13 cụm** không có border point nào nên giữ nguyên được toàn bộ điểm Core (phổ biến 4–17 điểm/cụm), tổng Core đạt cao nhất (**130 điểm**, chiếm 32.5%).
      - Ngược lại, `gaussian` tính mật độ theo hàm mũ trên toàn bộ khoảng cách cặp nên giá trị $\rho$ bị làm mượt và khuếch đại mạnh (ở mức 3%, $\rho_{\text{border}}$ lên tới `50–70`), khiến mật độ vùng biên dễ dàng vượt hoặc ngang bằng đỉnh cụm và xóa sạch điểm Core ở mức 2%–3%.
    """)


@app.cell
def _(ablation_models, ablation_results, distance_matrix, mo, pd):
    #5
    from sklearn.metrics import silhouette_score

    def evaluate_silhouette(results, models, distance_matrix):
        evaluated_rows = []

        for _, result_row in results.iterrows():
            key = (
                result_row["neighbor_percent"],
                result_row["kernel"],
            )

            current_model = models[key]

            score = silhouette_score(
                distance_matrix,
                current_model.labels_,
                metric="precomputed",
            )

            row = result_row.to_dict()
            row["silhouette"] = score

            evaluated_rows.append(row)

        return pd.DataFrame(evaluated_rows)


    ablation_metrics = evaluate_silhouette(
        ablation_results,
        ablation_models,
        distance_matrix,
    )

    mo.ui.table(ablation_metrics)
    return (ablation_metrics,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Đánh giá bảng tổng hợp Ablation Study (Olivetti Face)
    - **Cấu hình tối ưu nhất trong 6 thử nghiệm:** **`cutoff` với `neighbor_percent = 1.0%` ($d_c = 0.149899$)** cho kết quả tốt nhất trên mọi tiêu chí: giữ được nhiều điểm Core nhất (130/400) và đạt Silhouette Score cao nhất (`0.1908`).
    - **Xu hướng chung:** Tăng `neighbor_percent` từ 1% lên 3% làm giảm chất lượng phân cụm trên tập Olivetti (Silhouette của `cutoff` giảm dần từ `0.1908` $\to$ `0.1582` $\to$ `0.1523`) vì $d_c$ lớn gây gộp nhầm vùng lân cận giữa 40 lớp khuôn mặt khác nhau.
    """)


@app.cell
def _(FIGURE_DIR, ablation_metrics, plt):
    #6
    def plot_silhouette_comparison(metrics):
        pivot_data = metrics.pivot(
            index="neighbor_percent",
            columns="kernel",
            values="silhouette",
        )

        pivot_data.plot(
            kind="bar",
            figsize=(9, 6),
        )

        plt.title("Ablation Study - Silhouette Score")
        plt.xlabel("Neighbor percentage (%)")
        plt.ylabel("Silhouette Score")
        plt.xticks(rotation=0)
        plt.legend(title="Kernel")
        plt.tight_layout()

        plt.savefig(
            FIGURE_DIR / "ablation_silhouette_notebook.png",
            dpi=300,
        )

        plt.show()
        plt.close()


    plot_silhouette_comparison(ablation_metrics)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Đánh giá biểu đồ `Ablation Study - Silhouette Score`

    - **Chênh lệch rõ rệt giữa hai kernel:** Ở cả 3 mức `neighbor_percent` (1%, 2%, 3%), kernel **`cutoff`** luôn cho Silhouette Score dương và cao hơn hẳn (`0.152` đến `0.191`), trong khi **`gaussian`** cho điểm xấp xỉ 0 hoặc âm (`-0.026` ở 1%, `0.015` ở 2%, `-0.016` ở 3%).
    - **Giải thích:**
      - `cutoff` chỉ đếm láng giềng trong bán kính $d_c$, giúp giữ được tính cục bộ ở không gian nhiều cụm (40 lớp, mỗi lớp chỉ có 10 ảnh); khi giảm `neighbor_percent` xuống **1.0%**, các cụm tách bạch hơn nên Silhouette đạt đỉnh (`0.1908`).
      - `gaussian` với $d_c \in [0.15, 0.22]$ lại quá lớn so với mật độ thưa của Olivetti (trong bài báo gốc phải dùng $d_c = 0.07$), làm mật độ $\rho$ bị trơn quá mức, làm lệch thứ tự tâm cụm (điểm mật độ cao nhất đổi từ `64` $\to$ `87` $\to$ `358`) dẫn đến gán nhãn chồng chéo và Silhouette âm.
    """)


@app.cell
def _(FIGURE_DIR, ablation_metrics, plt):
    #7
    def plot_core_halo_comparison(metrics):
        for metric_name in ["core", "halo"]:
            pivot_data = metrics.pivot(
                index="neighbor_percent",
                columns="kernel",
                values=metric_name,
            )

            pivot_data.plot(
                kind="bar",
                figsize=(9, 6),
            )

            plt.title(f"Ablation Study - {metric_name.title()} Points")
            plt.xlabel("Neighbor percentage (%)")
            plt.ylabel("Number of points")
            plt.xticks(rotation=0)
            plt.legend(title="Kernel")
            plt.tight_layout()

            plt.savefig(
                FIGURE_DIR / f"ablation_{metric_name}_notebook.png",
                dpi=300,
            )

            plt.show()
            plt.close()


    plot_core_halo_comparison(ablation_metrics)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Đánh giá biểu đồ `Ablation Study - Halo Points`

    - **Xu hướng tăng Halo theo `neighbor_percent`:** Cả hai kernel đều có số lượng điểm Halo tăng dần khi tăng tỷ lệ láng giềng từ 1% lên 3%, do $d_c$ lớn hơn làm mở rộng vùng giao thoa biên (border region) giữa 40 cụm.
    - **`gaussian` luôn tạo nhiều Halo hơn `cutoff`:**
      - `cutoff` tăng từ **270** (1%) $\to$ **354** (2%) $\to$ **370** (3%) điểm Halo.
      - `gaussian` bắt đầu ở mức rất cao là **371** (1%) và chạm trần **400/400** (100% Halo, 0 Core) ở cả mức 2% và 3%.
    - **Kết luận:** Trên dữ liệu nhiều lớp ít mẫu như Olivetti, việc tăng $d_c$ hoặc dùng Gaussian kernel với $d_c$ lớn ($0.15 - 0.22$) khiến cơ chế Halo Detection trở nên quá khắt khe, đẩy gần như toàn bộ dữ liệu vào trạng thái nhiễu/biên. Để bảo toàn lõi cụm (Core), cần chọn `cutoff` với `neighbor_percent` nhỏ (1%).
    """)


@app.cell
def _(FIGURE_DIR, N_CLUSTERS, ablation_metrics):
    #9 Ghi kết quả lên W&B (đặt WANDB_MODE=disabled để bỏ qua)
    from src.tracking import log_results

    ablation_wandb_urls = log_results(
        ablation_metrics,
        group="03-ablation-olivetti",
        run_name=lambda row: f"olivetti-{row['kernel']}-{row['neighbor_percent']:g}pct",
        config_columns=["dataset", "kernel", "neighbor_percent", "dc"],
        metric_columns=["clusters", "core", "halo", "silhouette"],
        summary_figures={
            "silhouette_by_kernel": FIGURE_DIR / "ablation_silhouette_notebook.png",
            "core_by_kernel": FIGURE_DIR / "ablation_core_notebook.png",
            "halo_by_kernel": FIGURE_DIR / "ablation_halo_notebook.png",
        },
        extra_config={"notebook": "03_ablation", "n_clusters": N_CLUSTERS},
        tags=["ablation", "olivetti"],
    )


if __name__ == "__main__":
    app.run()
