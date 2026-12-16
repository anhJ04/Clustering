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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Đánh giá thống kê Cluster & Halo Detection (Olivetti Face)

    - **Cấu hình thực nghiệm:** Tập dữ liệu gồm **400 ảnh** (tương ứng 40 người, mỗi người 10 ảnh), chạy với `kernel = cutoff`, `neighbor_percent = 2.0` ($d_c = 0.196798$) và số tâm cụm được chọn là **40** (điểm mật độ cao nhất là index `87`, `Is highest density point a center: True`).
    - **Hiện tượng Core rất thấp (11.5%) và Halo chiếm đa số (88.5%):**
      - Tổng cộng có tới **217 border points** (chiếm 54.25% toàn tập dữ liệu), dẫn đến **Total Core points = 46** và **Total Halo points = 354**.
      - **34/40 cụm có `Core points = 0`:** Do $d_c \approx 0.1968$ khá lớn so với khoảng cách giữa các khuôn mặt trong không gian đặc trưng, hơn một nửa số điểm nằm trong vùng giao thoa biên với cụm khác. Nhiều cụm có $\rho_{\text{border}}$ rất cao (từ `18.0` đến `35.0` — ngang bằng hoặc cao hơn mật độ các điểm bên trong cụm), khiến không có điểm nào thỏa điều kiện $\rho_i > \rho_{\text{border}}$ và toàn bộ cụm bị đẩy sang Halo.
      - **4 cụm tách biệt hoàn toàn (Cluster 10, 19, 22, 26):** Có `Border points = 0` và mỗi cụm giữ trọn **10 Core points** (khớp đúng 10 ảnh/người của tập Olivetti), cho thấy 4 cá nhân này tách biệt rõ rệt với phần còn lại.
      - **2 cụm còn lại (Cluster 36, 40):** Có $\rho_{\text{border}} = 6.0$ thấp nên giữ lại được lần lượt 5 và 1 điểm Core.
    - **Liên hệ với bài báo gốc:** Kết quả này minh họa đúng nhận định của Rodriguez & Laio (2014) rằng Olivetti là bài toán khó vì số cụm kỳ vọng (40) quá lớn so với số mẫu mỗi cụm (10), khiến ước lượng mật độ bằng `cutoff` kernel chịu sai số thống kê lớn và ranh giới giữa các cụm chồng lấn mạnh (trong bài báo gốc, tác giả phải chuyển sang Gaussian kernel với $d_c = 0.07$ và gán nhãn có điều kiện thay vì dùng `cutoff` chuẩn).
    """)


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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Đánh giá biểu đồ phân cụm Olivetti Face (MDS 2D)

    - **Phân bố các tâm cụm trên không gian MDS 2D:** Biểu đồ biểu diễn 400 điểm ảnh được chiếu xuống 2 chiều (`MDS Dimension 1` và `MDS Dimension 2` trong khoảng $[-0.45, 0.45]$) cùng **40 tâm cụm** (ngôi sao đỏ).
    - **Mức độ chồng lấn cao ở vùng trung tâm:** Phần lớn các tâm cụm và điểm dữ liệu tập trung dày đặc và đan xen mạnh ở vùng trung tâm ($[-0.2, 0.2] \times [-0.15, 0.2]$), giải thích trực quan vì sao có tới 217 điểm bị nhận diện là border points và nhiều cụm bị lẫn ranh giới.
    - **Một số cụm ngoại vi tách biệt rõ:** Ở vùng rìa vẫn quan sát được một số cụm đứng tách biệt khá rõ với tâm cụm nằm đúng trọng tâm nhóm điểm, tiêu biểu như cụm màu nâu ở góc dưới bên trái ($\approx (-0.34, -0.19)$), cụm xanh lá ở góc dưới ($\approx (-0.25, -0.34)$) và cụm xanh ngọc ở phía trên bên trái.
    """)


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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Đánh giá Decision Graph ($\rho$ vs. $\delta$) — Olivetti Face

    - **Khác biệt lớn so với dữ liệu tổng hợp (Figure 2):**
      - Chỉ có **1 tâm cụm nổi bật nhất** tách hẳn lên góc trên bên phải tại $\rho = 35, \delta \approx 0.61$.
      - **39 tâm cụm còn lại** phân bố rải rác ở vùng $\rho \in [7, 32]$ và $\delta \in [0.07, 0.36]$, **không tạo thành một khoảng trống (gap) tách biệt rõ ràng** với nhóm điểm không phải tâm cụm.
    - **Ảnh hưởng của dữ liệu thưa (10 ảnh/người):**
      - Ở vùng mật độ thấp ($\rho \in [0, 6]$), có rất nhiều điểm không phải tâm cụm nhưng sở hữu giá trị $\delta$ rất cao (lên tới $0.20 - 0.37$), thậm chí cao hơn $\delta$ của nhiều tâm cụm được chọn ở vùng $\rho \in [15, 32]$.
      - Điều này chứng tỏ khi số mẫu trên mỗi cụm quá ít (10 mẫu/cụm), Decision Graph theo $\rho$ và $\delta$ đơn thuần không đủ để tách biệt rạch ròi 40 tâm cụm thực sự khỏi các cực đại mật độ cục bộ do nhiễu/độ thưa gây ra.
    """)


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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Tổng kết từ bảng Summary (Olivetti Face)

    | Dataset | Kernel | Samples | $d_c$ | Neighbor (%) | Clusters | Core | Halo |
    | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
    | **Olivetti Face** | cutoff | 400 | 0.196798 | 2.0 | 40 | 46 (11.5%) | 354 (88.5%) |

    **Kết luận ngắn:** Với `cutoff` kernel và `neighbor_percent = 2%`, thuật toán vẫn có thể ép chọn đủ 40 tâm cụm, nhưng vì số mẫu mỗi lớp quá nhỏ (10 ảnh/người) và không gian đặc trưng khuôn mặt có độ chồng lấn cao, $d_c = 0.1968$ làm vùng biên phình to (217 border points), khiến **88.5% dữ liệu bị phân loại thành Halo** và hầu hết các cụm (34/40) không còn điểm Core. Điều này cho thấy cần sử dụng **Gaussian kernel** với $d_c$ nhỏ hơn (như thiết lập trong bài báo gốc) để ước lượng mật độ mượt và tách cụm chính xác hơn trên Olivetti.
    """)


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


if __name__ == "__main__":
    app.run()
