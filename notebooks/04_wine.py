import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 4. Thực nghiệm trên tập dữ liệu Wine

    ## 4.1. Mục tiêu thực nghiệm

    Thực nghiệm này đánh giá khả năng phân cụm của thuật toán Density Peaks Clustering (DPC) trên tập dữ liệu Wine. Khác với hai thực nghiệm trước sử dụng dữ liệu Figure 2 và Olivetti Face, Wine là tập dữ liệu mới được sử dụng để khảo sát khả năng áp dụng thuật toán trên dữ liệu có nhiều thuộc tính.

    Tập dữ liệu gồm 178 mẫu, 13 thuộc tính hóa học và 3 lớp tham chiếu. Hai hàm mật độ Cutoff và Gaussian được khảo sát trong cùng điều kiện thực nghiệm.

    Nhãn lớp tham chiếu chỉ được sử dụng trong giai đoạn đánh giá, không tham gia vào quá trình phân cụm.
    """)


@app.cell
def _():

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

    from src.distances import pairwise_distances
    from src.dpc import DensityPeakClustering

    DATA_DIR = ROOT / "data" / "raw" / "wine"
    RESULT_DIR = ROOT / "results" / "data"
    FIGURE_DIR = ROOT / "results" / "figures"

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    print("Project root:", ROOT)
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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4.2. Mô tả dữ liệu
    Các thuộc tính của tập Wine có phạm vi giá trị và đơn vị khác nhau. Vì vậy, dữ liệu được chuẩn hóa bằng StandardScaler trước khi tính khoảng cách Euclidean.

    Sau chuẩn hóa, ma trận khoảng cách kích thước 178 × 178 được xây dựng và sử dụng làm đầu vào cho thuật toán DPC.
    """)


@app.cell
def _(DATA_DIR, mo, np, pd):
    #2
    from sklearn.datasets import load_wine

    def load_wine_dataset():
        wine_data = load_wine(as_frame=True)

        features = wine_data.data.copy()
        reference_labels = wine_data.target.to_numpy()

        dataset = features.copy()
        dataset["target"] = reference_labels

        dataset.to_csv(
            DATA_DIR / "wine.csv",
            index=False,
        )

        return features, reference_labels, wine_data.target_names


    wine_features, wine_reference_labels, wine_class_names = (
        load_wine_dataset()
    )

    print("Number of samples:", len(wine_features))
    print("Number of features:", wine_features.shape[1])
    print("Number of reference classes:", len(np.unique(wine_reference_labels)))

    print("\nClass distribution:")
    print(pd.Series(wine_reference_labels).value_counts().sort_index())

    mo.ui.table(wine_features.head())
    return wine_features, wine_reference_labels


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4.3. Tiền xử lý và xây dựng ma trận khoảng cách
    """)


@app.cell
def _(pairwise_distances, wine_features):
    #3
    from sklearn.preprocessing import StandardScaler

    def prepare_wine_data(features):
        scaler = StandardScaler()

        standardized_data = scaler.fit_transform(features)

        distance_matrix = pairwise_distances(
            standardized_data,
            metric="euclidean",
        )

        return standardized_data, distance_matrix, scaler


    wine_scaled, wine_distance_matrix, wine_scaler = (
        prepare_wine_data(wine_features)
    )

    print("Standardized data shape:", wine_scaled.shape)
    print("Distance matrix shape:", wine_distance_matrix.shape)
    print("Minimum distance:", wine_distance_matrix.min())
    print("Maximum distance:", wine_distance_matrix.max())
    return wine_distance_matrix, wine_scaled


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4.4. Cấu hình thực nghiệm

    Hai hàm mật độ Cutoff và Gaussian được khảo sát với cùng cấu hình:

    - Tỷ lệ láng giềng dùng để ước lượng khoảng cách \(d_c\): 2%.
    - Số cụm yêu cầu: 3.
    - Khoảng cách: Euclidean trên dữ liệu đã chuẩn hóa.

    Việc sử dụng cùng cấu hình giúp so sánh ảnh hưởng của hàm mật độ đến kết quả phân cụm.
    """)


@app.cell
def _():
    #4
    KERNELS = ["cutoff", "gaussian"]
    NEIGHBOR_PERCENT = 2.0
    N_CLUSTERS = 3
    return KERNELS, NEIGHBOR_PERCENT, N_CLUSTERS


@app.cell
def _(
    DensityPeakClustering,
    KERNELS,
    NEIGHBOR_PERCENT,
    N_CLUSTERS,
    mo,
    np,
    pd,
    wine_distance_matrix,
):
    #5
    def run_wine_experiments(distance_matrix):
        all_models = {}
        all_results = []

        for kernel_name in KERNELS:
            current_model = DensityPeakClustering()

            current_model.fit(
                distance_matrix,
                kernel=kernel_name,
                n_clusters=N_CLUSTERS,
                neighbor_percent=NEIGHBOR_PERCENT,
            )

            all_models[kernel_name] = current_model

            all_results.append({
                "dataset": "Wine",
                "kernel": kernel_name,
                "dc": current_model.dc_,
                "neighbor_percent": NEIGHBOR_PERCENT,
                "clusters": len(np.unique(current_model.labels_)),
                "core": int(np.sum(current_model.core_mask_)),
                "halo": int(np.sum(current_model.halo_)),
            })

        return all_models, pd.DataFrame(all_results)


    wine_models, wine_results = run_wine_experiments(
        wine_distance_matrix
    )

    mo.ui.table(wine_results)
    return wine_models, wine_results


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Đánh giá thống kê Cluster & Halo Detection (Wine)

    - **Với `cutoff` kernel ($d_c = 2.1205$):**
      - Xác định đúng **3 tâm cụm** (điểm mật độ cao nhất là index `34`).
      - Tổng số border points rất ít (**3 điểm**: 2 ở Cluster 1 và 1 ở Cluster 3), cho thấy ranh giới giữa các cụm khá rõ ràng trong không gian khoảng cách.
      - Phân tách được **73 điểm Core (41.01%)** và **105 điểm Halo (58.99%)**. Riêng **Cluster 2** (51 điểm) không có border point nào nên toàn bộ 51 điểm đều là Core; trong khi Cluster 1 và Cluster 3 có $\rho_{\text{border}} = 7.0$ khá cao so với mật độ nội cụm nên phần lớn điểm bị xếp vào Halo (46/65 và 59/62).

    - **Với `gaussian` kernel ($d_c = 2.1205$):**
      - Điểm mật độ cao nhất đổi sang index `35` (`Number of centers: 3`).
      - Số border points tăng vọt lên **36 điểm** (gấp 12 lần `cutoff`), chia đều ở Cluster 1 (18 điểm, $\rho_{\text{border}} = 17.84$) và Cluster 3 (18 điểm, $\rho_{\text{border}} = 15.70$).
      - Tổng Core giảm xuống còn **55 điểm (30.90%)** và Halo tăng lên **123 điểm (69.10%)**. Cluster 2 vẫn tách biệt hoàn toàn (`Border points = 0`, 54 Core), nhưng Cluster 1 bị gộp lớn tới 94 điểm và mất sạch Core (`Core = 0`).
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4.5. Đánh giá chất lượng phân cụm

    Ba chỉ số được sử dụng:

    - **Silhouette Score:** Đánh giá độ gắn kết của các điểm trong cùng cụm và mức độ phân tách giữa các cụm.
    - **Adjusted Rand Index (ARI):** Đánh giá sự tương đồng giữa nhãn phân cụm và nhãn tham chiếu, có hiệu chỉnh yếu tố ngẫu nhiên.
    - **Normalized Mutual Information (NMI):** Đo lường lượng thông tin chung giữa hai cách phân chia dữ liệu.

    Silhouette sử dụng ma trận khoảng cách, trong khi ARI và NMI sử dụng nhãn tham chiếu để đánh giá sau phân cụm. Giá trị của các chỉ số càng cao thì kết quả càng tốt theo tiêu chí tương ứng.
    """)


@app.cell
def _(mo, pd, wine_distance_matrix, wine_models, wine_reference_labels):
    #6
    from sklearn.metrics import (
        silhouette_score,
        adjusted_rand_score,
        normalized_mutual_info_score,
    )

    def evaluate_wine_models(
        models,
        distance_matrix,
        reference_labels,
    ):
        evaluation_rows = []

        for kernel_name, current_model in models.items():
            predicted_labels = current_model.labels_

            silhouette = silhouette_score(
                distance_matrix,
                predicted_labels,
                metric="precomputed",
            )

            ari = adjusted_rand_score(
                reference_labels,
                predicted_labels,
            )

            nmi = normalized_mutual_info_score(
                reference_labels,
                predicted_labels,
            )

            evaluation_rows.append({
                "kernel": kernel_name,
                "silhouette": silhouette,
                "ARI": ari,
                "NMI": nmi,
            })

        return pd.DataFrame(evaluation_rows)


    wine_metrics = evaluate_wine_models(
        wine_models,
        wine_distance_matrix,
        wine_reference_labels,
    )

    mo.ui.table(wine_metrics)
    return (wine_metrics,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4.6. Trực quan hóa kết quả

    PCA được sử dụng để giảm dữ liệu từ 13 chiều xuống 2 chiều nhằm hỗ trợ quan sát cấu trúc các cụm. Việc giảm chiều chỉ phục vụ trực quan hóa, không thay đổi dữ liệu đầu vào của DPC.

    Decision Graph biểu diễn mối quan hệ giữa mật độ cục bộ \(\rho\) và khoảng cách \(\delta\). Các điểm được chọn làm tâm cụm được đánh dấu riêng để quan sát vị trí của chúng trong không gian quyết định.
    """)


@app.cell
def _(FIGURE_DIR, plt, wine_models, wine_scaled):
    #7
    from sklearn.decomposition import PCA

    def plot_wine_clusters(
        standardized_data,
        models,
    ):
        pca = PCA(n_components=2)
        embedding = pca.fit_transform(standardized_data)

        for kernel_name, current_model in models.items():
            plt.figure(figsize=(9, 7))

            plt.scatter(
                embedding[:, 0],
                embedding[:, 1],
                c=current_model.labels_,
                cmap="tab10",
                s=45,
                alpha=0.8,
            )

            plt.scatter(
                embedding[current_model.centers_, 0],
                embedding[current_model.centers_, 1],
                marker="*",
                s=250,
                c="red",
                edgecolors="black",
                label="Centers",
            )

            plt.title(f"Wine - DPC ({kernel_name})")
            plt.xlabel("Principal Component 1")
            plt.ylabel("Principal Component 2")
            plt.legend()
            plt.tight_layout()

            plt.savefig(
                FIGURE_DIR / f"wine_{kernel_name}_notebook.png",
                dpi=300,
            )

            plt.show()
            plt.close()

        return embedding


    wine_embedding = plot_wine_clusters(
        wine_scaled,
        wine_models,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Đánh giá biểu đồ phân cụm Wine trên PCA 2D (`cutoff` vs. `gaussian`)

    - **`Wine - DPC (cutoff)`:**
      - Ba tâm cụm (ngôi sao đỏ) nằm chính xác tại 3 cụm tự nhiên trên mặt phẳng PCA: cụm nâu bên trái ($\text{PC1} \approx -2.9, \text{PC2} \approx 1.9$), cụm xanh ngọc phía dưới ($\text{PC1} \approx -0.1, \text{PC2} \approx -2.1$) và cụm xanh dương phía trên bên phải ($\text{PC1} \approx 1.4, \text{PC2} \approx 0.7$).
      - Ranh giới giữa 3 cụm được phân tách tự nhiên, chỉ có một vài điểm giao thoa nhỏ giữa cụm xanh dương và xanh ngọc.

    - **`Wine - DPC (gaussian)`:**
      - **Lỗi chọn tâm cụm do làm mượt mật độ:** Trong khi cụm nâu bên trái vẫn được giữ nguyên, cả **2 tâm cụm còn lại đều rơi vào cùng một vùng phía trên bên phải** ($\text{PC1} \approx 1.9\text{–}2.2, \text{PC2} \approx 0.2\text{–}1.2$), còn vùng cụm phía dưới ($\text{PC2} \approx -2$) hoàn toàn **không có tâm nào**.
      - Hệ quả là cụm phía dưới bị gộp chung vào cụm xanh dương (tạo thành cụm 94 điểm), còn cụm phía trên bên phải bị xẻ đôi thành hai màu xanh dương và xanh ngọc.
    """)


@app.cell
def _(FIGURE_DIR, plt, wine_models):
    #8
    def plot_wine_decision_graphs(models):
        for kernel_name, current_model in models.items():
            plt.figure(figsize=(8, 6))

            plt.scatter(
                current_model.rho_,
                current_model.delta_,
                s=25,
                alpha=0.7,
            )

            plt.scatter(
                current_model.rho_[current_model.centers_],
                current_model.delta_[current_model.centers_],
                marker="*",
                s=200,
                c="red",
                edgecolors="black",
                label="Centers",
            )

            plt.xlabel("Local density (rho)")
            plt.ylabel("Delta")
            plt.title(f"Wine - Decision Graph ({kernel_name})")
            plt.legend()
            plt.tight_layout()

            plt.savefig(
                FIGURE_DIR / f"wine_decision_{kernel_name}_notebook.png",
                dpi=300,
            )

            plt.show()
            plt.close()


    plot_wine_decision_graphs(wine_models)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Đánh giá Decision Graph ($\rho$ vs. $\delta$) — Wine

    - **`Wine - Decision Graph (cutoff)`:**
      - **3 tâm cụm tách biệt hoàn toàn** ở vùng $\rho$ cao và $\delta$ lớn: $(\rho = 15, \delta \approx 6.95)$, $(\rho = 9, \delta \approx 5.13)$, và $(\rho = 11, \delta \approx 4.11)$, tạo khoảng trống rõ rệt phía trên đám mây điểm thường ($\delta \le 2.5$).
      - Các điểm có $\rho \in [0, 1]$ dù có $\delta$ lên tới $\sim 4.6$ vẫn bị loại khỏi tập tâm cụm vì mật độ quá thấp (điểm ngoại lai).

    - **`Wine - Decision Graph (gaussian)`:**
      - Chỉ có **2 tâm cụm** nổi bật rõ ở góc trên bên phải ($(\rho \approx 17.8, \delta \approx 7.0)$ và $(\rho \approx 12.3, \delta \approx 4.7)$).
      - Tâm thứ 3 được chọn lại nằm ở $(\rho \approx 15.8, \delta \approx 2.18)$ — **lẫn vào vùng $\delta$ thấp của các điểm không phải tâm**. Do Gaussian kernel với $d_c = 2.12$ làm mượt $\rho$ quá mạnh, một đỉnh phụ trong cụm đông nhất được gán $\rho$ cao hơn cả tâm thực sự của cụm thứ 3, dẫn đến việc chọn sai tâm cụm thứ 3.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4.7. Đối chiếu với nhãn tham chiếu

    Bảng đối chiếu thể hiện số lượng mẫu thuộc từng lớp tham chiếu được gán vào mỗi cụm do DPC tạo ra.

    Bảng này giúp quan sát sự phân bố của các lớp tham chiếu trong các cụm, đồng thời hỗ trợ giải thích các giá trị ARI và NMI.
    """)


@app.cell
def _(mo, pd, wine_models, wine_reference_labels):
    #9
    def show_contingency_tables(models, reference_labels):
        tables = {}

        for kernel_name, current_model in models.items():
            tables[kernel_name] = pd.crosstab(
                pd.Series(
                    reference_labels,
                    name="Reference class",
                ),
                pd.Series(
                    current_model.labels_,
                    name="Predicted cluster",
                ),
            )

        return tables


    wine_contingency_tables = show_contingency_tables(
        wine_models,
        wine_reference_labels,
    )

    cutoff_table = wine_contingency_tables["cutoff"]
    gaussian_table = wine_contingency_tables["gaussian"]

    print("Cutoff - Contingency Table")
    mo.ui.table(cutoff_table)
    return (gaussian_table,)


@app.cell
def _(gaussian_table, mo):
    print("Gaussian - Contingency Table")
    mo.ui.table(gaussian_table)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4.8. Nhận xét và kết luận

    Kết quả thực nghiệm được tổng hợp bằng Silhouette Score, ARI và NMI để so sánh hai hàm mật độ Cutoff và Gaussian.

    Cần xem xét đồng thời cả ba chỉ số vì Silhouette đánh giá cấu trúc hình học của cụm, trong khi ARI và NMI đánh giá mức độ tương đồng với nhãn tham chiếu. Sự khác biệt giữa các chỉ số có thể phản ánh việc cấu trúc hình học của dữ liệu không hoàn toàn trùng khớp với nhãn phân loại ban đầu.
    """)


@app.cell
def _(RESULT_DIR, mo, wine_metrics, wine_results):
    #10
    wine_final_results = wine_results.merge(
        wine_metrics,
        on="kernel",
    )

    wine_final_results.to_csv(
        RESULT_DIR / "wine_notebook_results.csv",
        index=False,
    )

    print("Saved:", RESULT_DIR / "wine_notebook_results.csv")

    mo.ui.table(wine_final_results)
    return (wine_final_results,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Đánh giá định lượng (Metrics Summary & Contingency Tables)

    | Kernel | $d_c$ | Core / Halo | Silhouette | ARI | NMI |
    | :--- | :---: | :---: | :---: | :---: | :---: |
    | **cutoff** | 2.1205 | 73 / 105 | **0.2755** | **0.8471** | **0.8347** |
    | **gaussian** | 2.1205 | 55 / 123 | 0.1617 | 0.4989 | 0.5794 |

    - **So sánh chỉ số đánh giá:** `cutoff` vượt trội hoàn toàn so với `gaussian` trên cả 3 thước đo: **ARI cao hơn +0.348** (`0.8471` vs. `0.4989`), **NMI cao hơn +0.255** (`0.8347` vs. `0.5794`) và **Silhouette cao hơn +0.114** (`0.2755` vs. `0.1617`).
    - **Phân tích Contingency Table (so với 3 nhãn gốc `0`, `1`, `2`):**
      - **`cutoff`:**
        - Lớp `0` (59 mẫu): **59/59 (100%)** vào Cluster 1.
        - Lớp `2` (48 mẫu): **48/48 (100%)** vào Cluster 2.
        - Lớp `1` (71 mẫu): **62/71 (87.32%)** vào Cluster 3, chỉ 9 điểm vùng biên bị lệch sang Cluster 1 (6) và Cluster 2 (3). Tổng độ chính xác đạt **169/178 (94.94%)**.
      - **`gaussian`:**
        - Lớp `2` (48 mẫu) vẫn tách sạch **48/48 (100%)** vào Cluster 2.
        - Tuy nhiên, lớp `0` (59 mẫu) bị **chia đôi** sang Cluster 1 (31 mẫu) và Cluster 3 (28 mẫu), đồng thời lớp `1` (63/71 mẫu) lại bị gộp vào cùng Cluster 1 với nửa lớp `0` — giải thích trực tiếp lý do ARI tụt mạnh xuống `0.4989`.

    **Kết luận cho Wine:** Với cùng $d_c = 2.1205$ (`neighbor_percent = 2%`), **`cutoff` kernel** là lựa chọn phù hợp nhất cho tập Wine khi khôi phục chính xác cấu trúc 3 lớp với ARI = `0.8471` và độ thuần khiết 94.94%, trong khi `gaussian` làm mượt quá mức khiến hai tâm cụm trùng vào cùng một lớp.
    """)


@app.cell
def _(
    FIGURE_DIR,
    NEIGHBOR_PERCENT,
    N_CLUSTERS,
    wine_final_results,
    wine_scaled,
):
    #11 Ghi kết quả lên W&B (đặt WANDB_MODE=disabled để bỏ qua)
    from src.tracking import log_results

    wine_wandb_urls = log_results(
        wine_final_results,
        group="04-wine",
        run_name=lambda row: f"wine-{row['kernel']}",
        config_columns=["dataset", "kernel", "neighbor_percent", "dc"],
        metric_columns=["clusters", "core", "halo", "silhouette", "ARI", "NMI"],
        run_figures=lambda row: {
            "clusters_pca": FIGURE_DIR / f"wine_{row['kernel']}_notebook.png",
            "decision_graph": FIGURE_DIR / f"wine_decision_{row['kernel']}_notebook.png",
        },
        extra_config={
            "notebook": "04_wine",
            "n_clusters": N_CLUSTERS,
            "neighbor_percent": NEIGHBOR_PERCENT,
            "distance": "euclidean",
            "preprocessing": "StandardScaler",
            "n_samples": int(wine_scaled.shape[0]),
            "n_features": int(wine_scaled.shape[1]),
        },
        tags=["new-dataset", "wine"],
    )


if __name__ == "__main__":
    app.run()
