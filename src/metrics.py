"""Độ đo đánh giá phân cụm dùng trong đồ án.

Có nhãn thật:  ACC (ghép Hungarian), NMI, ARI.
Không có nhãn: Silhouette, Davies-Bouldin, Calinski-Harabasz.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn import metrics as skm
from sklearn.metrics.cluster import contingency_matrix


def cluster_acc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Clustering accuracy theo định nghĩa trong bài báo.

        ACC = max_m (1/n) * sum_i 1{ y_i = m(c_i) }

    với m chạy trên mọi ánh xạ một-một giữa cụm và lớp. Ánh xạ tốt nhất được
    tìm bằng thuật toán Hungarian trên bảng chéo (contingency matrix). Nếu số
    cụm khác số lớp, các cụm hoặc lớp thừa không được ghép và tính là sai.

    Parameters
    ----------
    y_true, y_pred : array-like (N,)
        Nhãn thật và nhãn cụm.

    Returns
    -------
    float trong [0, 1].
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    C = contingency_matrix(y_true, y_pred)
    rows, cols = linear_sum_assignment(-C)
    return float(C[rows, cols].sum() / y_true.shape[0])


def nmi(y_true: np.ndarray, y_pred: np.ndarray, average_method: str = "arithmetic") -> float:
    """Normalized Mutual Information.

    Bài báo không nói dùng cách chuẩn hóa nào. scikit-learn mặc định dùng trung
    bình cộng ("arithmetic"); nhiều bài cũ dùng trung bình nhân ("geometric").
    Hai cách cho kết quả gần nhau khi số cụm gần số lớp.
    """
    return float(skm.normalized_mutual_info_score(y_true, y_pred, average_method=average_method))


def ari(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Adjusted Rand Index: bằng 0 khi gán ngẫu nhiên, bằng 1 khi trùng khớp hoàn toàn."""
    return float(skm.adjusted_rand_score(y_true, y_pred))


def _valid_for_internal(labels: np.ndarray) -> bool:
    """Độ đo nội tại chỉ xác định khi 2 <= số cụm <= N - 1."""
    k = np.unique(labels).shape[0]
    return 2 <= k <= labels.shape[0] - 1


def silhouette(
    X: np.ndarray,
    labels: np.ndarray,
    metric: str = "euclidean",
    sample_size: Optional[int] = 10000,
    random_state: int = 0,
) -> float:
    """Silhouette score, lấy mẫu con khi N lớn để giữ chi phí O(sample_size^2).

    Trả về NaN nếu số cụm không hợp lệ.
    """
    labels = np.asarray(labels)
    if not _valid_for_internal(labels):
        return float("nan")
    if sample_size is not None and labels.shape[0] <= sample_size:
        sample_size = None
    return float(skm.silhouette_score(X, labels, metric=metric, sample_size=sample_size, random_state=random_state))


def davies_bouldin(X: np.ndarray, labels: np.ndarray) -> float:
    """Davies-Bouldin index (càng nhỏ càng tốt). NaN nếu số cụm không hợp lệ."""
    labels = np.asarray(labels)
    return float(skm.davies_bouldin_score(X, labels)) if _valid_for_internal(labels) else float("nan")


def calinski_harabasz(X: np.ndarray, labels: np.ndarray) -> float:
    """Calinski-Harabasz index (càng lớn càng tốt). NaN nếu số cụm không hợp lệ."""
    labels = np.asarray(labels)
    return float(skm.calinski_harabasz_score(X, labels)) if _valid_for_internal(labels) else float("nan")


def evaluate(
    y_pred: np.ndarray,
    y_true: Optional[np.ndarray] = None,
    X: Optional[np.ndarray] = None,
    metric: str = "euclidean",
    internal: bool = False,
    sample_size: Optional[int] = 10000,
    random_state: int = 0,
) -> Dict[str, float]:
    """Tính một lượt các độ đo cho một phân hoạch.

    Parameters
    ----------
    y_pred : array-like (N,)
        Nhãn cụm.
    y_true : array-like (N,), optional
        Nhãn thật; nếu có thì tính ACC, NMI, ARI (theo thang 0-100 như bài báo).
    X : ndarray (N, d), optional
        Dữ liệu; cần khi ``internal=True``.
    metric : str
        Khoảng cách cho Silhouette.
    internal : bool
        Có tính Silhouette, Davies-Bouldin, Calinski-Harabasz hay không.

    Returns
    -------
    dict: n_clusters và các độ đo đã tính.
    """
    y_pred = np.asarray(y_pred)
    out: Dict[str, float] = {"n_clusters": int(np.unique(y_pred).shape[0])}
    if y_true is not None:
        out["ACC"] = 100 * cluster_acc(y_true, y_pred)
        out["NMI"] = 100 * nmi(y_true, y_pred)
        out["ARI"] = 100 * ari(y_true, y_pred)
    if internal:
        if X is None:
            raise ValueError("Cần X để tính độ đo nội tại.")
        out["Silhouette"] = silhouette(X, y_pred, metric=metric, sample_size=sample_size, random_state=random_state)
        out["DaviesBouldin"] = davies_bouldin(X, y_pred)
        out["CalinskiHarabasz"] = calinski_harabasz(X, y_pred)
    return out
