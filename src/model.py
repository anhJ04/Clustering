"""Cài đặt lại FINCH (Sarfraz et al., CVPR 2019) từ mô tả trong bài báo.

Mô-đun gồm bốn khối, khớp với cấu trúc Mục 3 của bài:

1. ``first_neighbors``      -- tìm láng giềng thứ nhất kappa(i) của mỗi điểm.
2. ``adjacency_matrix``     -- Phương trình (1): ma trận kề từ kappa.
3. ``finch``                -- Thuật toán 1: lặp Phương trình (1) trên tâm cụm.
4. ``required_clusters``    -- Thuật toán 2: gộp từng cặp để có đúng K cụm.

Ký hiệu trong docstring theo bảng ký hiệu của nhóm:
    X (N x d) dữ liệu, kappa(i) láng giềng thứ nhất, Gamma_l phân hoạch mức l,
    C_l số cụm ở mức l, M_l ma trận tâm cụm ở mức l.

Ngoài phiên bản đúng theo bài báo, hàm ``finch`` có thêm vài tùy chọn phục vụ
ablation study. Giá trị mặc định của mọi tùy chọn đều là phiên bản của bài báo.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import NearestNeighbors

VALID_METRICS = ("euclidean", "cosine")
VALID_NN_METHODS = ("brute", "kd_tree", "ball_tree")
VALID_LINKAGES = ("centroid", "single")
VALID_ADJACENCY = ("eq1", "1nn")
VALID_STOP_RULES = ("paper", "code")


# ---------------------------------------------------------------------------
# 1. Láng giềng thứ nhất
# ---------------------------------------------------------------------------
def _as_float(X: np.ndarray) -> np.ndarray:
    """Đưa dữ liệu về mảng số thực 2 chiều, giữ float32 nếu đầu vào là float32."""
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError(f"X phải là ma trận 2 chiều, nhận được shape={X.shape}")
    if X.dtype not in (np.float32, np.float64):
        X = X.astype(np.float32)
    return X


def _first_neighbors_brute(
    X: np.ndarray, metric: str, chunk_size: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Tìm 1-NN chính xác bằng cách tính khoảng cách theo từng khối hàng.

    Mỗi lần chỉ giữ một khối ``chunk_size x N`` trong bộ nhớ, nên dùng được cho
    N = 70.000 trên máy 16 GB (ma trận đầy đủ sẽ cần khoảng 19,6 GB).
    Khi có nhiều láng giềng cùng khoảng cách, chọn chỉ số nhỏ nhất (np.argmin).
    """
    n = X.shape[0]
    kappa = np.empty(n, dtype=np.int64)
    dist = np.empty(n, dtype=np.float64)
    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        D = pairwise_distances(X[start:stop], X, metric=metric)
        rows = np.arange(stop - start)
        D[rows, np.arange(start, stop)] = np.inf  # loại chính điểm đó
        k = np.argmin(D, axis=1)
        kappa[start:stop] = k
        dist[start:stop] = D[rows, k]
    return kappa, dist


def _first_neighbors_tree(
    X: np.ndarray, metric: str, method: str
) -> Tuple[np.ndarray, np.ndarray]:
    """Tìm 1-NN bằng cây (k-d tree hoặc ball tree) của scikit-learn.

    Cây không hỗ trợ cosine, nên với cosine ta chuẩn hóa L2 rồi dùng Euclid:
    ||a - b||^2 = 2 - 2 cos(a, b), tức khoảng cách cosine = ||a - b||^2 / 2.
    Thứ tự láng giềng vì vậy giữ nguyên.
    """
    n = X.shape[0]
    Z = X
    if metric == "cosine":
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        Z = X / norms
    nn = NearestNeighbors(n_neighbors=min(3, n), algorithm=method, metric="euclidean")
    nn.fit(Z)
    d, idx = nn.kneighbors(Z)
    # Thường cột 0 là chính điểm i; nếu có điểm trùng thì có thể không phải.
    self_mask = idx == np.arange(n)[:, None]
    d = np.where(self_mask, np.inf, d)
    col = np.argmin(d, axis=1)
    kappa = idx[np.arange(n), col].astype(np.int64)
    dist = d[np.arange(n), col].astype(np.float64)
    if metric == "cosine":
        dist = dist**2 / 2.0
    return kappa, dist


def first_neighbors(
    X: np.ndarray,
    metric: str = "euclidean",
    method: str = "brute",
    chunk_size: int = 2048,
) -> Tuple[np.ndarray, np.ndarray]:
    """Tìm láng giềng thứ nhất kappa(i) = argmin_{j != i} dist(x_i, x_j).

    Parameters
    ----------
    X : ndarray (N, d)
        Dữ liệu, mỗi hàng một mẫu. Cần N >= 2.
    metric : {"euclidean", "cosine"}
        Hàm khoảng cách.
    method : {"brute", "kd_tree", "ball_tree"}
        "brute" tính chính xác theo khối (dùng cho Bảng 2 của bài);
        hai lựa chọn còn lại dùng cây của scikit-learn.
    chunk_size : int
        Số hàng mỗi khối khi method = "brute".

    Returns
    -------
    kappa : ndarray (N,) int64
        Chỉ số láng giềng thứ nhất của từng điểm.
    dist : ndarray (N,) float64
        Khoảng cách từ mỗi điểm tới láng giềng thứ nhất của nó.
    """
    if metric not in VALID_METRICS:
        raise ValueError(f"metric phải thuộc {VALID_METRICS}")
    if method not in VALID_NN_METHODS:
        raise ValueError(f"method phải thuộc {VALID_NN_METHODS}")
    X = _as_float(X)
    if X.shape[0] < 2:
        raise ValueError("Cần ít nhất 2 điểm để có láng giềng.")
    if method == "brute":
        return _first_neighbors_brute(X, metric, chunk_size)
    return _first_neighbors_tree(X, metric, method)


# ---------------------------------------------------------------------------
# 2. Phương trình (1)
# ---------------------------------------------------------------------------
def adjacency_matrix(kappa: np.ndarray, mode: str = "eq1") -> sp.csr_matrix:
    """Dựng ma trận kề A theo Phương trình (1) của bài báo.

        A(i, j) = 1  nếu  j = kappa(i)  hoặc  kappa(j) = i  hoặc  kappa(i) = kappa(j)

    Parameters
    ----------
    kappa : ndarray (N,)
        Chỉ số láng giềng thứ nhất. Giá trị -1 nghĩa là điểm i không có cạnh
        (chỉ xảy ra khi bật ngưỡng ``early_exit`` trong ``finch``).
    mode : {"eq1", "1nn"}
        "eq1": đủ cả ba điều kiện như bài báo.
        "1nn": chỉ hai điều kiện đầu, tức đồ thị 1-NN vô hướng. Theo Tính chất 1
        của nhóm, hai chế độ cho cùng thành phần liên thông.

    Returns
    -------
    A : scipy.sparse.csr_matrix (N, N), dtype int8
        Ma trận kề đối xứng, đường chéo bằng 0.
    """
    if mode not in VALID_ADJACENCY:
        raise ValueError(f"mode phải thuộc {VALID_ADJACENCY}")
    kappa = np.asarray(kappa, dtype=np.int64)
    n = kappa.shape[0]
    valid = kappa >= 0
    rows = np.arange(n)[valid]
    cols = kappa[valid]
    # S(i, kappa(i)) = 1: điều kiện 1. S + S^T thêm điều kiện 2 (đối xứng).
    S = sp.csr_matrix((np.ones(rows.shape[0], dtype=np.float32), (rows, cols)), shape=(n, n))
    A = S + S.T
    if mode == "eq1":
        # (S S^T)(i, j) = 1 khi và chỉ khi kappa(i) = kappa(j): điều kiện 3.
        A = A + S @ S.T
    A = A.tocsr()
    A.setdiag(0)
    A.eliminate_zeros()
    A.data[:] = 1
    return A.astype(np.int8)


def partition_from_neighbors(kappa: np.ndarray, mode: str = "eq1") -> Tuple[np.ndarray, int]:
    """Áp Phương trình (1) rồi lấy thành phần liên thông làm cụm.

    Returns
    -------
    labels : ndarray (N,) int64
        Nhãn cụm 0..C-1.
    n_clusters : int
        Số cụm C.
    """
    A = adjacency_matrix(kappa, mode=mode)
    n_clusters, labels = connected_components(A, directed=False)
    return labels.astype(np.int64), int(n_clusters)


# ---------------------------------------------------------------------------
# 3. Thuật toán 1
# ---------------------------------------------------------------------------
def cluster_centroids(X: np.ndarray, labels: np.ndarray, n_clusters: int) -> np.ndarray:
    """Tính tâm (trung bình) mỗi cụm trên dữ liệu gốc.

    Dùng một ma trận thưa U (C x N) với U(c, i) = 1 nếu i thuộc cụm c, nên
    M = U X / |c| chỉ tốn O(N d).

    Returns
    -------
    M : ndarray (C, d)
        Tâm cụm, cùng dtype với X.
    """
    n = X.shape[0]
    counts = np.bincount(labels, minlength=n_clusters).astype(np.float64)
    U = sp.csr_matrix((np.ones(n), (labels, np.arange(n))), shape=(n_clusters, n))
    M = (U @ X.astype(np.float64)) / counts[:, None]
    return M.astype(X.dtype)


def _single_linkage_neighbors(
    X: np.ndarray, labels: np.ndarray, n_clusters: int, metric: str, chunk_size: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Láng giềng thứ nhất giữa các CỤM theo single linkage (dùng cho ablation).

    Khoảng cách hai cụm = khoảng cách nhỏ nhất giữa hai điểm thuộc hai cụm.
    Với mỗi cụm, tìm cụm khác gần nhất theo nghĩa đó. Đây chính là một vòng
    của thuật toán Borůvka. Chi phí O(N^2 d) mỗi mức, chỉ dùng cho dữ liệu nhỏ.

    Returns
    -------
    kappa_c : ndarray (C,)  cụm láng giềng thứ nhất của mỗi cụm.
    dist_c  : ndarray (C,)  khoảng cách single linkage tương ứng.
    """
    n = X.shape[0]
    best_d = np.full(n_clusters, np.inf)
    best_k = np.full(n_clusters, -1, dtype=np.int64)
    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        D = pairwise_distances(X[start:stop], X, metric=metric)
        cl = labels[start:stop]
        D[cl[:, None] == labels[None, :]] = np.inf  # bỏ điểm cùng cụm
        j = np.argmin(D, axis=1)
        dj = D[np.arange(stop - start), j]
        # Với mỗi cụm xuất hiện trong khối, lấy điểm có dj nhỏ nhất.
        order = np.argsort(dj, kind="stable")
        _, first = np.unique(cl[order], return_index=True)
        idx = order[first]
        clusters = cl[idx]
        better = dj[idx] < best_d[clusters]
        best_d[clusters[better]] = dj[idx][better]
        best_k[clusters[better]] = labels[j[idx][better]]
    return best_k, best_d


@dataclass
class FinchResult:
    """Kết quả của Thuật toán 1.

    Attributes
    ----------
    partitions : list of ndarray (N,)
        Danh sách phân hoạch Gamma_1, ..., Gamma_L trên mẫu gốc, từ mịn tới thô.
    n_clusters : list of int
        C_1 > C_2 > ... > C_L.
    level_times : list of float
        Thời gian (giây) để tạo từng mức, kể cả bước tìm láng giềng.
    first_level_dist : ndarray (N,)
        Khoảng cách từ mỗi điểm tới láng giềng thứ nhất ở mức 1.
    stop_reason : str
        Lý do dừng vòng lặp.
    params : dict
        Tham số đã dùng, để ghi lại trên W&B.
    """

    partitions: List[np.ndarray] = field(default_factory=list)
    n_clusters: List[int] = field(default_factory=list)
    level_times: List[float] = field(default_factory=list)
    first_level_dist: Optional[np.ndarray] = None
    stop_reason: str = ""
    params: Dict[str, object] = field(default_factory=dict)

    @property
    def n_levels(self) -> int:
        """Số phân hoạch L."""
        return len(self.partitions)

    def labels(self, level: int = -1) -> np.ndarray:
        """Nhãn của phân hoạch ở mức ``level`` (chỉ số Python, mặc định mức cuối)."""
        return self.partitions[level]

    def as_matrix(self) -> np.ndarray:
        """Ma trận N x L, cột l là nhãn của Gamma_{l+1}."""
        return np.column_stack(self.partitions)


def finch(
    X: np.ndarray,
    metric: str = "euclidean",
    nn_method: str = "brute",
    linkage: str = "centroid",
    adjacency: str = "eq1",
    early_exit: bool = False,
    stop_rule: str = "paper",
    chunk_size: int = 2048,
    verbose: bool = False,
) -> FinchResult:
    """Thuật toán 1 của bài báo: tạo chuỗi phân hoạch từ mịn tới thô.

    Các bước:
      1. kappa <- first_neighbors(X); Gamma_1 <- Phương trình (1).
      2. Lặp khi còn >= 2 cụm: tính tâm M_l, tìm kappa trên M_l,
         áp Phương trình (1) để gộp cụm, ánh xạ nhãn về mẫu gốc.
      3. Dừng khi mức mới chỉ còn 1 cụm (mức đó không được giữ lại).

    Parameters
    ----------
    X : ndarray (N, d)
        Dữ liệu.
    metric : {"euclidean", "cosine"}
        Hàm khoảng cách. Bài không nói rõ; mã gốc mặc định cosine.
    nn_method : {"brute", "kd_tree", "ball_tree"}
        Cách tìm láng giềng thứ nhất (xem ``first_neighbors``).
    linkage : {"centroid", "single"}
        "centroid" như bài báo. "single" thay tâm bằng single linkage,
        biến FINCH thành thuật toán Borůvka (ablation).
    adjacency : {"eq1", "1nn"}
        Dùng đủ 3 điều kiện của Phương trình (1) hay chỉ đồ thị 1-NN.
    early_exit : bool
        False như bài báo. True mô phỏng ngưỡng ẩn trong mã gốc: từ mức 2,
        bỏ các cạnh láng giềng dài hơn khoảng cách 1-NN lớn nhất ở mức 1.
    stop_rule : {"paper", "code"}
        "paper": dừng khi mức mới chỉ còn 1 cụm (hoặc không gộp được gì).
        "code": như mã gốc, dừng thêm khi số cụm chỉ giảm <= 1.
    chunk_size : int
        Kích thước khối khi tính khoảng cách.
    verbose : bool
        In số cụm từng mức.

    Returns
    -------
    FinchResult
    """
    if linkage not in VALID_LINKAGES:
        raise ValueError(f"linkage phải thuộc {VALID_LINKAGES}")
    if stop_rule not in VALID_STOP_RULES:
        raise ValueError(f"stop_rule phải thuộc {VALID_STOP_RULES}")
    X = _as_float(X)
    result = FinchResult(
        params=dict(
            metric=metric, nn_method=nn_method, linkage=linkage, adjacency=adjacency,
            early_exit=early_exit, stop_rule=stop_rule, n_samples=X.shape[0], n_features=X.shape[1],
        )
    )

    # Mức 1: Phương trình (1) trên mẫu gốc.
    t0 = time.perf_counter()
    kappa, dist = first_neighbors(X, metric=metric, method=nn_method, chunk_size=chunk_size)
    labels, c = partition_from_neighbors(kappa, mode=adjacency)
    result.level_times.append(time.perf_counter() - t0)
    result.partitions.append(labels)
    result.n_clusters.append(c)
    result.first_level_dist = dist
    tau = float(dist.max()) if early_exit else np.inf
    if verbose:
        print(f"Mức 1: {c} cụm")

    # Các mức tiếp theo: Phương trình (1) trên tâm cụm (hoặc single linkage).
    result.stop_reason = "chỉ còn 1 cụm ở mức 1" if c < 2 else ""
    while c >= 2:
        t0 = time.perf_counter()
        if linkage == "centroid":
            M = cluster_centroids(X, labels, c)
            kappa_c, dist_c = first_neighbors(M, metric=metric, method=nn_method, chunk_size=chunk_size)
        else:
            kappa_c, dist_c = _single_linkage_neighbors(X, labels, c, metric, chunk_size)
        if early_exit:
            kappa_c = np.where(dist_c > tau, -1, kappa_c)
        u, c_new = partition_from_neighbors(kappa_c, mode=adjacency)
        elapsed = time.perf_counter() - t0

        if c_new == 1:
            result.stop_reason = "mức mới chỉ còn 1 cụm"
            break
        if c_new == c:
            result.stop_reason = "không còn cặp nào gộp được"
            break
        if stop_rule == "code" and c - c_new <= 1:
            result.stop_reason = "số cụm chỉ giảm 1 (quy tắc của mã gốc)"
            break

        labels = u[labels]  # ánh xạ nhãn cụm về mẫu gốc: Gamma_{l+1}
        c = c_new
        result.partitions.append(labels)
        result.n_clusters.append(c)
        result.level_times.append(elapsed)
        if verbose:
            print(f"Mức {len(result.partitions)}: {c} cụm")
    return result


# ---------------------------------------------------------------------------
# 4. Thuật toán 2
# ---------------------------------------------------------------------------
def required_clusters(
    X: np.ndarray,
    result: FinchResult,
    k: int,
    metric: str = "euclidean",
) -> Tuple[np.ndarray, int]:
    """Thuật toán 2: lấy phân hoạch có đúng ``k`` cụm.

    Nếu một mức đã có đúng k cụm thì trả về mức đó. Ngược lại, bắt đầu từ mức
    có ít cụm nhất mà vẫn >= k, rồi mỗi vòng giữ lại đúng một cạnh của
    Phương trình (1) có khoảng cách nhỏ nhất và gộp hai cụm đó. Cạnh ngắn nhất
    toàn cục luôn là một cặp láng giềng tương hỗ, nên điều này tương đương gộp
    cặp tâm gần nhất. Sau mỗi lần gộp chỉ cần tính lại khoảng cách từ tâm mới.

    Parameters
    ----------
    X : ndarray (N, d)
        Dữ liệu gốc đã dùng để chạy ``finch``.
    result : FinchResult
        Kết quả Thuật toán 1.
    k : int
        Số cụm mong muốn, 1 <= k <= C_1.
    metric : {"euclidean", "cosine"}
        Phải trùng với metric đã dùng.

    Returns
    -------
    labels : ndarray (N,)
        Nhãn 0..k-1.
    start_level : int
        Chỉ số (từ 0) của mức được dùng làm điểm xuất phát.
    """
    if k in result.n_clusters:
        level = result.n_clusters.index(k)
        return result.partitions[level].copy(), level
    if k > result.n_clusters[0]:
        raise ValueError(f"k={k} lớn hơn số cụm của mức 1 ({result.n_clusters[0]}): không thể tách thêm.")
    if k < 1:
        raise ValueError("k phải >= 1")

    X = _as_float(X)
    level = max(i for i, c in enumerate(result.n_clusters) if c >= k)
    labels = result.partitions[level].copy()
    c = result.n_clusters[level]

    counts = np.bincount(labels, minlength=c).astype(np.float64)
    M = cluster_centroids(X, labels, c).astype(np.float64)
    D = pairwise_distances(M, metric=metric)
    np.fill_diagonal(D, np.inf)
    active = np.ones(c, dtype=bool)

    for _ in range(c - k):
        a, b = np.unravel_index(np.argmin(D), D.shape)
        a, b = (a, b) if a < b else (b, a)
        # Gộp b vào a, cập nhật tâm của a theo trung bình có trọng số.
        M[a] = (counts[a] * M[a] + counts[b] * M[b]) / (counts[a] + counts[b])
        counts[a] += counts[b]
        labels[labels == b] = a
        active[b] = False
        D[b, :] = np.inf
        D[:, b] = np.inf
        new_row = pairwise_distances(M[a : a + 1], M, metric=metric).ravel()
        new_row[~active] = np.inf
        new_row[a] = np.inf
        D[a, :] = new_row
        D[:, a] = new_row

    _, labels = np.unique(labels, return_inverse=True)
    return labels.astype(np.int64), level
