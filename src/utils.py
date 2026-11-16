"""Tiện ích chung: cố định seed, đo thời gian, chọn phân hoạch, bảng theo mức."""

from __future__ import annotations

import os
import random
import time
from contextlib import contextmanager
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

from .metrics import evaluate, silhouette
from .model import FinchResult, required_clusters


def set_seed(seed: int = 0) -> None:
    """Cố định seed cho random, numpy và torch (nếu đã cài) để tái lập kết quả."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


@contextmanager
def timer() -> Iterator[Dict[str, float]]:
    """Đo thời gian chạy một khối lệnh.

    Ví dụ::

        with timer() as t:
            result = finch(X)
        print(t["seconds"])
    """
    box: Dict[str, float] = {}
    start = time.perf_counter()
    try:
        yield box
    finally:
        box["seconds"] = time.perf_counter() - start


def partition_at_k(
    X: np.ndarray, result: FinchResult, k: int, metric: str = "euclidean"
) -> Tuple[np.ndarray, str]:
    """Giao thức (a): phân hoạch có đúng k cụm, dùng để so với Bảng 2 của bài.

    Nếu một mức có sẵn đúng k cụm thì lấy mức đó; nếu không, chạy Thuật toán 2
    từ mức gần nhất có nhiều cụm hơn (cách tác giả làm với Gestalt và BFs05).

    Returns
    -------
    labels : ndarray (N,)
    how : str
        Mô tả cách lấy, để ghi vào bảng kết quả.
    """
    labels, level = required_clusters(X, result, k, metric=metric)
    if result.n_clusters[level] == k:
        how = f"mức {level + 1} có sẵn {k} cụm"
    else:
        how = f"Thuật toán 2 từ mức {level + 1} ({result.n_clusters[level]} cụm)"
    return labels, how


def partition_by_silhouette(
    X: np.ndarray,
    result: FinchResult,
    metric: str = "euclidean",
    sample_size: Optional[int] = 10000,
    random_state: int = 0,
) -> Tuple[int, List[float]]:
    """Giao thức (b): chọn mức có Silhouette cao nhất, không dùng nhãn.

    Returns
    -------
    best_level : int
        Chỉ số (từ 0) của mức được chọn.
    scores : list of float
        Silhouette của từng mức (NaN nếu không xác định).
    """
    scores = [
        silhouette(X, p, metric=metric, sample_size=sample_size, random_state=random_state)
        for p in result.partitions
    ]
    arr = np.array(scores, dtype=float)
    if np.all(np.isnan(arr)):
        return len(scores) - 1, scores
    return int(np.nanargmax(arr)), scores


def level_table(result: FinchResult, y_true: Optional[np.ndarray] = None) -> List[Dict[str, float]]:
    """Bảng từng mức (số cụm, ACC, NMI, thời gian), giống Bảng 2 của supplementary.

    Returns
    -------
    list of dict, mỗi dict một mức.
    """
    rows = []
    for i, (labels, c, t) in enumerate(zip(result.partitions, result.n_clusters, result.level_times)):
        row: Dict[str, float] = {"level": i + 1, "n_clusters": c, "seconds": t}
        if y_true is not None:
            scores = evaluate(labels, y_true)
            row.update({"ACC": scores["ACC"], "NMI": scores["NMI"], "ARI": scores["ARI"]})
        rows.append(row)
    return rows


def relative_deviation(ours: float, paper: float) -> float:
    """Độ lệch tương đối (%) giữa số của nhóm và số trong bài: (ours - paper) / paper * 100."""
    if paper == 0:
        return float("nan")
    return (ours - paper) / paper * 100.0
