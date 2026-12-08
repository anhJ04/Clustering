"""Đối chiếu với mã gốc của tác giả (gói ``finch-clust``).

Mã gốc CHỈ được dùng ở đây để kiểm tra kết quả, đúng quy định của đề.
Mã gốc dừng theo quy tắc riêng (số cụm giảm <= 1 thì dừng), nên ta so với
``stop_rule="code"``. Nếu chưa cài ``finch-clust``, các test này được bỏ qua.
"""

import numpy as np
import pytest
from sklearn.datasets import load_digits, load_iris, load_wine, make_blobs

from src.model import finch

ref = pytest.importorskip("finch")


def same_partition(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    pairs = set(zip(a.tolist(), b.tolist()))
    return len(pairs) == len(set(a.tolist())) == len(set(b.tolist()))


def datasets():
    yield "digits", load_digits(return_X_y=True)[0]
    yield "iris", load_iris(return_X_y=True)[0]
    yield "wine", load_wine(return_X_y=True)[0]
    yield "blobs", make_blobs(n_samples=3000, centers=12, n_features=20, random_state=0)[0]
    rng = np.random.default_rng(7)
    yield "aniso", rng.normal(size=(2000, 50)) @ rng.normal(size=(50, 50))


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
@pytest.mark.parametrize("name,X", list(datasets()))
def test_matches_reference(name, X, metric):
    """Bản của nhóm (theo bài báo) cho đúng từng phân hoạch như mã gốc."""
    X = np.asarray(X, dtype=np.float32)
    c_ref, n_ref, _ = ref.FINCH(X, distance=metric, ensure_early_exit=False, verbose=False)
    ours = finch(X, metric=metric, stop_rule="code")
    assert list(n_ref) == ours.n_clusters, (name, list(n_ref), ours.n_clusters)
    for level in range(len(n_ref)):
        assert same_partition(c_ref[:, level], ours.partitions[level])


@pytest.mark.parametrize("name,X", list(datasets()))
def test_reference_early_exit_is_a_no_op(name, X):
    """Phát hiện của nhóm: trong finch-clust 0.2.3, ``ensure_early_exit`` không đổi kết quả.

    Mã gốc gán 0 vào ma trận kề thưa, nhưng scipy.sparse.csgraph coi số 0 được
    lưu tường minh là một cạnh, nên không cạnh nào bị cắt thật. Bản
    ``early_exit=True`` của nhóm cài đặt đúng ý đồ (cắt cạnh thật).
    """
    X = np.asarray(X, dtype=np.float32)
    c_off, n_off, _ = ref.FINCH(X, distance="euclidean", ensure_early_exit=False, verbose=False)
    c_on, n_on, _ = ref.FINCH(X, distance="euclidean", ensure_early_exit=True, verbose=False)
    assert list(n_off) == list(n_on)
    assert np.array_equal(c_off, c_on)
