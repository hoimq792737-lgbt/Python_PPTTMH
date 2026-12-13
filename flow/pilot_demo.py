"""Pilot demo (Phần A – A7): Trung bình/Phương sai Welford & Nhân ma trận từ đầu."""

from __future__ import annotations

import numpy as np


def mean_variance_naive_two_sum(x: np.ndarray, ddof: int = 1) -> tuple[float, float]:
    """
    Công thức 1-pass ngây thơ: Var(x) = (sum(x^2) - n * mean^2) / (n - ddof).
    CHÚ Ý: Dễ bị triệt tiêu chữ số có nghĩa (catastrophic cancellation) khi dữ liệu có độ lệch lớn.
    Chỉ giữ lại để minh chứng lỗi số học trong bài Pilot A7.
    """
    arr = np.asarray(x, dtype=float).ravel()
    n = arr.size
    if n <= ddof:
        raise ValueError(f"Cần ít nhất {ddof + 1} phần tử, nhận được n = {n}.")
    mean = float(np.sum(arr) / n)
    sum_sq = float(np.sum(arr * arr))
    var = (sum_sq - n * mean * mean) / (n - ddof)
    return mean, float(var)


def mean_variance_welford(x: np.ndarray, ddof: int = 1) -> tuple[float, float]:
    """
    Thuật toán Welford (1-pass ổn định số học) tính trung bình và phương sai mẫu.

    Công thức cập nhật với phần tử thứ k (k = 1..n):
        delta  = x_k - mean_{k-1}
        mean_k = mean_{k-1} + delta / k
        M2_k   = M2_{k-1} + delta * (x_k - mean_k)
        var    = M2_n / (n - ddof)

    Độ phức tạp: O(n) thời gian, O(1) bộ nhớ phụ.
    """
    arr = np.asarray(x, dtype=float).ravel()
    n = arr.size
    if n == 0 or n <= ddof:
        raise ValueError(f"Cần số phần tử n > ddof (nhận n={n}, ddof={ddof}).")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Dữ liệu đầu vào chứa NaN hoặc Inf.")

    mean = 0.0
    m2 = 0.0
    for k, val in enumerate(arr, start=1):
        delta = float(val) - mean
        mean += delta / k
        delta2 = float(val) - mean
        m2 += delta * delta2

    return float(mean), float(m2 / (n - ddof))


def matmul_pilot(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Nhân hai ma trận A (m x p) và B (p x n) từ đầu theo công thức c_ij = sum_k a_ik * b_kj.
    Không dùng @, np.dot hay np.matmul. Độ phức tạp: O(m * p * n).
    """
    A_arr = np.asarray(A, dtype=float)
    B_arr = np.asarray(B, dtype=float)
    if A_arr.ndim != 2 or B_arr.ndim != 2:
        raise ValueError("Cả A và B phải là ma trận 2 chiều.")
    if A_arr.shape[1] != B_arr.shape[0]:
        raise ValueError(
            f"Kích thước không tương thích để nhân: {A_arr.shape} và {B_arr.shape}."
        )

    m, p = A_arr.shape
    n = B_arr.shape[1]
    C = np.zeros((m, n), dtype=float)
    for i in range(m):
        for k in range(p):
            aik = A_arr[i, k]
            for j in range(n):
                C[i, j] += aik * B_arr[k, j]
    return C
