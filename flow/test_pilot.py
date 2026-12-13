"""Kiểm thử độc lập cho bài Pilot A7 (flow/pilot_demo.py)."""

from __future__ import annotations

import numpy as np
import pytest

from flow.pilot_demo import (
    matmul_pilot,
    mean_variance_naive_two_sum,
    mean_variance_welford,
)


def test_pilot_welford_matches_hand_and_numpy():
    # Đáp án tính tay: x = [2, 4, 4, 4, 5, 5, 7, 9] -> mean = 5.0, var(ddof=0) = 4.0, var(ddof=1) = 32/7
    x = np.array([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0])
    m0, v0 = mean_variance_welford(x, ddof=0)
    m1, v1 = mean_variance_welford(x, ddof=1)
    assert np.isclose(m0, 5.0, atol=1e-12)
    assert np.isclose(v0, 4.0, atol=1e-12)
    assert np.isclose(m1, np.mean(x), atol=1e-12)
    assert np.isclose(v1, 32.0 / 7.0, atol=1e-12)
    assert np.isclose(v1, np.var(x, ddof=1), atol=1e-12)


def test_pilot_welford_beats_naive_on_shifted_data():
    # Trường hợp biên gây catastrophic cancellation cho công thức (sum(x^2) - n*mean^2)/(n-1)
    x_shifted = 1e9 + np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=float)
    _, var_naive = mean_variance_naive_two_sum(x_shifted, ddof=1)
    _, var_welford = mean_variance_welford(x_shifted, ddof=1)

    # Đáp án đúng của [1, 2, 3, 4, 5] là 2.5 (bất biến theo phép tịnh tiến hằng số)
    assert np.isclose(var_welford, 2.5, atol=1e-10)
    assert abs(var_naive - 2.5) > 1.0  # Công thức ngây thơ sai lệch cực lớn


def test_pilot_welford_edge_cases():
    with pytest.raises(ValueError):
        mean_variance_welford(np.array([42.0]), ddof=1)
    with pytest.raises(ValueError):
        mean_variance_welford(np.array([1.0, np.nan, 3.0]), ddof=1)
    m, v = mean_variance_welford(np.array([42.0]), ddof=0)
    assert m == 42.0 and v == 0.0


def test_pilot_matmul_vs_numpy_and_edges():
    A = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    B = np.array([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]])
    expected = np.array([[58.0, 64.0], [139.0, 154.0]])
    C = matmul_pilot(A, B)
    assert np.allclose(C, expected, atol=1e-12)
    assert np.allclose(C, A @ B, atol=1e-12)

    with pytest.raises(ValueError):
        matmul_pilot(np.ones((2, 3)), np.ones((2, 2)))
