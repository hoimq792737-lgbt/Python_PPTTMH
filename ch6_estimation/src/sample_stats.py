"""Bài 6.1: Các đặc trưng mẫu từ dữ liệu thô, bảng tần số/bảng khoảng & Mô phỏng độ chệch S^2."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def raw_sample_stats(
    data: ArrayLike,
    event_mask: ArrayLike | None = None,
) -> dict[str, float | int]:
    """Tính trung bình mẫu X_bar, phương sai mẫu chệch S^2, phương sai hiệu chỉnh S'^2 và tần suất mẫu."""
    x = np.asarray(data, dtype=float)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("data phải là mảng 1 chiều khác rỗng.")
    if not np.all(np.isfinite(x)):
        raise ValueError("data không được chứa NaN hoặc Inf.")

    n = int(x.size)
    mean_val = float(np.sum(x) / n)
    ss = float(np.sum((x - mean_val) ** 2))
    s2_biased = ss / n
    s2_unbiased = ss / (n - 1) if n >= 2 else float("nan")

    if event_mask is not None:
        mask = np.asarray(event_mask, dtype=bool)
        if mask.shape != x.shape:
            raise ValueError("event_mask phải có cùng kích thước với data.")
        sample_prop = float(np.sum(mask) / n)
    else:
        # Nếu dữ liệu nhị phân {0, 1} thì tần suất mẫu trùng với X_bar, ngược lại tính tỷ lệ > mean
        if np.all((x == 0.0) | (x == 1.0)):
            sample_prop = mean_val
        else:
            sample_prop = float(np.sum(x > mean_val) / n)

    return {
        "n": n,
        "mean": mean_val,
        "s2_biased": s2_biased,
        "s2_unbiased": s2_unbiased,
        "std_biased": float(np.sqrt(s2_biased)),
        "std_unbiased": float(np.sqrt(s2_unbiased)) if n >= 2 else float("nan"),
        "sample_proportion": sample_prop,
    }


def frequency_table_stats(values: ArrayLike, counts: ArrayLike) -> dict[str, float | int]:
    """Tính các đặc trưng mẫu từ bảng tần số rời rạc (x_k, n_k)."""
    v = np.asarray(values, dtype=float)
    c = np.asarray(counts, dtype=float)
    if v.ndim != 1 or c.ndim != 1 or v.size == 0 or v.size != c.size:
        raise ValueError("values và counts phải là mảng 1 chiều cùng kích thước khác rỗng.")
    if np.any(c < 0.0) or np.any(c != np.floor(c)):
        raise ValueError("Tần số counts phải là các số nguyên không âm.")

    n = int(np.sum(c))
    if n < 1:
        raise ValueError("Tổng tần số n phải >= 1.")

    mean_val = float(np.dot(v, c) / n)
    ss = float(np.dot((v - mean_val) ** 2, c))
    s2_biased = ss / n
    s2_unbiased = ss / (n - 1) if n >= 2 else float("nan")

    return {
        "n": n,
        "mean": mean_val,
        "s2_biased": s2_biased,
        "s2_unbiased": s2_unbiased,
        "frequencies": c / n,
    }


def build_interval_table(data: ArrayLike, n_bins: int = 8) -> dict[str, np.ndarray]:
    """Lập bảng phân tổ theo khoảng đều nhau từ dữ liệu thô kèm điểm giữa đại diện c_k."""
    x = np.asarray(data, dtype=float)
    if x.ndim != 1 or x.size == 0 or n_bins < 1:
        raise ValueError("data phải 1D khác rỗng và n_bins >= 1.")

    counts, bin_edges = np.histogram(x, bins=n_bins)
    lower = bin_edges[:-1]
    upper = bin_edges[1:]
    midpoints = 0.5 * (lower + upper)
    return {
        "lower_bounds": lower,
        "upper_bounds": upper,
        "midpoints": midpoints,
        "counts": counts,
    }


def interval_table_stats(
    lower_bounds: ArrayLike,
    upper_bounds: ArrayLike,
    counts: ArrayLike,
) -> dict[str, float | int | np.ndarray]:
    """Tính đặc trưng mẫu xấp xỉ từ bảng phân tổ theo khoảng ([a_k, b_k), n_k) qua giá trị đại diện."""
    lo = np.asarray(lower_bounds, dtype=float)
    hi = np.asarray(upper_bounds, dtype=float)
    c = np.asarray(counts, dtype=float)

    if lo.ndim != 1 or lo.shape != hi.shape or lo.shape != c.shape or lo.size == 0:
        raise ValueError("lower_bounds, upper_bounds, counts phải cùng kích thước 1D khác rỗng.")
    if np.any(hi <= lo):
        raise ValueError("Mọi khoảng phải thỏa mãn lower < upper.")

    midpoints = 0.5 * (lo + hi)
    res = frequency_table_stats(midpoints, c)
    res["midpoints"] = midpoints
    return res


def multivariate_sample_stats(X: ArrayLike) -> dict[str, np.ndarray]:
    """Với vector mẫu X kích thước (n, d), tính vector trung bình X_bar và ma trận hiệp phương sai mẫu."""
    mat = np.asarray(X, dtype=float)
    if mat.ndim != 2 or mat.shape[0] < 2:
        raise ValueError("X phải là ma trận 2D có ít nhất n >= 2 quan sát.")

    n = mat.shape[0]
    mean_vec = np.sum(mat, axis=0) / float(n)
    centered = mat - mean_vec[None, :]
    cov_biased = (centered.T @ centered) / float(n)
    cov_unbiased = (centered.T @ centered) / float(n - 1)

    return {
        "mean_vector": mean_vec,
        "cov_biased": cov_biased,
        "cov_unbiased": cov_unbiased,
    }


def simulate_variance_bias(
    sample_size_n: int = 5,
    true_mu: float = 2.0,
    true_sigma2: float = 10.0,
    n_simulations: int = 30_000,
    seed: int = 42,
) -> dict[str, float]:
    """Mô phỏng để chứng minh E[S^2] = (n - 1)/n * sigma^2 (chệch) còn E[S'^2] = sigma^2 (không chệch)."""
    if sample_size_n < 2 or true_sigma2 <= 0.0 or n_simulations < 100:
        raise ValueError("Yêu cầu sample_size_n >= 2, true_sigma2 > 0, n_simulations >= 100.")

    rng = np.random.default_rng(seed)
    samples = rng.normal(loc=true_mu, scale=np.sqrt(true_sigma2), size=(n_simulations, sample_size_n))
    means = np.mean(samples, axis=1, keepdims=True)
    ss = np.sum((samples - means) ** 2, axis=1)

    s2_vals = ss / float(sample_size_n)
    s2_prime_vals = ss / float(sample_size_n - 1)

    theo_s2 = ((sample_size_n - 1.0) / sample_size_n) * true_sigma2
    return {
        "sample_size_n": float(sample_size_n),
        "true_sigma2": float(true_sigma2),
        "theoretical_E_S2": float(theo_s2),
        "empirical_E_S2": float(np.mean(s2_vals)),
        "theoretical_E_S2_unbiased": float(true_sigma2),
        "empirical_E_S2_unbiased": float(np.mean(s2_prime_vals)),
    }
