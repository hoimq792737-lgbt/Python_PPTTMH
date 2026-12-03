"""Bài 4.5: Bất đẳng thức Markov, Chebyshev, Luật số lớn (LLN) và Xấp xỉ chuẩn (CLT)."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from .distributions import normal_pdf, sample_exponential_inverse


def markov_bound_comparison(
    samples: ArrayLike,
    thresholds: ArrayLike,
    theoretical_mean: float | None = None,
) -> dict[str, np.ndarray]:
    """Đối chiếu xác suất thực nghiệm P(X >= a) với cận Markov E[X] / a cho X >= 0, a > 0."""
    x = np.asarray(samples, dtype=float)
    a_arr = np.asarray(thresholds, dtype=float)

    if x.ndim != 1 or x.size == 0:
        raise ValueError("samples phải là mảng 1 chiều khác rỗng.")
    if np.any(x < -1e-15):
        raise ValueError("Bất đẳng thức Markov chỉ áp dụng cho đại lượng ngẫu nhiên không âm (X >= 0).")
    if np.any(a_arr <= 0.0):
        raise ValueError("Ngưỡng a trong bất đẳng thức Markov phải > 0.")

    mean_val = float(np.mean(x)) if theoretical_mean is None else float(theoretical_mean)
    empirical_probs = np.array([np.mean(x >= a) for a in a_arr], dtype=float)
    raw_bounds = mean_val / a_arr
    clipped_bounds = np.minimum(1.0, raw_bounds)

    return {
        "thresholds": a_arr,
        "empirical_prob": empirical_probs,
        "markov_bound": raw_bounds,
        "clipped_markov_bound": clipped_bounds,
        "bound_holds": empirical_probs <= raw_bounds + 1e-9,
    }


def chebyshev_bound_comparison(
    samples: ArrayLike,
    epsilons: ArrayLike,
    theoretical_mean: float | None = None,
    theoretical_var: float | None = None,
) -> dict[str, np.ndarray]:
    """Đối chiếu P(|X - mu| >= eps) với cận Chebyshev sigma^2 / eps^2 cho eps > 0."""
    x = np.asarray(samples, dtype=float)
    eps_arr = np.asarray(epsilons, dtype=float)

    if x.ndim != 1 or x.size == 0:
        raise ValueError("samples phải là mảng 1 chiều khác rỗng.")
    if np.any(eps_arr <= 0.0):
        raise ValueError("Ngưỡng epsilon trong bất đẳng thức Chebyshev phải > 0.")

    mu = float(np.mean(x)) if theoretical_mean is None else float(theoretical_mean)
    var = float(np.var(x, ddof=0)) if theoretical_var is None else float(theoretical_var)

    empirical_probs = np.array([np.mean(np.abs(x - mu) >= eps) for eps in eps_arr], dtype=float)
    raw_bounds = var / (eps_arr**2)
    clipped_bounds = np.minimum(1.0, raw_bounds)

    return {
        "epsilons": eps_arr,
        "empirical_prob": empirical_probs,
        "chebyshev_bound": raw_bounds,
        "clipped_chebyshev_bound": clipped_bounds,
        "bound_holds": empirical_probs <= raw_bounds + 5e-3,  # Cho phép dao động lấy mẫu nhỏ nếu dùng mu/var lý thuyết
    }


def simulate_lln(
    n_max: int = 20_000,
    lam: float = 0.5,
    n_paths: int = 5,
    seed: int = 42,
) -> dict[str, float | np.ndarray]:
    """Mô phỏng Luật số lớn (LLN) trên phân phối Exponential(lam) có kỳ vọng lý thuyết mu = 1/lam."""
    if n_max <= 0 or n_paths <= 0:
        raise ValueError("n_max và n_paths phải > 0.")
    rng = np.random.default_rng(seed)

    paths = np.empty((n_paths, n_max), dtype=float)
    indices = np.arange(1, n_max + 1, dtype=float)
    for idx in range(n_paths):
        sub_seed = int(rng.integers(0, 2**31 - 1))
        samples = sample_exponential_inverse(n_max, lam=lam, seed=sub_seed)
        paths[idx] = np.cumsum(samples) / indices

    true_mean = 1.0 / float(lam)
    return {
        "n_grid": indices,
        "running_means": paths,
        "true_mean": true_mean,
        "final_abs_errors": np.abs(paths[:, -1] - true_mean),
    }


def simulate_clt_normal_approx(
    sample_size_n: int = 50,
    n_replications: int = 20_000,
    lam: float = 0.5,
    seed: int = 42,
) -> dict[str, float | np.ndarray]:
    """Mô phỏng Xấp xỉ chuẩn (CLT) của trung bình mẫu X_bar ~ N(mu, sigma^2 / n).

    Dùng bộ sinh mẫu biến đổi ngược Exponential(lam) rất lệch phải ở n=1 để thấy rõ
    trung bình mẫu hội tụ về đường cong hình chuông N(1/lam, 1/(n * lam^2)).
    """
    if sample_size_n <= 0 or n_replications <= 0:
        raise ValueError("sample_size_n và n_replications phải > 0.")

    raw = sample_exponential_inverse(sample_size_n * n_replications, lam=lam, seed=seed)
    matrix = raw.reshape(n_replications, sample_size_n)
    sample_means = np.mean(matrix, axis=1)

    theo_mu = 1.0 / float(lam)
    theo_var = 1.0 / (float(lam) ** 2 * sample_size_n)
    theo_std = float(np.sqrt(theo_var))

    x_grid = np.linspace(
        theo_mu - 4.0 * theo_std,
        theo_mu + 4.0 * theo_std,
        300,
    )
    normal_curve = np.asarray(normal_pdf(x_grid, mu=theo_mu, sigma=theo_std), dtype=float)

    return {
        "sample_means": sample_means,
        "theoretical_mean": theo_mu,
        "theoretical_var": theo_var,
        "theoretical_std": theo_std,
        "empirical_mean": float(np.mean(sample_means)),
        "empirical_var": float(np.var(sample_means, ddof=1)),
        "x_grid": x_grid,
        "normal_pdf_grid": normal_curve,
    }
