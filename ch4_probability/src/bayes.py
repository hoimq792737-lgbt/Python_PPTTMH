"""Bài 4.2: Công thức xác suất đầy đủ, công thức Bayes và đối chiếu Monte Carlo."""

from __future__ import annotations

from typing import Sequence
import numpy as np
from numpy.typing import ArrayLike


def _validate_bayes_inputs(priors: ArrayLike, likelihoods: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Kiểm tra tính hợp lệ của vector tiên nghiệm P(A_i) và hợp lý P(B | A_i)."""
    p = np.asarray(priors, dtype=float)
    lik = np.asarray(likelihoods, dtype=float)

    if p.ndim != 1 or lik.ndim != 1:
        raise ValueError("priors và likelihoods phải là mảng 1 chiều.")
    if p.size == 0 or p.size != lik.size:
        raise ValueError("priors và likelihoods phải khác rỗng và có cùng kích thước.")
    if np.any(np.isnan(p)) or np.any(np.isnan(lik)):
        raise ValueError("priors và likelihoods không được chứa NaN.")
    if np.any(p < 0.0):
        raise ValueError("Xác suất tiên nghiệm P(A_i) không được âm.")
    if abs(float(np.sum(p)) - 1.0) > 1e-8:
        raise ValueError(f"Tổng xác suất tiên nghiệm phải bằng 1, nhận được {np.sum(p):.10f}.")
    if np.any((lik < 0.0) | (lik > 1.0)):
        raise ValueError("Xác suất có điều kiện P(B | A_i) phải thuộc đoạn [0, 1].")

    return p, lik


def total_probability(priors: ArrayLike, likelihoods: ArrayLike) -> float:
    """Tính xác suất đầy đủ P(B) = sum_{i=1}^m P(A_i) * P(B | A_i)."""
    p, lik = _validate_bayes_inputs(priors, likelihoods)
    return float(np.dot(p, lik))


def bayes_posterior(priors: ArrayLike, likelihoods: ArrayLike) -> np.ndarray:
    """Tính vector xác suất hậu nghiệm P(A_k | B) = P(A_k) * P(B | A_k) / P(B)."""
    p, lik = _validate_bayes_inputs(priors, likelihoods)
    joint = p * lik
    p_b = float(np.sum(joint))
    if p_b <= 0.0:
        raise ValueError("P(B) = 0: biến cố B không thể xảy ra, xác suất hậu nghiệm không xác định.")
    return joint / p_b


def simulate_bayes_monte_carlo(
    priors: ArrayLike,
    likelihoods: ArrayLike,
    n_samples: int = 100_000,
    seed: int = 42,
) -> dict[str, float | np.ndarray]:
    """Mô phỏng Monte Carlo cho công thức xác suất đầy đủ và công thức Bayes.

    Quy trình sinh mẫu:
    1. Sinh U_1 ~ Uniform(0, 1), dùng biến đổi ngược trên CDF của priors để chọn nhánh A_i.
    2. Sinh U_2 ~ Uniform(0, 1), biến cố B xảy ra nếu U_2 < P(B | A_i).
    3. Ước lượng P(B) bằng tỷ lệ mẫu có B xảy ra; ước lượng P(A_k | B) bằng tần suất của A_k
       trong tập con các mẫu có B xảy ra.
    """
    if n_samples <= 0:
        raise ValueError("n_samples phải > 0.")

    p, lik = _validate_bayes_inputs(priors, likelihoods)
    exact_p_b = total_probability(p, lik)
    exact_post = bayes_posterior(p, lik)

    rng = np.random.default_rng(seed)
    u_a = rng.random(n_samples)
    cdf_priors = np.cumsum(p)
    cdf_priors[-1] = 1.0  # Đảm bảo biên phải bằng đúng 1.0
    sampled_a = np.searchsorted(cdf_priors, u_a, side="right")

    u_b = rng.random(n_samples)
    event_b = u_b < lik[sampled_a]

    count_b = int(np.sum(event_b))
    if count_b == 0:
        raise RuntimeError("Không có mẫu nào xảy ra biến cố B; hãy tăng n_samples.")

    mc_p_b = count_b / n_samples
    a_given_b = sampled_a[event_b]
    counts_post = np.bincount(a_given_b, minlength=p.size)
    mc_post = counts_post / count_b

    return {
        "exact_p_b": exact_p_b,
        "mc_p_b": mc_p_b,
        "abs_err_p_b": abs(mc_p_b - exact_p_b),
        "exact_posterior": exact_post,
        "mc_posterior": mc_post,
        "max_abs_err_posterior": float(np.max(np.abs(mc_post - exact_post))),
        "count_b": count_b,
    }


def bayes_convergence_study(
    priors: ArrayLike,
    likelihoods: ArrayLike,
    sample_sizes: Sequence[int] = (500, 2_000, 10_000, 50_000, 200_000),
    n_trials: int = 20,
    seed: int = 123,
) -> dict[str, np.ndarray]:
    """Khảo sát sự hội tụ sai số Monte Carlo theo quy luật 1 / sqrt(N)."""
    p, lik = _validate_bayes_inputs(priors, likelihoods)
    exact_post = bayes_posterior(p, lik)
    rng = np.random.default_rng(seed)

    mean_errors = []
    for n in sample_sizes:
        trial_errs = []
        for _ in range(n_trials):
            sub_seed = int(rng.integers(0, 2**31 - 1))
            res = simulate_bayes_monte_carlo(p, lik, n_samples=int(n), seed=sub_seed)
            trial_errs.append(float(np.linalg.norm(res["mc_posterior"] - exact_post, ord=np.inf)))
        mean_errors.append(float(np.mean(trial_errs)))

    sizes_arr = np.asarray(sample_sizes, dtype=float)
    return {
        "sample_sizes": sizes_arr,
        "mean_max_abs_error": np.asarray(mean_errors, dtype=float),
        "inv_sqrt_n": 1.0 / np.sqrt(sizes_arr),
    }
