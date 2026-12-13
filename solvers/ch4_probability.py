"""Chương 4 – Tổ hợp và Xác suất (tổng hợp toàn bộ 8 module tự cài đặt).

Gom từ:
- ch4_probability/src/combinatorics.py
- ch4_probability/src/bayes.py
- ch4_probability/src/distributions.py
- ch4_probability/src/discrete_rv.py
- ch4_probability/src/inequalities_limit.py
- ch4_probability/src/bivariate_discrete.py
- ch4_probability/src/multivariate_normal.py
- ch4_probability/src/custom_problems.py
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Dict

import numpy as np
from numpy.typing import ArrayLike

__all__ = [
    "FORMULA_CATALOG_CH4",
    # 4.1 Tổ hợp
    "log_gamma",
    "log_factorial",
    "permutation",
    "arrangement",
    "combination",
    "binomial_prob",
    "hypergeometric_prob",
    # 4.2 Bayes & Monte Carlo
    "total_probability",
    "bayes_posterior",
    "simulate_bayes_monte_carlo",
    "bayes_convergence_study",
    # 4.3 Phân phối & Biến đổi ngược
    "erf_approx",
    "binomial_pmf",
    "binomial_cdf",
    "poisson_pmf",
    "poisson_cdf",
    "normal_pdf",
    "normal_cdf",
    "uniform_pdf",
    "uniform_cdf",
    "sample_uniform_inverse",
    "exponential_pdf",
    "exponential_cdf",
    "sample_exponential_inverse",
    # 4.4 Đại lượng ngẫu nhiên rời rạc
    "discrete_summary",
    "compare_equal_mean_risk",
    # 4.5 Bất đẳng thức & Định lý giới hạn
    "markov_bound_comparison",
    "chebyshev_bound_comparison",
    "simulate_lln",
    "simulate_clt_normal_approx",
    # 4.6 Vector 2D rời rạc & Danh mục
    "analyze_bivariate_discrete",
    "conditional_expectation_y_given_x",
    "optimize_portfolio_weight",
    # 4.7 Chuẩn nhiều chiều Cholesky
    "cholesky_decomposition",
    "sample_standard_normal_box_muller",
    "sample_multivariate_normal",
    "estimate_multivariate_normal",
    # 4.8 Bài tự đặt
    "sequential_medical_bayes",
    "CategoricalNaiveBayes",
    "get_weather_play_dataset",
]

FORMULA_CATALOG_CH4: Dict[str, Dict[str, str]] = {
    "CH4_F01_COMBINATORICS": {
        "name": "Hoán vị, Chỉnh hợp, Tổ hợp, Nhị thức & Siêu bội (log-space Lanczos)",
        "math": r"P_n = n!,\quad A_n^k = \frac{n!}{(n-k)!},\quad C_n^k = \binom{n}{k},\quad P(X=k)=\binom{n}{k}p^k(1-p)^{n-k}",
    },
    "CH4_F02_BAYES": {
        "name": "Công thức Xác suất đầy đủ, Công thức Bayes & Monte Carlo",
        "math": r"P(B)=\sum_i P(A_i)P(B\mid A_i),\qquad P(A_k\mid B)=\frac{P(A_k)P(B\mid A_k)}{P(B)}",
    },
    "CH4_F03_DISTRIBUTIONS": {
        "name": "5 phân phối (Binomial, Poisson, Normal, Uniform, Exp) & Inverse Transform",
        "math": r"X = F^{-1}(U),\quad \Phi(z)=\frac{1}{2}\big(1+\operatorname{erf}(z/\sqrt{2})\big)",
    },
    "CH4_F04_DISCRETE_RV": {
        "name": "Đặc trưng đại lượng rời rạc (EX, DX, ModX, MedX) & So sánh rủi ro",
        "math": r"E[X]=\sum x_i p_i,\quad D[X]=\sum (x_i - E[X])^2 p_i",
    },
    "CH4_F05_LIMIT_BOUNDS": {
        "name": "Bất đẳng thức Markov, Chebyshev, Luật số lớn (LLN) & Xấp xỉ chuẩn (CLT)",
        "math": r"P(X\ge a)\le \frac{E[X]}{a},\quad P(|X-\mu|\ge \varepsilon)\le \frac{\sigma^2}{\varepsilon^2},\quad \bar{X}_n \approx \mathcal{N}(\mu,\sigma^2/n)",
    },
    "CH4_F06_BIVARIATE": {
        "name": "Vector 2D rời rạc (Cov, Corr, E[Y|X]) & Cực tiểu hóa Var(sX+(1-s)Y)",
        "math": r"s^* = \frac{\operatorname{Var}(Y)-\operatorname{Cov}(X,Y)}{\operatorname{Var}(X)+\operatorname{Var}(Y)-2\operatorname{Cov}(X,Y)}",
    },
    "CH4_F07_MVN_CHOLESKY": {
        "name": "Sinh mẫu chuẩn nhiều chiều N(μ, Λ) bằng Cholesky & Box–Muller",
        "math": r"\Lambda = L L^T,\qquad X = \mu + L Z,\quad Z\sim \mathcal{N}(0, I)",
    },
    "CH4_F08_NAIVE_BAYES": {
        "name": "Chẩn đoán Bayes tuần tự & Categorical Naive Bayes (Laplace smoothing)",
        "math": r"\hat{P}(X_j=v\mid Y=c)=\frac{N_{c,j,v}+\alpha}{N_c+\alpha K_j}",
    },
}

# =====================================================================
# 4.1 Tổ hợp an toàn số học, Nhị thức & Siêu bội
# =====================================================================
_LANCZOS_G: float = 7.0
_LANCZOS_COEFFS: tuple[float, ...] = (
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
)


def _check_non_negative_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"Tham số '{name}' phải là số nguyên, nhận được {type(value).__name__}.")
    ival = int(value)
    if ival < 0:
        raise ValueError(f"Tham số '{name}' phải >= 0, nhận được {ival}.")
    return ival


def log_gamma(z: float) -> float:
    """Tính ln(Gamma(z)) cho z > 0 bằng xấp xỉ Lanczos tự cài (~1e-15)."""
    z_val = float(z)
    if z_val <= 0.0 or math.isnan(z_val):
        raise ValueError(f"log_gamma chỉ xác định cho z > 0, nhận được z = {z}.")
    if z_val < 0.5:
        return math.log(math.pi) - math.log(abs(math.sin(math.pi * z_val))) - log_gamma(1.0 - z_val)
    x = z_val - 1.0
    acc = _LANCZOS_COEFFS[0]
    for i in range(1, len(_LANCZOS_COEFFS)):
        acc += _LANCZOS_COEFFS[i] / (x + i)
    t = x + _LANCZOS_G + 0.5
    val = 0.5 * math.log(2.0 * math.pi) + (x + 0.5) * math.log(t) - t + math.log(acc)
    if abs(val) < 1e-15 and z_val in (1.0, 2.0):
        return 0.0
    return val


def log_factorial(n: int) -> float:
    n_int = _check_non_negative_int(n, "n")
    if n_int <= 1:
        return 0.0
    return log_gamma(n_int + 1.0)


def permutation(n: int, use_log: bool = False) -> int | float:
    n_int = _check_non_negative_int(n, "n")
    if use_log:
        return log_factorial(n_int)
    result = 1
    for i in range(2, n_int + 1):
        result *= i
    return result


def arrangement(n: int, k: int, use_log: bool = False) -> int | float:
    n_int = _check_non_negative_int(n, "n")
    k_int = _check_non_negative_int(k, "k")
    if k_int > n_int:
        return -math.inf if use_log else 0
    if k_int == 0:
        return 0.0 if use_log else 1
    if use_log:
        return log_factorial(n_int) - log_factorial(n_int - k_int)
    result = 1
    for i in range(k_int):
        result *= n_int - i
    return result


def combination(n: int, k: int, use_log: bool = False) -> int | float:
    n_int = _check_non_negative_int(n, "n")
    k_int = _check_non_negative_int(k, "k")
    if k_int > n_int:
        return -math.inf if use_log else 0
    if k_int == 0 or k_int == n_int:
        return 0.0 if use_log else 1
    if use_log:
        return log_factorial(n_int) - log_factorial(k_int) - log_factorial(n_int - k_int)
    m = min(k_int, n_int - k_int)
    result = 1
    for i in range(1, m + 1):
        result = (result * (n_int - m + i)) // i
    return result


def binomial_prob(k: int, n: int, p: float) -> float:
    n_int = _check_non_negative_int(n, "n")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise TypeError("k phải là số nguyên.")
    k_int = int(k)
    p_val = float(p)
    if not (0.0 <= p_val <= 1.0) or math.isnan(p_val):
        raise ValueError(f"Xác suất p phải thuộc [0, 1], nhận được p = {p}.")
    if k_int < 0 or k_int > n_int:
        return 0.0
    if p_val == 0.0:
        return 1.0 if k_int == 0 else 0.0
    if p_val == 1.0:
        return 1.0 if k_int == n_int else 0.0
    log_p = (
        float(combination(n_int, k_int, use_log=True))
        + k_int * math.log(p_val)
        + (n_int - k_int) * math.log(1.0 - p_val)
    )
    return math.exp(log_p)


def hypergeometric_prob(k: int, N: int, K: int, n: int) -> float:
    N_int = _check_non_negative_int(N, "N")
    K_int = _check_non_negative_int(K, "K")
    n_int = _check_non_negative_int(n, "n")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise TypeError("k phải là số nguyên.")
    k_int = int(k)
    if K_int > N_int:
        raise ValueError(f"K ({K_int}) không được vượt quá N ({N_int}).")
    if n_int > N_int:
        raise ValueError(f"Cỡ mẫu n ({n_int}) không được vượt quá N ({N_int}).")
    low = max(0, n_int - (N_int - K_int))
    high = min(n_int, K_int)
    if k_int < low or k_int > high:
        return 0.0
    log_prob = (
        float(combination(K_int, k_int, use_log=True))
        + float(combination(N_int - K_int, n_int - k_int, use_log=True))
        - float(combination(N_int, n_int, use_log=True))
    )
    return math.exp(log_prob)


# =====================================================================
# 4.2 Công thức xác suất đầy đủ, Bayes & Monte Carlo
# =====================================================================
def _validate_bayes_inputs(priors: ArrayLike, likelihoods: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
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
    p, lik = _validate_bayes_inputs(priors, likelihoods)
    return float(np.dot(p, lik))


def bayes_posterior(priors: ArrayLike, likelihoods: ArrayLike) -> np.ndarray:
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
    if n_samples <= 0:
        raise ValueError("n_samples phải > 0.")
    p, lik = _validate_bayes_inputs(priors, likelihoods)
    exact_p_b = total_probability(p, lik)
    exact_post = bayes_posterior(p, lik)
    rng = np.random.default_rng(seed)
    u_a = rng.random(n_samples)
    cdf_priors = np.cumsum(p)
    cdf_priors[-1] = 1.0
    sampled_a = np.searchsorted(cdf_priors, u_a, side="right")
    u_b = rng.random(n_samples)
    event_b = u_b < lik[sampled_a]
    count_b = int(np.sum(event_b))
    if count_b == 0:
        raise RuntimeError("Không có mẫu nào xảy ra biến cố B; hãy tăng n_samples.")
    mc_p_b = count_b / n_samples
    counts_post = np.bincount(sampled_a[event_b], minlength=p.size)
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


# =====================================================================
# 4.3 Năm phân phối xác suất & Biến đổi ngược
# =====================================================================
def _format_output(arr: np.ndarray, is_scalar: bool) -> float | np.ndarray:
    return float(arr.item()) if is_scalar else arr


def erf_approx(z: ArrayLike) -> float | np.ndarray:
    is_scalar = np.ndim(z) == 0
    z_arr = np.atleast_1d(np.asarray(z, dtype=float))
    abs_z = np.abs(z_arr)
    sign_z = np.where(z_arr >= 0.0, 1.0, -1.0)
    out = np.empty_like(z_arr)
    mask_small = abs_z <= 3.5
    if np.any(mask_small):
        zs = abs_z[mask_small]
        zs2 = zs * zs
        term = zs.copy()
        total = zs.copy()
        for m in range(1, 55):
            term = -term * zs2 / m
            total += term / (2 * m + 1)
        out[mask_small] = sign_z[mask_small] * (2.0 / math.sqrt(math.pi)) * total
    mask_large = ~mask_small
    if np.any(mask_large):
        zl = abs_z[mask_large]
        cf = np.zeros_like(zl)
        for k in range(40, 0, -1):
            cf = (0.5 * k) / (zl + cf)
        erfc_val = np.exp(-zl * zl) / (math.sqrt(math.pi) * (zl + cf))
        out[mask_large] = sign_z[mask_large] * (1.0 - erfc_val)
    return _format_output(out, is_scalar)


def binomial_pmf(k: ArrayLike, n: int, p: float) -> float | np.ndarray:
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 0:
        raise ValueError("n phải là số nguyên không âm.")
    if not (0.0 <= p <= 1.0):
        raise ValueError("p phải thuộc [0, 1].")
    is_scalar = np.ndim(k) == 0
    k_arr = np.atleast_1d(np.asarray(k, dtype=float))
    out = np.zeros_like(k_arr, dtype=float)
    for idx, val in np.ndenumerate(k_arr):
        if math.isfinite(val) and val == math.floor(val):
            out[idx] = binomial_prob(int(val), int(n), float(p))
    return _format_output(out, is_scalar)


def binomial_cdf(x: ArrayLike, n: int, p: float) -> float | np.ndarray:
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 0:
        raise ValueError("n phải là số nguyên không âm.")
    if not (0.0 <= p <= 1.0):
        raise ValueError("p phải thuộc [0, 1].")
    is_scalar = np.ndim(x) == 0
    x_arr = np.atleast_1d(np.asarray(x, dtype=float))
    all_pmf = np.array([binomial_prob(i, int(n), float(p)) for i in range(int(n) + 1)], dtype=float)
    cum_pmf = np.clip(np.cumsum(all_pmf), 0.0, 1.0)
    cum_pmf[-1] = 1.0
    out = np.zeros_like(x_arr, dtype=float)
    for idx, val in np.ndenumerate(x_arr):
        if val < 0.0:
            out[idx] = 0.0
        elif val >= n:
            out[idx] = 1.0
        else:
            out[idx] = cum_pmf[int(math.floor(val))]
    return _format_output(out, is_scalar)


def poisson_pmf(k: ArrayLike, lam: float) -> float | np.ndarray:
    lam_val = float(lam)
    if lam_val <= 0.0 or math.isnan(lam_val):
        raise ValueError(f"Tham số lam phải > 0, nhận được {lam}.")
    is_scalar = np.ndim(k) == 0
    k_arr = np.atleast_1d(np.asarray(k, dtype=float))
    out = np.zeros_like(k_arr, dtype=float)
    log_lam = math.log(lam_val)
    for idx, val in np.ndenumerate(k_arr):
        if math.isfinite(val) and val >= 0.0 and val == math.floor(val):
            k_int = int(val)
            out[idx] = math.exp(-lam_val + k_int * log_lam - log_factorial(k_int))
    return _format_output(out, is_scalar)


def poisson_cdf(x: ArrayLike, lam: float) -> float | np.ndarray:
    lam_val = float(lam)
    if lam_val <= 0.0 or math.isnan(lam_val):
        raise ValueError(f"Tham số lam phải > 0, nhận được {lam}.")
    is_scalar = np.ndim(x) == 0
    x_arr = np.atleast_1d(np.asarray(x, dtype=float))
    out = np.zeros_like(x_arr, dtype=float)
    finite_pos = x_arr[np.isfinite(x_arr) & (x_arr >= 0.0)]
    max_k = int(math.floor(float(np.max(finite_pos)))) if finite_pos.size > 0 else 0
    log_lam = math.log(lam_val)
    pmfs = np.array(
        [math.exp(-lam_val + i * log_lam - log_factorial(i)) for i in range(max_k + 1)],
        dtype=float,
    )
    cum_pmfs = np.clip(np.cumsum(pmfs), 0.0, 1.0)
    for idx, val in np.ndenumerate(x_arr):
        if val < 0.0:
            out[idx] = 0.0
        elif math.isinf(val) and val > 0:
            out[idx] = 1.0
        else:
            out[idx] = cum_pmfs[int(math.floor(val))]
    return _format_output(out, is_scalar)


def normal_pdf(x: ArrayLike, mu: float = 0.0, sigma: float = 1.0) -> float | np.ndarray:
    mu_val, sigma_val = float(mu), float(sigma)
    if sigma_val <= 0.0 or math.isnan(sigma_val):
        raise ValueError(f"Độ lệch chuẩn sigma phải > 0, nhận được {sigma}.")
    is_scalar = np.ndim(x) == 0
    x_arr = np.atleast_1d(np.asarray(x, dtype=float))
    z = (x_arr - mu_val) / sigma_val
    pdf = np.exp(-0.5 * z * z) / (sigma_val * math.sqrt(2.0 * math.pi))
    return _format_output(pdf, is_scalar)


def normal_cdf(x: ArrayLike, mu: float = 0.0, sigma: float = 1.0) -> float | np.ndarray:
    mu_val, sigma_val = float(mu), float(sigma)
    if sigma_val <= 0.0 or math.isnan(sigma_val):
        raise ValueError(f"Độ lệch chuẩn sigma phải > 0, nhận được {sigma}.")
    is_scalar = np.ndim(x) == 0
    x_arr = np.atleast_1d(np.asarray(x, dtype=float))
    scaled = (x_arr - mu_val) / (sigma_val * math.sqrt(2.0))
    cdf = 0.5 * (1.0 + np.asarray(erf_approx(scaled), dtype=float))
    return _format_output(np.clip(cdf, 0.0, 1.0), is_scalar)


def uniform_pdf(x: ArrayLike, a: float = 0.0, b: float = 1.0) -> float | np.ndarray:
    a_val, b_val = float(a), float(b)
    if not (a_val < b_val):
        raise ValueError(f"Yêu cầu a < b, nhận được a = {a}, b = {b}.")
    is_scalar = np.ndim(x) == 0
    x_arr = np.atleast_1d(np.asarray(x, dtype=float))
    pdf = np.where((x_arr >= a_val) & (x_arr <= b_val), 1.0 / (b_val - a_val), 0.0)
    return _format_output(pdf, is_scalar)


def uniform_cdf(x: ArrayLike, a: float = 0.0, b: float = 1.0) -> float | np.ndarray:
    a_val, b_val = float(a), float(b)
    if not (a_val < b_val):
        raise ValueError(f"Yêu cầu a < b, nhận được a = {a}, b = {b}.")
    is_scalar = np.ndim(x) == 0
    x_arr = np.atleast_1d(np.asarray(x, dtype=float))
    cdf = np.clip((x_arr - a_val) / (b_val - a_val), 0.0, 1.0)
    return _format_output(cdf, is_scalar)


def sample_uniform_inverse(size: int, a: float = 0.0, b: float = 1.0, seed: int | None = 42) -> np.ndarray:
    if size <= 0:
        raise ValueError("size phải > 0.")
    a_val, b_val = float(a), float(b)
    if not (a_val < b_val):
        raise ValueError("Yêu cầu a < b.")
    rng = np.random.default_rng(seed)
    return a_val + (b_val - a_val) * rng.random(size)


def exponential_pdf(x: ArrayLike, lam: float = 1.0) -> float | np.ndarray:
    lam_val = float(lam)
    if lam_val <= 0.0 or math.isnan(lam_val):
        raise ValueError(f"Tham số tốc độ lam phải > 0, nhận được {lam}.")
    is_scalar = np.ndim(x) == 0
    x_arr = np.atleast_1d(np.asarray(x, dtype=float))
    pdf = np.where(x_arr >= 0.0, lam_val * np.exp(-lam_val * np.maximum(x_arr, 0.0)), 0.0)
    return _format_output(pdf, is_scalar)


def exponential_cdf(x: ArrayLike, lam: float = 1.0) -> float | np.ndarray:
    lam_val = float(lam)
    if lam_val <= 0.0 or math.isnan(lam_val):
        raise ValueError(f"Tham số tốc độ lam phải > 0, nhận được {lam}.")
    is_scalar = np.ndim(x) == 0
    x_arr = np.atleast_1d(np.asarray(x, dtype=float))
    cdf = np.where(x_arr >= 0.0, 1.0 - np.exp(-lam_val * np.maximum(x_arr, 0.0)), 0.0)
    return _format_output(cdf, is_scalar)


def sample_exponential_inverse(size: int, lam: float = 1.0, seed: int | None = 42) -> np.ndarray:
    if size <= 0:
        raise ValueError("size phải > 0.")
    lam_val = float(lam)
    if lam_val <= 0.0 or math.isnan(lam_val):
        raise ValueError("lam phải > 0.")
    rng = np.random.default_rng(seed)
    return -np.log(1.0 - rng.random(size)) / lam_val


# =====================================================================
# 4.4 Đại lượng ngẫu nhiên rời rạc & So sánh rủi ro
# =====================================================================
def _validate_and_consolidate_discrete(
    x_values: ArrayLike, probabilities: ArrayLike, tol: float = 1e-8
) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x_values, dtype=float)
    p = np.asarray(probabilities, dtype=float)
    if x.ndim != 1 or p.ndim != 1 or x.size == 0 or x.size != p.size:
        raise ValueError("x_values và probabilities phải là mảng 1D cùng độ dài khác rỗng.")
    if np.any(~np.isfinite(x)) or np.any(~np.isfinite(p)):
        raise ValueError("x_values và probabilities phải hữu hạn.")
    if np.any(p < -1e-15):
        raise ValueError("Xác suất p_i không được âm.")
    p = np.maximum(p, 0.0)
    if abs(float(np.sum(p)) - 1.0) > tol:
        raise ValueError(f"Tổng xác suất phải bằng 1, nhận được {np.sum(p):.10f}.")
    unique_x, inverse_idx = np.unique(x, return_inverse=True)
    consolidated_p = np.zeros_like(unique_x, dtype=float)
    np.add.at(consolidated_p, inverse_idx, p)
    consolidated_p /= np.sum(consolidated_p)
    return unique_x, consolidated_p


def discrete_summary(x_values: ArrayLike, probabilities: ArrayLike) -> dict[str, float | list[float]]:
    x, p = _validate_and_consolidate_discrete(x_values, probabilities)
    ex = float(np.dot(x, p))
    dx = float(np.dot((x - ex) ** 2, p))
    std = float(np.sqrt(max(dx, 0.0)))
    max_p = float(np.max(p))
    modes = [float(val) for val, prob in zip(x, p) if abs(prob - max_p) <= 1e-12]
    active_mask = p > 1e-15
    x_act, p_act = x[active_mask], p[active_mask]
    cdf = np.cumsum(p_act)
    idx_half = np.where(np.abs(cdf - 0.5) <= 1e-12)[0]
    if idx_half.size > 0 and idx_half[0] + 1 < x_act.size:
        k_idx = int(idx_half[0])
        med = 0.5 * float(x_act[k_idx] + x_act[k_idx + 1])
    else:
        k_idx = int(np.searchsorted(cdf, 0.5 - 1e-12, side="left"))
        med = float(x_act[min(k_idx, x_act.size - 1)])
    return {"EX": ex, "DX": dx, "std": std, "ModX": modes, "MedX": med}


def compare_equal_mean_risk(
    x_a: ArrayLike, p_a: ArrayLike, x_b: ArrayLike, p_b: ArrayLike, mean_tol: float = 1e-7
) -> dict[str, object]:
    xa, pa = _validate_and_consolidate_discrete(x_a, p_a)
    xb, pb = _validate_and_consolidate_discrete(x_b, p_b)
    sum_a = discrete_summary(xa, pa)
    sum_b = discrete_summary(xb, pb)
    if abs(float(sum_a["EX"]) - float(sum_b["EX"])) > mean_tol:
        raise ValueError(
            f"Hai phương án phải có cùng kỳ vọng để so sánh chuẩn tắc (EA={sum_a['EX']}, EB={sum_b['EX']})."
        )
    safer = (
        "A"
        if float(sum_a["DX"]) < float(sum_b["DX"])
        else ("B" if float(sum_b["DX"]) < float(sum_a["DX"]) else "Equal")
    )
    loss_prob_a = float(np.sum(pa[xa < 0.0]))
    loss_prob_b = float(np.sum(pb[xb < 0.0]))
    min_val = min(float(np.min(xa)), float(np.min(xb)))
    wealth_base = abs(min_val) + 50.0
    eu_a = float(np.dot(np.sqrt(wealth_base + xa), pa))
    eu_b = float(np.dot(np.sqrt(wealth_base + xb), pb))
    return {
        "summary_A": sum_a,
        "summary_B": sum_b,
        "safer_option": safer,
        "loss_prob_A": loss_prob_a,
        "loss_prob_B": loss_prob_b,
        "expected_concave_utility_A": eu_a,
        "expected_concave_utility_B": eu_b,
    }


# =====================================================================
# 4.5 Bất đẳng thức Markov, Chebyshev, LLN & CLT
# =====================================================================
def markov_bound_comparison(
    samples: ArrayLike, thresholds: ArrayLike, theoretical_mean: float | None = None
) -> dict[str, np.ndarray]:
    x = np.asarray(samples, dtype=float)
    a_arr = np.asarray(thresholds, dtype=float)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("samples phải là mảng 1 chiều khác rỗng.")
    if np.any(x < -1e-15):
        raise ValueError("Bất đẳng thức Markov chỉ áp dụng cho X >= 0.")
    if np.any(a_arr <= 0.0):
        raise ValueError("Ngưỡng a phải > 0.")
    mean_val = float(np.mean(x)) if theoretical_mean is None else float(theoretical_mean)
    empirical_probs = np.array([np.mean(x >= a) for a in a_arr], dtype=float)
    raw_bounds = mean_val / a_arr
    return {
        "thresholds": a_arr,
        "empirical_prob": empirical_probs,
        "markov_bound": raw_bounds,
        "clipped_markov_bound": np.minimum(1.0, raw_bounds),
        "bound_holds": empirical_probs <= raw_bounds + 1e-9,
    }


def chebyshev_bound_comparison(
    samples: ArrayLike,
    epsilons: ArrayLike,
    theoretical_mean: float | None = None,
    theoretical_var: float | None = None,
) -> dict[str, np.ndarray]:
    x = np.asarray(samples, dtype=float)
    eps_arr = np.asarray(epsilons, dtype=float)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("samples phải là mảng 1 chiều khác rỗng.")
    if np.any(eps_arr <= 0.0):
        raise ValueError("Ngưỡng epsilon phải > 0.")
    mu = float(np.mean(x)) if theoretical_mean is None else float(theoretical_mean)
    var = float(np.var(x, ddof=0)) if theoretical_var is None else float(theoretical_var)
    empirical_probs = np.array([np.mean(np.abs(x - mu) >= eps) for eps in eps_arr], dtype=float)
    raw_bounds = var / (eps_arr**2)
    return {
        "epsilons": eps_arr,
        "empirical_prob": empirical_probs,
        "chebyshev_bound": raw_bounds,
        "clipped_chebyshev_bound": np.minimum(1.0, raw_bounds),
        "bound_holds": empirical_probs <= raw_bounds + 5e-3,
    }


def simulate_lln(n_max: int = 20_000, lam: float = 0.5, n_paths: int = 5, seed: int = 42) -> dict[str, float | np.ndarray]:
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
    sample_size_n: int = 50, n_replications: int = 20_000, lam: float = 0.5, seed: int = 42
) -> dict[str, float | np.ndarray]:
    if sample_size_n <= 0 or n_replications <= 0:
        raise ValueError("sample_size_n và n_replications phải > 0.")
    raw = sample_exponential_inverse(sample_size_n * n_replications, lam=lam, seed=seed)
    sample_means = np.mean(raw.reshape(n_replications, sample_size_n), axis=1)
    theo_mu = 1.0 / float(lam)
    theo_var = 1.0 / (float(lam) ** 2 * sample_size_n)
    theo_std = float(np.sqrt(theo_var))
    x_grid = np.linspace(theo_mu - 4.0 * theo_std, theo_mu + 4.0 * theo_std, 300)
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


# =====================================================================
# 4.6 Vector ngẫu nhiên 2 chiều rời rạc & Tối ưu phương sai danh mục
# =====================================================================
def _validate_joint_table(
    x_values: ArrayLike, y_values: ArrayLike, joint_prob: ArrayLike, tol: float = 1e-8
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(x_values, dtype=float)
    y = np.asarray(y_values, dtype=float)
    P = np.asarray(joint_prob, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or P.ndim != 2:
        raise ValueError("x_values, y_values phải 1D và joint_prob phải là ma trận 2D.")
    if P.shape != (x.size, y.size) or x.size == 0 or y.size == 0:
        raise ValueError(f"Kích thước joint_prob {P.shape} không khớp ({x.size}, {y.size}).")
    if len(np.unique(x)) != x.size or len(np.unique(y)) != y.size:
        raise ValueError("Các giá trị trong x_values và y_values phải phân biệt đôi một.")
    if np.any(P < -1e-15):
        raise ValueError("Xác suất đồng thời không được âm.")
    P = np.maximum(P, 0.0)
    if abs(float(np.sum(P)) - 1.0) > tol:
        raise ValueError(f"Tổng xác suất đồng thời phải bằng 1, nhận được {np.sum(P):.10f}.")
    return x, y, P


def analyze_bivariate_discrete(
    x_values: ArrayLike, y_values: ArrayLike, joint_prob: ArrayLike
) -> dict[str, object]:
    x, y, P = _validate_joint_table(x_values, y_values, joint_prob)
    px = np.sum(P, axis=1)
    py = np.sum(P, axis=0)
    ex = float(np.dot(x, px))
    ey = float(np.dot(y, py))
    var_x = float(np.dot((x - ex) ** 2, px))
    var_y = float(np.dot((y - ey) ** 2, py))
    cov_xy = float(np.sum((x - ex)[:, None] * (y - ey)[None, :] * P))
    if var_x <= 1e-15 or var_y <= 1e-15:
        corr_xy = float("nan")
    else:
        corr_xy = float(np.clip(cov_xy / float(np.sqrt(var_x * var_y)), -1.0, 1.0))
    cond_ey_given_x: dict[float, float] = {}
    for idx, xi in enumerate(x):
        if px[idx] > 1e-15:
            cond_ey_given_x[float(xi)] = float(np.dot(y, P[idx, :] / px[idx]))
    is_independent = bool(np.allclose(P, np.outer(px, py), atol=1e-10))
    return {
        "marginal_x": px,
        "marginal_y": py,
        "EX": ex,
        "EY": ey,
        "VarX": var_x,
        "VarY": var_y,
        "CovXY": cov_xy,
        "CorrXY": corr_xy,
        "E_Y_given_X": cond_ey_given_x,
        "is_independent": is_independent,
    }


def conditional_expectation_y_given_x(
    x_target: float, x_values: ArrayLike, y_values: ArrayLike, joint_prob: ArrayLike
) -> float:
    x, y, P = _validate_joint_table(x_values, y_values, joint_prob)
    matches = np.where(np.isclose(x, float(x_target), atol=1e-12))[0]
    if matches.size == 0:
        raise ValueError(f"Giá trị x = {x_target} không có trong bảng phân phối của X.")
    row_idx = int(matches[0])
    px_i = float(np.sum(P[row_idx, :]))
    if px_i <= 1e-15:
        raise ValueError(f"P(X = {x_target}) = 0, phân phối có điều kiện không xác định.")
    return float(np.dot(y, P[row_idx, :] / px_i))


def optimize_portfolio_weight(
    x_values: ArrayLike,
    y_values: ArrayLike,
    joint_prob: ArrayLike,
    clamp_unit_interval: bool = False,
) -> dict[str, float]:
    stats = analyze_bivariate_discrete(x_values, y_values, joint_prob)
    vx, vy, cov = float(stats["VarX"]), float(stats["VarY"]), float(stats["CovXY"])
    denom = vx + vy - 2.0 * cov
    s_opt = 0.5 if denom <= 1e-14 else (vy - cov) / denom
    if clamp_unit_interval:
        s_opt = float(np.clip(s_opt, 0.0, 1.0))
    min_var = max(0.0, float((s_opt**2) * vx + ((1.0 - s_opt) ** 2) * vy + 2.0 * s_opt * (1.0 - s_opt) * cov))
    return {"optimal_s": float(s_opt), "min_variance": min_var, "VarX": vx, "VarY": vy, "CovXY": cov}


# =====================================================================
# 4.7 Chuẩn nhiều chiều N(mu, Lambda) qua Cholesky & Box-Muller
# =====================================================================
def cholesky_decomposition(matrix: ArrayLike, sym_tol: float = 1e-8) -> np.ndarray:
    A = np.asarray(matrix, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
        raise ValueError(f"Ma trận đầu vào phải vuông khác rỗng, nhận được shape {A.shape}.")
    if not np.all(np.isfinite(A)):
        raise ValueError("Ma trận chứa phần tử NaN hoặc Inf.")
    if np.max(np.abs(A - A.T)) > sym_tol:
        raise ValueError("Ma trận hiệp phương sai phải đối xứng (A == A.T).")
    A_sym = 0.5 * (A + A.T)
    d = A_sym.shape[0]
    L = np.zeros((d, d), dtype=float)
    for i in range(d):
        for j in range(i + 1):
            sum_k = float(np.dot(L[i, :j], L[j, :j]))
            if i == j:
                diag_val = A_sym[i, i] - sum_k
                if diag_val <= 1e-14:
                    raise ValueError(f"Ma trận không xác định dương tại bước i={i} ({diag_val:.3e}).")
                L[i, j] = float(np.sqrt(diag_val))
            else:
                L[i, j] = (A_sym[i, j] - sum_k) / L[j, j]
    return L


def sample_standard_normal_box_muller(n_samples: int, dim: int, seed: int | None = 42) -> np.ndarray:
    if n_samples <= 0 or dim <= 0:
        raise ValueError("n_samples và dim phải > 0.")
    rng = np.random.default_rng(seed)
    total = n_samples * dim
    n_pairs = (total + 1) // 2
    u1 = 1.0 - rng.random(n_pairs)
    u2 = rng.random(n_pairs)
    radius = np.sqrt(-2.0 * np.log(u1))
    theta = 2.0 * np.pi * u2
    z_all = np.empty(2 * n_pairs, dtype=float)
    z_all[0::2] = radius * np.cos(theta)
    z_all[1::2] = radius * np.sin(theta)
    return z_all[:total].reshape(n_samples, dim)


def sample_multivariate_normal(
    mean: ArrayLike, cov: ArrayLike, n_samples: int, seed: int | None = 42
) -> np.ndarray:
    mu = np.asarray(mean, dtype=float)
    Lambda = np.asarray(cov, dtype=float)
    if mu.ndim != 1:
        raise ValueError("Vector kỳ vọng mean phải là mảng 1 chiều.")
    if Lambda.shape != (mu.size, mu.size):
        raise ValueError(f"Kích thước cov {Lambda.shape} không khớp với chiều mean ({mu.size},).")
    if n_samples <= 0:
        raise ValueError("n_samples phải > 0.")
    L = cholesky_decomposition(Lambda)
    Z = sample_standard_normal_box_muller(n_samples, mu.size, seed=seed)
    return mu[None, :] + Z @ L.T


def estimate_multivariate_normal(samples: ArrayLike) -> dict[str, np.ndarray]:
    X = np.asarray(samples, dtype=float)
    if X.ndim != 2 or X.shape[0] < 2:
        raise ValueError("samples phải là ma trận 2D có ít nhất 2 quan sát.")
    n = X.shape[0]
    mu_hat = np.mean(X, axis=0)
    centered = X - mu_hat[None, :]
    return {
        "mean_hat": mu_hat,
        "cov_mle": (centered.T @ centered) / float(n),
        "cov_unbiased": (centered.T @ centered) / float(n - 1),
    }


# =====================================================================
# 4.8 Bài tự đặt: Chẩn đoán Bayes nhiều bước & Categorical Naive Bayes
# =====================================================================
def sequential_medical_bayes(
    prevalence: float = 0.01,
    sensitivity: float = 0.99,
    specificity: float = 0.95,
    n_positive_tests: int = 2,
    n_monte_carlo: int = 200_000,
    seed: int = 42,
) -> dict[str, object]:
    if not (0.0 < prevalence < 1.0):
        raise ValueError("prevalence phải thuộc (0, 1).")
    if not (0.0 < sensitivity <= 1.0) or not (0.0 < specificity <= 1.0):
        raise ValueError("sensitivity và specificity phải thuộc (0, 1].")
    if n_positive_tests < 1:
        raise ValueError("n_positive_tests phải >= 1.")
    false_pos_rate = 1.0 - specificity
    likelihood_pos = np.array([sensitivity, false_pos_rate], dtype=float)
    prior = np.array([prevalence, 1.0 - prevalence], dtype=float)
    analytic_posteriors: list[float] = []
    for _ in range(n_positive_tests):
        posterior = bayes_posterior(prior, likelihood_pos)
        analytic_posteriors.append(float(posterior[0]))
        prior = posterior

    rng = np.random.default_rng(seed)
    has_disease = rng.random(n_monte_carlo) < prevalence
    u_tests = rng.random((n_monte_carlo, n_positive_tests))
    pos_probs = np.where(has_disease[:, None], sensitivity, false_pos_rate)
    test_positive = u_tests < pos_probs
    mc_posteriors: list[float] = []
    positive_counts: list[int] = []
    all_pos = np.ones(n_monte_carlo, dtype=bool)
    for step in range(n_positive_tests):
        all_pos &= test_positive[:, step]
        cnt = int(np.sum(all_pos))
        positive_counts.append(cnt)
        mc_posteriors.append(float("nan") if cnt == 0 else float(np.mean(has_disease[all_pos])))
    return {
        "analytic_disease_prob_by_step": np.asarray(analytic_posteriors, dtype=float),
        "mc_disease_prob_by_step": np.asarray(mc_posteriors, dtype=float),
        "abs_errors": np.abs(np.asarray(analytic_posteriors) - np.asarray(mc_posteriors)),
        "positive_cohort_sizes": positive_counts,
    }


class CategoricalNaiveBayes:
    """Bộ phân loại Categorical Naive Bayes tự cài đặt với làm trơn Laplace (alpha >= 0)."""

    def __init__(self, alpha: float = 1.0, min_categories: Sequence[int] | None = None) -> None:
        if alpha < 0.0:
            raise ValueError(f"Tham số làm trơn alpha phải >= 0, nhận được {alpha}.")
        self.alpha = float(alpha)
        self.min_categories = min_categories
        self.classes_: np.ndarray | None = None
        self.class_log_prior_: np.ndarray | None = None
        self.feature_log_prob_: list[np.ndarray] | None = None
        self.n_categories_: np.ndarray | None = None

    def fit(self, X: ArrayLike, y: ArrayLike) -> "CategoricalNaiveBayes":
        X_arr = np.asarray(X, dtype=int)
        y_arr = np.asarray(y)
        if X_arr.ndim != 2 or X_arr.shape[0] == 0:
            raise ValueError("X phải là ma trận 2 chiều khác rỗng.")
        if y_arr.ndim != 1 or y_arr.shape[0] != X_arr.shape[0]:
            raise ValueError("y phải là mảng 1 chiều cùng số mẫu với X.")
        if np.any(X_arr < 0):
            raise ValueError("Các đặc trưng categorical phải là số nguyên >= 0.")
        n_samples, n_features = X_arr.shape
        self.classes_, y_indices = np.unique(y_arr, return_inverse=True)
        n_classes = self.classes_.size
        class_counts = np.bincount(y_indices, minlength=n_classes).astype(float)
        self.class_log_prior_ = np.log(class_counts) - np.log(float(n_samples))
        inferred_cats = np.max(X_arr, axis=0) + 1
        if self.min_categories is not None:
            min_cats_arr = np.asarray(self.min_categories, dtype=int)
            if min_cats_arr.shape != (n_features,):
                raise ValueError("min_categories phải có độ dài bằng số đặc trưng d.")
            self.n_categories_ = np.maximum(inferred_cats, min_cats_arr)
        else:
            self.n_categories_ = inferred_cats
        self.feature_log_prob_ = []
        for j in range(n_features):
            k_j = int(self.n_categories_[j])
            counts_cj = np.zeros((n_classes, k_j), dtype=float)
            for c_idx in range(n_classes):
                counts_cj[c_idx] = np.bincount(X_arr[y_indices == c_idx, j], minlength=k_j)
            smoothed_num = counts_cj + self.alpha
            smoothed_den = class_counts[:, None] + self.alpha * float(k_j)
            with np.errstate(divide="ignore"):
                self.feature_log_prob_.append(np.log(smoothed_num) - np.log(smoothed_den))
        return self

    def predict_log_joint(self, X: ArrayLike) -> np.ndarray:
        if self.classes_ is None or self.feature_log_prob_ is None or self.class_log_prior_ is None or self.n_categories_ is None:
            raise RuntimeError("Mô hình chưa được huấn luyện; hãy gọi fit(X, y) trước.")
        X_arr = np.asarray(X, dtype=int)
        if X_arr.ndim != 2 or X_arr.shape[1] != len(self.feature_log_prob_):
            raise ValueError("Kích thước đặc trưng của X không khớp.")
        if np.any(X_arr < 0):
            raise ValueError("X không được chứa chỉ số âm.")
        jll = np.tile(self.class_log_prior_, (X_arr.shape[0], 1))
        for j, log_prob_j in enumerate(self.feature_log_prob_):
            col = X_arr[:, j]
            if np.any(col >= int(self.n_categories_[j])):
                raise ValueError(f"Cột {j} vượt số phạm trù K_{j}={self.n_categories_[j]}.")
            jll += log_prob_j[:, col].T
        return jll

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        jll = self.predict_log_joint(X)
        max_log = np.max(jll, axis=1, keepdims=True)
        shifted_exp = np.exp(jll - max_log)
        log_norm = max_log + np.log(np.sum(shifted_exp, axis=1, keepdims=True))
        return np.exp(jll - log_norm)

    def predict(self, X: ArrayLike) -> np.ndarray:
        assert self.classes_ is not None
        return self.classes_[np.argmax(self.predict_log_joint(X), axis=1)]


def get_weather_play_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, ...]]:
    X_train = np.array(
        [
            [0, 0, 0, 0], [0, 0, 0, 1], [1, 0, 0, 0], [2, 1, 0, 0],
            [2, 2, 1, 0], [2, 2, 1, 1], [1, 2, 1, 1], [0, 1, 0, 0],
            [0, 2, 1, 0], [2, 1, 1, 0], [0, 1, 1, 1], [1, 1, 0, 1],
            [1, 0, 1, 0], [2, 1, 0, 1],
        ],
        dtype=int,
    )
    y_train = np.array([0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1, 0], dtype=int)
    X_test = np.array([[0, 2, 0, 1], [1, 1, 1, 0], [3, 1, 0, 1]], dtype=int)
    return X_train, y_train, X_test, (4, 3, 2, 2)
