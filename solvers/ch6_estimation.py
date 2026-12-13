"""Chương 6 – Các đặc trưng mẫu và Các phương pháp Ước lượng (tổng hợp toàn bộ 8 module).

Gom từ:
- ch6_estimation/src/foundations_ch1_3_5.py
- ch6_estimation/src/quantiles.py
- ch6_estimation/src/sample_stats.py
- ch6_estimation/src/confidence_intervals.py
- ch6_estimation/src/ols.py
- ch6_estimation/src/mle.py
- ch6_estimation/src/map_estimation.py
- ch6_estimation/src/custom_problems.py
"""

from __future__ import annotations

from collections.abc import Callable
import math
from typing import Dict

import numpy as np
from numpy.typing import ArrayLike

__all__ = [
    "FORMULA_CATALOG_CH6",
    # 6.0 Nền tảng
    "gauss_jordan_inverse",
    "cholesky_spd",
    "numerical_gradient",
    "gradient_ascent",
    "gradient_descent",
    # Phân vị tự cài
    "log_gamma",
    "std_normal_cdf",
    "normal_ppf",
    "regularized_gamma_p",
    "chi2_cdf",
    "chi2_ppf",
    "regularized_incomplete_beta",
    "student_t_cdf",
    "student_t_ppf",
    # 6.1 Đặc trưng mẫu
    "raw_sample_stats",
    "frequency_table_stats",
    "build_interval_table",
    "interval_table_stats",
    "multivariate_sample_stats",
    "simulate_variance_bias",
    # 6.2 Khoảng tin cậy
    "ci_mean_known_var",
    "ci_mean_unknown_var",
    "ci_proportion",
    "ci_variance_chi2",
    "simulate_ci_coverage",
    # 6.3 OLS
    "ols_simple_closed_form",
    "build_polynomial_design_matrix",
    "ols_normal_equation",
    "ols_gradient_optimization",
    "ols_polynomial_fit",
    # 6.4 MLE
    "mle_normal_1d",
    "mle_multivariate_normal",
    "mle_categorical",
    "mle_binomial",
    "mle_poisson",
    "mle_exponential",
    "simulate_mle_error_rate",
    # 6.5 MAP
    "beta_pdf",
    "map_beta_bernoulli",
    "study_prior_influence",
    # 6.6 Bài tự đặt
    "ev_battery_ci_and_coverage_experiment",
    "GaussianGenerativeClassifier",
    "linear_regression_mle_map_ridge",
]

FORMULA_CATALOG_CH6: Dict[str, Dict[str, str]] = {
    "CH6_F01_SAMPLE_STATS": {
        "name": "Đặc trưng mẫu (X̄, S², S'²) & Chứng minh độ chệch E[S²] = (n-1)/n · σ²",
        "math": r"\bar{X}=\frac{1}{n}\sum X_i,\quad S^2=\frac{1}{n}\sum(X_i-\bar{X})^2,\quad S'^2=\frac{1}{n-1}\sum(X_i-\bar{X})^2",
    },
    "CH6_F02_CONF_INT": {
        "name": "Khoảng tin cậy 1 phía & 2 phía cho μ (z / Student-t), p (Wald / Wilson) & σ² (χ²)",
        "math": r"\bar{X}\pm t_{n-1,1-\alpha/2}\frac{S'}{\sqrt{n}},\qquad \left[\frac{(n-1)S'^2}{\chi^2_{n-1,1-\alpha/2}},\;\frac{(n-1)S'^2}{\chi^2_{n-1,\alpha/2}}\right]",
    },
    "CH6_F03_OLS": {
        "name": "Ước lượng Bình phương Bé nhất (OLS): Đóng, PT chuẩn & Gradient Descent",
        "math": r"\hat{\beta} = (X^T X)^{-1} X^T y = \arg\min_\beta \frac{1}{2n}\|X\beta - y\|_2^2",
    },
    "CH6_F04_MLE": {
        "name": "Ước lượng Hợp lý Cực đại (MLE) giải tích vs Gradient Ascent",
        "math": r"\hat{\theta}_{\text{MLE}} = \arg\max_\theta \sum_{i=1}^n \ln p(x_i \mid \theta)",
    },
    "CH6_F05_MAP_BETA": {
        "name": "Ước lượng MAP liên hợp Beta–Bernoulli & Hội tụ về MLE khi n → ∞",
        "math": r"\hat{\theta}_{\text{MAP}} = \frac{m + \alpha - 1}{n + \alpha + \beta - 2},\qquad \theta\mid D \sim \operatorname{Beta}(m+\alpha,\; n-m+\beta)",
    },
    "CH6_F06_GGC_RIDGE": {
        "name": "Phân loại sinh Gaussian (MLE + Bayes) & Hồi quy Ridge = MAP tiên nghiệm Chuẩn",
        "math": r"\hat{\beta}_{\text{MAP}} = (X^T X + \lambda P)^{-1} X^T y,\qquad \lambda = \frac{\sigma^2}{\tau^2}",
    },
}


# =====================================================================
# 6.0 Các thuật toán nền tảng (Gauss–Jordan, Cholesky, Gradient Ascent/Descent)
# =====================================================================
def gauss_jordan_inverse(matrix: ArrayLike, pivot_tol: float = 1e-12) -> np.ndarray:
    A = np.asarray(matrix, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
        raise ValueError(f"Ma trận cần nghịch đảo phải vuông khác rỗng, nhận được shape {A.shape}.")
    if not np.all(np.isfinite(A)):
        raise ValueError("Ma trận chứa NaN hoặc Inf.")
    n = A.shape[0]
    aug = np.hstack([A.copy(), np.eye(n, dtype=float)])
    for col in range(n):
        pivot_row = col + int(np.argmax(np.abs(aug[col:, col])))
        pivot_val = aug[pivot_row, col]
        if abs(pivot_val) <= pivot_tol:
            raise ValueError(f"Ma trận suy biến tại cột {col} (|pivot| = {abs(pivot_val):.3e}).")
        if pivot_row != col:
            aug[[col, pivot_row]] = aug[[pivot_row, col]]
        aug[col] /= aug[col, col]
        for row in range(n):
            if row != col and aug[row, col] != 0.0:
                aug[row] -= aug[row, col] * aug[col]
    return aug[:, n:]


def cholesky_spd(matrix: ArrayLike, sym_tol: float = 1e-8) -> np.ndarray:
    A = np.asarray(matrix, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
        raise ValueError("Ma trận phải vuông khác rỗng.")
    if np.max(np.abs(A - A.T)) > sym_tol:
        raise ValueError("Ma trận phải đối xứng.")
    A_sym = 0.5 * (A + A.T)
    n = A_sym.shape[0]
    L = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1):
            s = float(np.dot(L[i, :j], L[j, :j]))
            if i == j:
                diag = A_sym[i, i] - s
                if diag <= 1e-14:
                    raise ValueError("Ma trận không xác định dương.")
                L[i, j] = float(np.sqrt(diag))
            else:
                L[i, j] = (A_sym[i, j] - s) / L[j, j]
    return L


def numerical_gradient(
    func: Callable[[np.ndarray], float], theta: ArrayLike, eps: float = 1e-6
) -> np.ndarray:
    th = np.asarray(theta, dtype=float).copy()
    grad = np.empty_like(th, dtype=float)
    it = np.nditer(th, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        orig = th[idx]
        step = eps * max(1.0, abs(float(orig)))
        th[idx] = orig + step
        f_plus = float(func(th))
        th[idx] = orig - step
        f_minus = float(func(th))
        th[idx] = orig
        grad[idx] = (f_plus - f_minus) / (2.0 * step)
        it.iternext()
    return grad


def gradient_ascent(
    log_likelihood_fn: Callable[[np.ndarray], float],
    init_theta: ArrayLike,
    grad_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    lr: float = 0.5,
    max_iter: int = 2_000,
    tol: float = 1e-9,
) -> dict[str, object]:
    theta = np.asarray(init_theta, dtype=float).copy()
    g_fn = grad_fn if grad_fn is not None else (lambda t: numerical_gradient(log_likelihood_fn, t))
    f_val = float(log_likelihood_fn(theta))
    history = [f_val]
    converged = False
    n_iters = 0
    for it in range(1, max_iter + 1):
        n_iters = it
        grad = np.asarray(g_fn(theta), dtype=float)
        grad_norm = float(np.linalg.norm(grad))
        if grad_norm <= tol:
            converged = True
            break
        step = lr
        grad_sq = grad_norm * grad_norm
        accepted = False
        for _ in range(35):
            cand = theta + step * grad
            cand_val = float(log_likelihood_fn(cand))
            if np.isfinite(cand_val) and cand_val >= f_val + 1e-4 * step * grad_sq:
                theta = cand
                f_val = cand_val
                accepted = True
                break
            step *= 0.5
        history.append(f_val)
        if not accepted or step * grad_norm <= tol * 1e-2:
            converged = grad_norm <= 1e-5
            break
    return {
        "theta": theta,
        "optimal_value": f_val,
        "iterations": n_iters,
        "converged": converged,
        "history": np.asarray(history, dtype=float),
    }


def gradient_descent(
    loss_fn: Callable[[np.ndarray], float],
    init_theta: ArrayLike,
    grad_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    lr: float = 0.5,
    max_iter: int = 2_000,
    tol: float = 1e-9,
) -> dict[str, object]:
    neg_grad = (lambda t: -np.asarray(grad_fn(t), dtype=float)) if grad_fn is not None else None
    res = gradient_ascent(
        log_likelihood_fn=lambda t: -float(loss_fn(t)),
        init_theta=init_theta,
        grad_fn=neg_grad,
        lr=lr,
        max_iter=max_iter,
        tol=tol,
    )
    return {
        "theta": res["theta"],
        "optimal_loss": -float(res["optimal_value"]),
        "iterations": res["iterations"],
        "converged": res["converged"],
        "history": -np.asarray(res["history"], dtype=float),
    }


# =====================================================================
# Các hàm phân vị thống kê tự cài (Chuẩn, Chi-square, Student-t)
# =====================================================================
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


def log_gamma(z: float) -> float:
    if z <= 0.0:
        raise ValueError("z phải > 0.")
    if z < 0.5:
        return math.log(math.pi) - math.log(abs(math.sin(math.pi * z))) - log_gamma(1.0 - z)
    x = z - 1.0
    acc = _LANCZOS_COEFFS[0]
    for i in range(1, len(_LANCZOS_COEFFS)):
        acc += _LANCZOS_COEFFS[i] / (x + i)
    t = x + 7.5
    return 0.5 * math.log(2.0 * math.pi) + (x + 0.5) * math.log(t) - t + math.log(acc)


def std_normal_cdf(z: float) -> float:
    az = abs(z) / math.sqrt(2.0)
    if az <= 3.5:
        z2 = az * az
        term = az
        total = az
        for m in range(1, 55):
            term = -term * z2 / m
            total += term / (2 * m + 1)
        erf_val = (2.0 / math.sqrt(math.pi)) * total
    else:
        cf = 0.0
        for k in range(45, 0, -1):
            cf = (0.5 * k) / (az + cf)
        erf_val = 1.0 - math.exp(-az * az) / (math.sqrt(math.pi) * (az + cf))
    if z < 0.0:
        erf_val = -erf_val
    return 0.5 * (1.0 + erf_val)


def normal_ppf(q: float) -> float:
    p = float(q)
    if not (0.0 < p < 1.0) or math.isnan(p):
        raise ValueError(f"Mức phân vị q phải thuộc (0, 1), nhận được {q}.")
    a = (
        -3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
        1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
        6.680131188771972e01, -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
        -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00,
    )
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00)
    p_low, p_high = 0.02425, 1.0 - 0.02425
    if p < p_low:
        r = math.sqrt(-2.0 * math.log(p))
        z = (((((c[0]*r+c[1])*r+c[2])*r+c[3])*r+c[4])*r+c[5]) / ((((d[0]*r+d[1])*r+d[2])*r+d[3])*r+1.0)
    elif p <= p_high:
        r = p - 0.5
        s = r * r
        z = (((((a[0]*s+a[1])*s+a[2])*s+a[3])*s+a[4])*s+a[5])*r / (((((b[0]*s+b[1])*s+b[2])*s+b[3])*s+b[4])*s+1.0)
    else:
        r = math.sqrt(-2.0 * math.log(1.0 - p))
        z = -(((((c[0]*r+c[1])*r+c[2])*r+c[3])*r+c[4])*r+c[5]) / ((((d[0]*r+d[1])*r+d[2])*r+d[3])*r+1.0)
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    for _ in range(3):
        err = std_normal_cdf(z) - p
        pdf = inv_sqrt_2pi * math.exp(-0.5 * z * z)
        if pdf > 0.0:
            z -= err / pdf
    return z


def regularized_gamma_p(a: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x < a + 1.0:
        ap, term = a, 1.0 / a
        total = term
        for _ in range(200):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        return total * math.exp(-x + a * math.log(x) - log_gamma(a))
    tiny = 1e-30
    b = x + 1.0 - a
    c, d = 1.0 / tiny, 1.0 / b
    h = d
    for i in range(1, 200):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    q_val = h * math.exp(-x + a * math.log(x) - log_gamma(a))
    return max(0.0, min(1.0, 1.0 - q_val))


def chi2_cdf(x: float, df: float) -> float:
    if df <= 0.0:
        raise ValueError("df phải > 0.")
    return 0.0 if x <= 0.0 else regularized_gamma_p(0.5 * df, 0.5 * x)


def chi2_ppf(q: float, df: float) -> float:
    p, nu = float(q), float(df)
    if not (0.0 < p < 1.0) or nu <= 0.0:
        raise ValueError("Yêu cầu q ∈ (0, 1) và df > 0.")
    z = normal_ppf(p)
    wh = 1.0 - 2.0 / (9.0 * nu) + z * math.sqrt(2.0 / (9.0 * nu))
    x = max(1e-8, nu * (wh**3)) if wh > 0.0 else 1e-4
    lo, hi = 0.0, max(x * 2.0, nu + 10.0 * math.sqrt(2.0 * nu))
    while chi2_cdf(hi, nu) < p:
        hi *= 2.0
    half_nu = 0.5 * nu
    log_norm = half_nu * math.log(2.0) + log_gamma(half_nu)
    for _ in range(60):
        f_val = chi2_cdf(x, nu) - p
        if abs(f_val) < 1e-13:
            break
        if f_val < 0.0:
            lo = x
        else:
            hi = x
        if x > 0.0:
            log_pdf = (half_nu - 1.0) * math.log(x) - 0.5 * x - log_norm
            pdf = math.exp(log_pdf) if log_pdf > -700.0 else 0.0
        else:
            pdf = 0.0
        if pdf > 1e-20:
            cand = x - f_val / pdf
            x = cand if lo < cand < hi else 0.5 * (lo + hi)
        else:
            x = 0.5 * (lo + hi)
    return x


def _betacf(a: float, b: float, x: float) -> float:
    tiny = 1e-30
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 200):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + aa / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return h


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(log_gamma(a + b) - log_gamma(a) - log_gamma(b) + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_cdf(t: float, df: float) -> float:
    if df <= 0.0:
        raise ValueError("df phải > 0.")
    if t == 0.0:
        return 0.5
    ib = regularized_incomplete_beta(0.5 * df, 0.5, df / (df + t * t))
    return 1.0 - 0.5 * ib if t > 0.0 else 0.5 * ib


def student_t_ppf(q: float, df: float) -> float:
    p, nu = float(q), float(df)
    if not (0.0 < p < 1.0) or nu <= 0.0:
        raise ValueError("Yêu cầu q ∈ (0, 1) và df > 0.")
    if abs(p - 0.5) < 1e-15:
        return 0.0
    if p < 0.5:
        return -student_t_ppf(1.0 - p, nu)
    lo, hi = 0.0, max(normal_ppf(p) * 2.0, 2.0)
    while student_t_cdf(hi, nu) < p:
        hi *= 2.0
    t = 0.5 * (lo + hi)
    log_c = log_gamma(0.5 * (nu + 1.0)) - 0.5 * math.log(nu * math.pi) - log_gamma(0.5 * nu)
    for _ in range(60):
        f_val = student_t_cdf(t, nu) - p
        if abs(f_val) < 1e-13:
            break
        if f_val < 0.0:
            lo = t
        else:
            hi = t
        pdf = math.exp(log_c - 0.5 * (nu + 1.0) * math.log(1.0 + (t * t) / nu))
        if pdf > 1e-20:
            cand = t - f_val / pdf
            t = cand if lo < cand < hi else 0.5 * (lo + hi)
        else:
            t = 0.5 * (lo + hi)
    return t


# =====================================================================
# 6.1 Đặc trưng mẫu & Mô phỏng độ chệch phương sai S²
# =====================================================================
def raw_sample_stats(data: ArrayLike, event_mask: ArrayLike | None = None) -> dict[str, float | int]:
    x = np.asarray(data, dtype=float)
    if x.ndim != 1 or x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError("data phải là mảng 1D hữu hạn khác rỗng.")
    n = int(x.size)
    mean_val = float(np.sum(x) / n)
    ss = float(np.sum((x - mean_val) ** 2))
    s2_biased = ss / n
    s2_unbiased = ss / (n - 1) if n >= 2 else float("nan")
    if event_mask is not None:
        mask = np.asarray(event_mask, dtype=bool)
        if mask.shape != x.shape:
            raise ValueError("event_mask phải cùng kích thước với data.")
        sample_prop = float(np.sum(mask) / n)
    else:
        sample_prop = mean_val if np.all((x == 0.0) | (x == 1.0)) else float(np.sum(x > mean_val) / n)
    return {
        "n": n,
        "mean": mean_val,
        "s2_biased": s2_biased,
        "s2_unbiased": s2_unbiased,
        "std_biased": float(np.sqrt(s2_biased)),
        "std_unbiased": float(np.sqrt(s2_unbiased)) if n >= 2 else float("nan"),
        "sample_proportion": sample_prop,
    }


def frequency_table_stats(values: ArrayLike, counts: ArrayLike) -> dict[str, float | int | np.ndarray]:
    v, c = np.asarray(values, dtype=float), np.asarray(counts, dtype=float)
    if v.ndim != 1 or c.ndim != 1 or v.size == 0 or v.size != c.size:
        raise ValueError("values và counts phải là mảng 1D cùng kích thước khác rỗng.")
    if np.any(c < 0.0) or np.any(c != np.floor(c)):
        raise ValueError("Tần số counts phải là số nguyên không âm.")
    n = int(np.sum(c))
    if n < 1:
        raise ValueError("Tổng tần số n phải >= 1.")
    mean_val = float(np.dot(v, c) / n)
    ss = float(np.dot((v - mean_val) ** 2, c))
    return {
        "n": n,
        "mean": mean_val,
        "s2_biased": ss / n,
        "s2_unbiased": ss / (n - 1) if n >= 2 else float("nan"),
        "frequencies": c / n,
    }


def build_interval_table(data: ArrayLike, n_bins: int = 8) -> dict[str, np.ndarray]:
    x = np.asarray(data, dtype=float)
    if x.ndim != 1 or x.size == 0 or n_bins < 1:
        raise ValueError("data phải 1D khác rỗng và n_bins >= 1.")
    counts, bin_edges = np.histogram(x, bins=n_bins)
    lower, upper = bin_edges[:-1], bin_edges[1:]
    return {"lower_bounds": lower, "upper_bounds": upper, "midpoints": 0.5 * (lower + upper), "counts": counts}


def interval_table_stats(
    lower_bounds: ArrayLike, upper_bounds: ArrayLike, counts: ArrayLike
) -> dict[str, float | int | np.ndarray]:
    lo, hi, c = np.asarray(lower_bounds, float), np.asarray(upper_bounds, float), np.asarray(counts, float)
    if lo.ndim != 1 or lo.shape != hi.shape or lo.shape != c.shape or lo.size == 0:
        raise ValueError("lower_bounds, upper_bounds, counts phải cùng kích thước 1D khác rỗng.")
    if np.any(hi <= lo):
        raise ValueError("Mọi khoảng phải thỏa lower < upper.")
    midpoints = 0.5 * (lo + hi)
    res = frequency_table_stats(midpoints, c)
    res["midpoints"] = midpoints
    return res


def multivariate_sample_stats(X: ArrayLike) -> dict[str, np.ndarray]:
    mat = np.asarray(X, dtype=float)
    if mat.ndim != 2 or mat.shape[0] < 2:
        raise ValueError("X phải là ma trận 2D có n >= 2.")
    n = mat.shape[0]
    mean_vec = np.sum(mat, axis=0) / float(n)
    centered = mat - mean_vec[None, :]
    return {
        "mean_vector": mean_vec,
        "cov_biased": (centered.T @ centered) / float(n),
        "cov_unbiased": (centered.T @ centered) / float(n - 1),
    }


def simulate_variance_bias(
    sample_size_n: int = 5,
    true_mu: float = 2.0,
    true_sigma2: float = 10.0,
    n_simulations: int = 30_000,
    seed: int = 42,
) -> dict[str, float]:
    if sample_size_n < 2 or true_sigma2 <= 0.0 or n_simulations < 100:
        raise ValueError("Yêu cầu sample_size_n >= 2, true_sigma2 > 0, n_simulations >= 100.")
    rng = np.random.default_rng(seed)
    samples = rng.normal(loc=true_mu, scale=np.sqrt(true_sigma2), size=(n_simulations, sample_size_n))
    means = np.mean(samples, axis=1, keepdims=True)
    ss = np.sum((samples - means) ** 2, axis=1)
    return {
        "sample_size_n": float(sample_size_n),
        "true_sigma2": float(true_sigma2),
        "theoretical_E_S2": float(((sample_size_n - 1.0) / sample_size_n) * true_sigma2),
        "empirical_E_S2": float(np.mean(ss / float(sample_size_n))),
        "theoretical_E_S2_unbiased": float(true_sigma2),
        "empirical_E_S2_unbiased": float(np.mean(ss / float(sample_size_n - 1))),
    }


# =====================================================================
# 6.2 Khoảng tin cậy & Mô phỏng độ phủ
# =====================================================================
def _validate_ci_params(confidence: float, side: str) -> tuple[float, str]:
    gamma = float(confidence)
    if not (0.0 < gamma < 1.0):
        raise ValueError(f"Mức tin cậy gamma phải thuộc (0, 1), nhận được {confidence}.")
    s = side.strip().lower()
    if s not in ("two-sided", "left", "right"):
        raise ValueError("side phải thuộc {'two-sided', 'left', 'right'}.")
    return 1.0 - gamma, s


def ci_mean_known_var(
    data: ArrayLike, sigma2: float, confidence: float = 0.95, side: str = "two-sided"
) -> tuple[float, float]:
    if sigma2 <= 0.0:
        raise ValueError("sigma2 phải > 0.")
    alpha, s = _validate_ci_params(confidence, side)
    stats = raw_sample_stats(data)
    n, mean_val = int(stats["n"]), float(stats["mean"])
    se = math.sqrt(float(sigma2) / n)
    if s == "two-sided":
        z = normal_ppf(1.0 - 0.5 * alpha)
        return (mean_val - z * se, mean_val + z * se)
    z = normal_ppf(1.0 - alpha)
    return (mean_val - z * se, math.inf) if s == "left" else (-math.inf, mean_val + z * se)


def ci_mean_unknown_var(
    data: ArrayLike, confidence: float = 0.95, side: str = "two-sided"
) -> tuple[float, float]:
    alpha, s = _validate_ci_params(confidence, side)
    stats = raw_sample_stats(data)
    n = int(stats["n"])
    if n < 2:
        raise ValueError("Cần ít nhất n >= 2 quan sát.")
    mean_val = float(stats["mean"])
    se = float(stats["std_unbiased"]) / math.sqrt(n)
    df = float(n - 1)
    if s == "two-sided":
        t_crit = student_t_ppf(1.0 - 0.5 * alpha, df)
        return (mean_val - t_crit * se, mean_val + t_crit * se)
    t_crit = student_t_ppf(1.0 - alpha, df)
    return (mean_val - t_crit * se, math.inf) if s == "left" else (-math.inf, mean_val + t_crit * se)


def ci_proportion(
    successes: int, n: int, confidence: float = 0.95, side: str = "two-sided", method: str = "wald"
) -> tuple[float, float]:
    if n <= 0 or successes < 0 or successes > n:
        raise ValueError("Yêu cầu n > 0 và 0 <= successes <= n.")
    alpha, s = _validate_ci_params(confidence, side)
    p_hat = float(successes) / float(n)
    z = normal_ppf(1.0 - 0.5 * alpha) if s == "two-sided" else normal_ppf(1.0 - alpha)
    m = method.strip().lower()
    if m == "wald":
        se = math.sqrt(max(p_hat * (1.0 - p_hat), 0.0) / n)
        if s == "two-sided":
            return (max(0.0, p_hat - z * se), min(1.0, p_hat + z * se))
        return (max(0.0, p_hat - z * se), 1.0) if s == "left" else (0.0, min(1.0, p_hat + z * se))
    if m == "wilson":
        z2 = z * z
        denom = 1.0 + z2 / n
        center = (p_hat + z2 / (2.0 * n)) / denom
        half = (z / denom) * math.sqrt((p_hat * (1.0 - p_hat)) / n + z2 / (4.0 * n * n))
        if s == "two-sided":
            return (max(0.0, center - half), min(1.0, center + half))
        return (max(0.0, center - half), 1.0) if s == "left" else (0.0, min(1.0, center + half))
    raise ValueError("method phải là 'wald' hoặc 'wilson'.")


def ci_variance_chi2(
    data: ArrayLike, confidence: float = 0.95, side: str = "two-sided"
) -> tuple[float, float]:
    alpha, s = _validate_ci_params(confidence, side)
    stats = raw_sample_stats(data)
    n = int(stats["n"])
    if n < 2:
        raise ValueError("Cần ít nhất n >= 2 quan sát.")
    df = float(n - 1)
    ss = df * float(stats["s2_unbiased"])
    if s == "two-sided":
        return (ss / chi2_ppf(1.0 - 0.5 * alpha, df), ss / chi2_ppf(0.5 * alpha, df))
    if s == "left":
        return (ss / chi2_ppf(1.0 - alpha, df), math.inf)
    return (0.0, ss / chi2_ppf(alpha, df))


def simulate_ci_coverage(
    confidence: float = 0.95,
    n_simulations: int = 20_000,
    n_normal: int = 25,
    n_binom: int = 200,
    true_mu: float = 5.0,
    true_sigma2: float = 4.0,
    true_p: float = 0.35,
    seed: int = 42,
) -> dict[str, float]:
    if n_simulations < 10_000:
        raise ValueError("n_simulations phải >= 10,000.")
    alpha, _ = _validate_ci_params(confidence, "two-sided")
    rng = np.random.default_rng(seed)
    sigma = math.sqrt(true_sigma2)
    norm_samples = rng.normal(loc=true_mu, scale=sigma, size=(n_simulations, n_normal))
    x_bar = np.mean(norm_samples, axis=1)
    ss = np.sum((norm_samples - x_bar[:, None]) ** 2, axis=1)
    s_prime = np.sqrt(ss / (n_normal - 1.0))

    z_two, z_one = normal_ppf(1.0 - 0.5 * alpha), normal_ppf(1.0 - alpha)
    se_known = sigma / math.sqrt(n_normal)
    df = float(n_normal - 1)
    t_two, t_one = student_t_ppf(1.0 - 0.5 * alpha, df), student_t_ppf(1.0 - alpha, df)
    se_unk = s_prime / math.sqrt(n_normal)
    chi_hi_2s, chi_lo_2s = chi2_ppf(1.0 - 0.5 * alpha, df), chi2_ppf(0.5 * alpha, df)
    chi_hi_1s, chi_lo_1s = chi2_ppf(1.0 - alpha, df), chi2_ppf(alpha, df)

    m_counts = rng.binomial(n=n_binom, p=true_p, size=n_simulations)
    p_hat = m_counts / float(n_binom)
    se_prop = np.sqrt(np.maximum(p_hat * (1.0 - p_hat), 0.0) / n_binom)
    z2 = z_two * z_two
    denom = 1.0 + z2 / n_binom
    center = (p_hat + z2 / (2.0 * n_binom)) / denom
    half = (z_two / denom) * np.sqrt((p_hat * (1.0 - p_hat)) / n_binom + z2 / (4.0 * n_binom * n_binom))

    return {
        "nominal_gamma": float(confidence),
        "n_simulations": float(n_simulations),
        "mean_known_two_sided": float(np.mean((x_bar - z_two * se_known <= true_mu) & (true_mu <= x_bar + z_two * se_known))),
        "mean_known_left": float(np.mean(x_bar - z_one * se_known <= true_mu)),
        "mean_known_right": float(np.mean(true_mu <= x_bar + z_one * se_known)),
        "mean_unknown_student_two_sided": float(np.mean((x_bar - t_two * se_unk <= true_mu) & (true_mu <= x_bar + t_two * se_unk))),
        "mean_unknown_student_left": float(np.mean(x_bar - t_one * se_unk <= true_mu)),
        "mean_unknown_student_right": float(np.mean(true_mu <= x_bar + t_one * se_unk)),
        "variance_chi2_two_sided": float(np.mean((ss / chi_hi_2s <= true_sigma2) & (true_sigma2 <= ss / chi_lo_2s))),
        "variance_chi2_left": float(np.mean(ss / chi_hi_1s <= true_sigma2)),
        "variance_chi2_right": float(np.mean(true_sigma2 <= ss / chi_lo_1s)),
        "proportion_wald_two_sided": float(np.mean((p_hat - z_two * se_prop <= true_p) & (true_p <= p_hat + z_two * se_prop))),
        "proportion_wilson_two_sided": float(np.mean((center - half <= true_p) & (true_p <= center + half))),
    }


# =====================================================================
# 6.3 Ước lượng Bình phương Bé nhất (OLS)
# =====================================================================
def ols_simple_closed_form(x: ArrayLike, y: ArrayLike) -> dict[str, float]:
    x_arr, y_arr = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x_arr.ndim != 1 or y_arr.ndim != 1 or x_arr.size < 2 or x_arr.size != y_arr.size:
        raise ValueError("x và y phải là mảng 1D cùng độ dài n >= 2.")
    x_bar, y_bar = float(np.mean(x_arr)), float(np.mean(y_arr))
    dx, dy = x_arr - x_bar, y_arr - y_bar
    ss_xx = float(np.dot(dx, dx))
    if ss_xx <= 1e-14:
        raise ValueError("Phương sai của x bằng 0.")
    b = float(np.dot(dx, dy)) / ss_xx
    a = y_bar - b * x_bar
    ss_res = float(np.sum((y_arr - (a + b * x_arr)) ** 2))
    ss_tot = float(np.dot(dy, dy))
    return {"intercept_a": a, "slope_b": b, "r2": 1.0 - ss_res / ss_tot if ss_tot > 1e-15 else 1.0, "mse": ss_res / x_arr.size}


def build_polynomial_design_matrix(x: ArrayLike, degree: int) -> np.ndarray:
    x_arr = np.asarray(x, dtype=float)
    if x_arr.ndim != 1 or x_arr.size == 0 or degree < 0:
        raise ValueError("x phải 1D khác rỗng và degree >= 0.")
    return np.column_stack([x_arr**k for k in range(degree + 1)])


def ols_normal_equation(X: ArrayLike, y: ArrayLike, fit_intercept: bool = True) -> dict[str, np.ndarray | float]:
    X_mat = np.asarray(X, dtype=float)
    y_vec = np.asarray(y, dtype=float)
    if X_mat.ndim == 1:
        X_mat = X_mat[:, None]
    if X_mat.ndim != 2 or y_vec.ndim != 1 or X_mat.shape[0] != y_vec.size:
        raise ValueError("Kích thước X và y không hợp lệ.")
    n = X_mat.shape[0]
    X_design = np.column_stack([np.ones(n, dtype=float), X_mat]) if fit_intercept else X_mat
    if n < X_design.shape[1]:
        raise ValueError("Số quan sát n nhỏ hơn số tham số.")
    xtx_inv = gauss_jordan_inverse(X_design.T @ X_design)
    beta_hat = xtx_inv @ (X_design.T @ y_vec)
    y_pred = X_design @ beta_hat
    return {"coefficients": beta_hat, "predictions": y_pred, "mse": float(np.mean((y_vec - y_pred) ** 2)), "xtx_inverse": xtx_inv}


def ols_gradient_optimization(
    X: ArrayLike,
    y: ArrayLike,
    fit_intercept: bool = True,
    use_numerical_grad: bool = False,
    max_iter: int = 3_000,
    tol: float = 1e-10,
) -> dict[str, object]:
    X_mat = np.asarray(X, dtype=float)
    y_vec = np.asarray(y, dtype=float)
    if X_mat.ndim == 1:
        X_mat = X_mat[:, None]
    n, d = X_mat.shape
    if fit_intercept:
        col_means = np.mean(X_mat, axis=0)
        col_stds = np.where(np.std(X_mat, axis=0) > 1e-12, np.std(X_mat, axis=0), 1.0)
        Z = np.column_stack([np.ones(n, dtype=float), (X_mat - col_means) / col_stds])
    else:
        col_means = np.zeros(d, dtype=float)
        col_stds = np.where(np.std(X_mat, axis=0) > 1e-12, np.std(X_mat, axis=0), 1.0)
        Z = X_mat / col_stds

    def loss_fn(w: np.ndarray) -> float:
        r = Z @ w - y_vec
        return 0.5 * float(np.dot(r, r)) / float(n)

    def analytic_grad(w: np.ndarray) -> np.ndarray:
        return (Z.T @ (Z @ w - y_vec)) / float(n)

    init_w = np.zeros(Z.shape[1], dtype=float)
    grad_diff = float(np.max(np.abs(analytic_grad(init_w) - numerical_gradient(loss_fn, init_w))))
    opt_res = gradient_descent(
        loss_fn=loss_fn,
        init_theta=init_w,
        grad_fn=None if use_numerical_grad else analytic_grad,
        lr=1.0,
        max_iter=max_iter,
        tol=tol,
    )
    w_opt = np.asarray(opt_res["theta"], dtype=float)
    if fit_intercept:
        slopes = w_opt[1:] / col_stds
        beta_orig = np.concatenate([[w_opt[0] - float(np.dot(col_means, slopes))], slopes])
    else:
        beta_orig = w_opt / col_stds
    return {
        "coefficients": beta_orig,
        "iterations": opt_res["iterations"],
        "converged": opt_res["converged"],
        "grad_check_max_diff": grad_diff,
    }


def ols_polynomial_fit(x: ArrayLike, y: ArrayLike, degree: int) -> dict[str, object]:
    X_poly = build_polynomial_design_matrix(x, degree)[:, 1:] if degree >= 1 else np.empty((len(np.asarray(x)), 0))
    ne_res = ols_normal_equation(X_poly, y, fit_intercept=True)
    gd_res = ols_gradient_optimization(X_poly, y, fit_intercept=True)
    return {
        "coefficients_asc": ne_res["coefficients"],
        "coefficients_desc": ne_res["coefficients"][::-1],
        "coefficients_grad_asc": gd_res["coefficients"],
        "mse": ne_res["mse"],
    }


# =====================================================================
# 6.4 Ước lượng Hợp lý Cực đại (MLE)
# =====================================================================
def mle_normal_1d(data: ArrayLike, verify_numeric: bool = True) -> dict[str, object]:
    x = np.asarray(data, dtype=float)
    if x.ndim != 1 or x.size < 2:
        raise ValueError("data phải là mảng 1D có ít nhất 2 phần tử.")
    n = float(x.size)
    mu_hat = float(np.mean(x))
    sigma2_hat = float(np.mean((x - mu_hat) ** 2))
    if sigma2_hat <= 0.0:
        raise ValueError("Phương sai mẫu bằng 0.")
    result: dict[str, object] = {"mu_mle": mu_hat, "sigma2_mle": sigma2_hat}
    if verify_numeric:
        def log_lik(theta: np.ndarray) -> float:
            mu_c, eta = float(theta[0]), float(theta[1])
            s2 = math.exp(max(min(eta, 50.0), -50.0))
            return -0.5 * n * math.log(2.0 * math.pi) - 0.5 * n * math.log(s2) - 0.5 * float(np.sum((x - mu_c) ** 2)) / s2
        opt = gradient_ascent(log_lik, init_theta=[mu_hat + 1.2, math.log(sigma2_hat * 1.8)], lr=0.2)
        th = np.asarray(opt["theta"], dtype=float)
        result["mu_numeric"] = float(th[0])
        result["sigma2_numeric"] = float(math.exp(th[1]))
    return result


def mle_multivariate_normal(X: ArrayLike, verify_numeric: bool = False) -> dict[str, object]:
    mat = np.asarray(X, dtype=float)
    if mat.ndim != 2 or mat.shape[0] <= mat.shape[1]:
        raise ValueError("X phải là ma trận (n, d) với n > d.")
    n, d = mat.shape
    mu_hat = np.mean(mat, axis=0)
    centered = mat - mu_hat[None, :]
    cov_hat = (centered.T @ centered) / float(n)
    L_hat = cholesky_spd(cov_hat)
    log_det = 2.0 * float(np.sum(np.log(np.diag(L_hat))))
    cov_inv = gauss_jordan_inverse(cov_hat)
    quad = float(np.sum((centered @ cov_inv) * centered))
    res: dict[str, object] = {
        "mu_mle": mu_hat,
        "cov_mle": cov_hat,
        "max_log_likelihood": -0.5 * n * (d * math.log(2.0 * math.pi) + log_det) - 0.5 * quad,
    }
    if verify_numeric:
        tril_idx = np.tril_indices(d)
        def unpack(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            L = np.zeros((d, d), dtype=float)
            L[tril_idx] = theta[d:]
            diag_i = np.arange(d)
            L[diag_i, diag_i] = np.exp(np.clip(np.diag(L), -20.0, 20.0))
            return theta[:d], L
        def mvn_ll(theta: np.ndarray) -> float:
            m_vec, L = unpack(theta)
            try:
                L_inv = gauss_jordan_inverse(L, pivot_tol=1e-14)
            except ValueError:
                return -math.inf
            ld = 2.0 * float(np.sum(np.log(np.diag(L))))
            w = (mat - m_vec[None, :]) @ L_inv.T
            return -0.5 * (d * math.log(2.0 * math.pi) + ld) - 0.5 * float(np.sum(w * w)) / float(n)
        L_init = cholesky_spd(np.diag(np.var(mat, axis=0) + 1e-3))
        raw_chol = L_init[tril_idx].copy()
        for k, (r, c) in enumerate(zip(*tril_idx)):
            if r == c:
                raw_chol[k] = math.log(L_init[r, c] * 1.3)
        opt = gradient_ascent(mvn_ll, init_theta=np.concatenate([mu_hat + 0.5, raw_chol]), lr=0.5, max_iter=2_500, tol=1e-8)
        m_num, L_num = unpack(np.asarray(opt["theta"], dtype=float))
        res["mu_numeric"] = m_num
        res["cov_numeric"] = L_num @ L_num.T
    return res


def mle_categorical(data: ArrayLike, n_categories: int | None = None, verify_numeric: bool = True) -> dict[str, object]:
    arr = np.asarray(data, dtype=int)
    if arr.ndim != 1 or arr.size == 0 or np.any(arr < 0):
        raise ValueError("data phải là mảng 1D các chỉ số nguyên không âm.")
    K = int(np.max(arr)) + 1 if n_categories is None else int(n_categories)
    if K <= int(np.max(arr)):
        raise ValueError("n_categories phải lớn hơn mọi chỉ số trong data.")
    counts = np.bincount(arr, minlength=K).astype(float)
    res: dict[str, object] = {"probs_mle": counts / float(arr.size), "counts": counts}
    if verify_numeric and K >= 2:
        def cat_ll(z_free: np.ndarray) -> float:
            z_full = np.append(z_free, 0.0)
            z_shift = z_full - np.max(z_full)
            return float(np.dot(counts, z_shift - math.log(float(np.sum(np.exp(z_shift))))))
        opt = gradient_ascent(cat_ll, init_theta=np.zeros(K - 1, dtype=float), lr=0.5, tol=1e-9)
        z_opt = np.append(np.asarray(opt["theta"], dtype=float), 0.0)
        z_opt -= np.max(z_opt)
        exp_z = np.exp(z_opt)
        res["probs_numeric"] = exp_z / np.sum(exp_z)
    return res


def mle_binomial(data: ArrayLike, n_trials_m: int, verify_numeric: bool = True) -> dict[str, float]:
    x = np.asarray(data, dtype=float)
    if x.ndim != 1 or x.size == 0 or n_trials_m <= 0 or np.any((x < 0) | (x > n_trials_m)):
        raise ValueError("Dữ liệu Binomial không hợp lệ.")
    total_s, total_t = float(np.sum(x)), float(x.size * n_trials_m)
    p_mle = total_s / total_t
    res = {"p_mle": p_mle}
    if verify_numeric and 0.0 < p_mle < 1.0:
        def binom_ll(theta: np.ndarray) -> float:
            eta = float(np.clip(theta[0], -30.0, 30.0))
            p_c = 1.0 / (1.0 + math.exp(-eta))
            return total_s * math.log(p_c) + (total_t - total_s) * math.log(1.0 - p_c)
        opt = gradient_ascent(binom_ll, init_theta=[0.0], lr=0.1)
        res["p_numeric"] = 1.0 / (1.0 + math.exp(-float(np.asarray(opt["theta"])[0])))
    return res


def mle_poisson(data: ArrayLike, verify_numeric: bool = True) -> dict[str, float]:
    x = np.asarray(data, dtype=float)
    if x.ndim != 1 or x.size == 0 or np.any(x < 0):
        raise ValueError("Mẫu Poisson phải 1D không âm.")
    lam_mle = float(np.mean(x))
    res = {"lam_mle": lam_mle}
    if verify_numeric and lam_mle > 0.0:
        n, sum_x = float(x.size), float(np.sum(x))
        def pois_ll(theta: np.ndarray) -> float:
            eta = float(np.clip(theta[0], -30.0, 30.0))
            return -n * math.exp(eta) + sum_x * eta
        opt = gradient_ascent(pois_ll, init_theta=[0.0], lr=0.1)
        res["lam_numeric"] = math.exp(float(np.asarray(opt["theta"])[0]))
    return res


def mle_exponential(data: ArrayLike, verify_numeric: bool = True) -> dict[str, float]:
    x = np.asarray(data, dtype=float)
    if x.ndim != 1 or x.size == 0 or np.any(x < 0.0):
        raise ValueError("Mẫu phân phối Mũ phải 1D không âm.")
    mean_x = float(np.mean(x))
    if mean_x <= 0.0:
        raise ValueError("Trung bình mẫu bằng 0.")
    res = {"lam_mle": 1.0 / mean_x}
    if verify_numeric:
        n, sum_x = float(x.size), float(np.sum(x))
        def exp_ll(theta: np.ndarray) -> float:
            eta = float(np.clip(theta[0], -30.0, 30.0))
            return n * eta - math.exp(eta) * sum_x
        opt = gradient_ascent(exp_ll, init_theta=[0.0], lr=0.1)
        res["lam_numeric"] = math.exp(float(np.asarray(opt["theta"])[0]))
    return res


def simulate_mle_error_rate(
    true_lam: float = 2.0,
    sample_sizes: tuple[int, ...] = (50, 200, 800, 3_200, 12_800),
    n_trials: int = 200,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    rmses = []
    for n in sample_sizes:
        samples = rng.exponential(scale=1.0 / true_lam, size=(n_trials, n))
        lam_hats = 1.0 / np.mean(samples, axis=1)
        rmses.append(float(np.sqrt(np.mean((lam_hats - true_lam) ** 2))))
    n_arr = np.asarray(sample_sizes, dtype=float)
    return {"sample_sizes": n_arr, "rmse": np.asarray(rmses, dtype=float), "theoretical_se": true_lam / np.sqrt(n_arr)}


# =====================================================================
# 6.5 MAP Beta–Bernoulli
# =====================================================================
def beta_pdf(theta: ArrayLike, alpha: float, beta: float) -> np.ndarray:
    if alpha <= 0.0 or beta <= 0.0:
        raise ValueError("alpha và beta phải > 0.")
    th = np.asarray(theta, dtype=float)
    log_norm = log_gamma(alpha + beta) - log_gamma(alpha) - log_gamma(beta)
    out = np.zeros_like(th, dtype=float)
    interior = (th > 0.0) & (th < 1.0)
    if np.any(interior):
        ti = th[interior]
        out[interior] = np.exp(log_norm + (alpha - 1.0) * np.log(ti) + (beta - 1.0) * np.log(1.0 - ti))
    if alpha == 1.0 and beta == 1.0:
        out[(th == 0.0) | (th == 1.0)] = 1.0
    elif alpha == 1.0:
        out[th == 0.0] = math.exp(log_norm)
    elif beta == 1.0:
        out[th == 1.0] = math.exp(log_norm)
    return out


def map_beta_bernoulli(
    m_successes: int, n_trials: int, alpha: float = 2.0, beta: float = 2.0
) -> dict[str, float]:
    if n_trials <= 0 or m_successes < 0 or m_successes > n_trials or alpha <= 0.0 or beta <= 0.0:
        raise ValueError("Tham số đầu vào không hợp lệ.")
    alpha_post = float(m_successes) + float(alpha)
    beta_post = float(n_trials - m_successes) + float(beta)
    if alpha_post < 1.0 or beta_post < 1.0 or (alpha_post + beta_post <= 2.0):
        raise ValueError("Hậu nghiệm Beta có mốt suy biến ở biên.")
    theta_mle = float(m_successes) / float(n_trials)
    theta_map = (alpha_post - 1.0) / (alpha_post + beta_post - 2.0)
    return {
        "theta_mle": theta_mle,
        "theta_map": theta_map,
        "posterior_mean": alpha_post / (alpha_post + beta_post),
        "alpha_post": alpha_post,
        "beta_post": beta_post,
        "abs_diff_map_mle": abs(theta_map - theta_mle),
    }


def study_prior_influence(
    true_theta: float = 0.7,
    sample_sizes: tuple[int, ...] = (5, 15, 50, 200, 1_000, 5_000),
    priors: tuple[tuple[float, float], ...] = ((1.0, 1.0), (3.0, 3.0), (2.0, 8.0)),
    seed: int = 42,
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    stream = rng.binomial(1, true_theta, size=max(sample_sizes))
    records: list[dict[str, float]] = []
    for n in sample_sizes:
        m = int(np.sum(stream[:n]))
        row: dict[str, float] = {"n": float(n), "m": float(m), "mle": m / float(n)}
        for a, b in priors:
            row[f"map_Beta({a:.0f},{b:.0f})"] = map_beta_bernoulli(m, n, alpha=a, beta=b)["theta_map"]
        records.append(row)
    return {"true_theta": true_theta, "records": records}


# =====================================================================
# 6.6 Bài tự đặt: Pin EV, Bộ phân loại sinh Gaussian & Ridge-MAP
# =====================================================================
def ev_battery_ci_and_coverage_experiment(
    true_mu: float = 480.0,
    true_sigma: float = 15.0,
    sample_n: int = 25,
    small_n: int = 6,
    confidence: float = 0.95,
    n_simulations: int = 20_000,
    seed: int = 2026,
) -> dict[str, object]:
    if n_simulations < 10_000:
        raise ValueError("n_simulations phải >= 10,000.")
    rng = np.random.default_rng(seed)
    single_sample = rng.normal(loc=true_mu, scale=true_sigma, size=sample_n)
    ci_mu = ci_mean_unknown_var(single_sample, confidence=confidence, side="two-sided")
    ci_var = ci_variance_chi2(single_sample, confidence=confidence, side="two-sided")
    alpha = 1.0 - confidence

    sim_mat = rng.normal(loc=true_mu, scale=true_sigma, size=(n_simulations, sample_n))
    xb = np.mean(sim_mat, axis=1)
    sp_arr = np.sqrt(np.sum((sim_mat - xb[:, None]) ** 2, axis=1) / (sample_n - 1.0))
    t_crit = student_t_ppf(1.0 - 0.5 * alpha, sample_n - 1.0)
    cov_student = float(np.mean(np.abs(xb - true_mu) <= t_crit * sp_arr / math.sqrt(sample_n)))

    small_mat = rng.normal(loc=true_mu, scale=true_sigma, size=(n_simulations, small_n))
    xb_s = np.mean(small_mat, axis=1)
    sp_s = np.sqrt(np.sum((small_mat - xb_s[:, None]) ** 2, axis=1) / (small_n - 1.0))
    t_small = student_t_ppf(1.0 - 0.5 * alpha, small_n - 1.0)
    z_naive = normal_ppf(1.0 - 0.5 * alpha)
    return {
        "single_sample": single_sample,
        "sample_mean": float(np.mean(single_sample)),
        "sample_var_unbiased": float(np.var(single_sample, ddof=1)),
        "ci_mean_95": ci_mu,
        "ci_var_95": ci_var,
        "coverage_student_n25": cov_student,
        "coverage_small_n_student": float(np.mean(np.abs(xb_s - true_mu) <= t_small * sp_s / math.sqrt(small_n))),
        "coverage_small_n_naive_z": float(np.mean(np.abs(xb_s - true_mu) <= z_naive * sp_s / math.sqrt(small_n))),
    }


class GaussianGenerativeClassifier:
    """Bộ phân loại sinh Gaussian (QDA bằng MLE + Quy tắc Bayes)."""

    def __init__(self, reg_eps: float = 1e-8, unbiased_cov: bool = False) -> None:
        self.reg_eps = float(reg_eps)
        self.unbiased_cov = bool(unbiased_cov)
        self.classes_: np.ndarray | None = None
        self.log_priors_: np.ndarray | None = None
        self.means_: list[np.ndarray] | None = None
        self.covs_: list[np.ndarray] | None = None
        self.cov_invs_: list[np.ndarray] | None = None
        self.log_dets_: list[float] | None = None

    def fit(self, X: ArrayLike, y: ArrayLike) -> "GaussianGenerativeClassifier":
        X_mat, y_vec = np.asarray(X, dtype=float), np.asarray(y)
        if X_mat.ndim != 2 or y_vec.ndim != 1 or X_mat.shape[0] != y_vec.size:
            raise ValueError("Kích thước X và y không hợp lệ.")
        n_samples, d = X_mat.shape
        self.classes_, y_idx = np.unique(y_vec, return_inverse=True)
        self.log_priors_ = np.empty(self.classes_.size, dtype=float)
        self.means_, self.covs_, self.cov_invs_, self.log_dets_ = [], [], [], []
        eye_reg = self.reg_eps * np.eye(d, dtype=float)
        for k in range(self.classes_.size):
            X_k = X_mat[y_idx == k]
            n_k = X_k.shape[0]
            if n_k <= d:
                raise ValueError(f"Lớp {self.classes_[k]} có quá ít mẫu ({n_k} <= {d}).")
            self.log_priors_[k] = math.log(float(n_k) / float(n_samples))
            mle_k = mle_multivariate_normal(X_k, verify_numeric=False)
            mu_k = np.asarray(mle_k["mu_mle"], dtype=float)
            cov_k = np.asarray(mle_k["cov_mle"], dtype=float)
            if self.unbiased_cov:
                cov_k = cov_k * (float(n_k) / float(n_k - 1))
            cov_k = cov_k + eye_reg
            L_k = cholesky_spd(cov_k)
            self.means_.append(mu_k)
            self.covs_.append(cov_k)
            self.cov_invs_.append(gauss_jordan_inverse(cov_k))
            self.log_dets_.append(2.0 * float(np.sum(np.log(np.diag(L_k)))))
        return self

    def predict_log_joint(self, X: ArrayLike) -> np.ndarray:
        if self.classes_ is None or self.log_priors_ is None or self.means_ is None or self.cov_invs_ is None or self.log_dets_ is None:
            raise RuntimeError("Hãy gọi fit(X, y) trước.")
        X_mat = np.asarray(X, dtype=float)
        n_samples, d = X_mat.shape
        scores = np.empty((n_samples, self.classes_.size), dtype=float)
        const_term = -0.5 * d * math.log(2.0 * math.pi)
        for k in range(self.classes_.size):
            diff = X_mat - self.means_[k][None, :]
            mahal_sq = np.sum((diff @ self.cov_invs_[k]) * diff, axis=1)
            scores[:, k] = self.log_priors_[k] + const_term - 0.5 * self.log_dets_[k] - 0.5 * mahal_sq
        return scores

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        scores = self.predict_log_joint(X)
        exp_s = np.exp(scores - np.max(scores, axis=1, keepdims=True))
        return exp_s / np.sum(exp_s, axis=1, keepdims=True)

    def predict(self, X: ArrayLike) -> np.ndarray:
        assert self.classes_ is not None
        return self.classes_[np.argmax(self.predict_log_joint(X), axis=1)]


def linear_regression_mle_map_ridge(
    X: ArrayLike,
    y: ArrayLike,
    noise_sigma2: float = 1.0,
    prior_tau2: float = 0.5,
    fit_intercept: bool = True,
) -> dict[str, np.ndarray | float]:
    if noise_sigma2 <= 0.0 or prior_tau2 <= 0.0:
        raise ValueError("noise_sigma2 và prior_tau2 phải > 0.")
    X_mat, y_vec = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    if X_mat.ndim == 1:
        X_mat = X_mat[:, None]
    n = X_mat.shape[0]
    X_des = np.column_stack([np.ones(n, dtype=float), X_mat]) if fit_intercept else X_mat
    p = X_des.shape[1]
    lam_ridge = float(noise_sigma2) / float(prior_tau2)
    penalty = np.eye(p, dtype=float)
    if fit_intercept:
        penalty[0, 0] = 0.0
    xtx, xty = X_des.T @ X_des, X_des.T @ y_vec
    return {
        "lambda_ridge": lam_ridge,
        "beta_mle": gauss_jordan_inverse(xtx) @ xty,
        "beta_map": gauss_jordan_inverse(xtx + lam_ridge * penalty) @ xty,
    }
