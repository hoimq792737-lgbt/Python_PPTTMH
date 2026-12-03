"""Bài 4.3: Hàm PMF/PDF/CDF tự cài cho 5 phân phối và bộ sinh mẫu biến đổi ngược.

Các phân phối được cài đặt từ đầu (không gọi scipy.stats hay math.erf):
1. Nhị thức: Binomial(n, p)
2. Poisson: Poisson(lam)
3. Chuẩn: Normal(mu, sigma) — dùng hàm lỗi erf tự cài độ chính xác ~1e-15
4. Đều liên tục: Uniform(a, b) + sinh mẫu biến đổi ngược
5. Mũ: Exponential(lam) + sinh mẫu biến đổi ngược
"""

from __future__ import annotations

import math
import numpy as np
from numpy.typing import ArrayLike

from .combinatorics import binomial_prob, log_factorial


def _format_output(arr: np.ndarray, is_scalar: bool) -> float | np.ndarray:
    """Trả về float nếu đầu vào là vô hướng, ngược lại trả về np.ndarray."""
    if is_scalar:
        return float(arr.item())
    return arr


def erf_approx(z: ArrayLike) -> float | np.ndarray:
    """Tính hàm lỗi erf(z) = (2/sqrt(pi)) * int_0^z exp(-t^2) dt tự cài độ chính xác ~1e-15.

    Phương pháp kết hợp giải tích:
    - Với |z| <= 3.5: Khai triển chuỗi Maclaurin 50 số hạng hội tụ máy.
    - Với |z| > 3.5: Phân số liên tục Legendre cho erfc(|z|), sau đó erf(z) = sign(z)*(1 - erfc(|z|)).
    """
    is_scalar = np.ndim(z) == 0
    z_arr = np.atleast_1d(np.asarray(z, dtype=float))
    abs_z = np.abs(z_arr)
    sign_z = np.where(z_arr >= 0.0, 1.0, -1.0)
    out = np.empty_like(z_arr)

    # Miền 1: |z| <= 3.5 dùng chuỗi lũy thừa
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

    # Miền 2: |z| > 3.5 dùng phân số liên tục Legendre cho erfc(|z|)
    mask_large = ~mask_small
    if np.any(mask_large):
        zl = abs_z[mask_large]
        # Tính ngược phân số liên tục: f = z + (1/2)/(z + 1/(z + (3/2)/(z + ...)))
        cf = np.zeros_like(zl)
        for k in range(40, 0, -1):
            cf = (0.5 * k) / (zl + cf)
        erfc_val = np.exp(-zl * zl) / (math.sqrt(math.pi) * (zl + cf))
        out[mask_large] = sign_z[mask_large] * (1.0 - erfc_val)

    return _format_output(out, is_scalar)


# =====================================================================
# 1. Phân phối Nhị thức Binomial(n, p)
# =====================================================================
def binomial_pmf(k: ArrayLike, n: int, p: float) -> float | np.ndarray:
    """Hàm khối lượng xác suất (PMF) tự cài cho X ~ Binomial(n, p)."""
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
    """Hàm phân phối tích lũy (CDF) tự cài cho X ~ Binomial(n, p)."""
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


# =====================================================================
# 2. Phân phối Poisson(lam)
# =====================================================================
def poisson_pmf(k: ArrayLike, lam: float) -> float | np.ndarray:
    """Hàm khối lượng xác suất (PMF) tự cài cho X ~ Poisson(lam) bằng log-space."""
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
    """Hàm phân phối tích lũy (CDF) tự cài cho X ~ Poisson(lam)."""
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


# =====================================================================
# 3. Phân phối Chuẩn Normal(mu, sigma^2)
# =====================================================================
def normal_pdf(x: ArrayLike, mu: float = 0.0, sigma: float = 1.0) -> float | np.ndarray:
    """Hàm mật độ xác suất (PDF) tự cài cho X ~ N(mu, sigma^2)."""
    mu_val = float(mu)
    sigma_val = float(sigma)
    if sigma_val <= 0.0 or math.isnan(sigma_val):
        raise ValueError(f"Độ lệch chuẩn sigma phải > 0, nhận được {sigma}.")

    is_scalar = np.ndim(x) == 0
    x_arr = np.atleast_1d(np.asarray(x, dtype=float))
    z = (x_arr - mu_val) / sigma_val
    pdf = np.exp(-0.5 * z * z) / (sigma_val * math.sqrt(2.0 * math.pi))
    return _format_output(pdf, is_scalar)


def normal_cdf(x: ArrayLike, mu: float = 0.0, sigma: float = 1.0) -> float | np.ndarray:
    """Hàm phân phối tích lũy (CDF) tự cài cho X ~ N(mu, sigma^2) qua erf_approx."""
    mu_val = float(mu)
    sigma_val = float(sigma)
    if sigma_val <= 0.0 or math.isnan(sigma_val):
        raise ValueError(f"Độ lệch chuẩn sigma phải > 0, nhận được {sigma}.")

    is_scalar = np.ndim(x) == 0
    x_arr = np.atleast_1d(np.asarray(x, dtype=float))
    scaled = (x_arr - mu_val) / (sigma_val * math.sqrt(2.0))
    cdf = 0.5 * (1.0 + np.asarray(erf_approx(scaled), dtype=float))
    return _format_output(np.clip(cdf, 0.0, 1.0), is_scalar)


# =====================================================================
# 4. Phân phối Đều liên tục Uniform(a, b) & Biến đổi ngược
# =====================================================================
def uniform_pdf(x: ArrayLike, a: float = 0.0, b: float = 1.0) -> float | np.ndarray:
    """Hàm mật độ xác suất (PDF) tự cài cho X ~ Uniform(a, b)."""
    a_val, b_val = float(a), float(b)
    if not (a_val < b_val):
        raise ValueError(f"Yêu cầu a < b, nhận được a = {a}, b = {b}.")

    is_scalar = np.ndim(x) == 0
    x_arr = np.atleast_1d(np.asarray(x, dtype=float))
    pdf = np.where((x_arr >= a_val) & (x_arr <= b_val), 1.0 / (b_val - a_val), 0.0)
    return _format_output(pdf, is_scalar)


def uniform_cdf(x: ArrayLike, a: float = 0.0, b: float = 1.0) -> float | np.ndarray:
    """Hàm phân phối tích lũy (CDF) tự cài cho X ~ Uniform(a, b)."""
    a_val, b_val = float(a), float(b)
    if not (a_val < b_val):
        raise ValueError(f"Yêu cầu a < b, nhận được a = {a}, b = {b}.")

    is_scalar = np.ndim(x) == 0
    x_arr = np.atleast_1d(np.asarray(x, dtype=float))
    cdf = np.clip((x_arr - a_val) / (b_val - a_val), 0.0, 1.0)
    return _format_output(cdf, is_scalar)


def sample_uniform_inverse(
    size: int,
    a: float = 0.0,
    b: float = 1.0,
    seed: int | None = 42,
) -> np.ndarray:
    """Sinh mẫu Uniform(a, b) bằng phương pháp biến đổi ngược: X = F^{-1}(U) = a + (b - a)*U."""
    if size <= 0:
        raise ValueError("size phải > 0.")
    a_val, b_val = float(a), float(b)
    if not (a_val < b_val):
        raise ValueError("Yêu cầu a < b.")

    rng = np.random.default_rng(seed)
    u = rng.random(size)  # U ~ Uniform[0, 1)
    return a_val + (b_val - a_val) * u


# =====================================================================
# 5. Phân phối Mũ Exponential(lam) & Biến đổi ngược
# =====================================================================
def exponential_pdf(x: ArrayLike, lam: float = 1.0) -> float | np.ndarray:
    """Hàm mật độ xác suất (PDF) tự cài cho X ~ Exponential(lam): f(x) = lam * exp(-lam * x)."""
    lam_val = float(lam)
    if lam_val <= 0.0 or math.isnan(lam_val):
        raise ValueError(f"Tham số tốc độ lam phải > 0, nhận được {lam}.")

    is_scalar = np.ndim(x) == 0
    x_arr = np.atleast_1d(np.asarray(x, dtype=float))
    pdf = np.where(x_arr >= 0.0, lam_val * np.exp(-lam_val * np.maximum(x_arr, 0.0)), 0.0)
    return _format_output(pdf, is_scalar)


def exponential_cdf(x: ArrayLike, lam: float = 1.0) -> float | np.ndarray:
    """Hàm phân phối tích lũy (CDF) tự cài cho X ~ Exponential(lam): F(x) = 1 - exp(-lam * x)."""
    lam_val = float(lam)
    if lam_val <= 0.0 or math.isnan(lam_val):
        raise ValueError(f"Tham số tốc độ lam phải > 0, nhận được {lam}.")

    is_scalar = np.ndim(x) == 0
    x_arr = np.atleast_1d(np.asarray(x, dtype=float))
    cdf = np.where(x_arr >= 0.0, 1.0 - np.exp(-lam_val * np.maximum(x_arr, 0.0)), 0.0)
    return _format_output(cdf, is_scalar)


def sample_exponential_inverse(
    size: int,
    lam: float = 1.0,
    seed: int | None = 42,
) -> np.ndarray:
    """Sinh mẫu Exponential(lam) bằng phương pháp biến đổi ngược: X = -ln(1 - U) / lam.

    Vì U thuộc [0, 1), đại lượng (1 - U) thuộc (0, 1], đảm bảo ln(1 - U) luôn xác định hữu hạn.
    """
    if size <= 0:
        raise ValueError("size phải > 0.")
    lam_val = float(lam)
    if lam_val <= 0.0 or math.isnan(lam_val):
        raise ValueError("lam phải > 0.")

    rng = np.random.default_rng(seed)
    u = rng.random(size)
    return -np.log(1.0 - u) / lam_val
