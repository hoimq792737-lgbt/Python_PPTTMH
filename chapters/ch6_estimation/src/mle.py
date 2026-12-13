"""Bài 6.4: Ước lượng Hợp lý Cực đại (MLE) & Đối chiếu tối ưu số Gradient Ascent (Chương 5).

Cài đặt công thức đóng và kiểm chứng bằng cực đại hóa log-hợp lý số học cho:
1. Phân phối Chuẩn 1 chiều N(mu, sigma^2)
2. Phân phối Chuẩn nhiều chiều N_d(mu, Lambda)
3. Phân phối Categorical(lambda_1, ..., lambda_K)
4. Phân phối Nhị thức B(m, p), Poisson(lam) và Mũ Exp(lam)
"""

from __future__ import annotations

import math
import numpy as np
from numpy.typing import ArrayLike

from .foundations_ch1_3_5 import cholesky_spd, gauss_jordan_inverse, gradient_ascent


# =====================================================================
# 1. Phân phối Chuẩn 1 chiều
# =====================================================================
def mle_normal_1d(data: ArrayLike, verify_numeric: bool = True) -> dict[str, object]:
    """MLE cho N(mu, sigma^2): mu_hat = X_bar, sigma2_hat = S^2 = (1/n) sum (X_i - X_bar)^2."""
    x = np.asarray(data, dtype=float)
    if x.ndim != 1 or x.size < 2:
        raise ValueError("data phải là mảng 1D có ít nhất 2 phần tử.")

    n = float(x.size)
    mu_hat = float(np.mean(x))
    sigma2_hat = float(np.mean((x - mu_hat) ** 2))
    if sigma2_hat <= 0.0:
        raise ValueError("Phương sai mẫu bằng 0 (dữ liệu hằng), log-likelihood suy biến.")

    result: dict[str, object] = {
        "mu_mle": mu_hat,
        "sigma2_mle": sigma2_hat,
    }

    if verify_numeric:
        # Tham số hóa không ràng buộc: theta = [mu, eta] với sigma^2 = exp(eta) > 0
        def log_lik(theta: np.ndarray) -> float:
            mu_c, eta = float(theta[0]), float(theta[1])
            s2 = math.exp(max(min(eta, 50.0), -50.0))
            ss = float(np.sum((x - mu_c) ** 2))
            return -0.5 * n * math.log(2.0 * math.pi) - 0.5 * n * math.log(s2) - 0.5 * ss / s2

        opt = gradient_ascent(log_lik, init_theta=[mu_hat + 1.2, math.log(sigma2_hat * 1.8)], lr=0.2)
        th_opt = np.asarray(opt["theta"], dtype=float)
        result["mu_numeric"] = float(th_opt[0])
        result["sigma2_numeric"] = float(math.exp(th_opt[1]))

    return result


# =====================================================================
# 2. Phân phối Chuẩn nhiều chiều
# =====================================================================
def mle_multivariate_normal(X: ArrayLike, verify_numeric: bool = False) -> dict[str, object]:
    """MLE cho N_d(mu, Lambda): mu_hat = X_bar, Lambda_hat = (1/n) (X - X_bar)^T (X - X_bar)."""
    mat = np.asarray(X, dtype=float)
    if mat.ndim != 2 or mat.shape[0] <= mat.shape[1]:
        raise ValueError("X phải là ma trận (n, d) với n > d để Lambda_hat khả nghịch.")

    n, d = mat.shape
    mu_hat = np.mean(mat, axis=0)
    centered = mat - mu_hat[None, :]
    cov_hat = (centered.T @ centered) / float(n)

    # Tính giá trị log-likelihood cực đại bằng Cholesky tự cài
    L_hat = cholesky_spd(cov_hat)
    log_det = 2.0 * float(np.sum(np.log(np.diag(L_hat))))
    cov_inv = gauss_jordan_inverse(cov_hat)
    quad = float(np.sum((centered @ cov_inv) * centered))
    max_ll = -0.5 * n * (d * math.log(2.0 * math.pi) + log_det) - 0.5 * quad

    res: dict[str, object] = {
        "mu_mle": mu_hat,
        "cov_mle": cov_hat,
        "max_log_likelihood": max_ll,
    }

    if verify_numeric:
        # Tham số hóa Cholesky đảm bảo xác định dương: Sigma = L(phi) @ L(phi)^T
        tril_idx = np.tril_indices(d)
        n_chol = len(tril_idx[0])

        def unpack_params(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            m_vec = theta[:d]
            L = np.zeros((d, d), dtype=float)
            L[tril_idx] = theta[d:]
            # Đường chéo của L dùng hàm mũ để luôn dương ngặt
            diag_i = np.arange(d)
            L[diag_i, diag_i] = np.exp(np.clip(np.diag(L), -20.0, 20.0))
            return m_vec, L

        def mvn_ll(theta: np.ndarray) -> float:
            m_vec, L = unpack_params(theta)
            try:
                L_inv = gauss_jordan_inverse(L, pivot_tol=1e-14)
            except ValueError:
                return -math.inf
            ld = 2.0 * float(np.sum(np.log(np.diag(L))))
            diff = mat - m_vec[None, :]
            whitened = diff @ L_inv.T
            q = float(np.sum(whitened * whitened))
            # Tối ưu trung bình log-likelihood (1/n) giúp gradient chuẩn hóa ổn định với mọi cỡ mẫu n
            return -0.5 * (d * math.log(2.0 * math.pi) + ld) - 0.5 * q / float(n)

        L_init = cholesky_spd(np.diag(np.var(mat, axis=0) + 1e-3))
        raw_chol = L_init[tril_idx].copy()
        for k, (r, c) in enumerate(zip(*tril_idx)):
            if r == c:
                raw_chol[k] = math.log(L_init[r, c] * 1.3)
        init_th = np.concatenate([mu_hat + 0.5, raw_chol])
        opt = gradient_ascent(mvn_ll, init_theta=init_th, lr=0.5, max_iter=2_500, tol=1e-8)
        m_num, L_num = unpack_params(np.asarray(opt["theta"], dtype=float))
        res["mu_numeric"] = m_num
        res["cov_numeric"] = L_num @ L_num.T

    return res


# =====================================================================
# 3. Phân phối Categorical
# =====================================================================
def mle_categorical(
    data: ArrayLike,
    n_categories: int | None = None,
    verify_numeric: bool = True,
) -> dict[str, object]:
    """MLE cho phân phối Categorical: lambda_hat_i = N_i / n."""
    arr = np.asarray(data, dtype=int)
    if arr.ndim != 1 or arr.size == 0 or np.any(arr < 0):
        raise ValueError("data phải là mảng 1D các chỉ số nguyên không âm.")

    K = int(np.max(arr)) + 1 if n_categories is None else int(n_categories)
    if K <= int(np.max(arr)):
        raise ValueError("n_categories phải lớn hơn mọi chỉ số trong data.")

    counts = np.bincount(arr, minlength=K).astype(float)
    n = float(arr.size)
    probs_mle = counts / n

    res: dict[str, object] = {
        "probs_mle": probs_mle,
        "counts": counts,
    }

    if verify_numeric and K >= 2:
        # Tham số hóa Softmax cố định z_{K-1} = 0 để khử dư thừa bậc tự do
        def cat_ll(z_free: np.ndarray) -> float:
            z_full = np.append(z_free, 0.0)
            z_shift = z_full - np.max(z_full)
            log_probs = z_shift - math.log(float(np.sum(np.exp(z_shift))))
            return float(np.dot(counts, log_probs))

        opt = gradient_ascent(cat_ll, init_theta=np.zeros(K - 1, dtype=float), lr=0.5, tol=1e-9)
        z_opt = np.append(np.asarray(opt["theta"], dtype=float), 0.0)
        z_opt -= np.max(z_opt)
        exp_z = np.exp(z_opt)
        res["probs_numeric"] = exp_z / np.sum(exp_z)

    return res


# =====================================================================
# 4. Phân phối Nhị thức, Poisson và Mũ
# =====================================================================
def mle_binomial(data: ArrayLike, n_trials_m: int, verify_numeric: bool = True) -> dict[str, float]:
    """MLE cho X_1..X_n i.i.d. ~ Binomial(m, p) với m đã biết: p_hat = sum(X_i) / (n * m)."""
    x = np.asarray(data, dtype=float)
    if x.ndim != 1 or x.size == 0 or n_trials_m <= 0:
        raise ValueError("Dữ liệu không hợp lệ.")
    if np.any((x < 0) | (x > n_trials_m)):
        raise ValueError("Giá trị mẫu vượt ngoài [0, m].")

    total_success = float(np.sum(x))
    total_trials = float(x.size * n_trials_m)
    p_mle = total_success / total_trials
    res = {"p_mle": p_mle}

    if verify_numeric and 0.0 < p_mle < 1.0:
        # Tham số hóa logit: p = 1 / (1 + exp(-eta))
        def binom_ll(theta: np.ndarray) -> float:
            eta = float(np.clip(theta[0], -30.0, 30.0))
            p_c = 1.0 / (1.0 + math.exp(-eta))
            return total_success * math.log(p_c) + (total_trials - total_success) * math.log(1.0 - p_c)

        opt = gradient_ascent(binom_ll, init_theta=[0.0], lr=0.1)
        eta_opt = float(np.asarray(opt["theta"])[0])
        res["p_numeric"] = 1.0 / (1.0 + math.exp(-eta_opt))

    return res


def mle_poisson(data: ArrayLike, verify_numeric: bool = True) -> dict[str, float]:
    """MLE cho X_1..X_n i.i.d. ~ Poisson(lam): lam_hat = X_bar."""
    x = np.asarray(data, dtype=float)
    if x.ndim != 1 or x.size == 0 or np.any(x < 0):
        raise ValueError("Mẫu Poisson phải 1D không âm.")

    lam_mle = float(np.mean(x))
    res = {"lam_mle": lam_mle}

    if verify_numeric and lam_mle > 0.0:
        n = float(x.size)
        sum_x = float(np.sum(x))

        def pois_ll(theta: np.ndarray) -> float:
            eta = float(np.clip(theta[0], -30.0, 30.0))
            lam_c = math.exp(eta)
            return -n * lam_c + sum_x * eta

        opt = gradient_ascent(pois_ll, init_theta=[0.0], lr=0.1)
        res["lam_numeric"] = math.exp(float(np.asarray(opt["theta"])[0]))

    return res


def mle_exponential(data: ArrayLike, verify_numeric: bool = True) -> dict[str, float]:
    """MLE cho X_1..X_n i.i.d. ~ Exponential(lam): lam_hat = 1 / X_bar."""
    x = np.asarray(data, dtype=float)
    if x.ndim != 1 or x.size == 0 or np.any(x < 0.0):
        raise ValueError("Mẫu phân phối Mũ phải 1D không âm.")
    mean_x = float(np.mean(x))
    if mean_x <= 0.0:
        raise ValueError("Trung bình mẫu bằng 0, MLE không hữu hạn.")

    lam_mle = 1.0 / mean_x
    res = {"lam_mle": lam_mle}

    if verify_numeric:
        n = float(x.size)
        sum_x = float(np.sum(x))

        def exp_ll(theta: np.ndarray) -> float:
            eta = float(np.clip(theta[0], -30.0, 30.0))
            lam_c = math.exp(eta)
            return n * eta - lam_c * sum_x

        opt = gradient_ascent(exp_ll, init_theta=[0.0], lr=0.1)
        res["lam_numeric"] = math.exp(float(np.asarray(opt["theta"])[0]))

    return res


def simulate_mle_error_rate(
    true_lam: float = 2.0,
    sample_sizes: tuple[int, ...] = (50, 200, 800, 3_200, 12_800),
    n_trials: int = 200,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Khảo sát thực nghiệm sai số RMSE của MLE giảm theo quy luật 1 / sqrt(n)."""
    rng = np.random.default_rng(seed)
    rmses = []
    for n in sample_sizes:
        samples = rng.exponential(scale=1.0 / true_lam, size=(n_trials, n))
        lam_hats = 1.0 / np.mean(samples, axis=1)
        rmses.append(float(np.sqrt(np.mean((lam_hats - true_lam) ** 2))))

    n_arr = np.asarray(sample_sizes, dtype=float)
    return {
        "sample_sizes": n_arr,
        "rmse": np.asarray(rmses, dtype=float),
        "theoretical_se": true_lam / np.sqrt(n_arr),  # Đạt cận Cramer-Rao tiệm cận lam / sqrt(n)
    }
