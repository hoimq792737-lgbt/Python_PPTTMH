"""Bài 4.7: Khai triển Cholesky (Chương 2) & Phân phối chuẩn nhiều chiều N(mu, Lambda)."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def cholesky_decomposition(matrix: ArrayLike, sym_tol: float = 1e-8) -> np.ndarray:
    """Tự cài khai triển Cholesky (Chương 2): tìm L tam giác dưới sao cho A = L @ L.T.

    Ràng buộc:
    - Không gọi np.linalg.cholesky hay scipy.linalg.cholesky.
    - Kiểm tra ma trận vuông, đối xứng và xác định dương nghiêm ngặt.
    """
    A = np.asarray(matrix, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
        raise ValueError(f"Ma trận đầu vào phải vuông khác rỗng, nhận được shape {A.shape}.")
    if not np.all(np.isfinite(A)):
        raise ValueError("Ma trận chứa phần tử NaN hoặc Inf.")
    if np.max(np.abs(A - A.T)) > sym_tol:
        raise ValueError("Ma trận hiệp phương sai phải đối xứng (A == A.T).")

    # Đối xứng hóa nhẹ để triệt tiêu nhiễu dấu chấm động cỡ 1e-16
    A_sym = 0.5 * (A + A.T)
    d = A_sym.shape[0]
    L = np.zeros((d, d), dtype=float)

    for i in range(d):
        for j in range(i + 1):
            sum_k = float(np.dot(L[i, :j], L[j, :j]))
            if i == j:
                diag_val = A_sym[i, i] - sum_k
                if diag_val <= 1e-14:
                    raise ValueError(
                        f"Ma trận không xác định dương tại bước i={i} (phần tử dưới căn = {diag_val:.3e})."
                    )
                L[i, j] = float(np.sqrt(diag_val))
            else:
                L[i, j] = (A_sym[i, j] - sum_k) / L[j, j]

    return L


def sample_standard_normal_box_muller(
    n_samples: int,
    dim: int,
    seed: int | None = 42,
) -> np.ndarray:
    """Sinh ma trận Z kích thước (n_samples, dim) có các phần tử i.i.d. N(0, 1) bằng Box-Muller."""
    if n_samples <= 0 or dim <= 0:
        raise ValueError("n_samples và dim phải > 0.")

    rng = np.random.default_rng(seed)
    total = n_samples * dim
    n_pairs = (total + 1) // 2

    # Đảm bảo u1 thuộc (0, 1] tránh ln(0)
    u1 = 1.0 - rng.random(n_pairs)
    u2 = rng.random(n_pairs)

    radius = np.sqrt(-2.0 * np.log(u1))
    theta = 2.0 * np.pi * u2
    z1 = radius * np.cos(theta)
    z2 = radius * np.sin(theta)

    z_all = np.empty(2 * n_pairs, dtype=float)
    z_all[0::2] = z1
    z_all[1::2] = z2
    return z_all[:total].reshape(n_samples, dim)


def sample_multivariate_normal(
    mean: ArrayLike,
    cov: ArrayLike,
    n_samples: int,
    seed: int | None = 42,
) -> np.ndarray:
    """Sinh mẫu phân phối chuẩn nhiều chiều N(mu, Lambda) bằng khai triển Cholesky: X = mu + Z @ L.T."""
    mu = np.asarray(mean, dtype=float)
    Lambda = np.asarray(cov, dtype=float)

    if mu.ndim != 1:
        raise ValueError("Vector kỳ vọng mean phải là mảng 1 chiều.")
    if Lambda.shape != (mu.size, mu.size):
        raise ValueError(f"Kích thước cov {Lambda.shape} không khớp với chiều của mean ({mu.size},).")
    if n_samples <= 0:
        raise ValueError("n_samples phải > 0.")

    L = cholesky_decomposition(Lambda)
    Z = sample_standard_normal_box_muller(n_samples, mu.size, seed=seed)
    return mu[None, :] + Z @ L.T


def estimate_multivariate_normal(samples: ArrayLike) -> dict[str, np.ndarray]:
    """Ước lượng lại vector trung bình mu_hat và ma trận hiệp phương sai Lambda_hat từ mẫu."""
    X = np.asarray(samples, dtype=float)
    if X.ndim != 2 or X.shape[0] < 2:
        raise ValueError("samples phải là ma trận 2D có ít nhất 2 quan sát (n >= 2).")

    n = X.shape[0]
    mu_hat = np.mean(X, axis=0)
    centered = X - mu_hat[None, :]
    cov_mle = (centered.T @ centered) / float(n)
    cov_unbiased = (centered.T @ centered) / float(n - 1)

    return {
        "mean_hat": mu_hat,
        "cov_mle": cov_mle,
        "cov_unbiased": cov_unbiased,
    }
