"""Bài 6.5: Ước lượng Hậu nghiệm Cực đại (MAP) & Tiên nghiệm liên hợp Beta–Bernoulli."""

from __future__ import annotations

import math
import numpy as np
from numpy.typing import ArrayLike

from .quantiles import log_gamma


def beta_pdf(theta: ArrayLike, alpha: float, beta: float) -> np.ndarray:
    """Hàm mật độ xác suất Beta(alpha, beta) tự cài đặt bằng log_gamma."""
    if alpha <= 0.0 or beta <= 0.0:
        raise ValueError("alpha và beta của phân phối Beta phải > 0.")

    th = np.asarray(theta, dtype=float)
    log_norm = log_gamma(alpha + beta) - log_gamma(alpha) - log_gamma(beta)
    out = np.zeros_like(th, dtype=float)

    interior = (th > 0.0) & (th < 1.0)
    if np.any(interior):
        ti = th[interior]
        out[interior] = np.exp(log_norm + (alpha - 1.0) * np.log(ti) + (beta - 1.0) * np.log(1.0 - ti))

    # Xử lý điểm biên 0 và 1 khi alpha == 1 hoặc beta == 1
    if alpha == 1.0 and beta == 1.0:
        out[(th == 0.0) | (th == 1.0)] = 1.0
    elif alpha == 1.0:
        out[th == 0.0] = math.exp(log_norm)
    elif beta == 1.0:
        out[th == 1.0] = math.exp(log_norm)

    return out


def map_beta_bernoulli(
    m_successes: int,
    n_trials: int,
    alpha: float = 2.0,
    beta: float = 2.0,
) -> dict[str, float]:
    """Tính ước lượng MAP, MLE và kỳ vọng hậu nghiệm cho mô hình liên hợp Beta–Bernoulli.

    Công thức đóng:
        Hậu nghiệm: theta | D ~ Beta(m + alpha, n - m + beta)
        MAP (mốt hậu nghiệm): theta_MAP = (m + alpha - 1) / (n + alpha + beta - 2)
        với điều kiện hậu nghiệm đơn mốt trên [0, 1] (alpha_post >= 1, beta_post >= 1, alpha_post + beta_post > 2).
    """
    if n_trials <= 0 or m_successes < 0 or m_successes > n_trials:
        raise ValueError("Yêu cầu n_trials > 0 và 0 <= m_successes <= n_trials.")
    if alpha <= 0.0 or beta <= 0.0:
        raise ValueError("Siêu tham số tiên nghiệm alpha, beta phải > 0.")

    alpha_post = float(m_successes) + float(alpha)
    beta_post = float(n_trials - m_successes) + float(beta)
    if alpha_post < 1.0 or beta_post < 1.0 or (alpha_post + beta_post <= 2.0):
        raise ValueError(
            "Hậu nghiệm Beta(alpha_post, beta_post) có mốt suy biến ở biên (cần m+alpha >= 1, "
            "n-m+beta >= 1 và n+alpha+beta > 2)."
        )

    theta_mle = float(m_successes) / float(n_trials)
    theta_map = (alpha_post - 1.0) / (alpha_post + beta_post - 2.0)
    posterior_mean = alpha_post / (alpha_post + beta_post)

    # Biểu diễn trọng số lồi giữa MLE và mốt tiên nghiệm (khi alpha > 1, beta > 1)
    return {
        "theta_mle": theta_mle,
        "theta_map": theta_map,
        "posterior_mean": posterior_mean,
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
    """Minh họa ảnh hưởng của tiên nghiệm khi n nhỏ và sự hội tụ MAP -> MLE khi n lớn."""
    rng = np.random.default_rng(seed)
    max_n = max(sample_sizes)
    stream = rng.binomial(1, true_theta, size=max_n)

    records: list[dict[str, float]] = []
    for n in sample_sizes:
        m = int(np.sum(stream[:n]))
        row: dict[str, float] = {
            "n": float(n),
            "m": float(m),
            "mle": m / float(n),
        }
        for a, b in priors:
            est = map_beta_bernoulli(m, n, alpha=a, beta=b)
            row[f"map_Beta({a:.0f},{b:.0f})"] = est["theta_map"]
        records.append(row)

    return {
        "true_theta": true_theta,
        "records": records,
    }
