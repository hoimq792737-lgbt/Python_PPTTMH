"""Bài 6.2: Khoảng tin cậy (Hai phía & Một phía) và Mô phỏng độ phủ >= 10,000 mẫu."""

from __future__ import annotations

import math
import numpy as np
from numpy.typing import ArrayLike

from .quantiles import chi2_ppf, normal_ppf, student_t_ppf
from .sample_stats import raw_sample_stats


def _validate_ci_params(confidence: float, side: str) -> tuple[float, str]:
    gamma = float(confidence)
    if not (0.0 < gamma < 1.0):
        raise ValueError(f"Mức tin cậy gamma phải thuộc khoảng mở (0, 1), nhận được {confidence}.")
    s = side.strip().lower()
    if s not in ("two-sided", "left", "right"):
        raise ValueError("side phải thuộc {'two-sided', 'left', 'right'}.")
    return 1.0 - gamma, s


def ci_mean_known_var(
    data: ArrayLike,
    sigma2: float,
    confidence: float = 0.95,
    side: str = "two-sided",
) -> tuple[float, float]:
    """Khoảng tin cậy cho trung bình mu khi phương sai tổng thể sigma^2 đã biết (phân vị chuẩn)."""
    if sigma2 <= 0.0:
        raise ValueError("sigma2 phải > 0.")
    alpha, s = _validate_ci_params(confidence, side)
    stats = raw_sample_stats(data)
    n = int(stats["n"])
    mean_val = float(stats["mean"])
    se = math.sqrt(float(sigma2) / n)

    if s == "two-sided":
        z = normal_ppf(1.0 - 0.5 * alpha)
        return (mean_val - z * se, mean_val + z * se)
    if s == "left":
        z = normal_ppf(1.0 - alpha)
        return (mean_val - z * se, math.inf)
    z = normal_ppf(1.0 - alpha)
    return (-math.inf, mean_val + z * se)


def ci_mean_unknown_var(
    data: ArrayLike,
    confidence: float = 0.95,
    side: str = "two-sided",
) -> tuple[float, float]:
    """Khoảng tin cậy cho trung bình mu khi sigma^2 chưa biết (dùng phân phối Student t_{n-1})."""
    alpha, s = _validate_ci_params(confidence, side)
    stats = raw_sample_stats(data)
    n = int(stats["n"])
    if n < 2:
        raise ValueError("Cần ít nhất n >= 2 quan sát để ước lượng phương sai chưa biết.")

    mean_val = float(stats["mean"])
    se = float(stats["std_unbiased"]) / math.sqrt(n)
    df = float(n - 1)

    if s == "two-sided":
        t_crit = student_t_ppf(1.0 - 0.5 * alpha, df)
        return (mean_val - t_crit * se, mean_val + t_crit * se)
    if s == "left":
        t_crit = student_t_ppf(1.0 - alpha, df)
        return (mean_val - t_crit * se, math.inf)
    t_crit = student_t_ppf(1.0 - alpha, df)
    return (-math.inf, mean_val + t_crit * se)


def ci_proportion(
    successes: int,
    n: int,
    confidence: float = 0.95,
    side: str = "two-sided",
    method: str = "wald",
) -> tuple[float, float]:
    """Khoảng tin cậy cho tỷ lệ p (hỗ trợ cả công thức chuẩn cổ điển Wald và Wilson score)."""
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
        if s == "left":
            return (max(0.0, p_hat - z * se), 1.0)
        return (0.0, min(1.0, p_hat + z * se))

    if m == "wilson":
        z2 = z * z
        denom = 1.0 + z2 / n
        center = (p_hat + z2 / (2.0 * n)) / denom
        half = (z / denom) * math.sqrt((p_hat * (1.0 - p_hat)) / n + z2 / (4.0 * n * n))
        if s == "two-sided":
            return (max(0.0, center - half), min(1.0, center + half))
        if s == "left":
            return (max(0.0, center - half), 1.0)
        return (0.0, min(1.0, center + half))

    raise ValueError("method phải là 'wald' hoặc 'wilson'.")


def ci_variance_chi2(
    data: ArrayLike,
    confidence: float = 0.95,
    side: str = "two-sided",
) -> tuple[float, float]:
    """Khoảng tin cậy cho phương sai sigma^2 của tổng thể chuẩn qua thống kê (n-1)S'^2 / sigma^2 ~ chi^2_{n-1}."""
    alpha, s = _validate_ci_params(confidence, side)
    stats = raw_sample_stats(data)
    n = int(stats["n"])
    if n < 2:
        raise ValueError("Cần ít nhất n >= 2 quan sát.")

    df = float(n - 1)
    ss = df * float(stats["s2_unbiased"])

    if s == "two-sided":
        chi_upper = chi2_ppf(1.0 - 0.5 * alpha, df)
        chi_lower = chi2_ppf(0.5 * alpha, df)
        return (ss / chi_upper, ss / chi_lower)
    if s == "left":
        chi_upper = chi2_ppf(1.0 - alpha, df)
        return (ss / chi_upper, math.inf)
    chi_lower = chi2_ppf(alpha, df)
    return (0.0, ss / chi_lower)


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
    """Mô phỏng độ phủ thực nghiệm trên >= 10,000 mẫu cho toàn bộ các loại khoảng tin cậy (2 phía & 1 phía).

    Nhờ chỉ tính phân vị chuẩn/Student/Chi2 một lần cho mỗi bậc tự do rồi vector hóa trên ma trận
    (n_simulations, n), mô phỏng 20,000 mẫu hoàn thành trong vài mili-giây!
    """
    if n_simulations < 10_000:
        raise ValueError("Theo yêu cầu đề bài, n_simulations phải >= 10,000.")
    alpha, _ = _validate_ci_params(confidence, "two-sided")

    rng = np.random.default_rng(seed)
    sigma = math.sqrt(true_sigma2)

    # 1. Mẫu chuẩn (M, n_normal) cho trung bình & phương sai
    norm_samples = rng.normal(loc=true_mu, scale=sigma, size=(n_simulations, n_normal))
    x_bar = np.mean(norm_samples, axis=1)
    ss = np.sum((norm_samples - x_bar[:, None]) ** 2, axis=1)
    s_prime = np.sqrt(ss / (n_normal - 1.0))

    z_two = normal_ppf(1.0 - 0.5 * alpha)
    z_one = normal_ppf(1.0 - alpha)
    se_known = sigma / math.sqrt(n_normal)
    cov_mean_known_2s = float(np.mean((x_bar - z_two * se_known <= true_mu) & (true_mu <= x_bar + z_two * se_known)))
    cov_mean_known_left = float(np.mean(x_bar - z_one * se_known <= true_mu))
    cov_mean_known_right = float(np.mean(true_mu <= x_bar + z_one * se_known))

    df = float(n_normal - 1)
    t_two = student_t_ppf(1.0 - 0.5 * alpha, df)
    t_one = student_t_ppf(1.0 - alpha, df)
    se_unk = s_prime / math.sqrt(n_normal)
    cov_mean_unk_2s = float(np.mean((x_bar - t_two * se_unk <= true_mu) & (true_mu <= x_bar + t_two * se_unk)))
    cov_mean_unk_left = float(np.mean(x_bar - t_one * se_unk <= true_mu))
    cov_mean_unk_right = float(np.mean(true_mu <= x_bar + t_one * se_unk))

    # Phương sai (chi-square)
    chi_hi_2s = chi2_ppf(1.0 - 0.5 * alpha, df)
    chi_lo_2s = chi2_ppf(0.5 * alpha, df)
    chi_hi_1s = chi2_ppf(1.0 - alpha, df)
    chi_lo_1s = chi2_ppf(alpha, df)
    cov_var_2s = float(np.mean((ss / chi_hi_2s <= true_sigma2) & (true_sigma2 <= ss / chi_lo_2s)))
    cov_var_left = float(np.mean(ss / chi_hi_1s <= true_sigma2))
    cov_var_right = float(np.mean(true_sigma2 <= ss / chi_lo_1s))

    # 2. Mẫu nhị thức cho tỷ lệ p
    m_counts = rng.binomial(n=n_binom, p=true_p, size=n_simulations)
    p_hat = m_counts / float(n_binom)
    se_prop = np.sqrt(np.maximum(p_hat * (1.0 - p_hat), 0.0) / n_binom)
    cov_prop_wald_2s = float(np.mean((p_hat - z_two * se_prop <= true_p) & (true_p <= p_hat + z_two * se_prop)))

    z2 = z_two * z_two
    denom = 1.0 + z2 / n_binom
    center = (p_hat + z2 / (2.0 * n_binom)) / denom
    half = (z_two / denom) * np.sqrt((p_hat * (1.0 - p_hat)) / n_binom + z2 / (4.0 * n_binom * n_binom))
    cov_prop_wilson_2s = float(np.mean((center - half <= true_p) & (true_p <= center + half)))

    return {
        "nominal_gamma": float(confidence),
        "n_simulations": float(n_simulations),
        "mean_known_two_sided": cov_mean_known_2s,
        "mean_known_left": cov_mean_known_left,
        "mean_known_right": cov_mean_known_right,
        "mean_unknown_student_two_sided": cov_mean_unk_2s,
        "mean_unknown_student_left": cov_mean_unk_left,
        "mean_unknown_student_right": cov_mean_unk_right,
        "variance_chi2_two_sided": cov_var_2s,
        "variance_chi2_left": cov_var_left,
        "variance_chi2_right": cov_var_right,
        "proportion_wald_two_sided": cov_prop_wald_2s,
        "proportion_wilson_two_sided": cov_prop_wilson_2s,
    }
