"""Bài 4.1: Các công thức đếm an toàn số học, xác suất Nhị thức và Siêu bội.

Cài đặt từ đầu (không dùng math.factorial, math.comb, math.lgamma hay scipy.special):
- Xấp xỉ Lanczos cho hàm log_gamma(z) = ln Gamma(z).
- Hoán vị P_n, chỉnh hợp A_n^k, tổ hợp C_n^k (cả dạng nguyên truy hồi lẫn dạng log).
- Xác suất Nhị thức B(n, p) và Siêu bội Hypergeom(N, K, n) an toàn với n lớn.
"""

from __future__ import annotations

import math
import numpy as np

# Hệ số xấp xỉ Lanczos chuẩn (g = 7, 9 số hạng) đạt độ chính xác ~1e-15 trên float64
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
    """Kiểm tra biến đầu vào là số nguyên không âm (loại trừ kiểu bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"Tham số '{name}' phải là số nguyên, nhận được {type(value).__name__}.")
    ival = int(value)
    if ival < 0:
        raise ValueError(f"Tham số '{name}' phải >= 0, nhận được {ival}.")
    return ival


def log_gamma(z: float) -> float:
    """Tính ln(Gamma(z)) cho z > 0 bằng xấp xỉ Lanczos (tự cài từ đầu).

    Công thức:
        ln Gamma(z) = 0.5*ln(2*pi) + (z - 0.5)*ln(t) - t + ln(A_g(z - 1))
        với t = z - 1 + g + 0.5.
    """
    z_val = float(z)
    if z_val <= 0.0 or math.isnan(z_val):
        raise ValueError(f"log_gamma chỉ xác định cho z > 0, nhận được z = {z}.")

    if z_val < 0.5:
        # Công thức phản xạ Euler: Gamma(z)*Gamma(1-z) = pi / sin(pi*z)
        return math.log(math.pi) - math.log(abs(math.sin(math.pi * z_val))) - log_gamma(1.0 - z_val)

    x = z_val - 1.0
    acc = _LANCZOS_COEFFS[0]
    for i in range(1, len(_LANCZOS_COEFFS)):
        acc += _LANCZOS_COEFFS[i] / (x + i)

    t = x + _LANCZOS_G + 0.5
    val = 0.5 * math.log(2.0 * math.pi) + (x + 0.5) * math.log(t) - t + math.log(acc)
    # Làm sạch sai số dấu chấm động rất nhỏ tại z = 1 hoặc z = 2 (ln(0!) = ln(1!) = 0)
    if abs(val) < 1e-15 and z_val in (1.0, 2.0):
        return 0.0
    return val


def log_factorial(n: int) -> float:
    """Tính ln(n!) = ln(Gamma(n + 1)) an toàn số học cho mọi n >= 0."""
    n_int = _check_non_negative_int(n, "n")
    if n_int <= 1:
        return 0.0
    return log_gamma(n_int + 1.0)


def permutation(n: int, use_log: bool = False) -> int | float:
    """Tính hoán vị P_n = n! (trả về số nguyên hoặc ln(n!) nếu use_log=True)."""
    n_int = _check_non_negative_int(n, "n")
    if use_log:
        return log_factorial(n_int)

    result = 1
    for i in range(2, n_int + 1):
        result *= i
    return result


def arrangement(n: int, k: int, use_log: bool = False) -> int | float:
    """Tính chỉnh hợp A_n^k = n! / (n - k)! an toàn số học."""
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
    """Tính tổ hợp C_n^k = n! / (k!(n - k)!) bằng truy hồi tỉ số hoặc log-gamma.

    Khi use_log=False:
        C(n, k) = prod_{i=1}^{m} (n - m + i) // i, với m = min(k, n - k),
        tránh hoàn toàn việc tính n! trung gian quá lớn.
    Khi use_log=True:
        ln C(n, k) = ln Gamma(n+1) - ln Gamma(k+1) - ln Gamma(n-k+1),
        hoạt động tức thì ngay cả với n = 10^6 mà không tràn float64.
    """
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
    """Tính xác suất Nhị thức P(X = k) với X ~ Binomial(n, p) trong không gian log."""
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
    """Tính xác suất Siêu bội P(X = k) với X ~ Hypergeom(N, K, n) bằng log-combination.

    Trong đó:
        N: tổng số phần tử của tổng thể (N >= 0)
        K: số phần tử có tính chất đặc biệt trong tổng thể (0 <= K <= N)
        n: số phần tử lấy ra không hoàn lại (0 <= n <= N)
        k: số phần tử đặc biệt trong mẫu n phần tử
    """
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
