"""Các hàm phân phối và phân vị thống kê tự cài đặt (Chuẩn, Chi-bình phương, Student-t).

Cài đặt hoàn toàn từ đầu bằng giải tích số (không gọi scipy.stats hay scipy.special):
- Xấp xỉ Lanczos cho ln Gamma(z).
- Hàm lỗi erf(z) và phân vị chuẩn ngược normal_ppf(q) (xấp xỉ hữu tỷ Acklam + tinh chỉnh Newton).
- Hàm Gamma bất toàn chuẩn hóa P(a, x) -> CDF và phân vị chi2_ppf(q, df).
- Hàm Beta bất toàn chuẩn hóa I_x(a, b) (liên phân số Lentz) -> CDF và phân vị student_t_ppf(q, df).
"""

from __future__ import annotations

import math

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
    """Tính ln Gamma(z) cho z > 0 bằng công thức Lanczos."""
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


# =====================================================================
# 1. Phân vị Chuẩn tắc N(0, 1)
# =====================================================================
def std_normal_cdf(z: float) -> float:
    """Hàm phân phối chuẩn tắc Phi(z) = 0.5 * (1 + erf(z / sqrt(2))) độ chính xác ~1e-15."""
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
        erfc_val = math.exp(-az * az) / (math.sqrt(math.pi) * (az + cf))
        erf_val = 1.0 - erfc_val

    if z < 0.0:
        erf_val = -erf_val
    return 0.5 * (1.0 + erf_val)


def normal_ppf(q: float) -> float:
    """Phân vị chuẩn tắc Phi^{-1}(q) bằng xấp xỉ hữu tỷ Acklam + tinh chỉnh Newton–Raphson."""
    p = float(q)
    if not (0.0 < p < 1.0) or math.isnan(p):
        raise ValueError(f"Mức phân vị q phải thuộc khoảng mở (0, 1), nhận được {q}.")

    # Hệ số xấp xỉ hữu tỷ Peter J. Acklam
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )

    p_low = 0.02425
    p_high = 1.0 - p_low
    if p < p_low:
        r = math.sqrt(-2.0 * math.log(p))
        z = (((((c[0] * r + c[1]) * r + c[2]) * r + c[3]) * r + c[4]) * r + c[5]) / (
            ((((d[0] * r + d[1]) * r + d[2]) * r + d[3]) * r + 1.0)
        )
    elif p <= p_high:
        r = p - 0.5
        s = r * r
        z = (
            (((((a[0] * s + a[1]) * s + a[2]) * s + a[3]) * s + a[4]) * s + a[5])
            * r
            / (((((b[0] * s + b[1]) * s + b[2]) * s + b[3]) * s + b[4]) * s + 1.0)
        )
    else:
        r = math.sqrt(-2.0 * math.log(1.0 - p))
        z = -(((((c[0] * r + c[1]) * r + c[2]) * r + c[3]) * r + c[4]) * r + c[5]) / (
            ((((d[0] * r + d[1]) * r + d[2]) * r + d[3]) * r + 1.0)
        )

    # 3 bước tinh chỉnh Newton–Raphson đưa sai số xuống ~1e-15
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    for _ in range(3):
        err = std_normal_cdf(z) - p
        pdf = inv_sqrt_2pi * math.exp(-0.5 * z * z)
        if pdf > 0.0:
            z -= err / pdf
    return z


# =====================================================================
# 2. Phân vị Chi-bình phương chi2_ppf(q, df)
# =====================================================================
def regularized_gamma_p(a: float, x: float) -> float:
    """Hàm Gamma bất toàn chuẩn hóa dưới P(a, x) = gamma(a, x) / Gamma(a)."""
    if x <= 0.0:
        return 0.0
    if x < a + 1.0:
        # Khai triển chuỗi lũy thừa
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(200):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        return total * math.exp(-x + a * math.log(x) - log_gamma(a))

    # Liên phân số Lentz cho Q(a, x) = 1 - P(a, x)
    tiny = 1e-30
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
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
    """Hàm phân phối tích lũy Chi-bình phương với bậc tự do df > 0."""
    if df <= 0.0:
        raise ValueError("Bậc tự do df phải > 0.")
    if x <= 0.0:
        return 0.0
    return regularized_gamma_p(0.5 * df, 0.5 * x)


def chi2_ppf(q: float, df: float) -> float:
    """Phân vị Chi-bình phương F^{-1}_{chi2}(q; df) bằng xấp xỉ Wilson–Hilferty + Newton–chia đôi."""
    p = float(q)
    nu = float(df)
    if not (0.0 < p < 1.0):
        raise ValueError("q phải thuộc (0, 1).")
    if nu <= 0.0:
        raise ValueError("df phải > 0.")

    # Khởi tạo Wilson–Hilferty
    z = normal_ppf(p)
    wh = 1.0 - 2.0 / (9.0 * nu) + z * math.sqrt(2.0 / (9.0 * nu))
    x = max(1e-8, nu * (wh**3)) if wh > 0.0 else 1e-4

    # Đóng khung khoảng [lo, hi] chứa nghiệm
    lo = 0.0
    hi = max(x * 2.0, nu + 10.0 * math.sqrt(2.0 * nu))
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

        # Đạo hàm PDF của chi2(nu) tại x
        if x > 0.0:
            log_pdf = (half_nu - 1.0) * math.log(x) - 0.5 * x - log_norm
            pdf = math.exp(log_pdf) if log_pdf > -700.0 else 0.0
        else:
            pdf = 0.0

        if pdf > 1e-20:
            cand = x - f_val / pdf
            if lo < cand < hi:
                x = cand
            else:
                x = 0.5 * (lo + hi)
        else:
            x = 0.5 * (lo + hi)

    return x


# =====================================================================
# 3. Phân vị Student-t student_t_ppf(q, df)
# =====================================================================
def _betacf(a: float, b: float, x: float) -> float:
    """Liên phân số Lentz cho hàm Beta bất toàn."""
    tiny = 1e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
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
    """Hàm Beta bất toàn chuẩn hóa I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        log_gamma(a + b) - log_gamma(a) - log_gamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_cdf(t: float, df: float) -> float:
    """Hàm phân phối tích lũy Student-t với bậc tự do df > 0."""
    if df <= 0.0:
        raise ValueError("df phải > 0.")
    if t == 0.0:
        return 0.5
    w = df / (df + t * t)
    ib = regularized_incomplete_beta(0.5 * df, 0.5, w)
    return 1.0 - 0.5 * ib if t > 0.0 else 0.5 * ib


def student_t_ppf(q: float, df: float) -> float:
    """Phân vị Student-t F^{-1}_{t}(q; df) bằng phương pháp lai Newton–chia đôi."""
    p = float(q)
    nu = float(df)
    if not (0.0 < p < 1.0):
        raise ValueError("q phải thuộc (0, 1).")
    if nu <= 0.0:
        raise ValueError("df phải > 0.")
    if abs(p - 0.5) < 1e-15:
        return 0.0
    if p < 0.5:
        return -student_t_ppf(1.0 - p, nu)

    # Với p > 0.5, nghiệm t > 0; đóng khung [0, hi]
    lo = 0.0
    hi = max(normal_ppf(p) * 2.0, 2.0)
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
            if lo < cand < hi:
                t = cand
            else:
                t = 0.5 * (lo + hi)
        else:
            t = 0.5 * (lo + hi)

    return t
