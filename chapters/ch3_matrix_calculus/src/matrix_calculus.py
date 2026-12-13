"""
Chương 3 – Giải tích Ma trận: Đạo hàm số, Jacobian, Hessian, Bảng đạo hàm giải tích,
Quy tắc tích/chuỗi, Khai triển Taylor 2D và 2 bài toán tự đặt.

Quy ước bố trí đạo hàm (denominator layout — theo giáo trình (3.10)):
- Với f: R^n -> R: gradient là vector 1D shape (n,) (tương ứng vector cột n x 1).
- Với f: R^m -> R^n: ma trận đạo hàm nabla_x f(x) có kích thước (m, n),
  trong đó phần tử (i, j) là df_j / dx_i (hàng = biến đầu vào, cột = thành phần đầu ra).
  Quy tắc chuỗi: nabla_x g(f(x)) = nabla_x f(x) @ nabla_f g(f(x)).
"""

from __future__ import annotations

from typing import Callable

import numpy as np


def numerical_gradient_forward(
    f: Callable[[np.ndarray], float], x: np.ndarray, delta: float = 1e-5
) -> np.ndarray:
    """Xấp xỉ gradient bằng sai phân tiến: (f(x + delta*e_i) - f(x)) / delta, sai số O(delta)."""
    if delta <= 0:
        raise ValueError("delta phải dương.")
    x_arr = np.array(x, dtype=float, copy=True).ravel()
    fx = float(f(x_arr))
    grad = np.zeros_like(x_arr, dtype=float)
    for i in range(x_arr.size):
        x_p = x_arr.copy()
        x_p[i] += delta
        grad[i] = (float(f(x_p)) - fx) / delta
    return grad


def numerical_gradient_central(
    f: Callable[[np.ndarray], float], x: np.ndarray, delta: float = 1e-5
) -> np.ndarray:
    """Xấp xỉ gradient bằng sai phân trung tâm: (f(x+delta*e_i) - f(x-delta*e_i)) / (2*delta), sai số O(delta^2)."""
    if delta <= 0:
        raise ValueError("delta phải dương.")
    x_arr = np.array(x, dtype=float, copy=True).ravel()
    grad = np.zeros_like(x_arr, dtype=float)
    for i in range(x_arr.size):
        x_p = x_arr.copy()
        x_m = x_arr.copy()
        x_p[i] += delta
        x_m[i] -= delta
        grad[i] = (float(f(x_p)) - float(f(x_m))) / (2.0 * delta)
    return grad


def numerical_gradient_matrix(
    f: Callable[[np.ndarray], float], X: np.ndarray, delta: float = 1e-5
) -> np.ndarray:
    """Xấp xỉ đạo hàm theo ma trận nabla_X f(X) (shape khớp X) bằng sai phân trung tâm."""
    if delta <= 0:
        raise ValueError("delta phải dương.")
    X_arr = np.array(X, dtype=float, copy=True)
    grad = np.zeros_like(X_arr, dtype=float)
    for idx in np.ndindex(X_arr.shape):
        X_p = X_arr.copy()
        X_m = X_arr.copy()
        X_p[idx] += delta
        X_m[idx] -= delta
        grad[idx] = (float(f(X_p)) - float(f(X_m))) / (2.0 * delta)
    return grad


def numerical_jacobian(
    f: Callable[[np.ndarray], np.ndarray], x: np.ndarray, delta: float = 1e-5
) -> np.ndarray:
    """
    Tính ma trận đạo hàm (m x n) theo quy ước (3.10) cho f: R^m -> R^n bằng sai phân trung tâm:
        J[i, j] = df_j / dx_i.
    """
    if delta <= 0:
        raise ValueError("delta phải dương.")
    x_arr = np.array(x, dtype=float, copy=True).ravel()
    f0 = np.asarray(f(x_arr), dtype=float).ravel()
    m = x_arr.size
    n = f0.size
    J = np.zeros((m, n), dtype=float)
    for i in range(m):
        x_p = x_arr.copy()
        x_m = x_arr.copy()
        x_p[i] += delta
        x_m[i] -= delta
        J[i, :] = (np.asarray(f(x_p), dtype=float).ravel() - np.asarray(f(x_m), dtype=float).ravel()) / (2.0 * delta)
    return J


def numerical_hessian(
    f: Callable[[np.ndarray], float], x: np.ndarray, delta: float = 1e-4
) -> np.ndarray:
    """Tính ma trận Hessian (n x n) bằng sai phân trung tâm bậc hai."""
    if delta <= 0:
        raise ValueError("delta phải dương.")
    x_arr = np.array(x, dtype=float, copy=True).ravel()
    n = x_arr.size
    H = np.zeros((n, n), dtype=float)
    f0 = float(f(x_arr))
    for i in range(n):
        x_pi = x_arr.copy()
        x_mi = x_arr.copy()
        x_pi[i] += delta
        x_mi[i] -= delta
        H[i, i] = (float(f(x_pi)) - 2.0 * f0 + float(f(x_mi))) / (delta**2)
        for j in range(i + 1, n):
            x_pp = x_arr.copy(); x_pp[i] += delta; x_pp[j] += delta
            x_pm = x_arr.copy(); x_pm[i] += delta; x_pm[j] -= delta
            x_mp = x_arr.copy(); x_mp[i] -= delta; x_mp[j] += delta
            x_mm = x_arr.copy(); x_mm[i] -= delta; x_mm[j] -= delta
            val = (float(f(x_pp)) - float(f(x_pm)) - float(f(x_mp)) + float(f(x_mm))) / (4.0 * delta**2)
            H[i, j] = H[j, i] = val
    return H


def relative_error(a: np.ndarray, b: np.ndarray) -> float:
    """Sai số tương đối ||a - b|| / max(1, ||a||, ||b||)."""
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    denom = max(1.0, float(np.linalg.norm(a_arr)), float(np.linalg.norm(b_arr)))
    return float(np.linalg.norm(a_arr - b_arr) / denom)


def benchmark_delta_errors(
    f: Callable[[np.ndarray], float],
    grad_exact: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    deltas: tuple[float, ...] = (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8, 1e-10, 1e-12),
) -> list[dict]:
    """Khảo sát sai số sai phân tiến O(delta) và trung tâm O(delta^2) theo bước delta."""
    g_true = np.asarray(grad_exact(x), dtype=float)
    rows = []
    for d in deltas:
        g_fwd = numerical_gradient_forward(f, x, delta=d)
        g_cen = numerical_gradient_central(f, x, delta=d)
        rows.append(
            {
                "delta": d,
                "err_forward": relative_error(g_fwd, g_true),
                "err_central": relative_error(g_cen, g_true),
            }
        )
    return rows


# ==============================================================================
# BẢNG 10 CÔNG THỨC ĐẠO HÀM GIẢI TÍCH (VECTOR & MA TRẬN)
# ==============================================================================
def build_derivative_table(seed: int = 42) -> list[dict]:
    """
    Trả về 10 công thức đạo hàm giải tích cốt lõi của Chương 3 kèm đối chiếu sai phân trung tâm:
    1. a^T x             -> a
    2. A x (vector)      -> A^T (theo quy ước m x n)
    3. x^T A x           -> (A + A^T) x
    4. ||A x - b||_2^2   -> 2 A^T (A x - b)
    5. trace(A X)        -> A^T
    6. trace(X^T A X)    -> (A + A^T) X
    7. a^T X b           -> a b^T
    8. ||X||_F^2         -> 2 X
    9. det(X)            -> det(X) * X^{-T}
    10. ||A X - B||_F^2  -> 2 A^T (A X - B)
    """
    rng = np.random.default_rng(seed)
    x = rng.normal(size=3)
    a = rng.normal(size=3)
    b = rng.normal(size=3)
    A = rng.normal(size=(3, 3))
    B = rng.normal(size=(3, 3))
    X = rng.normal(size=(3, 3)) + 3.0 * np.eye(3)  # Đảm bảo khả nghịch cho det(X)

    entries = [
        {
            "name": "a^T x",
            "analytic": a.copy(),
            "numeric": numerical_gradient_central(lambda v: float(a @ v), x),
        },
        {
            "name": "A x (Jacobian m x n)",
            "analytic": A.T.copy(),
            "numeric": numerical_jacobian(lambda v: A @ v, x),
        },
        {
            "name": "x^T A x",
            "analytic": (A + A.T) @ x,
            "numeric": numerical_gradient_central(lambda v: float(v @ A @ v), x),
        },
        {
            "name": "||A x - b||_2^2",
            "analytic": 2.0 * A.T @ (A @ x - b),
            "numeric": numerical_gradient_central(lambda v: float(np.sum((A @ v - b) ** 2)), x),
        },
        {
            "name": "trace(A X)",
            "analytic": A.T.copy(),
            "numeric": numerical_gradient_matrix(lambda M: float(np.trace(A @ M)), X),
        },
        {
            "name": "trace(X^T A X)",
            "analytic": (A + A.T) @ X,
            "numeric": numerical_gradient_matrix(lambda M: float(np.trace(M.T @ A @ M)), X),
        },
        {
            "name": "a^T X b",
            "analytic": np.outer(a, b),
            "numeric": numerical_gradient_matrix(lambda M: float(a @ M @ b), X),
        },
        {
            "name": "||X||_F^2",
            "analytic": 2.0 * X,
            "numeric": numerical_gradient_matrix(lambda M: float(np.sum(M**2)), X),
        },
        {
            "name": "det(X)",
            "analytic": float(np.linalg.det(X)) * np.linalg.inv(X).T,
            "numeric": numerical_gradient_matrix(lambda M: float(np.linalg.det(M)), X),
        },
        {
            "name": "||A X - B||_F^2",
            "analytic": 2.0 * A.T @ (A @ X - B),
            "numeric": numerical_gradient_matrix(lambda M: float(np.sum((A @ M - B) ** 2)), X),
        },
    ]
    for e in entries:
        e["rel_err"] = relative_error(e["analytic"], e["numeric"])
    return entries


# ==============================================================================
# KHAI TRIỂN TAYLOR BẬC 1 & BẬC 2 HÀM 2 BIẾN
# ==============================================================================
def taylor_2d_approx(
    f: Callable[[np.ndarray], float],
    grad_f: Callable[[np.ndarray], np.ndarray],
    hess_f: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    x: np.ndarray,
) -> dict:
    """Tính xấp xỉ Taylor bậc 1 và bậc 2 quanh x0 tại điểm x kèm sai số thực."""
    x0_arr = np.asarray(x0, dtype=float).ravel()
    x_arr = np.asarray(x, dtype=float).ravel()
    h = x_arr - x0_arr
    f0 = float(f(x0_arr))
    g0 = np.asarray(grad_f(x0_arr), dtype=float).ravel()
    H0 = np.asarray(hess_f(x0_arr), dtype=float)

    t1 = f0 + float(g0 @ h)
    t2 = t1 + 0.5 * float(h @ H0 @ h)
    fx = float(f(x_arr))
    return {
        "f_exact": fx,
        "taylor_order1": t1,
        "taylor_order2": t2,
        "err_order1": abs(fx - t1),
        "err_order2": abs(fx - t2),
    }


# ==============================================================================
# HAI BÀI TOÁN TỰ ĐẶT (CƠ BẢN + ỨNG DỤNG ML)
# ==============================================================================
def solve_custom_basic_matrix_fn() -> dict:
    """
    Bài tự đặt cơ bản: f(X) = trace(X^T A X) + ln(det(X)) trên ma trận 3x3 xác định dương X.
    Công thức giải tích: nabla_X f(X) = (A + A^T) X + X^{-T}.
    """
    A = np.array([[2.0, -1.0, 0.5], [1.0, 3.0, -0.5], [0.0, 1.0, 4.0]])
    X = np.array([[4.0, 1.0, 0.2], [1.0, 3.5, -0.3], [0.2, -0.3, 2.5]])
    f = lambda M: float(np.trace(M.T @ A @ M) + np.log(np.linalg.det(M)))
    grad_analytic = (A + A.T) @ X + np.linalg.inv(X).T
    grad_numeric = numerical_gradient_matrix(f, X, delta=1e-5)
    return {
        "f_value": f(X),
        "grad_analytic": grad_analytic,
        "grad_numeric": grad_numeric,
        "rel_err": relative_error(grad_analytic, grad_numeric),
    }


def solve_custom_ml_ridge_and_logistic(seed: int = 42) -> dict:
    """
    Bài tự đặt ứng dụng ML:
    1. Hồi quy Ridge: L(w) = ||X w - y||_2^2 + lam * ||w||_2^2
       grad = 2 X^T (X w - y) + 2 lam w ;  Hessian = 2 (X^T X + lam I) xác định dương.
    2. Hồi quy Logistic + L2: J(w) = (1/n) sum log(1 + exp(-y_signed * (X w))) + (lam/2)||w||_2^2
       (với y_signed in {-1, +1}).
    """
    rng = np.random.default_rng(seed)
    n, d = 60, 4
    X = rng.normal(size=(n, d))
    y = X @ np.array([1.5, -0.8, 0.4, 2.0]) + rng.normal(0, 0.3, size=n)
    w = rng.normal(size=d)
    lam = 0.5

    # 1. Ridge
    ridge_loss = lambda v: float(np.sum((X @ v - y) ** 2) + lam * np.sum(v**2))
    ridge_grad_a = 2.0 * X.T @ (X @ w - y) + 2.0 * lam * w
    ridge_grad_n = numerical_gradient_central(ridge_loss, w, delta=1e-5)
    ridge_hess_a = 2.0 * (X.T @ X + lam * np.eye(d))
    ridge_hess_n = numerical_hessian(ridge_loss, w, delta=1e-4)
    # Kiểm tra xác định dương của Hessian bằng tiêu chuẩn định thức con chính góc trái (Ch.2 Sylvester)
    leading_minors = [float(np.linalg.det(ridge_hess_a[:k, :k])) for k in range(1, d + 1)]
    hess_is_pd = all(m > 1e-10 for m in leading_minors)

    # 2. Logistic L2
    y_bin = (y > np.median(y)).astype(float)
    sigmoid = lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))
    log_loss = lambda v: float(
        np.mean(np.logaddexp(0.0, X @ v) - y_bin * (X @ v)) + 0.5 * lam * np.sum(v**2)
    )
    log_grad_a = (X.T @ (sigmoid(X @ w) - y_bin)) / n + lam * w
    log_grad_n = numerical_gradient_central(log_loss, w, delta=1e-5)

    return {
        "ridge_grad_rel_err": relative_error(ridge_grad_a, ridge_grad_n),
        "ridge_hess_rel_err": relative_error(ridge_hess_a, ridge_hess_n),
        "ridge_hess_leading_minors": leading_minors,
        "ridge_hess_is_pd": hess_is_pd,
        "logistic_grad_rel_err": relative_error(log_grad_a, log_grad_n),
    }
