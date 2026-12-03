"""Bài 6.3: Ước lượng Bình phương Bé nhất (OLS).

- Hồi quy tuyến tính đơn f(x) = a + b*x bằng công thức đóng.
- Dạng tổng quát (đa thức bậc p, hồi quy bội nhiều biến) bằng:
  1. Phương trình chuẩn (X^T X)^{-1} X^T y sử dụng nghịch đảo Gauss–Jordan tự cài (Chương 1).
  2. Tối ưu hóa hàm mất mát bình phương bằng Gradient của Chương 3 & Gradient Descent của Chương 5.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from .foundations_ch1_3_5 import gauss_jordan_inverse, gradient_descent, numerical_gradient


def ols_simple_closed_form(x: ArrayLike, y: ArrayLike) -> dict[str, float]:
    """Hồi quy tuyến tính đơn f(x) = a + b*x bằng công thức đóng."""
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)

    if x_arr.ndim != 1 or y_arr.ndim != 1 or x_arr.size < 2 or x_arr.size != y_arr.size:
        raise ValueError("x và y phải là mảng 1 chiều cùng độ dài n >= 2.")

    x_bar = float(np.mean(x_arr))
    y_bar = float(np.mean(y_arr))
    dx = x_arr - x_bar
    dy = y_arr - y_bar

    ss_xx = float(np.dot(dx, dx))
    if ss_xx <= 1e-14:
        raise ValueError("Phương sai của x bằng 0 (mọi giá trị x trùng nhau), không xác định hệ số góc b.")

    b = float(np.dot(dx, dy)) / ss_xx
    a = y_bar - b * x_bar

    y_pred = a + b * x_arr
    ss_res = float(np.sum((y_arr - y_pred) ** 2))
    ss_tot = float(np.dot(dy, dy))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-15 else 1.0

    return {
        "intercept_a": a,
        "slope_b": b,
        "r2": r2,
        "mse": ss_res / x_arr.size,
    }


def build_polynomial_design_matrix(x: ArrayLike, degree: int) -> np.ndarray:
    """Tạo ma trận thiết kế Vandermonde [1, x, x^2, ..., x^degree] cho hồi quy đa thức."""
    x_arr = np.asarray(x, dtype=float)
    if x_arr.ndim != 1 or x_arr.size == 0 or degree < 0:
        raise ValueError("x phải 1D khác rỗng và bậc đa thức degree >= 0.")
    return np.column_stack([x_arr**k for k in range(degree + 1)])


def ols_normal_equation(
    X: ArrayLike,
    y: ArrayLike,
    fit_intercept: bool = True,
) -> dict[str, np.ndarray | float]:
    """Giải OLS tổng quát beta_hat = (X_aug^T X_aug)^{-1} X_aug^T y bằng nghịch đảo Chương 1."""
    X_mat = np.asarray(X, dtype=float)
    y_vec = np.asarray(y, dtype=float)

    if X_mat.ndim == 1:
        X_mat = X_mat[:, None]
    if X_mat.ndim != 2 or y_vec.ndim != 1 or X_mat.shape[0] != y_vec.size:
        raise ValueError("Kích thước X và y không hợp lệ.")

    n = X_mat.shape[0]
    X_design = np.column_stack([np.ones(n, dtype=float), X_mat]) if fit_intercept else X_mat
    if n < X_design.shape[1]:
        raise ValueError("Số quan sát n nhỏ hơn số tham số cần ước lượng (hệ thiếu hạng).")

    xtx = X_design.T @ X_design
    xtx_inv = gauss_jordan_inverse(xtx)
    beta_hat = xtx_inv @ (X_design.T @ y_vec)

    y_pred = X_design @ beta_hat
    residuals = y_vec - y_pred
    mse = float(np.mean(residuals**2))

    return {
        "coefficients": beta_hat,
        "predictions": y_pred,
        "mse": mse,
        "xtx_inverse": xtx_inv,
    }


def ols_gradient_optimization(
    X: ArrayLike,
    y: ArrayLike,
    fit_intercept: bool = True,
    use_numerical_grad: bool = False,
    max_iter: int = 3_000,
    tol: float = 1e-10,
) -> dict[str, object]:
    """Giải OLS tổng quát bằng tối ưu hóa Gradient (kết hợp Chương 3 và Chương 5).

    Chuẩn hóa cột đặc trưng nội bộ giúp số điều kiện (condition number) nhỏ lại khi bậc đa thức cao,
    sau đó biến đổi tuyến tính nghiệm trở lại hệ tọa độ gốc chính xác tuyệt đối.
    """
    X_mat = np.asarray(X, dtype=float)
    y_vec = np.asarray(y, dtype=float)
    if X_mat.ndim == 1:
        X_mat = X_mat[:, None]

    n, d = X_mat.shape
    if fit_intercept:
        col_means = np.mean(X_mat, axis=0)
        col_stds = np.std(X_mat, axis=0)
        col_stds = np.where(col_stds > 1e-12, col_stds, 1.0)
        X_scaled = (X_mat - col_means) / col_stds
        Z = np.column_stack([np.ones(n, dtype=float), X_scaled])
    else:
        col_means = np.zeros(d, dtype=float)
        col_stds = np.std(X_mat, axis=0)
        col_stds = np.where(col_stds > 1e-12, col_stds, 1.0)
        Z = X_mat / col_stds

    def loss_fn(w: np.ndarray) -> float:
        r = Z @ w - y_vec
        return 0.5 * float(np.dot(r, r)) / float(n)

    def analytic_grad(w: np.ndarray) -> np.ndarray:
        return (Z.T @ (Z @ w - y_vec)) / float(n)

    init_w = np.zeros(Z.shape[1], dtype=float)
    # Kiểm chứng chéo gradient giải tích với numerical_gradient của Chương 3 tại điểm đầu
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

    # Khôi phục hệ số về thang đo gốc của X
    if fit_intercept:
        slopes_orig = w_opt[1:] / col_stds
        intercept_orig = w_opt[0] - float(np.dot(col_means, slopes_orig))
        beta_orig = np.concatenate([[intercept_orig], slopes_orig])
    else:
        beta_orig = w_opt / col_stds

    return {
        "coefficients": beta_orig,
        "iterations": opt_res["iterations"],
        "converged": opt_res["converged"],
        "grad_check_max_diff": grad_diff,
    }


def ols_polynomial_fit(x: ArrayLike, y: ArrayLike, degree: int) -> dict[str, object]:
    """Hồi quy đa thức f(x) = beta_0 + beta_1*x + ... + beta_p*x^p bằng phương trình chuẩn & gradient."""
    X_poly = build_polynomial_design_matrix(x, degree)[:, 1:] if degree >= 1 else np.empty((len(np.asarray(x)), 0))
    ne_res = ols_normal_equation(X_poly, y, fit_intercept=True)
    gd_res = ols_gradient_optimization(X_poly, y, fit_intercept=True)
    return {
        "coefficients_asc": ne_res["coefficients"],  # Thứ tự [beta_0, beta_1, ..., beta_p]
        "coefficients_desc": ne_res["coefficients"][::-1],  # Tương thích thứ tự np.polyfit
        "coefficients_grad_asc": gd_res["coefficients"],
        "mse": ne_res["mse"],
    }
