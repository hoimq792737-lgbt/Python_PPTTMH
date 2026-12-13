"""Bài 4.6: Vector ngẫu nhiên 2 chiều rời rạc & Cực tiểu hóa Var(sX + (1 - s)Y)."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def _validate_joint_table(
    x_values: ArrayLike,
    y_values: ArrayLike,
    joint_prob: ArrayLike,
    tol: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Kiểm tra tính hợp lệ của bảng phân phối xác suất đồng thời 2 chiều P(X=x_i, Y=y_j)."""
    x = np.asarray(x_values, dtype=float)
    y = np.asarray(y_values, dtype=float)
    P = np.asarray(joint_prob, dtype=float)

    if x.ndim != 1 or y.ndim != 1 or P.ndim != 2:
        raise ValueError("x_values, y_values phải 1D và joint_prob phải là ma trận 2D.")
    if P.shape != (x.size, y.size) or x.size == 0 or y.size == 0:
        raise ValueError(f"Kích thước joint_prob {P.shape} không khớp với ({x.size}, {y.size}).")
    if len(np.unique(x)) != x.size or len(np.unique(y)) != y.size:
        raise ValueError("Các giá trị trong x_values và y_values phải phân biệt đôi một.")
    if np.any(P < -1e-15):
        raise ValueError("Xác suất đồng thời không được âm.")
    P = np.maximum(P, 0.0)
    if abs(float(np.sum(P)) - 1.0) > tol:
        raise ValueError(f"Tổng xác suất đồng thời phải bằng 1, nhận được {np.sum(P):.10f}.")
    return x, y, P


def analyze_bivariate_discrete(
    x_values: ArrayLike,
    y_values: ArrayLike,
    joint_prob: ArrayLike,
) -> dict[str, object]:
    """Tính đầy đủ các đặc trưng của vector ngẫu nhiên rời rạc 2 chiều (X, Y)."""
    x, y, P = _validate_joint_table(x_values, y_values, joint_prob)

    px = np.sum(P, axis=1)  # P(X = x_i)
    py = np.sum(P, axis=0)  # P(Y = y_j)

    ex = float(np.dot(x, px))
    ey = float(np.dot(y, py))
    var_x = float(np.dot((x - ex) ** 2, px))
    var_y = float(np.dot((y - ey) ** 2, py))

    # Hiệp phương sai: sum_{i,j} (x_i - EX)(y_j - EY) P_{ij}
    dx_mat = (x - ex)[:, None]
    dy_mat = (y - ey)[None, :]
    cov_xy = float(np.sum(dx_mat * dy_mat * P))

    if var_x <= 1e-15 or var_y <= 1e-15:
        corr_xy = float("nan")
    else:
        corr_xy = cov_xy / float(np.sqrt(var_x * var_y))
        corr_xy = float(np.clip(corr_xy, -1.0, 1.0))

    # Kỳ vọng có điều kiện E(Y | X = x_i) cho mọi x_i có P(X = x_i) > 0
    cond_ey_given_x: dict[float, float] = {}
    for idx, xi in enumerate(x):
        if px[idx] > 1e-15:
            cond_probs_y = P[idx, :] / px[idx]
            cond_ey_given_x[float(xi)] = float(np.dot(y, cond_probs_y))

    # Kiểm tra độc lập: P_{ij} == px_i * py_j với mọi (i, j)
    is_independent = bool(np.allclose(P, np.outer(px, py), atol=1e-10))

    return {
        "marginal_x": px,
        "marginal_y": py,
        "EX": ex,
        "EY": ey,
        "VarX": var_x,
        "VarY": var_y,
        "CovXY": cov_xy,
        "CorrXY": corr_xy,
        "E_Y_given_X": cond_ey_given_x,
        "is_independent": is_independent,
    }


def conditional_expectation_y_given_x(
    x_target: float,
    x_values: ArrayLike,
    y_values: ArrayLike,
    joint_prob: ArrayLike,
) -> float:
    """Tính kỳ vọng có điều kiện E(Y | X = x_target) tại một giá trị cụ thể x_target."""
    x, y, P = _validate_joint_table(x_values, y_values, joint_prob)
    matches = np.where(np.isclose(x, float(x_target), atol=1e-12))[0]
    if matches.size == 0:
        raise ValueError(f"Giá trị x = {x_target} không có trong bảng phân phối của X.")
    row_idx = int(matches[0])
    px_i = float(np.sum(P[row_idx, :]))
    if px_i <= 1e-15:
        raise ValueError(f"P(X = {x_target}) = 0, phân phối có điều kiện không xác định.")
    return float(np.dot(y, P[row_idx, :] / px_i))


def optimize_portfolio_weight(
    x_values: ArrayLike,
    y_values: ArrayLike,
    joint_prob: ArrayLike,
    clamp_unit_interval: bool = False,
) -> dict[str, float]:
    """Tìm tỷ lệ s để phương sai Var(sX + (1 - s)Y) đạt giá trị nhỏ nhất.

    Đặt g(s) = s^2 Var(X) + (1-s)^2 Var(Y) + 2s(1-s) Cov(X, Y)
             = s^2 Var(X - Y) - 2s (Var(Y) - Cov(X, Y)) + Var(Y).
    Vì Var(X - Y) = Var(X) + Var(Y) - 2Cov(X, Y) >= 0:
    - Nếu Var(X - Y) > 0: s* = (Var(Y) - Cov(X, Y)) / (Var(X) + Var(Y) - 2Cov(X, Y)).
    - Nếu Var(X - Y) == 0: X - Y là hằng số hầu chắc chắn, g(s) không đổi theo s -> chọn s* = 0.5.
    """
    stats = analyze_bivariate_discrete(x_values, y_values, joint_prob)
    vx = float(stats["VarX"])
    vy = float(stats["VarY"])
    cov = float(stats["CovXY"])

    denom = vx + vy - 2.0 * cov  # = Var(X - Y) >= 0
    if denom <= 1e-14:
        s_opt = 0.5
    else:
        s_opt = (vy - cov) / denom

    if clamp_unit_interval:
        s_opt = float(np.clip(s_opt, 0.0, 1.0))

    min_var = (s_opt**2) * vx + ((1.0 - s_opt) ** 2) * vy + 2.0 * s_opt * (1.0 - s_opt) * cov
    min_var = max(0.0, float(min_var))

    return {
        "optimal_s": float(s_opt),
        "min_variance": min_var,
        "VarX": vx,
        "VarY": vy,
        "CovXY": cov,
    }
