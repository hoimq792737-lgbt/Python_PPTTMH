"""Bài 6.0: Các thuật toán nền tảng kế thừa từ Chương 1, 2, 3 và 5.

- Chương 1: Khử Gauss–Jordan có chọn phần tử trụ cột (partial pivoting) tính nghịch đảo A^{-1}
  và log(|det A|), không gọi np.linalg.inv.
- Chương 2: Khai triển Cholesky A = L @ L.T cho ma trận đối xứng xác định dương.
- Chương 3: Gradient xấp xỉ số bằng sai phân trung tâm bậc hai O(h^2).
- Chương 5: Thuật toán Gradient Ascent / Gradient Descent kèm Armijo backtracking line search.
"""

from __future__ import annotations

from collections.abc import Callable
import numpy as np
from numpy.typing import ArrayLike


def gauss_jordan_inverse(matrix: ArrayLike, pivot_tol: float = 1e-12) -> np.ndarray:
    """Tính ma trận nghịch đảo A^{-1} bằng phương pháp khử Gauss–Jordan có chọn trụ (Chương 1).

    Ném ValueError nếu ma trận không vuông hoặc suy biến (|pivot| <= pivot_tol).
    """
    A = np.asarray(matrix, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
        raise ValueError(f"Ma trận cần nghịch đảo phải vuông khác rỗng, nhận được shape {A.shape}.")
    if not np.all(np.isfinite(A)):
        raise ValueError("Ma trận chứa NaN hoặc Inf.")

    n = A.shape[0]
    aug = np.hstack([A.copy(), np.eye(n, dtype=float)])

    for col in range(n):
        # Partial pivoting: tìm hàng từ col..n-1 có trị tuyệt đối lớn nhất
        pivot_rel = int(np.argmax(np.abs(aug[col:, col])))
        pivot_row = col + pivot_rel
        pivot_val = aug[pivot_row, col]

        if abs(pivot_val) <= pivot_tol:
            raise ValueError(
                f"Ma trận suy biến hoặc gần suy biến tại cột {col} (|pivot| = {abs(pivot_val):.3e})."
            )

        if pivot_row != col:
            aug[[col, pivot_row]] = aug[[pivot_row, col]]

        # Chuẩn hóa hàng trụ về 1
        aug[col] /= aug[col, col]

        # Khử toàn bộ các hàng khác ở cột hiện tại về 0
        for row in range(n):
            if row != col and aug[row, col] != 0.0:
                factor = aug[row, col]
                aug[row] -= factor * aug[col]

    return aug[:, n:]


def cholesky_spd(matrix: ArrayLike, sym_tol: float = 1e-8) -> np.ndarray:
    """Khai triển Cholesky A = L @ L.T (Chương 2) cho ma trận đối xứng xác định dương."""
    A = np.asarray(matrix, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
        raise ValueError("Ma trận phải vuông khác rỗng.")
    if np.max(np.abs(A - A.T)) > sym_tol:
        raise ValueError("Ma trận phải đối xứng.")

    A_sym = 0.5 * (A + A.T)
    n = A_sym.shape[0]
    L = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1):
            s = float(np.dot(L[i, :j], L[j, :j]))
            if i == j:
                diag = A_sym[i, i] - s
                if diag <= 1e-14:
                    raise ValueError("Ma trận không xác định dương.")
                L[i, j] = float(np.sqrt(diag))
            else:
                L[i, j] = (A_sym[i, j] - s) / L[j, j]
    return L


def numerical_gradient(
    func: Callable[[np.ndarray], float],
    theta: ArrayLike,
    eps: float = 1e-6,
) -> np.ndarray:
    """Tính gradient số bằng công thức sai phân trung tâm bậc hai (Chương 3):

        df / d(theta_j) ≈ (f(theta + eps*e_j) - f(theta - eps*e_j)) / (2 * eps).
    """
    th = np.asarray(theta, dtype=float).copy()
    grad = np.empty_like(th, dtype=float)

    it = np.nditer(th, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        orig = th[idx]
        step = eps * max(1.0, abs(float(orig)))

        th[idx] = orig + step
        f_plus = float(func(th))

        th[idx] = orig - step
        f_minus = float(func(th))

        th[idx] = orig
        grad[idx] = (f_plus - f_minus) / (2.0 * step)
        it.iternext()

    return grad


def gradient_ascent(
    log_likelihood_fn: Callable[[np.ndarray], float],
    init_theta: ArrayLike,
    grad_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    lr: float = 0.5,
    max_iter: int = 2_000,
    tol: float = 1e-9,
) -> dict[str, object]:
    """Cực đại hóa hàm mục tiêu khả vi bằng Gradient Ascent kèm Armijo line search (Chương 5).

    Nếu không truyền grad_fn giải tích, thuật toán tự động gọi numerical_gradient (Chương 3).
    """
    theta = np.asarray(init_theta, dtype=float).copy()
    g_fn = grad_fn if grad_fn is not None else (lambda t: numerical_gradient(log_likelihood_fn, t))

    f_val = float(log_likelihood_fn(theta))
    history = [f_val]
    converged = False
    n_iters = 0

    for it in range(1, max_iter + 1):
        n_iters = it
        grad = np.asarray(g_fn(theta), dtype=float)
        grad_norm = float(np.linalg.norm(grad))
        if grad_norm <= tol:
            converged = True
            break

        # Armijo backtracking line search đảm bảo hàm mục tiêu tăng đơn điệu
        step = lr
        grad_sq = grad_norm * grad_norm
        accepted = False
        for _ in range(35):
            cand = theta + step * grad
            cand_val = float(log_likelihood_fn(cand))
            if np.isfinite(cand_val) and cand_val >= f_val + 1e-4 * step * grad_sq:
                theta = cand
                f_val = cand_val
                accepted = True
                break
            step *= 0.5

        history.append(f_val)
        if not accepted or step * grad_norm <= tol * 1e-2:
            converged = grad_norm <= 1e-5
            break

    return {
        "theta": theta,
        "optimal_value": f_val,
        "iterations": n_iters,
        "converged": converged,
        "history": np.asarray(history, dtype=float),
    }


def gradient_descent(
    loss_fn: Callable[[np.ndarray], float],
    init_theta: ArrayLike,
    grad_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    lr: float = 0.5,
    max_iter: int = 2_000,
    tol: float = 1e-9,
) -> dict[str, object]:
    """Cực tiểu hóa hàm mất mát L(theta) bằng cách cực đại hóa -L(theta) (Chương 5)."""
    neg_grad = (lambda t: -np.asarray(grad_fn(t), dtype=float)) if grad_fn is not None else None
    res = gradient_ascent(
        log_likelihood_fn=lambda t: -float(loss_fn(t)),
        init_theta=init_theta,
        grad_fn=neg_grad,
        lr=lr,
        max_iter=max_iter,
        tol=tol,
    )
    return {
        "theta": res["theta"],
        "optimal_loss": -float(res["optimal_value"]),
        "iterations": res["iterations"],
        "converged": res["converged"],
        "history": -np.asarray(res["history"], dtype=float),
    }
