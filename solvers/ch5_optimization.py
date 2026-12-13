"""Chương 5 – Các bài toán Tối ưu (tổng hợp toàn bộ lõi, QHTT/QP & ứng dụng ML).

Gom từ:
- ch5_optimization/src/mlmath/code1.py  (Kho công thức CH5_F01–F10, kiểm tra lồi, GD, Newton, Lagrange)
- ch5_optimization/src/mlmath/code2.py  (check_feasibility, LP, Nhà xuất bản, Vận tải, Cắt vật liệu, QP, Logistic L2)
- ch5_optimization/src/mlmath/code3.py  (Chapter5Solver & 2 bài tự đặt)
- ch5_optimization/examples/ve_quydao.py (So sánh quỹ đạo GD cố định / Armijo / Momentum vs Newton)
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import linprog, minimize

__all__ = [
    "FORMULA_CATALOG_CH5",
    "numerical_gradient",
    "numerical_hessian",
    "is_convex_by_definition",
    "is_convex_by_hessian",
    "convexity_hessian_scan",
    "gradient_descent",
    "newton_method",
    "solve_lagrange_quadratic",
    "check_feasibility",
    "solve_linear_program",
    "solve_publisher_transport",
    "solve_transportation",
    "solve_cutting_stock",
    "nearest_point_on_polytope",
    "logistic_regression_gd",
    "Chapter5Solver",
    "solve_custom_basic",
    "solve_custom_ml",
    "compare_gd_and_newton_trajectories",
]

FORMULA_CATALOG_CH5: Dict[str, Dict[str, str]] = {
    "CH5_F01_GENERAL_OPT": {
        "name": "Bài toán tối ưu tổng quát",
        "math": r"x^* = \arg\min_{x \in D} f(x)",
    },
    "CH5_F02_CONVEX_SET": {
        "name": "Định nghĩa tập lồi",
        "math": r"\lambda x + (1-\lambda)y \in D,\quad \forall x, y \in D,\; \lambda \in [0, 1]",
    },
    "CH5_F03_CONVEX_FUNCTION": {
        "name": "Định nghĩa hàm lồi",
        "math": r"f(\lambda x + (1-\lambda)y) \le \lambda f(x) + (1-\lambda)f(y)",
    },
    "CH5_F04_HESSIAN": {
        "name": "Kiểm tra hàm lồi bằng Hessian bán xác định dương",
        "math": r"\nabla^2 f(x) \succeq 0\quad (\lambda_{\min}(\nabla^2 f(x)) \ge 0,\; \forall x \in D)",
    },
    "CH5_F05_LINEAR_PROGRAMMING": {
        "name": "Quy hoạch tuyến tính (LP: Nhà xuất bản, Vận tải, Cắt vật liệu)",
        "math": r"\min_x c^T x \quad \text{s.t.}\quad A_{\text{ub}} x \le b_{\text{ub}},\; A_{\text{eq}} x = b_{\text{eq}},\; x \ge 0",
    },
    "CH5_F06_GRADIENT_DESCENT": {
        "name": "Gradient Descent (Bước cố định / Armijo Backtracking / Momentum)",
        "math": r"v_{k+1} = \beta v_k + \nabla f(x_k),\qquad x_{k+1} = x_k - \alpha_k v_{k+1}",
    },
    "CH5_F07_NEWTON": {
        "name": "Phương pháp Newton (Levenberg damping + Armijo)",
        "math": r"x_{k+1} = x_k - \alpha_k \big(\nabla^2 f(x_k) + \mu I\big)^{-1} \nabla f(x_k)",
    },
    "CH5_F08_LAGRANGE": {
        "name": "Nhân tử Lagrange & Hệ điều kiện KKT cho dạng toàn phương",
        "math": r"\begin{pmatrix} 2Q & \mathbf{1} \\ \mathbf{1}^T & 0 \end{pmatrix}\begin{pmatrix} x \\ \lambda \end{pmatrix} = \begin{pmatrix} -c \\ \text{target} \end{pmatrix}",
    },
    "CH5_F09_QUADRATIC_PROGRAMMING": {
        "name": "Quy hoạch toàn phương (Điểm gần nhất trên đa diện lồi)",
        "math": r"\min_x \frac{1}{2}\|x - a\|_2^2 \quad \text{s.t.}\quad Gx \le h",
    },
    "CH5_F10_LOGISTIC_REGRESSION": {
        "name": "Logistic Regression nhị phân có chính quy hóa L2",
        "math": r"\min_w -\frac{1}{n}\sum_{i=1}^n \big[y_i\ln p_i + (1-y_i)\ln(1-p_i)\big] + \frac{\lambda}{2}\|w_{1:}\|_2^2",
    },
}


# ---------------------------------------------------------------------------
# 1. Đạo hàm số & Kiểm tra tính lồi
# ---------------------------------------------------------------------------
def numerical_gradient(f: Callable[[np.ndarray], float], x: ArrayLike, eps: float = 1e-6) -> np.ndarray:
    x_arr = np.asarray(x, dtype=float)
    g = np.zeros_like(x_arr)
    for i in range(len(x_arr)):
        xp, xm = x_arr.copy(), x_arr.copy()
        xp[i] += eps
        xm[i] -= eps
        g[i] = (float(f(xp)) - float(f(xm))) / (2.0 * eps)
    return g


def numerical_hessian(f: Callable[[np.ndarray], float], x: ArrayLike, eps: float = 1e-4) -> np.ndarray:
    x_arr = np.asarray(x, dtype=float)
    n = len(x_arr)
    H = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            ei, ej = np.zeros(n), np.zeros(n)
            ei[i], ej[j] = eps, eps
            H[i, j] = (
                float(f(x_arr + ei + ej))
                - float(f(x_arr + ei - ej))
                - float(f(x_arr - ei + ej))
                + float(f(x_arr - ei - ej))
            ) / (4.0 * eps * eps)
    return 0.5 * (H + H.T)


def is_convex_by_definition(
    f: Callable[[np.ndarray], float],
    dim: int,
    samples: int = 500,
    seed: int = 42,
    tol: float = 1e-7,
) -> bool:
    """Kiểm tra gần đúng định nghĩa hàm lồi bằng lấy mẫu cặp điểm trong [-2, 2]^dim."""
    rng = np.random.default_rng(seed)
    for _ in range(samples):
        x = rng.uniform(-2, 2, dim)
        y = rng.uniform(-2, 2, dim)
        t = rng.uniform(0, 1)
        if float(f(t * x + (1.0 - t) * y)) > t * float(f(x)) + (1.0 - t) * float(f(y)) + tol:
            return False
    return True


def is_convex_by_hessian(
    f: Callable[[np.ndarray], float], x: ArrayLike, tol: float = 1e-6
) -> Tuple[bool, np.ndarray, np.ndarray]:
    """Kiểm tra Hessian bán xác định dương tại một điểm cụ thể."""
    H = numerical_hessian(f, x)
    eigenvalues = np.linalg.eigvalsh(H)
    return bool(np.min(eigenvalues) >= -tol), eigenvalues, H


def convexity_hessian_scan(
    f: Callable[[np.ndarray], float],
    dim: int,
    n_points: int = 200,
    box: float = 2.0,
    seed: int = 0,
    tol: float = 1e-6,
) -> Tuple[bool, float, Optional[np.ndarray]]:
    """Quét Hessian tại nhiều điểm ngẫu nhiên trong [-box, box]^dim."""
    rng = np.random.default_rng(seed)
    min_eig, worst = np.inf, None
    for _ in range(n_points):
        x = rng.uniform(-box, box, dim)
        eig = np.linalg.eigvalsh(numerical_hessian(f, x))
        if eig[0] < min_eig:
            min_eig, worst = float(eig[0]), x
    return bool(min_eig >= -tol), float(min_eig), worst


# ---------------------------------------------------------------------------
# 2. Tối ưu không ràng buộc & Ràng buộc đẳng thức (GD, Newton, Lagrange)
# ---------------------------------------------------------------------------
def gradient_descent(
    f: Callable[[np.ndarray], float],
    grad: Callable[[np.ndarray], np.ndarray],
    x0: ArrayLike,
    learning_rate: float = 0.1,
    max_iter: int = 1000,
    tol: float = 1e-7,
    momentum: float = 0.0,
    backtracking: bool = False,
    diminishing: bool = False,
    c1: float = 1e-4,
) -> Dict[str, Any]:
    """Gradient Descent dừng theo chuẩn gradient ||∇f|| < tol, hỗ trợ Armijo & Momentum reset."""
    x = np.asarray(x0, dtype=float).copy()
    velocity = np.zeros_like(x)
    history = [float(f(x))]
    path = [x.copy()]
    converged = False
    for k in range(max_iter):
        g = np.asarray(grad(x), dtype=float)
        if float(np.linalg.norm(g)) < tol:
            converged = True
            break
        velocity = momentum * velocity + g
        if float(g @ velocity) <= 0.0:
            velocity = g.copy()
        alpha = learning_rate / np.sqrt(k + 1) if diminishing else learning_rate
        if backtracking:
            fx, slope = float(f(x)), float(g @ velocity)
            while alpha > 1e-14 and float(f(x - alpha * velocity)) > fx - c1 * alpha * slope:
                alpha *= 0.5
            if alpha <= 1e-14:
                break
        x = x - alpha * velocity
        history.append(float(f(x)))
        path.append(x.copy())
    g_final = np.asarray(grad(x), dtype=float)
    grad_norm = float(np.linalg.norm(g_final))
    converged = converged or bool(grad_norm < tol)
    return {
        "x": x,
        "value": float(f(x)),
        "iterations": len(history) - 1,
        "history": np.asarray(history),
        "path": np.asarray(path),
        "converged": converged,
        "grad_norm": grad_norm,
    }


def newton_method(
    f: Callable[[np.ndarray], float],
    grad: Callable[[np.ndarray], np.ndarray],
    hess: Callable[[np.ndarray], np.ndarray],
    x0: ArrayLike,
    max_iter: int = 100,
    tol: float = 1e-8,
    c1: float = 1e-4,
) -> Dict[str, Any]:
    """Phương pháp Newton có Levenberg damping (H + μI) & Armijo backtracking."""
    x = np.asarray(x0, dtype=float).copy()
    history = [float(f(x))]
    path = [x.copy()]
    converged = False
    for _ in range(max_iter):
        g = np.asarray(grad(x), dtype=float)
        if float(np.linalg.norm(g)) < tol:
            converged = True
            break
        H = np.atleast_2d(np.asarray(hess(x), dtype=float))
        mu = 0.0
        while True:
            try:
                np.linalg.cholesky(H + mu * np.eye(len(x)))
                break
            except np.linalg.LinAlgError:
                mu = 1e-3 if mu == 0 else mu * 10.0
        direction = np.linalg.solve(H + mu * np.eye(len(x)), g)
        fx, slope = float(f(x)), float(g @ direction)
        alpha = 1.0
        while alpha > 1e-14 and float(f(x - alpha * direction)) > fx - c1 * alpha * slope:
            alpha *= 0.5
        if alpha <= 1e-14:
            break
        x = x - alpha * direction
        history.append(float(f(x)))
        path.append(x.copy())
    g_final = np.asarray(grad(x), dtype=float)
    grad_norm = float(np.linalg.norm(g_final))
    converged = converged or bool(grad_norm < tol)
    return {
        "x": x,
        "value": float(f(x)),
        "iterations": len(history) - 1,
        "history": np.asarray(history),
        "path": np.asarray(path),
        "converged": converged,
        "grad_norm": grad_norm,
    }


def solve_lagrange_quadratic(Q: ArrayLike, c: ArrayLike, target: float) -> Dict[str, Any]:
    """Giải min x^T Q x + c^T x với ràng buộc sum(x) = target bằng hệ KKT Lagrange."""
    Q_arr = np.asarray(Q, dtype=float)
    c_arr = np.asarray(c, dtype=float).ravel()
    n = len(c_arr)
    if Q_arr.shape != (n, n):
        raise ValueError("Kích thước Q không phù hợp với c.")
    K = np.block([[2.0 * Q_arr, np.ones((n, 1))], [np.ones((1, n)), np.zeros((1, 1))]])
    rhs = np.concatenate([-c_arr, [float(target)]])
    try:
        solution = np.linalg.solve(K, rhs)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Hệ KKT suy biến: Q phải xác định dương trên không gian ràng buộc.") from exc
    x, lam = solution[:-1], float(solution[-1])
    # Đối xứng hóa kiểm tra điều kiện KKT: (Q + Q^T)x + c + lam*1 = 0 và sum(x) = target
    stationarity_err = float(np.linalg.norm((Q_arr + Q_arr.T) @ x + c_arr + lam * np.ones(n)))
    constraint_err = abs(float(np.sum(x)) - float(target))
    return {
        "x": x,
        "lambda": lam,
        "value": float(x @ Q_arr @ x + c_arr @ x),
        "kkt_stationarity_err": stationarity_err,
        "kkt_constraint_err": constraint_err,
    }


# ---------------------------------------------------------------------------
# 3. Quy hoạch tuyến tính (LP), QP & Logistic Regression L2
# ---------------------------------------------------------------------------
def check_feasibility(
    x: ArrayLike,
    A_ub: Optional[ArrayLike] = None,
    b_ub: Optional[ArrayLike] = None,
    A_eq: Optional[ArrayLike] = None,
    b_eq: Optional[ArrayLike] = None,
    bounds: Optional[Sequence[Tuple[Optional[float], Optional[float]]]] = None,
    tol: float = 1e-7,
) -> Dict[str, Any]:
    """Kiểm tra độc lập nghiệm x có thỏa mọi ràng buộc (không phụ thuộc linprog)."""
    x_arr = np.asarray(x, dtype=float)
    worst = 0.0
    if A_ub is not None:
        worst = max(worst, float(np.max(np.asarray(A_ub, float) @ x_arr - np.asarray(b_ub, float))))
    if A_eq is not None:
        worst = max(worst, float(np.max(np.abs(np.asarray(A_eq, float) @ x_arr - np.asarray(b_eq, float)))))
    bnds = [(0.0, None)] * len(x_arr) if bounds is None else bounds
    for xi, (lo, hi) in zip(x_arr, bnds):
        if lo is not None:
            worst = max(worst, float(lo - xi))
        if hi is not None:
            worst = max(worst, float(xi - hi))
    return {"feasible": bool(worst <= tol), "max_violation": max(worst, 0.0)}


def solve_linear_program(
    c: ArrayLike,
    A_ub: Optional[ArrayLike] = None,
    b_ub: Optional[ArrayLike] = None,
    A_eq: Optional[ArrayLike] = None,
    b_eq: Optional[ArrayLike] = None,
    bounds: Optional[Sequence[Tuple[Optional[float], Optional[float]]]] = None,
    maximize: bool = False,
) -> Dict[str, Any]:
    """Giải QHTT bằng scipy.optimize.linprog (HiGHS) kèm kiểm tra ràng buộc độc lập."""
    c_arr = np.asarray(c, dtype=float)
    objective = -c_arr if maximize else c_arr
    result = linprog(objective, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not result.success:
        raise ValueError("Không tìm được nghiệm tối ưu: " + result.message)
    value = -float(result.fun) if maximize else float(result.fun)
    check = check_feasibility(result.x, A_ub, b_ub, A_eq, b_eq, bounds)
    if not check["feasible"]:
        raise ValueError(f"Nghiệm trả về vi phạm ràng buộc: {check['max_violation']:.3e}")
    return {
        "x": result.x,
        "value": value,
        "success": result.success,
        "message": result.message,
        "feasible": check["feasible"],
        "max_violation": check["max_violation"],
    }


def solve_publisher_transport() -> Dict[str, Any]:
    """Bài nhà xuất bản: chuyển 800 sách tới A, 600 tới B từ kho C(1000) và D(800)."""
    c = [50, 80, 100, 40]
    A_eq = [[1, 0, 1, 0], [0, 1, 0, 1]]
    b_eq = [800, 600]
    A_ub = [[1, 1, 0, 0], [0, 0, 1, 1]]
    b_ub = [1000, 800]
    return solve_linear_program(c, A_ub, b_ub, A_eq, b_eq, bounds=[(0, None)] * 4)


def solve_transportation(cost: ArrayLike, supply: ArrayLike, demand: ArrayLike) -> Dict[str, Any]:
    """Bài toán vận tải cân bằng (tổng cung == tổng cầu)."""
    cost_arr = np.asarray(cost, dtype=float)
    sup = np.asarray(supply, dtype=float).ravel()
    dem = np.asarray(demand, dtype=float).ravel()
    m, n = cost_arr.shape
    if len(sup) != m or len(dem) != n:
        raise ValueError("Kích thước cung, cầu và ma trận chi phí không khớp.")
    if not np.isclose(np.sum(sup), np.sum(dem)):
        raise ValueError(
            f"Bài toán chưa cân bằng (tổng cung = {np.sum(sup):g} ≠ tổng cầu = {np.sum(dem):g}). "
            "Cần thêm điểm phát/thu giả trước khi giải."
        )
    A_eq, b_eq = [], []
    for i in range(m):
        row = np.zeros((m, n))
        row[i, :] = 1.0
        A_eq.append(row.ravel())
        b_eq.append(sup[i])
    for j in range(n):
        row = np.zeros((m, n))
        row[:, j] = 1.0
        A_eq.append(row.ravel())
        b_eq.append(dem[j])
    res = solve_linear_program(
        cost_arr.ravel(), A_eq=np.asarray(A_eq), b_eq=np.asarray(b_eq), bounds=[(0, None)] * (m * n)
    )
    res["shipment"] = res["x"].reshape(m, n)
    return res


def solve_cutting_stock(pattern_matrix: ArrayLike, demand: ArrayLike, waste: ArrayLike) -> Dict[str, Any]:
    """Mô hình cắt thanh vật liệu theo các mẫu cắt đã liệt kê (tối thiểu hóa vật liệu dư)."""
    A = np.asarray(pattern_matrix, dtype=float)
    dem = np.asarray(demand, dtype=float).ravel()
    wst = np.asarray(waste, dtype=float).ravel()
    if A.ndim != 2 or A.shape[0] != len(dem) or A.shape[1] != len(wst):
        raise ValueError("Dữ liệu mẫu cắt không đúng kích thước.")
    result = linprog(wst, A_ub=-A, b_ub=-dem, bounds=[(0, None)] * A.shape[1], method="highs")
    if not result.success:
        raise ValueError("Không giải được bài toán cắt vật liệu: " + result.message)
    check = check_feasibility(result.x, A_ub=-A, b_ub=-dem)
    return {
        "cuts": result.x,
        "waste": float(result.fun),
        "produced": A @ result.x,
        "feasible": check["feasible"],
        "max_violation": check["max_violation"],
    }


def nearest_point_on_polytope(
    a: ArrayLike, G: ArrayLike, h: ArrayLike, x0: Optional[ArrayLike] = None
) -> Dict[str, Any]:
    """Quy hoạch toàn phương: tìm điểm x gần a nhất sao cho Gx <= h bằng SLSQP."""
    a_arr = np.asarray(a, dtype=float).ravel()
    G_arr = np.asarray(G, dtype=float)
    h_arr = np.asarray(h, dtype=float).ravel()
    objective = lambda x: 0.5 * float(np.sum((x - a_arr) ** 2))
    gradient = lambda x: x - a_arr
    constraints = [{"type": "ineq", "fun": lambda x: h_arr - G_arr @ x, "jac": lambda x: -G_arr}]
    init = np.zeros_like(a_arr) if x0 is None else np.asarray(x0, dtype=float).ravel()
    result = minimize(
        objective,
        init,
        jac=gradient,
        constraints=constraints,
        method="SLSQP",
        options={"maxiter": 1000, "ftol": 1e-10},
    )
    if not result.success:
        raise ValueError("Không tìm được điểm khả thi: " + result.message)
    return {
        "x": result.x,
        "distance": float(np.linalg.norm(result.x - a_arr)),
        "objective": float(result.fun),
        "success": result.success,
    }


def logistic_regression_gd(
    X: ArrayLike,
    y: ArrayLike,
    learning_rate: float = 0.5,
    lam: float = 0.01,
    max_iter: int = 20_000,
    tol: float = 1e-6,
) -> Dict[str, Any]:
    """Logistic Regression + L2 (không phạt hệ số chặn) bằng Gradient Descent."""
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    y_arr = np.asarray(y, dtype=float).ravel()
    X1 = np.column_stack([np.ones(len(X_arr)), X_arr])
    w = np.zeros(X1.shape[1], dtype=float)

    def sigmoid(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))

    history: List[float] = []
    grad_norm, converged = np.inf, False
    for _ in range(max_iter):
        p = sigmoid(X1 @ w)
        loss = -float(np.mean(y_arr * np.log(p + 1e-12) + (1.0 - y_arr) * np.log(1.0 - p + 1e-12)))
        loss += 0.5 * lam * float(np.sum(w[1:] ** 2))
        history.append(loss)
        grad = (X1.T @ (p - y_arr)) / float(len(y_arr))
        grad[1:] += lam * w[1:]
        grad_norm = float(np.linalg.norm(grad))
        if grad_norm < tol:
            converged = True
            break
        w -= learning_rate * grad

    def _predict_proba(data: ArrayLike) -> np.ndarray:
        D = np.asarray(data, dtype=float)
        if D.ndim == 1:
            D = D[:, None]
        return sigmoid(np.column_stack([np.ones(len(D)), D]) @ w)

    return {
        "weights": w,
        "history": np.asarray(history),
        "converged": converged,
        "grad_norm": grad_norm,
        "predict_proba": _predict_proba,
        "predict": lambda data: (_predict_proba(data) >= 0.5).astype(int),
    }


# ---------------------------------------------------------------------------
# 4. Bộ phân tích & Hai bài tự đặt + So sánh quỹ đạo GD/Newton
# ---------------------------------------------------------------------------
class Chapter5Solver:
    """Bộ phân tích và đề xuất công thức cho các dạng bài Chương 5."""

    def analyze(self, problem: Dict[str, Any]) -> Dict[str, Any]:
        task = problem["task"]
        plan: Dict[str, Any] = {"task": task, "valid": True, "observations": [], "formulas": []}
        mapping = {
            "convexity": (
                "Kiểm tra tính lồi bằng lấy mẫu định nghĩa và quét Hessian nhiều điểm.",
                ["CH5_F02_CONVEX_SET", "CH5_F03_CONVEX_FUNCTION", "CH5_F04_HESSIAN"],
            ),
            "linear_programming": (
                "Bài toán có hàm mục tiêu và hệ ràng buộc tuyến tính.",
                ["CH5_F01_GENERAL_OPT", "CH5_F05_LINEAR_PROGRAMMING"],
            ),
            "gradient_descent": (
                "Tìm cực tiểu không ràng buộc bằng cập nhật theo hướng ngược gradient.",
                ["CH5_F06_GRADIENT_DESCENT"],
            ),
            "newton": (
                "Cập nhật bậc hai sử dụng cả Gradient và Hessian (kèm Levenberg damping).",
                ["CH5_F07_NEWTON"],
            ),
            "lagrange": (
                "Tối ưu dạng toàn phương với ràng buộc đẳng thức tuyến tính (hệ KKT).",
                ["CH5_F08_LAGRANGE"],
            ),
            "quadratic_programming": (
                "Hàm mục tiêu toàn phương trên đa diện lồi Gx <= h.",
                ["CH5_F09_QUADRATIC_PROGRAMMING"],
            ),
            "logistic_regression": (
                "Bài toán phân loại nhị phân có chính quy hóa L2.",
                ["CH5_F10_LOGISTIC_REGRESSION"],
            ),
        }
        if task in mapping:
            obs, fids = mapping[task]
            plan["observations"].append(obs)
            plan["formulas"] = fids
        else:
            plan["valid"] = False
            plan["observations"].append(f"Chưa hỗ trợ dạng bài toán: {task}")
        return plan


def solve_custom_basic() -> Dict[str, Any]:
    """Bài cơ bản tự đặt Chương 5: min (x-2)^2 + 2(y+1)^2 (nghiệm đúng (2, -1))."""
    f = lambda z: (z[0] - 2.0) ** 2 + 2.0 * (z[1] + 1.0) ** 2
    grad = lambda z: np.array([2.0 * (z[0] - 2.0), 4.0 * (z[1] + 1.0)])
    hess = lambda z: np.array([[2.0, 0.0], [0.0, 4.0]])
    gd = gradient_descent(f, grad, [0.0, 0.0], learning_rate=0.2, max_iter=500, backtracking=True)
    nt = newton_method(f, grad, hess, [0.0, 0.0])
    return {"gradient_descent": gd, "newton": nt, "minimum_expected": [2.0, -1.0]}


def solve_custom_ml() -> Dict[str, Any]:
    """Bài ứng dụng ML tự đặt Chương 5: phân loại nhị phân bằng Logistic Regression L2."""
    X = np.array([[0.5], [1.0], [1.5], [2.0], [3.0], [3.5], [4.0], [4.5]])
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    return logistic_regression_gd(X, y, learning_rate=0.5, lam=0.01)


def compare_gd_and_newton_trajectories(
    x0: Sequence[float] = (-2.0, 2.0),
    lr_fixed: float = 0.1,
    momentum: float = 0.8,
) -> Dict[str, Dict[str, Any]]:
    """Chạy 4 phương pháp tối ưu trên f(x,y)=(x-2)²+2(y+1)² để so sánh quỹ đạo (từ ve_quydao.py)."""
    f = lambda z: (z[0] - 2.0) ** 2 + 2.0 * (z[1] + 1.0) ** 2
    grad = lambda z: np.array([2.0 * (z[0] - 2.0), 4.0 * (z[1] + 1.0)])
    hess = lambda z: np.array([[2.0, 0.0], [0.0, 4.0]])
    x_init = np.asarray(x0, dtype=float)
    return {
        f"GD bước cố định ({lr_fixed:g})": gradient_descent(f, grad, x_init, learning_rate=lr_fixed),
        "GD Armijo backtracking": gradient_descent(f, grad, x_init, learning_rate=1.0, backtracking=True),
        f"GD Momentum ({momentum:g})": gradient_descent(f, grad, x_init, learning_rate=0.05, momentum=momentum),
        "Newton (Levenberg)": newton_method(f, grad, hess, x_init),
    }
