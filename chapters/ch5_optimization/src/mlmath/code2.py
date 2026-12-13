import numpy as np
from scipy.optimize import linprog, minimize

# ==============================================================================
# 1. QUY HOẠCH TUYẾN TÍNH
# ==============================================================================
def check_feasibility(x, A_ub=None, b_ub=None, A_eq=None, b_eq=None,
                      bounds=None, tol=1e-7):
    """Kiểm tra độc lập nghiệm x có thỏa mọi ràng buộc không (không phụ thuộc linprog)."""
    x = np.asarray(x, dtype=float)
    worst = 0.0
    if A_ub is not None:
        worst = max(worst, float(np.max(np.asarray(A_ub, float) @ x - np.asarray(b_ub, float))))
    if A_eq is not None:
        worst = max(worst, float(np.max(np.abs(np.asarray(A_eq, float) @ x - np.asarray(b_eq, float)))))
    if bounds is None:
        bounds = [(0, None)] * len(x)
    for xi, (lo, hi) in zip(x, bounds):
        if lo is not None:
            worst = max(worst, float(lo - xi))
        if hi is not None:
            worst = max(worst, float(xi - hi))
    return {"feasible": bool(worst <= tol), "max_violation": max(worst, 0.0)}


def solve_linear_program(c, A_ub=None, b_ub=None, A_eq=None, b_eq=None,
                         bounds=None, maximize=False):
    """Giải QHTT bằng scipy.optimize.linprog (dùng làm bộ giải số)."""
    c = np.asarray(c, dtype=float)
    objective = -c if maximize else c
    result = linprog(objective, A_ub=A_ub, b_ub=b_ub,
                     A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not result.success:
        raise ValueError("Không tìm được nghiệm tối ưu: " + result.message)
    value = -result.fun if maximize else result.fun
    check = check_feasibility(result.x, A_ub, b_ub, A_eq, b_eq, bounds)
    if not check["feasible"]:
        raise ValueError("Nghiệm trả về vi phạm ràng buộc: %.3e" % check["max_violation"])
    return {"x": result.x, "value": float(value), "success": result.success,
            "message": result.message, "feasible": check["feasible"],
            "max_violation": check["max_violation"]}


def solve_publisher_transport():
    """
    Bài nhà xuất bản trong bài giảng:
    Cần chuyển 800 sách tới A, 600 sách tới B.
    Kho C có 1000, kho D có 800; chi phí lần lượt 50, 80, 100, 40.
    """
    c = [50, 80, 100, 40]
    A_eq = [[1, 0, 1, 0], [0, 1, 0, 1]]
    b_eq = [800, 600]
    A_ub = [[1, 1, 0, 0], [0, 0, 1, 1]]
    b_ub = [1000, 800]
    return solve_linear_program(c, A_ub, b_ub, A_eq, b_eq,
                                bounds=[(0, None)] * 4)


def solve_transportation(cost, supply, demand, allow_unbalanced: bool = False):
    """Bài toán vận tải cân bằng (mặc định) hoặc vận tải mở khi allow_unbalanced=True."""
    cost = np.asarray(cost, dtype=float)
    supply = np.asarray(supply, dtype=float)
    demand = np.asarray(demand, dtype=float)
    m, n = cost.shape
    if len(supply) != m or len(demand) != n:
        raise ValueError("Kích thước cung, cầu và ma trận chi phí không khớp.")

    total_supply = float(np.sum(supply))
    total_demand = float(np.sum(demand))
    dummy_type = "none"
    if not np.isclose(total_supply, total_demand):
        if not allow_unbalanced:
            raise ValueError("Bài toán chưa cân bằng. Cần thêm điểm giả trước khi giải.")
        diff = total_supply - total_demand
        if diff > 0:
            # Thừa cung -> thêm điểm thu giả (cột chi phí 0)
            cost = np.hstack([cost, np.zeros((m, 1), dtype=float)])
            demand = np.append(demand, diff)
            dummy_type = "dummy_demand"
        else:
            # Thiếu cung -> thêm điểm phát giả (hàng chi phí 0)
            cost = np.vstack([cost, np.zeros((1, n), dtype=float)])
            supply = np.append(supply, -diff)
            dummy_type = "dummy_supply"
        m, n = cost.shape

    A_eq, b_eq = [], []
    for i in range(m):
        row = np.zeros((m, n))
        row[i, :] = 1
        A_eq.append(row.ravel())
        b_eq.append(supply[i])
    for j in range(n):
        row = np.zeros((m, n))
        row[:, j] = 1
        A_eq.append(row.ravel())
        b_eq.append(demand[j])
    res = solve_linear_program(cost.ravel(), A_eq=np.asarray(A_eq),
                               b_eq=np.asarray(b_eq),
                               bounds=[(0, None)] * (m * n))
    res["shipment"] = res["x"].reshape(m, n)
    res["dummy_type"] = dummy_type
    return res


def solve_cutting_stock(pattern_matrix, demand, waste):
    """
    Mô hình cắt vật liệu theo các mẫu cắt đã liệt kê.
    pattern_matrix[i,j] = số đoạn loại i thu được từ mẫu cắt j.
    """
    A = np.asarray(pattern_matrix, dtype=float)
    demand = np.asarray(demand, dtype=float)
    waste = np.asarray(waste, dtype=float)
    if A.ndim != 2 or A.shape[0] != len(demand) or A.shape[1] != len(waste):
        raise ValueError("Dữ liệu mẫu cắt không đúng kích thước.")
    result = linprog(waste, A_ub=-A, b_ub=-demand,
                     bounds=[(0, None)] * A.shape[1], method="highs")
    if not result.success:
        raise ValueError("Không giải được bài toán cắt vật liệu: " + result.message)
    check = check_feasibility(result.x, A_ub=-A, b_ub=-demand)
    return {"cuts": result.x, "waste": float(result.fun),
            "produced": A @ result.x, "feasible": check["feasible"],
            "max_violation": check["max_violation"]}


# ==============================================================================
# 2. QUY HOẠCH TOÀN PHƯƠNG: ĐIỂM GẦN NHẤT TRÊN ĐA DIỆN LỒI
# ==============================================================================
def nearest_point_on_polytope(a, G, h, x0=None):
    """Tìm x gần a nhất sao cho Gx <= h bằng SLSQP."""
    a = np.asarray(a, dtype=float)
    G = np.asarray(G, dtype=float)
    h = np.asarray(h, dtype=float)
    objective = lambda x: 0.5 * np.sum((x - a) ** 2)
    gradient = lambda x: x - a
    constraints = [{"type": "ineq", "fun": lambda x: h - G @ x,
                    "jac": lambda x: -G}]
    if x0 is None:
        x0 = np.zeros_like(a)
    result = minimize(objective, np.asarray(x0, dtype=float),
                      jac=gradient, constraints=constraints, method="SLSQP",
                      options={"maxiter": 1000, "ftol": 1e-10})
    if not result.success:
        raise ValueError("Không tìm được điểm khả thi: " + result.message)
    return {"x": result.x, "distance": float(np.linalg.norm(result.x - a)),
            "objective": float(result.fun), "success": result.success}


# ==============================================================================
# 3. ỨNG DỤNG ML: LOGISTIC REGRESSION TỰ CÀI
# ==============================================================================
def logistic_regression_gd(X, y, learning_rate=0.5, lam=0.01,
                           max_iter=20000, tol=1e-6):
    """Logistic Regression + L2 (không phạt hệ số chặn) bằng gradient descent.
    Dừng khi ||grad|| < tol; trả về cờ converged và grad_norm để kiểm chứng."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    X1 = np.column_stack([np.ones(len(X)), X])
    w = np.zeros(X1.shape[1])

    def sigmoid(z):
        z = np.clip(z, -30, 30)
        return 1 / (1 + np.exp(-z))

    history, grad_norm, converged = [], np.inf, False
    for _ in range(max_iter):
        p = sigmoid(X1 @ w)
        loss = -np.mean(y * np.log(p + 1e-12) +
                        (1 - y) * np.log(1 - p + 1e-12))
        loss += lam * np.sum(w[1:] ** 2) / 2
        history.append(loss)
        grad = X1.T @ (p - y) / len(y)
        grad[1:] += lam * w[1:]
        grad_norm = float(np.linalg.norm(grad))
        if grad_norm < tol:
            converged = True
            break
        w -= learning_rate * grad
    return {"weights": w, "history": np.asarray(history),
            "converged": converged, "grad_norm": grad_norm,
            "predict": lambda data: (sigmoid(np.column_stack(
                [np.ones(len(data)), data]) @ w) >= 0.5).astype(int)}
